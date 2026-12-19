# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CuTe kernel shape and configuration assertions.
# ruff: noqa: S101

"""Gated output operations for the ``mma.sync`` FP16x3 GEMM (:mod:`.mma_fp16x3`; sm80, sm120).

The counterparts of :mod:`..sm90.wgmma_fp16x3_swiglu`, with the same compile-time
:class:`~.gated.GateActivation` objects, saved tensors and results (up to the
GEMMs' own rounding), as :class:`~.output_ops.TileOutputOps` objects:

- :class:`MmaGatedOutputOps`: the CTA tile is 128 x 128 and each thread's
  accumulator columns are ``8 w + 2 q + {0, 1} + 32 n`` (warp column ``w``,
  lane quad position ``q``, ``n < 4``), so value ``i`` and ``i + 32`` of a
  thread are 64 columns apart. :func:`gated_row_permutation` therefore makes
  each 128-column tile ``[value 64 | gate 64]`` of 64 hidden columns, the same
  row order as the sm90 kernel's (it is backend-specific API all the same).
  The first half of the accumulator is partitioned like a 128 x 64 tile of
  ``h``, so no shared memory is needed.
- :class:`MmaGatedGradOutputOps`: ``dh = dy @ W_out`` stays in registers; the
  output operations reads the saved tensors and writes ``[dv | dg]``.

Both apply their column steps (the column scales and ``b_in``) from the
kernel's staged column vectors first (``apply_column_steps``).

Entry points:
    gated_fp16x3_mma(A, b_hi, b_lo, col_inv, bias, save, activation) -> (h, saved)
    gated_grad_fp16x3_mma(dy, b_hi, b_lo, col_inv, saved, activation) -> [dv | dg]
"""

from __future__ import annotations

__all__ = (
    "GATED",
    "GATED_BLOCK",
    "gated_fp16x3_mma",
    "gated_grad_fp16x3_mma",
    "gated_row_permutation",
)

from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch

from nvalchemi_models._kernels.fastf32._backend_contract import GatedKernels
from nvalchemi_models._kernels.fastf32.common.gated import (
    SIGMOID,
    GateActivation,
    gate_activation,
    gated_backward,
    gated_forward_operands,
    gated_forward_steps,
    gated_forward_tile,
    gated_grad_operands,
    gated_outputs,
)
from nvalchemi_models._kernels.fastf32.common.mma_fp16x3 import (
    _GPU_ARCH,
    _bias_arg,
    _kernel,
    _operand,
    _pad_row,
)
from nvalchemi_models._kernels.fastf32.common.output_ops import TileOutputOps

# Hidden columns per gated forward tile: half of the 128-column CTA tile.
GATED_BLOCK = 64


def gated_row_permutation(d_ff: int, device=None) -> torch.Tensor:
    """Row order of ``W_in [2 d_ff, K]`` (``[value | gate]``) for :class:`MmaGatedOutputOps`.

    GEMM column ``128 t + c`` is value row ``64 t + c`` for ``c < 64`` and gate
    row ``d_ff + 64 t + c - 64`` otherwise.
    """
    assert d_ff % GATED_BLOCK == 0, f"d_ff must be a multiple of {GATED_BLOCK}, got {d_ff}"
    blocks = torch.arange(d_ff, device=device).view(-1, GATED_BLOCK)
    return torch.cat((blocks, blocks + d_ff), dim=1).reshape(-1)


class MmaGatedOutputOps(TileOutputOps):
    """``[v | g]`` tile of 64 hidden columns -> ``h = v * f(g)`` (and the saved tensors).

    Operands ``(col_inv, [bias], h, saved0, ...)``: with ``save``, the
    activation's saved tensors other than ``h`` (all outputs ``[M, N / 2]``).
    """

    n_multiple = 2 * GATED_BLOCK

    def __init__(self, activation: GateActivation, save: bool, bias: bool = False):
        self.activation = activation
        self.save = save
        self.steps = gated_forward_steps(bias)
        self.operands = gated_forward_operands(activation, save, self.steps)

    def outputs(self, ops: dict) -> tuple:
        return tuple(ops[op.name] for op in self.operands if op.output)

    @cute.jit
    def apply(self, gemm, thr_mma, thr_out, operands, tile_coord, num_rows, num_cols, acc, total):
        """Accumulator value ``i < 32`` is a value and ``i + 32`` the gate of the
        same hidden element; ``thr_mma`` partitions a 128 x 64 tile like the
        first half of the accumulator (its column mode has stride 32)."""
        ops = self.named(operands)
        self.column_steps(
            gemm, self.steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total
        )
        gated_forward_tile(
            self.activation,
            self.save,
            thr_mma,
            self.outputs(ops),
            (gemm.bM, gemm.bN // 2),
            tile_coord,
            num_rows,
            num_cols,
            acc,
            total,
        )


class MmaGatedGradOutputOps(TileOutputOps):
    """``dh`` tile -> ``(dv, dg) = activation.backward(dh, saved)`` into ``[dv | dg]``.

    Operands ``(col_inv, d_in, saved0, ...)``: the output ``d_in = [dv | dg]``
    (``[M, 2N]``) and the saved tensors (``[M, N]``).
    """

    def __init__(self, activation: GateActivation):
        self.activation = activation
        self.steps = gated_forward_steps(False)
        self.operands = gated_grad_operands(activation, self.steps)

    def saved(self, ops: dict) -> tuple:
        return tuple(ops[f"saved{k}"] for k in range(self.activation.num_saved))

    @cute.jit
    def apply(self, gemm, thr_mma, thr_out, operands, tile_coord, num_rows, num_cols, acc, total):
        ops = self.named(operands)
        self.column_steps(
            gemm, self.steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total
        )
        mD = ops["d_in"]
        width = num_cols
        half_layout = cute.make_layout((num_rows, width), stride=(2 * width, 1))
        mDv = cute.make_tensor(mD.iterator, half_layout)
        mDg = cute.make_tensor(mD.iterator + width, half_layout)
        tCgSaved = [self.tile_part(gemm, thr_mma, t, tile_coord) for t in self.saved(ops)]
        tCgDv = self.tile_part(gemm, thr_mma, mDv, tile_coord)
        tCgDg = self.tile_part(gemm, thr_mma, mDg, tile_coord)
        full_tile = (tile_coord[0] + 1) * gemm.bM <= num_rows and (
            tile_coord[1] + 1
        ) * gemm.bN <= num_cols
        if full_tile:
            saved = []
            for t in tCgSaved:
                r = cute.make_rmem_tensor(t.shape, cutlass.Float32)
                cute.autovec_copy(t, r)
                saved.append(r)
            gated_backward(self.activation, total, acc, saved)
            cute.autovec_copy(total, tCgDv)
            cute.autovec_copy(acc, tCgDg)
        else:
            tCcC = self.tile_part(
                gemm, thr_mma, cute.make_identity_tensor((num_rows, num_cols)), tile_coord
            )
            for i in cutlass.range_constexpr(cute.size(total)):
                if cute.elem_less(tCcC[i], (num_rows, num_cols)):
                    dv, dg = self.activation.backward(total[i], tuple(t[i] for t in tCgSaved))
                    tCgDv[i] = dv
                    tCgDg[i] = dg


# Cache one output operation group per activation, save mode, and bias option.
@lru_cache(maxsize=None)
def _forward_output_ops(
    activation: GateActivation, save: bool, bias: bool = False
) -> MmaGatedOutputOps:
    return MmaGatedOutputOps(activation, save, bias)


@lru_cache(maxsize=None)
def _grad_output_ops(activation: GateActivation) -> MmaGatedGradOutputOps:
    return MmaGatedGradOutputOps(activation)


# ------------
# Host entries
# ------------
def gated_fp16x3_mma(
    A: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    col_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    save: bool = False,
    activation: str | GateActivation = SIGMOID,
    *,
    fold_k: int | None = None,
    gpu_arch: str = _GPU_ARCH,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Gated activation of a GEMM: ``(h, saved)`` with ``h = v * f(g)`` (``[M, N / 2]``).

    ``[v | g] = A @ W_in.T (+ b_in)``; the planes are
    ``pack_fp16x3_weights(W_in[perm])`` and the bias ``b_in[perm]`` with
    ``perm = gated_row_permutation(N // 2)``. ``saved`` is ``()`` unless
    ``save``, else the activation's ``num_saved`` tensors for
    :func:`gated_grad_fp16x3_mma`. ``fold_k`` and ``gpu_arch`` as for
    :func:`~.mma_fp16x3.gemm_fp16x3_mma`.
    """
    activation = gate_activation(activation)
    fn = _kernel(
        _forward_output_ops(activation, save, bias is not None),
        A,
        b_hi,
        b_lo,
        col_inv,
        fold_k,
        gpu_arch,
    )
    A = _operand(A)
    M, N = A.shape[0], b_hi.shape[0]
    bias = _bias_arg(bias, N, A.device)
    if M <= 1:
        if M == 0:
            h = A.new_empty((0, N // 2))
            return h, gated_outputs(h, activation, save)[1]
        h, saved = gated_fp16x3_mma(
            _pad_row(A),
            b_hi,
            b_lo,
            col_inv,
            bias,
            save,
            activation,
            fold_k=fold_k,
            gpu_arch=gpu_arch,
        )
        return h[:1], tuple(t[:1] for t in saved)
    h = A.new_empty((M, N // 2))
    extras, saved = gated_outputs(h, activation, save)
    columns = (col_inv,) if bias is None else (col_inv, bias)
    fn(A, b_hi, b_lo, columns + (h,) + extras)
    return h, saved


def gated_grad_fp16x3_mma(
    dy: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    col_inv: torch.Tensor,
    saved: tuple[torch.Tensor, ...],
    activation: str | GateActivation = SIGMOID,
    *,
    fold_k: int | None = None,
    gpu_arch: str = _GPU_ARCH,
) -> torch.Tensor:
    """``[dv | dg]`` (``[M, 2 N]``) for ``dh = dy @ W_out``; ``saved`` from the forward.

    The planes are ``pack_fp16x3_weights(W_out.T)``; ``[dv | dg]`` is in the
    unpermuted ``W_in`` row order.
    """
    activation = gate_activation(activation)
    fn = _kernel(_grad_output_ops(activation), dy, b_hi, b_lo, col_inv, fold_k, gpu_arch)
    M, N = dy.shape[0], b_hi.shape[0]
    assert len(saved) == activation.num_saved, f"{activation} saves {activation.num_saved}"
    assert all(t.shape == (M, N) for t in saved), "the saved tensors must be [M, N]"
    dy = _operand(dy)
    saved = tuple(_operand(t) for t in saved)
    if M <= 1:
        if M == 0:
            return dy.new_zeros((0, 2 * N))
        return gated_grad_fp16x3_mma(
            _pad_row(dy),
            b_hi,
            b_lo,
            col_inv,
            tuple(_pad_row(t) for t in saved),
            activation,
            fold_k=fold_k,
            gpu_arch=gpu_arch,
        )[:1]
    D = dy.new_empty((M, 2 * N))
    fn(dy, b_hi, b_lo, (col_inv, D) + saved)
    return D


#: This module's gated kernels for the backend registry (:mod:`._backends`).
GATED = GatedKernels(gated_fp16x3_mma, gated_grad_fp16x3_mma, gated_row_permutation, GATED_BLOCK)
