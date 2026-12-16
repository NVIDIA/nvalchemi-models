# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CuTe kernel shape and configuration assertions.
# ruff: noqa: S101

"""Gated (SwiGLU-family) output operations for the sm90 FP16x3 WGMMA GEMM (:mod:`.wgmma_fp16x3`).

They let a gated feed-forward block skip its separate memory-bound activation
kernels (see :mod:`..fp16x3.gated_feed_forward`). Each is an
:class:`~..common.output_ops.TileOutputOps`, compiled into the GEMM kernel itself, and
generic over a compile-time :class:`~..common.gated.GateActivation` (``h = v *
f(g)``; sigmoid, SiLU, GELU-tanh):

- :class:`GatedOutputOps`: ``B`` holds ``W_in`` with its rows permuted
  (:func:`swiglu_row_permutation`) so that each 128-column tile is
  ``[value 64 | gate 64]`` of 64 hidden columns. Fragment value ``i`` and
  ``i + 32`` of a thread are then the value and gate of the same hidden
  element, and the output operations write ``h`` (``[M, N / 2]``) and, with ``save``,
  the activation's saved tensors (``s = sigmoid(g)`` for the sigmoid gate).
- :class:`GatedGradOutputOps`: ``dh = A @ B`` (``A = dy``, ``B = W_out``) never
  leaves registers; the output operations reads the saved tensors and writes
  ``[dv | dg]`` (``[M, 2N]``, the unpermuted ``W_in`` row order) for the
  ``dx = [dv | dg] @ W_in`` GEMM; for the sigmoid gate
  ``[dh * s | dh * h * (1 - s)]``.

Entry points:
    gated_fp16x3_wgmma(A, b_hi, b_lo, col_inv, bias, save, activation) -> (h, saved)
    gated_grad_fp16x3_wgmma(dy, b_hi, b_lo, col_inv, saved, activation) -> [dv | dg]
    swiglu_fp16x3_wgmma(A, b_hi, b_lo, col_inv, bias, save) -> (h, s or None)   # sigmoid
    swiglu_grad_fp16x3_wgmma(dy, b_hi, b_lo, col_inv, h, s) -> [dv | dg]       # sigmoid
"""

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
from nvalchemi_models._kernels.fastf32.common.output_ops import TileOutputOps
from nvalchemi_models._kernels.fastf32.sm90.wgmma_fp16x3 import (
    _bias_arg,
    _kernel,
    _operand,
    _pad_row,
)

# Hidden columns per gated forward tile: half of the 128-column GEMM tile.
SWIGLU_BLOCK = 64
GATED_BLOCK = SWIGLU_BLOCK


def swiglu_row_permutation(d_ff: int, device=None) -> torch.Tensor:
    """Row order of ``W_in [2 d_ff, K]`` (``[value | gate]``) for the gated forward output_ops.

    GEMM column ``128 t + c`` is value row ``64 t + c`` for ``c < 64`` and gate
    row ``d_ff + 64 t + c - 64`` otherwise.
    """
    assert d_ff % SWIGLU_BLOCK == 0, f"d_ff must be a multiple of {SWIGLU_BLOCK}, got {d_ff}"
    blocks = torch.arange(d_ff, device=device).view(-1, SWIGLU_BLOCK)
    return torch.cat((blocks, blocks + d_ff), dim=1).reshape(-1)


gated_row_permutation = swiglu_row_permutation


class GatedOutputOps(TileOutputOps):
    """``[v | g]`` tile of 64 hidden columns -> ``h = v * f(g)`` (and the saved tensors).

    Operands ``(col_inv, [bias], h, saved0, ...)``: with ``save``, the
    activation's saved tensors other than ``h`` (all outputs ``[M, N / 2]``).
    """

    block_n = 2 * SWIGLU_BLOCK
    n_multiple = 2 * SWIGLU_BLOCK

    def __init__(self, activation: GateActivation, save: bool, bias: bool = False):
        self.activation = activation
        self.save = save
        self.steps = gated_forward_steps(bias)
        self.operands = gated_forward_operands(activation, save, self.steps)

    def out_block_n(self, block_n: int) -> int:
        return block_n // 2

    def outputs(self, ops: dict) -> tuple:
        return tuple(ops[op.name] for op in self.operands if op.output)

    @cute.jit
    def apply(self, gemm, thr_mma, thr_out, operands, tile_coord, num_rows, num_cols, acc, total):
        """Accumulator value ``i < 32`` is a value and ``i + 32`` the gate of the
        same hidden element (``swiglu_row_permutation``); the first half of the
        accumulator is partitioned like a 64-wide tile (``thr_out``). The GEMM
        width is a multiple of the tile width, so only rows need predicates.
        """
        ops = self.named(operands)
        self.column_steps(
            gemm, self.steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total
        )
        gated_forward_tile(
            self.activation,
            self.save,
            thr_out,
            self.outputs(ops),
            (gemm.bM, gemm.bN // 2),
            tile_coord,
            num_rows,
            num_cols,
            acc,
            total,
        )


class GatedGradOutputOps(TileOutputOps):
    """``dh`` tile -> ``(dv, dg) = activation.backward(dh, saved)`` into ``[dv | dg]``.

    Operands ``(col_inv, d_in, saved0, ...)``: the output ``d_in = [dv | dg]``
    (``[M, 2N]``) and the saved tensors (``[M, N]``; for the sigmoid gate
    ``h`` and ``s``).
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
            self.column_steps(
                gemm, self.steps, ops, thr_mma, tile_coord, num_rows, num_cols, acc, total
            )
            gated_backward(self.activation, total, acc, saved)
            cute.autovec_copy(total, tCgDv)
            cute.autovec_copy(acc, tCgDg)
        else:
            tCcC = self.tile_part(
                gemm, thr_mma, cute.make_identity_tensor((num_rows, num_cols)), tile_coord
            )
            for i in cutlass.range_constexpr(cute.size(total)):
                if cute.elem_less(tCcC[i][1], num_cols):
                    if cute.elem_less(tCcC[i][0], num_rows):
                        dh = total[i]
                        for step in self.steps:
                            dh = step.element(dh, ops[step.operand.name][tCcC[i][1]])
                        dv, dg = self.activation.backward(dh, tuple(t[i] for t in tCgSaved))
                        tCgDv[i] = dv
                        tCgDg[i] = dg


# Cache one output operation group per activation, save mode, and bias option.
@lru_cache(maxsize=None)
def _forward_output_ops(
    activation: GateActivation, save: bool, bias: bool = False
) -> GatedOutputOps:
    return GatedOutputOps(activation, save, bias)


@lru_cache(maxsize=None)
def _grad_output_ops(activation: GateActivation) -> GatedGradOutputOps:
    return GatedGradOutputOps(activation)


# ------------
# Host entries
# ------------
def gated_fp16x3_wgmma(
    A: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    col_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    save: bool = False,
    activation: str | GateActivation = SIGMOID,
    *,
    block_k: int | None = None,
    fold_k: int | None = None,
    stages: int | None = None,
    unroll: int = 2,
    max_ctas: int | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Gated activation of a GEMM: ``(h, saved)`` with ``h = v * f(g)`` (``[M, N / 2]``).

    ``[v | g] = A @ W_in.T (+ b_in)``; the planes are
    ``pack_fp16x3_weights(W_in[perm])`` and the bias ``b_in[perm]`` with
    ``perm = swiglu_row_permutation(N // 2)``. ``saved`` is ``()`` unless
    ``save``, else the activation's ``num_saved`` tensors for
    :func:`gated_grad_fp16x3_wgmma` (``saved[0] is h`` when the activation
    saves ``h``).
    """
    activation = gate_activation(activation)
    fn = _kernel(
        _forward_output_ops(activation, save, bias is not None),
        A,
        b_hi,
        b_lo,
        col_inv,
        2 * SWIGLU_BLOCK,
        block_k,
        fold_k,
        stages,
        unroll,
        max_ctas,
    )
    A = _operand(A)
    M, N = A.shape[0], b_hi.shape[0]
    bias = _bias_arg(bias, N, A.device)
    if M <= 1:
        if M == 0:
            h = A.new_empty((0, N // 2))
            return h, gated_outputs(h, activation, save)[1]
        h, saved = gated_fp16x3_wgmma(
            _pad_row(A),
            b_hi,
            b_lo,
            col_inv,
            bias,
            save,
            activation,
            block_k=block_k,
            fold_k=fold_k,
            stages=stages,
            unroll=unroll,
            max_ctas=max_ctas,
        )
        return h[:1], tuple(t[:1] for t in saved)
    h = A.new_empty((M, N // 2))
    extras, saved = gated_outputs(h, activation, save)
    columns = (col_inv,) if bias is None else (col_inv, bias)
    fn(A, b_hi, b_lo, columns + (h,) + extras)
    return h, saved


def gated_grad_fp16x3_wgmma(
    dy: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    col_inv: torch.Tensor,
    saved: tuple[torch.Tensor, ...],
    activation: str | GateActivation = SIGMOID,
    *,
    block_n: int = 128,
    block_k: int | None = None,
    fold_k: int | None = None,
    stages: int | None = None,
    unroll: int = 2,
    max_ctas: int | None = None,
) -> torch.Tensor:
    """``[dv | dg]`` (``[M, 2 N]``) for ``dh = dy @ W_out``; ``saved`` from the forward.

    The planes are ``pack_fp16x3_weights(W_out.T)``; ``[dv | dg]`` is in the
    unpermuted ``W_in`` row order.
    """
    activation = gate_activation(activation)
    fn = _kernel(
        _grad_output_ops(activation),
        dy,
        b_hi,
        b_lo,
        col_inv,
        block_n,
        block_k,
        fold_k,
        stages,
        unroll,
        max_ctas,
    )
    M, N = dy.shape[0], b_hi.shape[0]
    assert len(saved) == activation.num_saved, f"{activation} saves {activation.num_saved}"
    assert all(t.shape == (M, N) for t in saved), "the saved tensors must be [M, N]"
    dy = _operand(dy)
    saved = tuple(_operand(t) for t in saved)
    if M <= 1:
        if M == 0:
            return dy.new_zeros((0, 2 * N))
        return gated_grad_fp16x3_wgmma(
            _pad_row(dy),
            b_hi,
            b_lo,
            col_inv,
            tuple(_pad_row(t) for t in saved),
            activation,
            block_n=block_n,
            block_k=block_k,
            fold_k=fold_k,
            stages=stages,
            unroll=unroll,
            max_ctas=max_ctas,
        )[:1]
    D = dy.new_empty((M, 2 * N))
    fn(dy, b_hi, b_lo, (col_inv, D) + saved)
    return D


def swiglu_fp16x3_wgmma(
    A: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    col_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    save: bool = False,
    **options,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """:func:`gated_fp16x3_wgmma` with the sigmoid gate: ``(h, s)`` (``s`` is ``None`` unless
    ``save``)."""
    h, saved = gated_fp16x3_wgmma(A, b_hi, b_lo, col_inv, bias, save, SIGMOID, **options)
    return h, (saved[1] if save else None)


def swiglu_grad_fp16x3_wgmma(
    dy: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    col_inv: torch.Tensor,
    h: torch.Tensor,
    s: torch.Tensor,
    **options,
) -> torch.Tensor:
    """:func:`gated_grad_fp16x3_wgmma` with the sigmoid gate: ``[dh * s | dh * h * (1 - s)]``."""
    return gated_grad_fp16x3_wgmma(dy, b_hi, b_lo, col_inv, (h, s), SIGMOID, **options)


#: This module's gated kernels for the backend registry (:mod:`._backends`).
GATED = GatedKernels(
    gated_fp16x3_wgmma, gated_grad_fp16x3_wgmma, swiglu_row_permutation, SWIGLU_BLOCK
)
