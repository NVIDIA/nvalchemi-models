# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gate activations and the shared parts of the FP16x3 gated (GLU) output operations, in CuTe DSL.

A gated block computes ``h = v * f(g)`` from ``[v | g] = x @ W_in.T + b_in``.
A :class:`GateActivation` holds ``f`` as ``@cute.jit`` element-wise methods that
the gated output operations of both FP16x3 GEMMs (:mod:`..sm90.wgmma_fp16x3_swiglu` on sm90,
:mod:`.mma_fp16x3_swiglu` on the ``mma.sync`` kernel) trace inline, so the activation
is fixed at compile time (one kernel per activation, no runtime dispatch):

- :meth:`~GateActivation.forward` ``(v, g, save) -> (h, saved)``: ``saved`` is
  ``()`` unless ``save``, else the ``num_saved`` values the gradient needs, each
  written as an ``[M, d_ff]`` tensor. With ``saves_h``, ``saved[0]`` is ``h``
  itself (the forward's output, not written twice).
- :meth:`~GateActivation.backward` ``(dh, saved) -> (dv, dg)``.

Activations (module-level instances: an activation is part of the output operations'
compile-cache key, by identity):

- :data:`SIGMOID` (``"sigmoid"``): ``f = sigmoid``, PET's ``"swiglu"``. Saves
  ``(h, s)`` with ``s = sigmoid(g)``; ``dv = dh * s``, ``dg = dh * h * (1 - s)``.
- :data:`SILU` (``"silu"``): ``f(g) = g * sigmoid(g)``, the standard SwiGLU.
- :data:`GELU_TANH` (``"gelu_tanh"``): ``f(g) = g * sigmoid(2 u)`` with
  ``u = sqrt(2 / pi) (g + 0.044715 g**3)``, i.e. ``0.5 g (1 + tanh(u))``: GeGLU
  with GELU's tanh approximation.

:data:`SILU` and :data:`GELU_TANH` save the two partial derivatives
``(f(g), v f'(g))``, so their gradient is two products and the saved state has
the size of ``[v | g]``.

The new activations evaluate ``sigmoid(x) = 1 / (1 + 2**(-x log2(e)))`` with
``ex2.approx`` and ``rcp.approx`` like :func:`_sigmoid`, and ``1 - sigmoid(x)``
as ``2**(-x log2(e)) * sigmoid(x)`` for ``x >= 0`` (no cancellation in either
tail). Their errors are stated on each class.
"""

from __future__ import annotations

__all__ = ("ACTIVATIONS", "GELU_TANH", "SIGMOID", "SILU", "GateActivation", "gate_activation")

import math
from fractions import Fraction

import cutlass
import cutlass.cute as cute
import torch

from nvalchemi_models._kernels.fastf32.common.output_ops import (
    Bias,
    ColumnScale,
    Operand,
    Step,
    matrix,
    output,
)

# log2(e): sigmoid(g) = 1 / (1 + 2**(-g log2(e))).
_LOG2E = 1.4426950408889634


@cute.jit
def _sigmoid(g):
    """``1 / (1 + exp(-g))`` with ``ex2.approx`` and ``rcp.approx`` (as Triton's sigmoid).

    The relative error is ``|g| * 2**-24`` (rounding of ``-g log2(e)``) times
    ``1 - sigmoid(g)`` plus a few ulp; large positive ``g`` gives 1 and large
    negative ``g`` gives 0 (flushed below ``2**-126``).
    """
    e = cute.math.exp2(g * cutlass.Float32(-_LOG2E), fastmath=True)
    return cute.arch.rcp_approx(cutlass.Float32(1.0) + e)


@cute.jit
def _sigmoid_pair(sign, minus_x_log2e):
    """``(sigmoid(x), 1 - sigmoid(x))`` from ``minus_x_log2e = -x log2(e)``.

    ``sign`` has the sign of ``x``.
    ``1 - sigmoid(x)`` is ``e * sigmoid(x)`` (``e = exp(-x) <= 1``) for
    ``x >= 0`` and ``1 - sigmoid(x)`` (at least 1/2) otherwise, so neither
    tail cancels: both are accurate to a few ulp beyond the rounding of
    ``minus_x_log2e``. ``x = -inf`` gives ``(0, 1)`` and ``x = +inf`` ``(1, 0)``.
    """
    e = cute.math.exp2(minus_x_log2e, fastmath=True)
    s = cute.arch.rcp_approx(cutlass.Float32(1.0) + e)
    c = cutlass.select_(sign >= cutlass.Float32(0.0), e * s, cutlass.Float32(1.0) - s)
    return s, c


class GateActivation:
    """``h = v * f(g)``, element-wise in the gated output operations (see the module docstring)."""

    #: Name used by the feed-forward modules and the custom ops.
    name: str = ""
    #: Number of ``[M, d_ff]`` tensors the forward saves for the gradient (at most 2).
    num_saved = 2
    #: Whether ``saved[0]`` is the output ``h`` itself.
    saves_h = False

    def forward(self, v, g, save: cutlass.Constexpr):
        """``(h, saved)`` for one hidden element (``saved = ()`` unless ``save``)."""
        raise NotImplementedError

    @cute.jit
    def backward(self, dh, saved):
        """``(dv, dg)`` for one hidden element; by default ``saved = (dh/dv, dh/dg)``."""
        dh_dv, dh_dg = saved
        return dh * dh_dv, dh * dh_dg

    def __repr__(self) -> str:
        return f"GateActivation({self.name!r})"


class SigmoidGate(GateActivation):
    """``f = sigmoid`` (PET's ``"swiglu"``); see :func:`_sigmoid` for its error.

    Saves ``(h, s)``; ``dg = dh * h * (1 - s)`` equals ``dh * v * s * (1 - s)``
    up to rounding.
    """

    name = "sigmoid"
    saves_h = True

    @cute.jit
    def forward(self, v, g, save: cutlass.Constexpr):
        sig = _sigmoid(g)
        h = v * sig
        saved = ()
        if cutlass.const_expr(save):
            saved = (h, sig)
        return h, saved

    @cute.jit
    def backward(self, dh, saved):
        h, sig = saved
        return dh * sig, dh * h * (cutlass.Float32(1.0) - sig)


class SiLUGate(GateActivation):
    """``f(g) = silu(g) = g * sigmoid(g)``; ``f'(g) = s (1 + g (1 - s))``.

    With ``s = sigmoid(g)`` to a relative ``(|g| (1 - s) + 3) 2**-24`` and
    ``1 - s`` to a few ulp (:func:`_sigmoid_pair`), ``f`` is accurate to a
    relative ``(|g| (1 - s) + 4) 2**-24`` and ``f'`` to about ``2**-22``
    relative to ``s (1 + |g| (1 - s))`` (the cancellation near its zero at
    ``g = -1.28`` is the function's own conditioning).
    """

    name = "silu"

    @cute.jit
    def forward(self, v, g, save: cutlass.Constexpr):
        s, c = _sigmoid_pair(g, g * cutlass.Float32(-_LOG2E))
        f = g * s
        h = v * f
        saved = ()
        if cutlass.const_expr(save):
            saved = (f, v * (s * (cutlass.Float32(1.0) + g * c)))
        return h, saved


# GELU's tanh approximation: 0.5 g (1 + tanh(u)) = g sigmoid(2 u) with
# 2 u = g (_GELU_K0 + _GELU_K1 g**2).
_GELU_K0 = 2.0 * math.sqrt(2.0 / math.pi)
_GELU_K1 = _GELU_K0 * 0.044715


class GeLUTanhGate(GateActivation):
    """``f(g) = 0.5 g (1 + tanh(u))`` with ``u = sqrt(2 / pi) (g + 0.044715 g**3)`` (GeGLU).

    Evaluated as ``g * s`` with ``s = sigmoid(2 u)`` (``x = 2 u`` and
    ``-x log2(e)`` from ``g`` with three roundings), so ``s`` is accurate to a
    relative ``(3 |x| (1 - s) + 3) 2**-24``; ``f'(g) = s (1 + g (1 - s) dx/dg)``
    to about ``(3 |x| + 8) 2**-24`` relative to ``s (1 + |g| (1 - s) dx/dg)``.
    Large ``|g|`` gives ``f = g`` or ``0``; ``f'`` is finite for ``|g| < 2**63``.
    """

    name = "gelu_tanh"

    @cute.jit
    def forward(self, v, g, save: cutlass.Constexpr):
        g2 = g * g
        # -x log2(e) for x = 2 u, which has the sign of g.
        minus_x_log2e = g * (
            cutlass.Float32(-_GELU_K0 * _LOG2E) + cutlass.Float32(-_GELU_K1 * _LOG2E) * g2
        )
        s, c = _sigmoid_pair(g, minus_x_log2e)
        f = g * s
        h = v * f
        saved = ()
        if cutlass.const_expr(save):
            dx = cutlass.Float32(_GELU_K0) + cutlass.Float32(3.0 * _GELU_K1) * g2
            saved = (f, v * (s * (cutlass.Float32(1.0) + g * c * dx)))
        return h, saved


SIGMOID = SigmoidGate()
SILU = SiLUGate()
GELU_TANH = GeLUTanhGate()
ACTIVATIONS: dict[str, GateActivation] = {a.name: a for a in (SIGMOID, SILU, GELU_TANH)}


def gate_activation(activation: str | GateActivation) -> GateActivation:
    """The registered activation for a name (or the activation itself)."""
    if isinstance(activation, GateActivation):
        return activation
    try:
        return ACTIVATIONS[activation]
    except KeyError:
        raise ValueError(
            f"unknown gate activation {activation!r} (supported: {', '.join(ACTIVATIONS)})"
        ) from None


def gated_outputs(
    h: torch.Tensor, activation: GateActivation, save: bool
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """``(extras, saved)`` for the forward output ``h``: the new tensors the output operations
    writes besides ``h`` and the saved tuple (both ``()`` unless ``save``)."""
    if not save:
        return (), ()
    extras = tuple(torch.empty_like(h) for _ in range(activation.num_saved - activation.saves_h))
    return extras, ((h,) + extras if activation.saves_h else extras)


# ---------------------------------------------------------------------------------------
# Operand declarations and register-level helpers shared by both GEMMs' output operations
# ---------------------------------------------------------------------------------------
def num_extras(activation: GateActivation, save: bool) -> int:
    """Saved tensors the forward writes besides ``h``."""
    return activation.num_saved - activation.saves_h if save else 0


def gated_forward_steps(bias: bool) -> tuple[Step, ...]:
    """Column steps before the gate: the column scale and, with ``bias``, ``b_in``."""
    return (ColumnScale(),) + ((Bias(),) if bias else ())


def gated_forward_operands(
    activation: GateActivation, save: bool, steps: tuple[Step, ...]
) -> tuple[Operand, ...]:
    """``(col_inv, [bias], h, saved0, ...)``: the outputs are ``[M, N / 2]``."""
    half = Fraction(1, 2)
    return (
        tuple(step.operand for step in steps)
        + (output("h", half),)
        + tuple(output(f"saved{k}", half) for k in range(num_extras(activation, save)))
    )


def gated_grad_operands(activation: GateActivation, steps: tuple[Step, ...]) -> tuple[Operand, ...]:
    """``(col_inv, d_in, saved0, ...)``: ``d_in = [dv | dg]`` is ``[M, 2N]``, the saved
    tensors ``[M, N]``."""
    return (
        tuple(step.operand for step in steps)
        + (output("d_in", 2),)
        + tuple(matrix(f"saved{k}") for k in range(activation.num_saved))
    )


@cute.jit
def gated_forward(activation: GateActivation, save: cutlass.Constexpr, total, acc, half_layout):
    """Apply ``activation`` to the column-scaled tile in ``total``, in registers.

    Value ``i < half`` of ``total`` is the value and ``i + half`` the gate of
    the same hidden element. Returns register views ``(h, extras)`` with
    ``half_layout``: ``h`` overwrites the values; ``extras``, the saved values
    other than ``h``, overwrite the gates, then the first and second half of
    ``acc`` (retired).
    """
    half = cute.size(half_layout)
    num_extra = 0
    if cutlass.const_expr(save):
        num_extra = activation.num_saved - (1 if activation.saves_h else 0)
    slots = (total.iterator + half, acc.iterator, acc.iterator + half)[:num_extra]
    views = tuple(cute.make_tensor(slot, half_layout) for slot in slots)
    for i in cutlass.range_constexpr(half):
        h, saved = activation.forward(total[i], total[i + half], save)
        total[i] = h
        extras = saved[1:] if activation.saves_h else saved
        for k in cutlass.range_constexpr(num_extra):
            views[k][i] = extras[k]
    return cute.make_tensor(total.iterator, half_layout), views


@cute.jit
def gated_backward(activation: GateActivation, total, acc, saved):
    """``dh`` in ``total`` and the saved values (register tensors like ``total``)
    -> ``dv`` in ``total`` and ``dg`` in ``acc``."""
    for i in cutlass.range_constexpr(cute.size(total)):
        dv, dg = activation.backward(total[i], tuple(t[i] for t in saved))
        total[i] = dv
        acc[i] = dg


@cute.jit
def gated_forward_tile(
    activation: GateActivation,
    save: cutlass.Constexpr,
    thr_out,
    dsts,
    half_tile,
    tile_coord,
    num_rows,
    num_cols,
    acc,
    total,
):
    """The gated forward output operations of one output tile, after the column scale and bias.

    ``total`` holds a ``[value | gate]`` GEMM tile whose first half ``thr_out``
    partitions like a ``half_tile`` (``bM x 64``) tile of ``h``, so value
    ``i < half`` and gate ``i + half`` belong to the same hidden element. Writes
    ``dsts = (h, saved...)``: ``h`` and, with ``save``, the saved tensors other
    than ``h`` (``[M, num_cols / 2]``). Whole tiles of hidden columns are
    written, so only rows need predicates.
    """
    coord = (tile_coord[0], tile_coord[1])
    tHgH = thr_out.partition_C(cute.local_tile(dsts[0], tiler=half_tile, coord=coord))
    half_layout = cute.make_layout(tHgH.shape)
    h, extras = gated_forward(activation, save, total, acc, half_layout)
    outs = (h,) + extras
    tHgO = [thr_out.partition_C(cute.local_tile(t, tiler=half_tile, coord=coord)) for t in dsts]
    if (tile_coord[0] + 1) * half_tile[0] <= num_rows:
        for k in cutlass.range_constexpr(len(outs)):
            cute.autovec_copy(outs[k], tHgO[k])
    else:
        tHcH = thr_out.partition_C(
            cute.local_tile(
                cute.make_identity_tensor((num_rows, num_cols // 2)), tiler=half_tile, coord=coord
            )
        )
        for i in cutlass.range_constexpr(cute.size(half_layout)):
            if cute.elem_less(tHcH[i][0], num_rows):
                for k in cutlass.range_constexpr(len(outs)):
                    tHgO[k][i] = outs[k][i]
