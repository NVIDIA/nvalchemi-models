# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The operations of the bf16-backbone training policy (torch only).

The policy keeps the decoder's fp32 ``Parameter``s as masters and rounds to bf16 at fixed points, as a bf16 transformer with an
fp32 master copy and an fp32 residual stream does:

* :func:`rms_norm_bf16`: the input rounded to bf16, the gain rounded to bf16, fp32 statistics, ONE rounding of the output. The
  gain's gradient and the input's gradient arrive bf16-rounded.
* :func:`linear_bf16`: ONE GEMM over the concatenated bf16 weights (``[q|k|v|rad_q|rad_k]``, ``[gate|up]``) while the
  ``Parameter``s stay separate. With ``fp32_wgrad=True`` the backward is bf16 for the activation gradient and bf16 operands with an
  fp32 accumulate and fp32 result for each weight gradient (no bf16 rounding of it); that form has no double backward. With
  ``fp32_wgrad=False`` it is the plain cast (twice differentiable, bf16-rounded weight gradient): the form a gradient head, which
  differentiates the model twice, needs.
* :func:`swiglu_bf16`: ``silu(gate) * up`` in fp32 with one rounding.

The GEMMs run inside :func:`fp32_split_k` (cuBLAS reduced-precision split-K reduction off), so they accumulate in fp32 end to end.
The scope is eager-only: under ``torch.compile`` the caller wraps the compiled call instead, and compiles with
:data:`INDUCTOR_OPTIONS` so the bf16 round trips survive.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "BF16",
    "INDUCTOR_OPTIONS",
    "fp32_split_k",
    "linear_bf16",
    "rms_norm_bf16",
    "swiglu_bf16",
    "wgrad_path",
]

BF16 = torch.bfloat16
_ACC = torch.float32

# Inductor options a compiled region needs to keep the rounding points, as ``(key, value)`` pairs:
#   emulate_precision_casts: fused kernels keep each bf16 down-cast instead of computing through it in fp32;
#   pattern_matcher=False: the joint-graph ``pointless_convert`` pattern rewrites every fp32 -> bf16 -> fp32 chain to a no-op
#     before code generation, whatever the first option says; that chain is the norms' input and gain rounding and the bf16
#     rounding of the gain and residual gradients.
INDUCTOR_OPTIONS: tuple[tuple[str, bool], ...] = (
    ("emulate_precision_casts", True),
    ("pattern_matcher", False),
)


@contextlib.contextmanager
def fp32_split_k() -> Iterator[None]:
    """cuBLAS bf16 GEMMs inside the block reduce split-K partials in fp32 (``allow_bf16_reduced_precision_reduction = False``,
    split-K itself still allowed); the previous setting is restored on exit. Not for use inside a compiled region: wrap the
    compiled call instead."""
    matmul = torch.backends.cuda.matmul
    prev = (
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction_split_k,
    )
    matmul.allow_bf16_reduced_precision_reduction = (False, prev[1])
    try:
        yield
    finally:
        matmul.allow_bf16_reduced_precision_reduction = prev


def _gemm_scope() -> contextlib.AbstractContextManager:
    """:func:`fp32_split_k` in eager mode; a no-op while Dynamo traces."""
    return contextlib.nullcontext() if torch.compiler.is_compiling() else fp32_split_k()


_MM_OUT_FP32: dict[str, bool] = {}


def _mm_out_fp32_available(t: torch.Tensor) -> bool:
    """``torch.mm(bf16, bf16, out_dtype=float32)`` (the fp32-epilogue GEMM; torch >= 2.8 on CUDA), probed once per device type."""
    key = t.device.type
    hit = _MM_OUT_FP32.get(key)
    if hit is None:
        try:
            a = torch.ones((16, 16), dtype=BF16, device=t.device)
            hit = torch.mm(a, a, out_dtype=torch.float32).dtype == torch.float32
        except Exception:  # noqa: BLE001 -- older torch / unsupported backend
            hit = False
        _MM_OUT_FP32[key] = hit
    return hit


def wgrad_path(t: torch.Tensor) -> str:
    """How a bf16 x bf16 -> fp32 GEMM runs for tensors on ``t``'s device: ``"mm_out_dtype"`` (``torch.mm(..., out_dtype=float32)``,
    the fp32-epilogue GEMM; CUDA only) or ``"upcast"`` (both operands upcast to fp32: bf16 values are exact in fp32, so every
    product is exact and the accumulation is fp32)."""
    return "mm_out_dtype" if t.is_cuda and _mm_out_fp32_available(t) else "upcast"


def _mm_fp32(a16: torch.Tensor, b16: torch.Tensor) -> torch.Tensor:
    """``a16 @ b16`` for 2-D bf16 operands with an fp32 result and no bf16 rounding."""
    if wgrad_path(a16) == "mm_out_dtype":
        return torch.mm(a16, b16, out_dtype=torch.float32)
    with torch.autocast(
        a16.device.type, enabled=False
    ):  # an ambient autocast would cast the upcast GEMM back down
        return torch.mm(a16.to(_ACC), b16.to(_ACC))


def _cat_bf16(weights: Sequence[torch.Tensor]) -> torch.Tensor:
    """The bf16 rounding of every master, concatenated along the output rows (one GEMM for the fused projections)."""
    if len(weights) == 1:
        return weights[0].to(BF16)
    return torch.cat([w.to(BF16) for w in weights])


# torch 2.14's Dynamo cannot trace the ``setup_context`` custom Function below (it fails inside ``forward`` / the context); 2.15 does.
_CUSTOM_FUNCTION_NEEDS_NEWER_TORCH = tuple(
    int(p) for p in torch.__version__.split("+")[0].split(".")[:2]
) < (2, 15)


class _MasterLinear(torch.autograd.Function):
    """``y16 = x16 @ cat(bf16(w_i))^T``: bf16 activation gradient, fp32 weight gradients.

    Inside ``forward`` autograd is off, so the bf16 weight copy is not connected to the fp32 masters: a second-order pass would
    silently drop the dependence on them. ``backward`` therefore raises when called with ``create_graph``; a gradient head takes
    the plain-cast form (``linear_bf16(..., fp32_wgrad=False)``). The ``setup_context`` form, so functorch transforms and
    ``torch.compile`` accept it."""

    @staticmethod
    def forward(x16: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        with _gemm_scope():
            return F.linear(x16, _cat_bf16(weights))

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        x16, *weights = inputs
        ctx.save_for_backward(x16, *weights)

    @staticmethod
    def backward(ctx, g16: torch.Tensor):  # type: ignore[override]
        if torch.is_grad_enabled():
            raise RuntimeError(
                "linear_bf16(fp32_wgrad=True) does not support double backward: its bf16 weight copy is not part of the "
                "autograd graph, so a second-order pass would drop the dependence on the weights. A gradient head must use "
                "the plain-cast form, linear_bf16(..., fp32_wgrad=False)."
            )
        x16, *weights = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1:]
        g16 = g16.to(BF16)
        w16 = _cat_bf16(weights)
        gx = None
        if need_x:
            with _gemm_scope():
                gx = torch.matmul(g16, w16)
        splits = [int(w.shape[0]) for w in weights]
        gws: list[torch.Tensor | None] = [None] * len(splits)
        if any(need_w):
            with _gemm_scope():
                gw = _mm_fp32(g16.reshape(-1, g16.shape[-1]).t(), x16.reshape(-1, x16.shape[-1]))
            gws = [
                part if need else None for part, need in zip(gw.split(splits), need_w, strict=True)
            ]
        return gx, *gws


def linear_bf16(
    x16: torch.Tensor, weights: torch.Tensor | Sequence[torch.Tensor], *, fp32_wgrad: bool
) -> torch.Tensor:
    """One bf16 GEMM over the bf16 rounding of the fp32 masters in ``weights`` (concatenated along the output rows), bf16 out.

    Args:
        x16: the bf16 activation ``(..., K)``.
        weights: one ``(N_i, K)`` master or several; each keeps its own Parameter and gets its own gradient.
        fp32_wgrad: ``True``: fp32 weight gradients, no double backward. ``False``: the plain-cast form, twice differentiable
            (required for a gradient head).

    Returns:
        ``(..., sum N_i)`` bf16; the caller splits it (views) and casts the outputs that feed the fp32 stream.
    """
    if isinstance(weights, torch.Tensor):
        weights = (weights,)
    if x16.dtype != BF16:
        raise TypeError(
            f"linear_bf16 expects a bf16 activation (round it at the policy's rounding point), got {x16.dtype}"
        )
    if fp32_wgrad:
        if _CUSTOM_FUNCTION_NEEDS_NEWER_TORCH and torch.compiler.is_compiling():
            raise NotImplementedError(
                "linear_bf16(fp32_wgrad=True) cannot be traced by torch.compile on torch < 2.15 (Dynamo cannot trace its custom "
                f"autograd Function; found torch {torch.__version__}): run it eagerly, use torch >= 2.15, or take the plain-cast "
                "form (fp32_wgrad=False, the gradient heads')."
            )
        return _MasterLinear.apply(x16, *weights)
    with _gemm_scope():
        return F.linear(x16, _cat_bf16(weights))


def rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm with a bf16 output: ``bf16( bf16(x) * rsqrt(mean(bf16(x)^2) + eps) * bf16(g) )``.

    The input is rounded to bf16 first (a no-op on a bf16 input), the gain is applied as its bf16 value, the statistics and
    products are fp32, and the output is rounded once. Plain differentiable ops."""
    x32 = x.to(BF16).to(_ACC)
    g32 = weight.to(BF16).to(_ACC)
    return (x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps) * g32).to(BF16)


def swiglu_bf16(gate16: torch.Tensor, up16: torch.Tensor) -> torch.Tensor:
    """``bf16( silu(f32(gate)) * f32(up) )``: the SwiGLU of the bf16 ``[gate | up]`` halves with ONE rounding."""
    return (F.silu(gate16.to(_ACC)) * up16.to(_ACC)).to(BF16)
