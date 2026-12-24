# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The six_term emulated-fp32 GEMM on the x6 CuTe family: the kernel host of the model's six_term arithmetic
(:mod:`nvalchemi_models.models.chi._layers.linear.six_term_matmul`, whose :func:`~nvalchemi_models.models.chi._layers.linear.six_term_matmul.six_term_matmul_reference`
defines the function).

``six_term_matmul(a, b)`` computes ``a @ b`` for fp32 ``a (M, K)``, ``b (K, N)`` on the bundle
``_kernels/<arch>/embedding_gemm_six_term`` (host entry ``x6_gemm``): the activation is split ON CHIP from fp32 tiles (no bf16
copies in global memory), the weight arrives pre-split (:func:`split_weight`), and the MMAs accumulate into bounded partial
accumulators promoted into fp32 (see the bundle header). It is a warp-specialised tcgen05 kernel (TMA, TMEM) on sm100 (B200 /
GB200 / B300 / GB300); elsewhere (and for shapes the family does not admit) the GEMM is true-fp32 cuBLAS. GEMMs with a dimension below the
family's floor or a reduction of at most ``FP32_MAX_K`` run as true-fp32 cuBLAS (memory-bound, exact fp32). On CPU and under
``kernel_impl=reference`` the product is the model's reference arithmetic.

The product is a ``setup_context`` autograd function over an opaque launch (``opaque.OpaqueKernel``, the ``chi::six_term_mm_x6`` custom
op under ``torch.compile``); its backward calls the same function (dgrad ``g @ b^T``, wgrad ``a^T @ g``), so double backward works
eagerly, under ``torch.func`` and inside a compiled region. Its users are the optimized pipeline's x6 GEMM rows
(``_backends/cute/gemm/tables.py``).
"""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as x6_gemm
from nvalchemi_models.models.chi._common.opaque import OpaqueKernel, allow_in_graph
from nvalchemi_models.models.chi._kernels._operations import cute_usable, kernel_impl
from nvalchemi_models.models.chi._layers.linear.six_term_matmul import six_term_matmul_reference

__all__ = [
    "FP32_MAX_K",
    "six_term_kernel_available",
    "six_term_matmul",
    "six_term_mm_cuda",
    "split_weight",
    "warm_cache_tensors",
]


def _fp32_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """True fp32 cuBLAS GEMM regardless of the process TF32 setting."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return a @ b
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def six_term_kernel_available() -> bool:
    """CUDA device + the CuTe DSL release the bundles target (``registry.cute_usable``)."""
    if not torch.cuda.is_available():
        return False
    return cute_usable()


def warm_cache_tensors(device: torch.device | str | None = None) -> int:
    """Create the x6 engines' lazily cached placeholder tensors now, outside any cudagraph recording (see ``x6_gemm.warm_cache_tensors``).
    0 when the kernel family is not available on this process / device."""
    if not six_term_kernel_available():
        return 0
    return x6_gemm.warm_cache_tensors(device)


# ---------------------------------------------------------------------------------- operand layouts
# The kernel reads an operand ``t (rows, K)`` either K-contiguous or rows-contiguous, with 16-byte
# vectors along the contiguous mode: base 16-byte aligned, the other stride a multiple of 4, the
# contiguous extent a multiple of _VEC. Anything else is copied here. The fallback never couples the
# two operands: a K-contiguous copy when K % _VEC == 0, else a rows-contiguous copy with the rows
# zero-padded to a multiple of _VEC (the padded output rows / columns are sliced off).
_VEC = 8

# Tests only: run the x6 family on shapes the routing rule would hand to cuBLAS.
_SKINNY_KERNEL = False

# True-fp32 cuBLAS (TF32 off for the call) versus the x6 family, per GEMM ``(m, k) @ (k, n)``. The family's tiles do not take a
# dimension below its floor (``x6_gemm.admits``: m, n >= 16: the head's out_dim-10 GEMMs), and a reduction this short does not fill
# a tensor-core tile pipeline, so those run cuBLAS fp32. Everything else runs the family. Fitted on the MEASURED times of
#   514 GEMMs of the D 512..2048 layers in fwd / dgrad / wgrad at
# M 16..2048, fp32 cuBLAS with TF32 off vs the family, CUDA-graph replay AND eager): the family is faster in 436 / 514 eager and 464 / 514
# graph cases (geomean cuBLAS / family 1.9x eager, 2.4x graph); cuBLAS wins the weight-gradient shapes whose reduction (the row count)
# is <= 32 (22 / 23 eager at 16 and 32 rows) and a few M <= 64 forward / dgrad cells by 0.7-0.9x. Mean time of the chosen route over the
# best route (1.0 = always the faster): this rule 1.007 eager / 1.006 graph (worst cell 1.48 / 2.02); never cuBLAS 1.18 / 1.06. fp32 cuBLAS is
# slightly MORE exact than the split (no precision-class change; its rounding can depend on M, so parity across row counts is fp32-exact
# rather than bitwise). ``_SMALL_GEMM`` (tests patch it): ``auto`` (this rule), ``0`` / ``off`` (the family wherever it admits the
# shape), or ``<flops>`` (a fixed ``2 M N K <= flops`` rule).
FP32_MAX_K = 32
_SMALL_GEMM = "auto"


def _prefer_fp32(m: int, n: int, k: int, device: torch.device | None = None) -> bool:
    """True when the GEMM should run as true-fp32 cuBLAS rather than the x6 family (see the constants above; ``device`` is unused)."""
    if not x6_gemm.admits(m, n, k):
        return True
    if _SMALL_GEMM in ("", "0", "off", "false", "False"):
        return False
    if _SMALL_GEMM != "auto":
        return 2.0 * m * n * k <= float(_SMALL_GEMM)
    return k <= FP32_MAX_K


def _layout_ok(t: torch.Tensor) -> bool:
    if t.data_ptr() % 16:
        return False
    rows, k = t.shape
    # (a zero stride -- an expanded autograd cotangent -- is copied: TMA descriptors need positive strides)
    if t.stride(1) == 1 and t.stride(0) > 0 and t.stride(0) % 4 == 0 and k % _VEC == 0:
        return True
    return t.stride(0) == 1 and t.stride(1) > 0 and t.stride(1) % 4 == 0 and rows % _VEC == 0


def _prep(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """``(operand, padded_rows)`` in a layout the kernel takes."""
    rows, k = t.shape
    if rows > 0 and k > 0 and _layout_ok(t):
        return t, rows
    if k % _VEC == 0:
        # explicit row-major copy: .contiguous() keeps e.g. stride (1, 1) for a 1-row view
        return torch.empty((rows, k), dtype=t.dtype, device=t.device).copy_(t), rows
    rows_p = -(-rows // _VEC) * _VEC
    buf = t.new_zeros((k, rows_p))
    buf[:, :rows] = t.t()
    return buf.t(), rows_p


# ---------------------------------------------------------------------------------- B pre-split
# On the tcgen05 kernel the B operand arrives ALREADY SPLIT (three bf16 tensors of B's own layout, one
# elementwise pass): only A is split on chip. A caller splits its weights ONCE (``split_weight``) and hands the pieces
# to every GEMM; the op saves them for its backward (dgrad reads W^T: the same pieces, transposed). No cross-call cache
# here: a cache keyed on storage / version would go stale under ``param.data`` updates (no version bump) or storage reuse.


def _split_flat(flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pieces = tuple(
        torch.empty(flat.numel(), dtype=torch.bfloat16, device=flat.device) for _ in range(3)
    )
    x6_gemm.split(flat, *pieces)
    return pieces


def _split_launch(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = w.contiguous().reshape(-1)
    if flat.data_ptr() % 16:
        flat = flat.clone()
    return tuple(p.view(w.shape) for p in _split_flat(flat))


def _split_fake(w):
    return tuple(torch.empty(w.shape, dtype=torch.bfloat16, device=w.device) for _ in range(3))


# ``chi::six_term_split``: the weight pre-split, opaque under tracing like the GEMM
_SPLIT = OpaqueKernel("six_term_split", _split_launch, _split_fake)


@torch.compiler.assume_constant_result
def _presplit_device(device: str) -> bool:
    """The tcgen05 pre-split path is available on ``device`` (a host decision: a trace-time constant under Dynamo)."""
    if not six_term_kernel_available():
        return False
    return x6_gemm.impl_for(torch.device(device)) != "none"


def split_weight(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """bf16 (hi, mid, lo) of an fp32 weight, same shape, row-major (w = hi + mid + lo exactly).

    None where the kernel path is unavailable (CPU, kernel_impl=reference, no DSL, non-tcgen05 GPU)."""
    if (
        not w.is_cuda
        or kernel_impl() == "reference"
        or w.numel() % _VEC
        or w.shape[-1] % _VEC
        or not _presplit_device(str(w.device))
    ):
        return None
    with torch.no_grad():
        return _SPLIT(w.detach())


def _pieces_as_bnk(pieces, n: int, k: int):
    """``pieces`` of b (K, N) -> (N, K) views, or None unless they are a layout the kernel takes."""
    if pieces is None or pieces[0] is None:
        return None
    views = tuple(p.t() for p in pieces)
    v = views[0]
    if tuple(v.shape) != (n, k) or v.data_ptr() % 16:
        return None
    if (v.stride(1) == 1 and v.stride(0) % 8 == 0 and k % _VEC == 0) or (
        v.stride(0) == 1 and v.stride(1) % 8 == 0 and n % _VEC == 0
    ):
        return views
    return None


def _presplit_b(b_nk: torch.Tensor):
    """bf16 (hi, mid, lo) views of ``b_nk (N, K)`` in its own dense layout (or a row-major copy)."""
    n, k = b_nk.shape
    if b_nk.stride() == (k, 1) and k % _VEC == 0 and b_nk.data_ptr() % 16 == 0:
        return tuple(p.view(n, k) for p in _split_flat(b_nk.reshape(-1)))
    if b_nk.stride() == (1, n) and n % _VEC == 0 and b_nk.data_ptr() % 16 == 0:
        return tuple(p.view(k, n).t() for p in _split_flat(b_nk.t().reshape(-1)))
    if k % _VEC == 0:
        flat = torch.empty((n, k), dtype=b_nk.dtype, device=b_nk.device).copy_(b_nk).reshape(-1)
        return tuple(p.view(n, k) for p in _split_flat(flat))
    return None


def six_term_mm_cuda(a: torch.Tensor, b: torch.Tensor, b_pieces=None) -> torch.Tensor:
    """``a (M, K) @ b (K, N)`` on CUDA: the x6 family (the pre-split ``b_pieces`` reused when given in a layout it takes), true-fp32
    cuBLAS for the shapes the routing rule hands to it (:func:`_prefer_fp32`) and where no tcgen05 family runs."""
    M, K = a.shape
    N = b.shape[1]
    if M == 0 or N == 0 or K == 0:
        return a.new_zeros((M, N))
    if (not x6_gemm.admits(M, N, K)) if _SKINNY_KERNEL else _prefer_fp32(M, N, K, a.device):
        return _fp32_mm(a, b).contiguous()
    if x6_gemm.impl_for(a.device) == "none":
        return _fp32_mm(a, b).contiguous()  # no tcgen05 family here: true-fp32 cuBLAS (exact fp32)
    a_op, mp = _prep(a)
    pieces = _pieces_as_bnk(b_pieces, N, K) or _presplit_b(b.t())
    if pieces is None or not x6_gemm.admits(
        mp, N, K
    ):  # a layout / shape the family does not take: exact fp32
        return _fp32_mm(a, b).contiguous()
    ldc = -(-N // 16) * 16  # the output row stride of the arena-style slice the family stores into
    c = torch.empty((mp, ldc), dtype=torch.float32, device=a.device)
    x6_gemm.run_presplit(a_op, *pieces, c[:, :N])
    return c[:M, :N].contiguous() if (mp != M or ldc != N) else c


# ---------------------------------------------------------------------------------- the op


def _mm_launch(
    a: torch.Tensor,
    b: torch.Tensor,
    bh: torch.Tensor | None,
    bm: torch.Tensor | None,
    bl: torch.Tensor | None,
) -> torch.Tensor:
    """One product: the CuTe GEMM on CUDA (or its true-fp32 cuBLAS fallbacks), the reference arithmetic on CPU and under
    ``kernel_impl=reference``."""
    if a.is_cuda and kernel_impl() != "reference":
        return six_term_mm_cuda(a, b, (bh, bm, bl))
    return six_term_matmul_reference(a, b).contiguous()


def _mm_fake(a, b, bh, bm, bl):
    return a.new_empty((a.shape[0], b.shape[1]))


# ``chi::six_term_mm_x6``: the launcher itself in eager (no dispatcher hop), an opaque custom op while ``torch.compile`` traces
_MM = OpaqueKernel("six_term_mm_x6", _mm_launch, _mm_fake)


@allow_in_graph
class _SixTermMM(torch.autograd.Function):
    """``a @ b`` (+ the optional bf16 pieces of ``b``) in the ``setup_context`` form, registered with Dynamo
    (``opaque.allow_in_graph``). The backward calls this function again (dgrad ``g @ b^T`` on the forward's pieces, wgrad
    ``a^T @ g``), so every derivative order runs the same GEMM."""

    @staticmethod
    def forward(a, b, bh, bm, bl):
        return _MM(a, b, bh, bm, bl)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        a, b, bh, bm, bl = inputs
        ctx.has_pieces = bh is not None
        if ctx.has_pieces:
            ctx.save_for_backward(a, b, bh, bm, bl)
        else:
            ctx.save_for_backward(a, b)

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        if ctx.has_pieces:
            a, b, bh, bm, bl = ctx.saved_tensors
            pt = (bh.t(), bm.t(), bl.t())  # pieces of B^T: dgrad reuses the forward's split
        else:
            a, b = ctx.saved_tensors
            pt = (None, None, None)
        ga = gb = None
        if ctx.needs_input_grad[0]:
            ga = _SixTermMM.apply(g, b.t(), *pt)
        if ctx.needs_input_grad[1]:
            gb = _SixTermMM.apply(a.t(), g, None, None, None)
        return ga, gb, None, None, None


def six_term_matmul(a: torch.Tensor, b: torch.Tensor, b_pieces=None) -> torch.Tensor:
    """``a (M, K) @ b (K, N)`` in fp32 via the six_term split on the x6 family; differentiable (incl. double backward).

    ``b_pieces``: optional bf16 (hi, mid, lo) of ``b`` (from :func:`split_weight`), reused by the kernel and by the backward
    instead of splitting ``b`` again."""
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(
            f"six_term_matmul: need a (M, K) @ b (K, N), got {tuple(a.shape)} @ {tuple(b.shape)}"
        )
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise TypeError(f"six_term_matmul: fp32 operands only, got {a.dtype} / {b.dtype}")
    bh, bm, bl = b_pieces if b_pieces is not None else (None, None, None)
    return _SixTermMM.apply(a, b, bh, bm, bl)
