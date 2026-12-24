# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""six_term emulated-fp32 matmul: fp32 accuracy from bf16 products, no TF32.

``six_term_matmul(a, b)`` computes ``a @ b`` for fp32 ``a (M, K)``, ``b (K, N)`` by splitting
every operand element into three bf16 pieces ``x = hi + mid + lo`` and summing the six
products of order >= 2^-16 relative (``hi.hi, hi.mid, mid.hi, hi.lo, lo.hi, mid.mid``) in
fp32; the three dropped terms are O(2^-24) relative (:func:`six_term_matmul_reference`, the arithmetic on every device).

It is the arithmetic of the stacked head MLP (``BatchedHeadStack``): the three head GEMMs and their backward run here. The
product is a ``setup_context`` autograd function over an opaque launch (``opaque.OpaqueKernel``, the ``chi::six_term_mm`` custom op
under ``torch.compile``); its backward calls the same function (dgrad
``g @ b^T``, wgrad ``a^T @ g``), so double backward (the gradient heads' force loss) works eagerly, under ``torch.func`` and inside
the compiled vjp split, and the gradients stay fp32-class (autograd through :func:`six_term_matmul_reference` itself would round
the cotangent of the bf16 ``hi`` piece to bf16). An optimized backend runs the same arithmetic on its own GEMM
(``nvalchemi_models.models.chi._backends.cute.gemm.six_term_matmul``).
"""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._common.opaque import OpaqueKernel, allow_in_graph

# ---------------------------------------------------------------------------------- reference


def bf16_widen(t: torch.Tensor) -> torch.Tensor:
    """``t.float()`` of a bf16 tensor through its bits (bf16 = the top 16 bits of an fp32). Bit-identical to the cast, but
    Inductor cannot fold it: it rewrites ``x.to(bf16).float()`` to ``x``, which turns an emulated hi / lo split into a
    single bf16 piece (a three_term product into one bf16 GEMM, 1e-6 -> 2e-3 error) under ``torch.compile``."""
    return (t.view(torch.int16).to(torch.int32) << 16).view(torch.float32)


def three_term_split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x = hi + mid + lo`` (bf16 each, round-to-nearest; the residuals are exact in fp32; compile-safe:
    :func:`bf16_widen`)."""
    x = x.float()
    hi = x.to(torch.bfloat16)
    r = x - bf16_widen(hi)
    mid = r.to(torch.bfloat16)
    lo = (r - bf16_widen(mid)).to(torch.bfloat16)
    return hi, mid, lo


def six_term_matmul_reference(a: torch.Tensor, b: torch.Tensor, *, terms: int = 6) -> torch.Tensor:
    """Pure-torch bf16xN product (``terms`` 6 or 9): the bf16 pieces are upcast to fp32 (exact) and
    multiplied with TF32 off, so each piece product is exact-input / fp32-accumulate like the MMA.
    Tests only; speed is irrelevant."""
    if terms not in (6, 9):
        raise ValueError(f"terms must be 6 or 9, got {terms}")
    ah, am, al = (bf16_widen(p) for p in three_term_split(a))
    bh, bm, bl = (bf16_widen(p) for p in three_term_split(b))
    pairs = [(al, bh), (ah, bl), (am, bm), (am, bh), (ah, bm), (ah, bh)]
    if terms == 9:
        pairs = [(al, bl), (am, bl), (al, bm), *pairs]
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        out = None
        for x, y in pairs:
            p = x @ y
            out = p if out is None else out + p
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    return out


# ---------------------------------------------------------------------------------- the op


def _mm_launch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """One product: the reference arithmetic."""
    return six_term_matmul_reference(a, b).contiguous()


def _mm_fake(a, b):
    return a.new_empty((a.shape[0], b.shape[1]))


# ``chi::six_term_mm``: the launcher itself in eager (no dispatcher hop), an opaque custom op while ``torch.compile``
# traces (``opaque.OpaqueKernel``; the compiled vjp split runs the gradient head's GEMMs inside its region)
_MM = OpaqueKernel("six_term_mm", _mm_launch, _mm_fake)


@allow_in_graph
class _SixTermMM(torch.autograd.Function):
    """``a @ b`` in the ``setup_context`` form, registered with Dynamo (``opaque.allow_in_graph``): functorch transforms and the
    compiled vjp split trace its forward, its backward and the backward's own products (the double backward of the gradient
    heads). The backward calls this function again (dgrad ``g @ b^T``, wgrad ``a^T @ g``), so every derivative order runs the
    same arithmetic."""

    @staticmethod
    def forward(a, b):
        return _MM(a, b)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        ctx.save_for_backward(*inputs)

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        a, b = ctx.saved_tensors
        ga = gb = None
        if ctx.needs_input_grad[0]:
            ga = _SixTermMM.apply(g, b.t())
        if ctx.needs_input_grad[1]:
            gb = _SixTermMM.apply(a.t(), g)
        return ga, gb


six_term_matmul_fn = None  # optional product ``fn(a, b)`` -> ``a @ b`` (differentiable) or None to take the path below


def six_term_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a (M, K) @ b (K, N)`` in fp32 via the six_term split; differentiable (incl. double backward)."""
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(
            f"six_term_matmul: need a (M, K) @ b (K, N), got {tuple(a.shape)} @ {tuple(b.shape)}"
        )
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise TypeError(f"six_term_matmul: fp32 operands only, got {a.dtype} / {b.dtype}")
    fn = six_term_matmul_fn
    if fn is not None and (out := fn(a, b)) is not None:
        return out
    return _SixTermMM.apply(a, b)


def six_term_slot_matmul(x: torch.Tensor, w: torch.Tensor, k: int) -> torch.Tensor:
    """``x @ w[k]``, the per-slot GEMM of the stacked head: the six_term GEMM on fp32 operands (the served models); an fp64 model
    (a ``.double()`` copy, e.g. for finite differences) multiplies in fp64, the exact product the six_term split approximates."""
    if x.dtype == torch.float64 and w.dtype == torch.float64:
        return x @ w[k]
    return six_term_matmul(x, w[k])
