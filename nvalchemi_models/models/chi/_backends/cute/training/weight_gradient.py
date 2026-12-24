# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training route: the weight gradient ``g^T x`` of the decoder linears on a faster kernel that is slightly less precise (about 4.5e-6 relative error against the fp32 weight gradient).

The route is opt-in: attach it explicitly. It is not selected by ``high_precision``, and a model without it computes the exact fp32
weight gradient.

It serves only the bf16w decoder linears (``Bf16wLayerLinear``: ``linear_gemm_impl='bf16w'``, the high-precision class). A model
whose decoder linears are plain ``nn.Linear`` (the default class, with or without ``Bf16Backbone``, whose weight gradients are plain casts)
has nothing for it to serve: ``apply`` then says so and registers nothing (``mode='auto'``), or refuses with
:class:`FastWeightGradientRefused` (``mode='kernel'``).

The registration is PROCESS-WIDE: ``layer_linear`` holds one weight-gradient callable. After any model applied the route, every bf16w linear
of every model of the process takes it (also a model built without the route, and a second model applied later), and nothing
un-registers it for a single model; models whose linears are not bf16w are not affected. Two high-precision models in one process
therefore always share the setting.

The canonical weight gradient of ``y = x W^T`` is the fp32 matmul ``g^T x`` with ``g (R, N)`` the output gradient and ``x (R, K)`` the
input. This route replaces it, for the GEMMs the kernel admits, by ``weight_gradient_fast``: each fp32 operand is split on
chip into two bf16 pieces and the product is formed from three bf16 products with fp32 accumulation, reading both operands in
place (a row-strided view, such as one half of a SwiGLU gradient buffer, needs no copy). The result differs from the fp32 matmul by
about 4.5e-6 relative RMS, and is deterministic.

Admission, per GEMM: CUDA operands with unit inner stride, a row stride and storage offset that are multiples of 4 elements,
``1 <= R <= 32768``, one of ``N`` / ``K`` a multiple of 128 in [256, 32768] with the other a multiple of 4 in [4, 524288]
(the kernel computes ``(M, Nn)`` with ``Nn`` the 128-aligned side, mirrored when that side is ``N``), every product of two of
``R``, ``N``, ``K`` below 2^31, on a device with the kernel (compute capability 10.x, 9.0 or 8.0). A GEMM outside this returns ``None``
to the caller, which keeps the canonical fp32 matmul. The kernel keeps only its compiled-code caches between calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from nvalchemi_models.models.chi._kernels import _operations as registry
from nvalchemi_models.models.chi._kernels import (
    _weight_gradient_operations,  # noqa: F401  (registers the spec)
)

__all__ = ["FastWeightGradient", "FastWeightGradientRefused"]

_OP = "weight_gradient_fast"
_SUPPORTED_CAPABILITIES = ((8, 0), (9, 0))  # plus every 10.x


def _arch_has_kernel(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    cap = tuple(torch.cuda.get_device_capability(device))
    return cap[0] == 10 or cap in _SUPPORTED_CAPABILITIES


def _aligned_side(m: int, n: int) -> bool:
    """``n`` the 128-aligned side in [256, 32768] and ``m`` a multiple of 4 in [4, 524288]."""
    return n % 128 == 0 and 256 <= n <= 32768 and m % 4 == 0 and 4 <= m <= 524288


def _admits(g: torch.Tensor, x: torch.Tensor) -> bool:
    """Whether ``g (R, N)^T x (R, K)`` is inside the kernel's scope on this device."""
    if (
        not (g.is_cuda and x.is_cuda)
        or g.dim() != 2
        or x.dim() != 2
        or g.stride(1) != 1
        or x.stride(1) != 1
    ):
        return False
    if g.device != x.device or not _arch_has_kernel(g.device):
        return False
    if g.storage_offset() % 4 or x.storage_offset() % 4 or g.stride(0) % 4 or x.stride(0) % 4:
        return False
    r, n = g.shape
    k = x.shape[1]
    return (
        1 <= r <= 32768
        and (_aligned_side(n, k) or _aligned_side(k, n))
        and r * n < 2**31
        and r * k < 2**31
        and n * k < 2**31
    )


def _weight_gradient(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor | None:
    """``g^T x`` as ``(N, K)`` fp32 on the kernel, or ``None`` for a GEMM it does not admit."""
    if not _admits(g, x) or not registry.kernel_usable(_OP, g.device):
        return None
    run = registry.kernel(_OP, g.device).module.run
    r, n = g.shape
    k = x.shape[1]
    g32, x32 = g.float(), x.float()
    if g32.stride(1) != 1 or x32.stride(1) != 1:
        return None
    if _aligned_side(n, k):
        a, b, m, nn, mirrored = g32, x32, n, k, False
    else:
        a, b, m, nn, mirrored = x32, g32, k, n, True
    y = torch.empty((m, nn), dtype=torch.float32, device=g.device)
    # flat views over the operands' own storage: a row-strided view is read in place
    af = a.as_strided(((r - 1) * a.stride(0) + m,), (1,))
    bf = b.as_strided(((r - 1) * b.stride(0) + nn,), (1,))
    run(af, bf, 3, r, m, nn, a.stride(0), 0, b.stride(0), 0, y)
    return y.t().contiguous() if mirrored else y


class FastWeightGradientRefused(ValueError):
    """``FastWeightGradient(mode='kernel')`` cannot serve the model (the message names the missing requirement)."""


@dataclass(frozen=True)
class FastWeightGradient:
    """Compute the weight gradients of the bf16w decoder linears on the fast kernel where it admits the GEMM, and on the exact fp32 matmul elsewhere.

    ``mode``: ``"auto"`` (default) rewires what it can and says in the summary line what it did not (no bf16w decoder linears, no
    kernel on the device); ``"kernel"`` raises :class:`FastWeightGradientRefused` instead of leaving the model on the canonical matmul.
    Admission of a single GEMM is decided by shape, strides and device in both modes (a GEMM outside it keeps the fp32 matmul).
    The registration is process-wide (see the module docstring).
    """

    mode: Literal["auto", "kernel"] = "auto"

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "kernel"):
            raise ValueError(
                f"FastWeightGradient mode must be 'auto' or 'kernel', got {self.mode!r}"
            )

    def _inert(self, why: str, requirement: str) -> str:
        if self.mode == "kernel":
            raise FastWeightGradientRefused(
                f"FastWeightGradient(mode='kernel'): {why}; it needs {requirement}"
            )
        return f"FastWeightGradient: {why}, nothing rewired (left on the canonical fp32 matmul)"

    def apply(self, model: torch.nn.Module) -> str:
        """Register the kernel as the weight-gradient implementation of the bf16w linear layers; return the one-line report."""
        from nvalchemi_models.models.chi._layers.linear import layer_linear

        try:
            device = next(model.parameters()).device
        except StopIteration:
            return self._inert("model without parameters", "a model with bf16w decoder linears")
        served = sum(isinstance(m, layer_linear.Bf16wLayerLinear) for m in model.modules())
        if not served:
            return self._inert(
                "the model has no bf16w decoder linears (the default class computes the weight gradient of its plain linears itself)",
                "linear_gemm_impl='bf16w' (the high-precision class)",
            )
        if not _arch_has_kernel(device):
            return self._inert(
                f"device {device} has no weight-gradient kernel",
                "a CUDA device of capability 10.x, 9.0 or 8.0",
            )
        if not registry.kernel_usable(_OP, device):
            return self._inert(f"kernel {_OP} unavailable on {device}", f"the {_OP} kernel to load")

        register = getattr(layer_linear, "register_weight_gradient_kernel", None)
        if register is None:
            raise RuntimeError(
                "FastWeightGradient: the linear layers expose no weight-gradient registration"
            )
        register(_weight_gradient)
        return (
            f"FastWeightGradient({self.mode}): weight gradients of {served} bf16w decoder linears on {_OP} where it admits the GEMM "
            "(row-strided fp32 operands, one of N / K a multiple of 128 in [256, 32768]); other GEMMs on the canonical fp32 matmul; "
            "the registration is process-wide"
        )
