# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-architecture FP16x3 GEMM backends and the device dispatch.

Each backend is a module exporting one entry point with the contract of
:func:`gemm_fp16x3`::

    entry(A, b_hi, b_lo, col_inv, bias=None, *, residual=None, out=None, rows=None) -> C

- ``A``: FP32 ``[M, K]`` on CUDA (any ``M``, including 0 and 1); ``K % 32 == 0``.
- ``b_hi``, ``b_lo``: FP16 ``[N, K]`` and ``col_inv``: FP32 ``[N]`` from
  :func:`~.packed_weights.pack_fp16x3_weights` of ``B.T``;
  ``N % 32 == 0``.
- ``bias``: optional FP32 ``[N]``, added after the column scale.
- ``residual``: optional FP32 ``[M, N]``, added after the bias in the output operations.
- ``out``: optional FP32 ``[M, N]`` (contiguous, 16-byte aligned, e.g. a row
  slice of a larger buffer) to write ``C`` into instead of a new tensor.
- ``rows``: optional int32 ``[M]`` row map: row ``m`` of the result goes to
  row ``rows[m]`` of ``out`` (then required, ``[R, N]``; dropped where
  negative), and ``residual`` is a sequence of ``[R, N]`` inputs read at those
  rows. Returns ``out``.
- Returns FP32 ``C [M, N] = A @ B (+ bias) (+ residual)``, with non-finite rows
  of ``A`` giving non-finite rows of ``C`` and no others.

Output operations are compile-time objects (:mod:`..common.output_ops`); the bias and residual
variants are separate kernels of the same GEMM.

Numerics every backend must keep (``test/kernels/test_fp16x3.py`` checks them
against FP64 for each registered backend):

- ``A`` is split inside the kernel with a power-of-two scale per row and per
  K block (at most 64 wide), keeping the scaled block maximum below
  ``2**_HI_EXP``.
- Products are ``lo_a hi_b + hi_a lo_b + hi_a hi_b``, smallest first.
- Each K block accumulates into a fresh tensor-core accumulator that is folded
  into the FP32 result with round-to-nearest adds (tensor-core accumulation
  truncates).

A backend may also name a module with gated (SwiGLU-family) feed-forward
output operations for its kernel (``gated``; see :class:`GatedKernels` and
:mod:`.gated_feed_forward`): sm90 has them on the WGMMA
kernel, sm80 and sm120 on the ``mma.sync`` kernel.

A backend may carry tuned ``options``, bound as keyword arguments of its
entry (and of its gated entries). This is how one kernel module serves several
architectures: sm120 runs the shared ``mma_fp16x3`` kernel with its own compile target and
fold width. A backend
with ``opt_in`` set is registered but disabled unless that environment
variable is ``1``.

There is no architecture fallback: an unregistered or disabled capability
raises with the list of supported ones. Architecture declarations contain only
metadata. Kernel implementations are imported lazily for the device in use and
pass the target architecture to ``cute.compile`` instead of setting ``CUTE_DSL_ARCH``.
"""

from __future__ import annotations

__all__ = (
    "BACKENDS",
    "GemmBackendSpec",
    "GatedKernels",
    "backend_for",
    "fp16x3_unsupported_reason",
    "gemm_fp16x3",
)

from collections.abc import Callable
from functools import lru_cache
from importlib import import_module

import torch

from nvalchemi_models._kernels.fastf32._backend_contract import GatedKernels, GemmBackendSpec
from nvalchemi_models._kernels.fastf32.registry import (
    BACKEND_MODULES,
    SM80,
    SM90,
    SM120,
    load_backend_spec,
)

BACKENDS: dict[tuple[int, int], GemmBackendSpec] = {
    capability: load_backend_spec(
        capability, BACKEND_MODULES, GemmBackendSpec, export="FP16X3_GEMM"
    )
    for capability in (SM80, SM90, SM120)
}


def _capability(device: torch.device | None) -> tuple[int, int]:
    major, minor = torch.cuda.get_device_capability(device)
    return major, minor


def fp16x3_unsupported_reason(device: torch.device | None = None) -> str | None:
    """Check whether FP16x3 can run on a CUDA device.

    Parameters
    ----------
    device : torch.device or None, optional
        CUDA device to check. Defaults to the current CUDA device.

    Returns
    -------
    str or None
        Reason the path is unavailable, or ``None`` when it is available.
    """
    if not torch.cuda.is_available():
        return "FP16x3 needs CUDA"
    capability = _capability(device)
    backend = BACKENDS.get(capability)
    if backend is None or not backend.enabled:
        supported = ", ".join(f"sm{m}{n}" for (m, n), b in sorted(BACKENDS.items()) if b.enabled)
        reason = (
            f"FP16x3 has no backend for sm{capability[0]}{capability[1]} (supported: {supported})"
        )
        if backend is not None:
            reason += f"; set {backend.opt_in}=1 to enable the opt-in {backend.name}"
        return reason
    try:
        import_module("cutlass.cute")
    except Exception as error:  # pragma: no cover - optional dependency
        return f"FP16x3 needs nvidia-cutlass-dsl: {error}"
    return None


def backend_for(device: torch.device | None = None) -> GemmBackendSpec:
    """Select the FP16x3 backend for a CUDA device.

    Raise ``RuntimeError`` if FP16x3 is unavailable.

    Parameters
    ----------
    device : torch.device or None, optional
        CUDA device to use. Defaults to the current CUDA device.

    Returns
    -------
    GemmBackendSpec
        Enabled backend for the device.
    """
    reason = fp16x3_unsupported_reason(device)
    if reason is not None:
        raise RuntimeError(reason)
    return BACKENDS[_capability(device)]


# Keyed by the backend itself (not its capability), so a replaced registry
# never serves a stale entry.
@lru_cache(maxsize=None)
def _entry(backend: GemmBackendSpec) -> Callable[..., torch.Tensor]:
    return backend.load()


# Per-device entry for the per-call path, filled on a device's first successful
# backend_for() (a device's capability cannot change in a process). Opt-in
# backends are not cached, so their environment switch stays live; an entry is
# used only while the registry it came from is still the registry.
_DEVICE_ENTRY: dict[torch.device, tuple[dict, Callable[..., torch.Tensor]]] = {}


def _device_entry(device: torch.device) -> Callable[..., torch.Tensor]:
    cached = _DEVICE_ENTRY.get(device)
    if cached is not None and cached[0] is BACKENDS:
        return cached[1]
    registry = BACKENDS
    backend = backend_for(device)
    entry = _entry(backend)
    if backend.opt_in is None and device.index is not None:
        _DEVICE_ENTRY[device] = (registry, entry)
    return entry


def gemm_fp16x3(
    a: torch.Tensor,
    b_hi: torch.Tensor,
    b_lo: torch.Tensor,
    col_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
    out: torch.Tensor | None = None,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``a @ B`` with the device's FP16x3 backend.

    Parameters
    ----------
    a : torch.Tensor
        FP32 CUDA input of shape ``(M, K)``. ``K`` must be divisible by 32.
    b_hi, b_lo : torch.Tensor
        Packed FP16 high and low parts of ``B.T``, each of shape ``(N, K)``. ``N`` must be
        divisible by 32.
    col_inv : torch.Tensor
        FP32 inverse weight scale for each of the ``N`` output columns.
    bias : torch.Tensor or None, optional
        FP32 bias of shape ``(N,)`` applied after the inverse weight scale.
    residual : torch.Tensor, tuple of torch.Tensor, or None, optional
        FP32 term of shape ``(M, N)`` added after the bias. With a row map, pass residual terms
        in output order, each of shape ``(R, N)``.
    out : torch.Tensor or None, optional
        Contiguous, 16-byte-aligned FP32 destination. Its shape is ``(M, N)`` without a row map
        or ``(R, N)`` when a row map is supplied.
    rows : torch.Tensor or None, optional
        Int32 destination indices of shape ``(M,)``. Requires ``out``. Negative indices drop the
        corresponding input rows.

    Returns
    -------
    torch.Tensor
        FP32 result of shape ``(M, N)``, or the supplied ``out`` tensor.
    """
    if a.shape[0] == 0:
        return a.new_zeros((0, b_hi.shape[0])) if out is None else out
    if rows is not None:
        return _device_entry(a.device)(
            a, b_hi, b_lo, col_inv, bias, residual=residual, out=out, rows=rows
        )
    if residual is None and out is None:
        return _device_entry(a.device)(a, b_hi, b_lo, col_inv, bias)
    return _device_entry(a.device)(a, b_hi, b_lo, col_inv, bias, residual=residual, out=out)
