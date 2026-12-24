# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training route: the periodic image lists of a step on the CuTe builder instead of the torch reference.

Every forward builds the lists of in-cutoff periodic images that the list attention and the displacement moments read. Without this
route the build is :func:`~nvalchemi_models.models.chi._geometry.list_images.lattice_neighbors_dense`: a Python loop over the rows, meant
for tests and small systems, which dominates the step at 20,000 atoms. :class:`FusedImageLists` is a
:class:`~nvalchemi_models.models.chi._training.routes.TrainingRoute`: :meth:`FusedImageLists.apply` sets the builder hook of
:mod:`~nvalchemi_models.models.chi._geometry.list_images` to the ``list_images`` kernel, one launch per pack.

The hook is process-wide: the list build has no model argument, so every model of the process uses the builder the last ``apply`` set
(:meth:`FusedImageLists.clear` restores the torch reference).

The kernel serves a call whose inputs are CUDA fp32 and whose rows are all built (no row window). A call outside that keeps the torch
reference in ``auto``: each reason is logged once (a warning) and :meth:`FusedImageLists.fallbacks` returns how many calls each reason
has kept on it, so a run or a test can assert that the count is zero. ``mode="kernel"`` raises :class:`FusedImageListsRefused` instead,
at ``apply`` where the device cannot run the kernel and at the call for a call it does not serve.

The list has the width of the requested capacity and holds its first slots, as the torch reference's does: the kernel builds a width rounded
up to a multiple of 32 (its slot granularity) and the route keeps the first ``capacity`` slots of it; the per-row counts are the true counts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch

from nvalchemi_models.models.chi._geometry import list_images as _li

__all__ = ["FusedImageLists", "FusedImageListsRefused"]

MODES = ("auto", "kernel")
_HOOK = "image_list_builder_fn"
_SLOT_GRANULE = 32
_ALIGN_BYTES = 16
_LOG = logging.getLogger(__name__)
_FALLBACKS: dict[str, int] = {}


class FusedImageListsRefused(ValueError):
    """``FusedImageLists`` cannot serve this model, device or call in ``mode='kernel'`` (the message names why)."""


def _kernel_usable(device: torch.device) -> bool:
    from nvalchemi_models.models.chi._kernels._operations import kernel_usable

    return kernel_usable("list_images", device)


def _declined(mode: str, why: str) -> None:
    """A call the kernel does not serve: ``kernel`` raises; ``auto`` counts it and logs the reason once, and the caller returns None."""
    if mode == "kernel":
        raise FusedImageListsRefused(f"fused image lists: {why}")
    if why not in _FALLBACKS:
        _LOG.warning("fused image lists: a call stays on the torch reference builder (%s)", why)
    _FALLBACKS[why] = _FALLBACKS.get(why, 0) + 1


def _pack(t: torch.Tensor, p: int) -> torch.Tensor:
    """Pack ``p`` of ``t (P, ...)`` as a contiguous tensor the kernel's 16-byte alignment contract accepts (a view of pack ``p`` starts
    ``p`` packs in, which is misaligned for odd ``p`` at some row counts: that one is copied)."""
    view = t[p : p + 1]
    if view.is_contiguous() and view.data_ptr() % _ALIGN_BYTES == 0:
        return view
    return view.clone(memory_format=torch.contiguous_format)


def _build_pack(pos, cell, inv, pbc, amask, sid, capacity: int, cutoff: float):
    """One pack ``(1, N, ...)`` through the kernel: ``(disp (1, N, C, 3), dist (1, N, C), col int32 (1, N, C), cnt int32 (1, N))`` with
    ``C = capacity`` (the first ``capacity`` slots of the kernel's rounded width)."""
    slots = -(-int(capacity) // _SLOT_GRANULE) * _SLOT_GRANULE
    from nvalchemi_models.models.chi._kernels._operations import kernel

    n, dev = int(pos.shape[1]), pos.device
    disp = torch.empty((n, slots, 3), dtype=torch.float32, device=dev)
    dist = torch.empty((n, slots), dtype=torch.float32, device=dev)
    col = torch.empty((n, slots), dtype=torch.int32, device=dev)
    cnt = torch.empty((n,), dtype=torch.int32, device=dev)
    kernel("list_images", dev).run(
        pos[0].contiguous(),
        cell[0].to(torch.float32).contiguous(),
        inv[0].to(torch.float32).contiguous(),
        pbc[0].to(torch.float32).contiguous(),
        amask[0].to(torch.int32).contiguous(),
        sid[0].to(torch.int32).contiguous(),
        float(cutoff),
        slots,
        0,
        n,
        disp,
        dist,
        col,
        cnt,
    )
    if slots != capacity:
        disp, dist, col = (t[:, :capacity].contiguous() for t in (disp, dist, col))
    return disp.unsqueeze(0), dist.unsqueeze(0), col.unsqueeze(0), cnt.unsqueeze(0)


def _build(mode, pos, cell, inv, pbc, amask, sid, capacity, cutoff, *, row_range=None):
    """The builder hook: ``(nbr_disp, nbr_dist, nbr_col int32, nbr_cnt)`` of ``lattice_neighbors_dense``'s layout, or None for a call
    the kernel does not serve (the torch reference builds it)."""
    if row_range is not None:
        return _declined(mode, "a row window is requested (the kernel route builds every row)")
    if not pos.is_cuda:
        return _declined(mode, f"the inputs are on {pos.device.type}, the kernel runs on CUDA")
    if pos.dtype != torch.float32:
        return _declined(mode, f"the inputs are {pos.dtype}, the kernel builds fp32 lists")
    if not _kernel_usable(pos.device):
        return _declined(
            mode, "the list_images kernel is not served on this device (kernel_impl or no bundle)"
        )
    capacity = int(capacity)
    packs = int(pos.shape[0])
    if packs > 1:  # one cast of the whole batch instead of one per pack
        amask, sid = amask.to(torch.int32), sid.to(torch.int32)
    parts = []
    for p in range(packs):
        args = (
            (pos, cell, inv, pbc, amask, sid)
            if packs == 1
            else tuple(_pack(t, p) for t in (pos, cell, inv, pbc, amask, sid))
        )
        parts.append(_build_pack(*args, capacity, cutoff))
    if packs == 1:
        return parts[0]
    return tuple(torch.cat(group, dim=0) for group in zip(*parts, strict=True))


@dataclass(frozen=True)
class FusedImageLists:
    """The image lists of every training step on the ``list_images`` kernel. ``mode``: ``auto`` (the torch reference for a device or a call
    the kernel does not serve, reported and counted) or ``kernel`` (refuse instead)."""

    mode: Literal["auto", "kernel"] = "auto"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"FusedImageLists: mode must be one of {MODES}, got {self.mode!r}")

    def apply(self, model: torch.nn.Module) -> str:
        if not hasattr(_li, _HOOK):
            raise FusedImageListsRefused(
                "fused image lists: this package has no image-list builder hook"
            )
        device = next(model.parameters()).device
        why = (
            f"the model is on {device.type}, the kernel runs on CUDA"
            if device.type != "cuda"
            else None
            if _kernel_usable(device)
            else "the list_images kernel is not served on this device (kernel_impl or no bundle)"
        )
        if why is not None:
            if self.mode == "kernel":
                raise FusedImageListsRefused(f"fused image lists: {why}")
            return f"fused image lists: auto, left on the torch reference ({why})"
        _FALLBACKS.clear()
        setattr(_li, _HOOK, partial(_build, self.mode))
        return (
            f"fused image lists: {self.mode} (process-wide; the list_images kernel, one launch per pack, for CUDA fp32 inputs; a call outside "
            + (
                "that is refused"
                if self.mode == "kernel"
                else "that keeps the torch reference, logged once per reason and counted in fallbacks()"
            )
            + ")"
        )

    @staticmethod
    def fallbacks() -> dict[str, int]:
        """``{reason: calls}`` of the list builds ``auto`` has kept on the torch reference since the last ``apply`` (empty when every call ran
        on the kernel). A new dict: changing it changes nothing."""
        return dict(_FALLBACKS)

    @staticmethod
    def clear() -> None:
        """Restore the torch reference builder (process-wide) and forget the fallback counts."""
        setattr(_li, _HOOK, None)
        _FALLBACKS.clear()
