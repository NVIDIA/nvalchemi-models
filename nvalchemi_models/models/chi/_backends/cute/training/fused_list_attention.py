# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training route: the model's list attention on the CuTe kernels (forward, backward and, with ``DoubleBackward``, double backward).

Without this route a training step runs the torch reference of every list-attention layer. :class:`FusedListAttention` is a
:class:`~nvalchemi_models.models.chi._training.routes.TrainingRoute`: :meth:`FusedListAttention.apply` sets the ``list_attention_fn``
of every attention layer that uses the list layer to :func:`~nvalchemi_models.models.chi._backends.cute.attention.list_attention.fused_list_attention`,
the entry the inference stages call. The kernel line follows the precision the model was built with (``kernel_precision``: ``bf16`` or
``six_term``); the image list, taper width and capacity are the layer's own.

``mode="auto"`` leaves a model or device the kernels do not serve on the torch reference and says so in the report line (a model on
CPU, ``kernel_impl='reference'``, a GPU no bundle loads on). ``mode="kernel"`` raises :class:`FusedListAttentionRefused` instead,
and a call made while the kernels have stopped being served (``kernel_impl`` switched to the reference after ``apply``) raises too.
A call outside the kernels' contract (a list wider than the capacity, a column count past the backward's limit) raises the typed
error of the kernel entry in both modes: there is no silent per-call fallback.

The route also runs the layer-0 displacement moments on their kernels (forward, backward and, with ``DoubleBackward``, double backward)
for the production embedding: two cutoff groups of 128 frozen Gaussians, an image list of at most 1024 slots, one rank, CUDA fp32, and no
periodic sample with the wide group live. A moments call outside that (another group count, a wider list, graph parallelism, the image-sum
route) stays on the torch reference in ``auto`` and raises :class:`FusedListAttentionRefused` in ``kernel`` mode. ``auto`` is not
silent about it: each reason is logged once (a warning), and :meth:`FusedListAttention.moments_fallbacks` returns how many calls
each reason has kept on the torch reference, so a training run or a test can assert that the count is zero.

The route covers one rank: a model under graph-parallel decomposition is refused. The second-order gradient of a force loss needs
the double-backward kernels, which :class:`~nvalchemi_models.models.chi._backends.cute.training.double_backward.DoubleBackward`
registers; without it the double backward takes the torch reference.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as _la
from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as _dm
from nvalchemi_models.models.chi._geometry.disp_basis import DispBasisEmbedding, _live_and_periodic
from nvalchemi_models.models.chi._geometry.tiles.csr import build_tile_csr

__all__ = ["FusedListAttention", "FusedListAttentionRefused"]

MODES = ("auto", "kernel")
_LOG = logging.getLogger(__name__)
_FALLBACKS_KEY = "_moments_fallbacks"


class FusedListAttentionRefused(ValueError):
    """``FusedListAttention`` cannot run on this model or device in ``mode='kernel'`` (the message names why)."""


def _kernel_entry(*args, **kwargs):
    return _la.fused_list_attention(*args, **kwargs)


def _strict_kernel_entry(*args, **kwargs):
    precision = kwargs.get("kernel_precision")
    if _la._reference_route(precision):
        raise FusedListAttentionRefused(
            "fused list attention: the kernels are not served any more (kernel_impl is 'reference' or the device has no bundle)"
        )
    return _la.fused_list_attention(*args, **kwargs)


_GROUPS = 2
_GAUSSIANS = 128
_MAX_SLOTS = 1024
_COVERED = (
    f"{_GROUPS} cutoff groups of {_GAUSSIANS} Gaussians, an image list of at most {_MAX_SLOTS} slots, one rank, CUDA fp32, "
    "no periodic sample with the wide group live"
)


def _stash_image_list_columns(embedding, args, kwargs):
    """Pre-hook of the embedding module: keep the batch's image-list columns (the moments kernels need them; the basis is not handed
    them) on the basis for the call that follows."""
    data = args[0] if args else kwargs.get("data")
    embedding.disp_basis.__dict__["_image_list_columns"] = getattr(data, "nbr_col", None)


def _moments_gap(basis, nbr_disp, nbr_dist, nbr_col, step_feats) -> str | None:
    """Why this moments call is outside what the kernels cover, or None."""
    if len(basis.rbfs) != _GROUPS or any(int(r.centers.numel()) != _GAUSSIANS for r in basis.rbfs):
        return (
            f"the embedding has {len(basis.rbfs)} groups, not {_GROUPS} of {_GAUSSIANS} Gaussians"
        )
    if nbr_col is None:
        return "the call carries no image-list columns"
    if nbr_disp.device.type != _dm.moments_device() or nbr_disp.dtype != _dm.moments_f32():
        return f"the list is {nbr_disp.dtype} on {nbr_disp.device.type}, not {_dm.moments_f32()} on {_dm.moments_device()}"
    if int(nbr_dist.shape[2]) > _MAX_SLOTS:
        return f"the image list has {int(nbr_dist.shape[2])} slots, more than {_MAX_SLOTS}"
    if (step_feats or {}).get("image_sum"):
        return "the image-sum periodic route is not covered"
    return None


def _keep_on_reference(basis, why: str) -> None:
    """Count one moments call kept on the torch reference for ``why`` and log the reason the first time."""
    counts = basis.__dict__.setdefault(_FALLBACKS_KEY, {})
    if why not in counts:
        _LOG.warning(
            "fused list attention (auto): displacement moments stay on the torch reference: %s; covered: %s",
            why,
            _COVERED,
        )
    counts[why] = counts.get(why, 0) + 1


def _kernel_moments(
    mode, capacity, basis, lattice, group_mask, nbr_disp, nbr_dist, list_cutoff, step_feats
):
    """``(agg (P, N, 2 * 128, 3), occ (P, N, 2 * 128))`` of :meth:`DispBasisEmbedding.moments_groups` from the moments kernels, or None
    (the torch reference) in ``auto`` where the call is outside the covered shape; ``kernel`` raises instead."""
    nbr_col = basis.__dict__.get(
        "_image_list_columns"
    )  # stashed by the embedding's pre-hook (:func:`_stash_image_list_columns`)
    why = _moments_gap(basis, nbr_disp, nbr_dist, nbr_col, step_feats)
    if why is None and group_mask is None:
        why = "the call has no per-atom group mask"
    live = None
    if why is None:
        live = _live_and_periodic(
            group_mask, lattice
        )  # [live_0, live_1, periodic wide group]: one host sync
        if live[-1] > 0:
            why = "a periodic sample has the wide group live"
    if why is not None:
        if mode == "kernel":
            raise FusedListAttentionRefused(
                f"fused list attention (displacement moments): {why}; covered: {_COVERED}"
            )
        _keep_on_reference(basis, why)
        return None
    f32 = _dm.moments_f32()
    p_, n_rows = nbr_dist.shape[:2]
    pos, amask, sid = lattice.pos, lattice.amask, lattice.sid
    if int(amask.shape[1]) != n_rows:
        why = f"the list covers {n_rows} of {int(amask.shape[1])} rows (graph parallelism)"
        if mode == "kernel":
            raise FusedListAttentionRefused(
                f"fused list attention (displacement moments): {why}; covered: {_COVERED}"
            )
        _keep_on_reference(basis, why)
        return None
    ge = basis.group_envelopes
    centers = torch.stack([r.centers for r in basis.rbfs]).detach().to(f32).contiguous()
    width = torch.stack([r.widths() for r in basis.rbfs]).detach().to(f32).contiguous()
    eparams = (
        torch.stack([ge.lattice_params(g, 0.0)[:3] for g in range(_GROUPS)]).to(f32).contiguous()
    )
    gm = (group_mask.to(f32) * amask.unsqueeze(-1)).contiguous()
    tiles = (n_rows + 127) // 128
    dev = nbr_disp.device
    rows_independent = bool(live[1] <= 0)
    if rows_independent:  # no dense pairs: an empty tile CSR is exact and skips the wide group
        rowptr = torch.zeros((p_, tiles + 1), dtype=torch.int32, device=dev)
        cols = torch.full((p_, 1), -1, dtype=torch.int32, device=dev)
    else:
        cutoff1 = float(ge.clamped_cutoffs()[1].detach())
        rowptr, cols = build_tile_csr(
            pos.float(), amask, sid, (gm[..., 1] > 0).to(torch.int32), cutoff1
        )
    moment, occ = _dm.list_moments.apply(
        nbr_disp.contiguous(), nbr_dist.contiguous(), nbr_col.to(torch.int32).contiguous(), pos.to(f32).contiguous(),
        amask.to(torch.int32).contiguous(), sid.to(torch.int32).contiguous(), centers, width, eparams, gm,
        float(list_cutoff), rowptr.contiguous(), cols.contiguous(), int(capacity), rows_independent,
    )  # fmt: skip
    return -moment.reshape(p_, n_rows, _GROUPS * _GAUSSIANS, 3), occ.reshape(
        p_, n_rows, _GROUPS * _GAUSSIANS
    )


def _no_list_layer_reason(model: torch.nn.Module) -> str:
    """Why no attention layer of ``model`` runs the fused list layer: the first way its configuration falls outside the layer's
    contract (``ChiSettings.list_attn_contract_violation``), so the layers run the dense torch attention."""
    config = getattr(model, "config", None)
    why = (
        config.list_attn_contract_violation()
        if hasattr(config, "list_attn_contract_violation")
        else None
    )
    base = "no attention layer of the model runs the fused list layer, so attention is the dense torch attention"
    return f"{base}: {why}" if why else base


def _unserved_reason(device: torch.device, precision: str) -> str | None:
    """Why the kernels do not serve a model of this precision on ``device``, or None."""
    if device.type != "cuda":
        return f"the model is on {device.type}, the kernels run on CUDA"
    if _la._reference_route(precision):
        return "kernel_impl is 'reference' or no list-attention bundle loads on this GPU"
    return None


@dataclass(frozen=True)
class FusedListAttention:
    """The list attention of every layer on the CuTe kernels. ``mode``: ``auto`` (the torch reference where the kernels are not
    served, reported) or ``kernel`` (refuse instead)."""

    mode: Literal["auto", "kernel"] = "auto"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"FusedListAttention mode must be one of {MODES}, got {self.mode!r}")

    def apply(self, model: torch.nn.Module) -> str:
        from nvalchemi_models.models.chi._network import ChiAttention

        layers = [m for m in model.modules() if isinstance(m, ChiAttention) and m.fused_list_attn]
        if not layers:
            return self._unserved(_no_list_layer_reason(model))
        if getattr(model, "graph_parallel", False):
            return self._unserved("graph-parallel decomposition is not covered (one rank only)")
        device = next(model.parameters()).device
        precisions = {m.kernel_precision for m in layers}
        for precision in sorted(precisions):
            reason = _unserved_reason(device, precision)
            if reason is not None:
                return self._unserved(reason)
        fn = _strict_kernel_entry if self.mode == "kernel" else _kernel_entry
        for m in layers:
            m.list_attention_fn = fn
        self._load_kernels(device, precisions)
        capacities = {int(m.list_attn_capacity) for m in layers}
        if len(capacities) != 1:
            return self._unserved(f"the layers disagree on the list capacity {sorted(capacities)}")
        capacity = capacities.pop()
        for emb in model.modules():
            basis = getattr(emb, "disp_basis", None)
            if isinstance(basis, DispBasisEmbedding) and basis.group_envelopes is not None:
                basis.moments_fn = partial(_kernel_moments, self.mode, capacity)
                basis.__dict__.pop(_FALLBACKS_KEY, None)
                old = emb.__dict__.pop("_image_list_columns_hook", None)
                if old is not None:  # a second apply replaces the first one's hook
                    old.remove()
                emb.__dict__["_image_list_columns_hook"] = emb.register_forward_pre_hook(
                    _stash_image_list_columns, with_kwargs=True
                )
        return (
            f"fused list attention: {self.mode} ({len(layers)} layers, {'/'.join(sorted(precisions))} line; "
            f"displacement moments on the kernels for {_COVERED}; a call outside that "
            + (
                "is refused"
                if self.mode == "kernel"
                else "keeps the torch reference, logged once per reason and counted in moments_fallbacks()"
            )
            + ")"
        )

    @staticmethod
    def moments_fallbacks(model: torch.nn.Module) -> dict[str, int]:
        """``{reason: calls}`` of the displacement-moments calls ``auto`` has kept on the torch reference since the route was applied
        (empty when every call ran on the kernels). A new dict: changing it changes nothing."""
        out: dict[str, int] = {}
        for emb in model.modules():
            basis = getattr(emb, "disp_basis", None)
            if isinstance(basis, DispBasisEmbedding):
                for why, n in basis.__dict__.get(_FALLBACKS_KEY, {}).items():
                    out[why] = out.get(why, 0) + n
        return out

    def _load_kernels(self, device: torch.device, precisions: set[str]) -> None:
        """Resolve the kernels of the route now (see :func:`double_backward._load_kernels`): a first resolution inside a compiled region
        would take the loader's lock there, which Dynamo cannot trace. ``kernel`` mode: a kernel that does not load raises."""
        from nvalchemi_models.models.chi._kernels._operations import kernel

        names = ["displacement_moments_forward", "displacement_moments_backward"]
        for precision in precisions:
            names += (
                [_la.LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE, _la.LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE]
                if precision == "six_term"
                else [_la.LIST_ATTN_FWD_BUNDLE, _la.LIST_ATTN_BWD_BUNDLE]
            )
        for name in names:
            try:
                kernel(name, device)
            except (RuntimeError, ImportError, OSError) as exc:
                if self.mode == "kernel":
                    raise FusedListAttentionRefused(
                        f"fused list attention: kernel {name} does not load: {exc}"
                    ) from exc

    def _unserved(self, reason: str) -> str:
        if self.mode == "kernel":
            raise FusedListAttentionRefused(f"fused list attention: {reason}")
        return f"fused list attention: auto, left on the torch reference ({reason})"
