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

"""
Backbone-boundary preprocessing: the ``ChiBatch`` -> backbone bridge
(``data_preprocess``, attention masks, PBC pairwise geometry).
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import TYPE_CHECKING, Any

import torch
from torch.profiler import record_function

from nvalchemi_models.models.chi._geometry._fairchem_cell_displacement import (
    get_displacement_and_cell as _get_displacement_and_cell,
)
from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom, wrap_shift

if TYPE_CHECKING:
    from nvalchemi_models.models.chi._inputs.batch import ChiBatch
    from nvalchemi_models.models.chi._settings import ChiSettings


def gather_list_columns(pos: torch.Tensor, col: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """``pos[p, col]`` ``(P, R, C, 3)`` for ``pos (P, N, 3)``, ``col (P, R, C)`` int64: the plain ``torch.gather`` (the gradient is torch's
    index-add; ``live`` is the slot mask of the call, unused by the gather)."""
    del live
    p_, r_, c_ = col.shape
    return torch.gather(pos, 1, col.reshape(p_, r_ * c_, 1).expand(-1, -1, 3)).reshape(
        p_, r_, c_, 3
    )


def broadcast_per_sample(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``table (R, *tail)`` -> ``(*index.shape, *tail)``, i.e. ``table[index]`` (the per-sample cell / strain
    broadcasts). The one-hot fp64 GEMM variant behind ``CHI_GEMM_SAMPLE_BROADCAST`` (default off,"""
    return table[index]


def _record_function(name: str):
    """``record_function`` that no-ops under ``torch.compile`` (the annotation
    would otherwise force a graph break)."""
    if torch.compiler.is_compiling():
        return contextlib.nullcontext()
    return record_function(name)


@dataclasses.dataclass
class ChiData:
    """Post-preprocess intermediate consumed by the backbone forward.

    All tensors are packed with leading axes ``(num_packs, max_packed_atoms,
    ...)``. Per-sample fields (``natoms`` / ``sample_id``) stay on the
    ``ChiBatch`` and are read there directly, not off this intermediate.
    """

    atomic_numbers: torch.Tensor
    charge: torch.Tensor
    spin: torch.Tensor
    pos: torch.Tensor | None = None
    dist_pairwise: torch.Tensor | None = None
    disp_pairwise: torch.Tensor | None = None
    valid_mask: torch.Tensor | None = None
    atom_mask: torch.Tensor | None = None
    dataset_id: torch.Tensor | None = None
    # (P, N) long, -1 on padding. Needed by the static MoE router's composition
    # pool, which must segment by SYSTEM: `valid_mask` cannot serve because it
    # optionally folds in a distance cutoff and is therefore position-dependent.
    sample_id: torch.Tensor | None = None
    # The per-atom periodic geometry (``lattice_geom.LatticeGeom``) the fused list-attention kernels and the
    # embedding cutoff groups' lattice-sum moments consume (list path only). None otherwise.
    # Not a tensor, so dtype-casting helpers that walk the dataclass skip it.
    lattice: Any = None
    # The compacted per-row periodic-image list (``list_images``). For every row atom i,
    # every (column atom j, shift T) with |r_i - r_j + T| < r_c:
    # nbr_disp (P, N, C, 3) = r_i - r_j + T;  nbr_dist (P, N, C), 2 r_c in unused
    # slots so env() is exactly 0 there;  nbr_col (P, N, C) long = j (0 when unused).
    nbr_disp: torch.Tensor | None = None
    nbr_dist: torch.Tensor | None = None
    nbr_col: torch.Tensor | None = None


def _check_dense_heads_not_periodic(data: ChiBatch, cfg: ChiSettings) -> None:
    """Raise when a periodic sample's dataset has a dense-group head on (``head_group_datasets``) under ``model.dense_periodic:
    plain``. There the dense groups (the wide attention heads and the wide embedding groups) sum the same-sample pairs at the
    PLAIN distance of the wrapped positions: no periodic images at all (the fused kernels take no cell for them), which is not
    a periodic function once the cutoff exceeds half the box. ``dense_periodic: image_sum`` is the exact route (the image sum
    over shift-carrying column copies, ``geometry/image_columns.py``) and is not refused. Eager only; configs without a
    ``head_group_datasets`` table (the tiny test models: every head on every atom) are not checked."""
    if not getattr(cfg, "head_group_datasets", None) or getattr(data, "pbc", None) is None:
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return  # eager only: a host-synced check cannot run inside CUDA-graph capture (the eager warm-up already ran it)
    if getattr(cfg, "dense_periodic", "plain") == "image_sum":
        return
    cached = getattr(cfg, "_dense_head_table", None)
    if cached is None:
        from nvalchemi_models.models.chi._network import build_dataset_head_mask

        hl = cfg.head_group_sizes_resolved[0]
        cached = (build_dataset_head_mask(cfg)[:, hl:] > 0).any(
            -1
        )  # (D,) a dense head of the dataset is on
        object.__setattr__(cfg, "_dense_head_table", cached)
    if not bool(cached.any()):
        return
    dense = cached.to(data.dataset_id.device)[data.dataset_id.long()]
    bad = data.pbc.to(torch.bool).any(-1) & dense
    if getattr(data, "sample_mask", None) is not None:
        bad = bad & data.sample_mask.to(torch.bool)
    if bool(bad.any()):
        raise ValueError(
            f"{int(bad.sum())} periodic sample(s) belong to a dataset with a dense-group head on (head_group_datasets): the dense "
            "group is molecular-only (min-image) under dense_periodic: plain; list its datasets only for non-periodic systems, or "
            "serve them with dense_periodic: image_sum"
        )


def data_preprocess(data: ChiBatch, cfg: ChiSettings):
    """Preprocess a packed ``ChiBatch`` into backbone-ready inputs.

    Returns ``(ChiData, attn_mask, displacement, orig_cell)`` — the last two
    are ``None`` for direct heads. ``_get_displacement_and_cell`` runs first and
    rewrites ``pos`` in-place, so it must precede reading ``data.pos`` here.
    """
    if not torch.compiler.is_compiling():
        _check_dense_heads_not_periodic(data, cfg)
    orig_pos = data.pos
    wrapped = False
    if not torch.compiler.is_compiling() and data.pos.shape[0] > 0:
        # Lattice-translation wrap (fp64, before any fp32 cast or the strain): the pairwise / list geometry below forms ``r_j - r_i + n . cell`` from the
        # positions, whose fp32 rounding error grows with ``|x|`` of unwrapped atoms. ``pos_w = pos - n . cell`` (integer n, no gradient) keeps
        # d pos_w / d pos = 1, the caller's leaf stays the differentiated tensor (restored below), and in-cell atoms are bit for bit.
        if (
            not cfg.direct_forces
            and (cfg.regress_forces or cfg.regress_stress)
            and not orig_pos.requires_grad
        ):
            orig_pos.requires_grad_(
                True
            )  # the leaf, exactly as ``_get_displacement_and_cell`` would make it (before the wrapped copy hangs off it)
        shift = wrap_shift(orig_pos.detach(), data.cell.detach(), data.pbc, data.sample_id).reshape(
            orig_pos.shape
        )
        data.pos = (orig_pos.to(torch.float64) - shift).to(orig_pos.dtype)
        wrapped = True
    uses_list = bool(getattr(cfg, "uses_list_attention", lambda: False)())
    displacement, orig_cell = _get_displacement_and_cell(
        data, cfg.regress_stress, cfg.regress_forces, cfg.direct_forces
    )

    atomic_numbers = data.atomic_numbers
    pos = data.pos
    atom_mask = data.atom_mask

    sample_id = data.sample_id

    # dataset_id (S,) is always present (zeros when unused); broadcast per-atom
    # unconditionally, consumers gate on cfg.use_dataset_embedding.
    dataset_id_per_sample = data.dataset_id

    # The cell glue ONCE per forward (``cell_geometry``): the singular-cell -> identity sentinel every consumer needs
    # (pairwise geometry, lattice sum, image list) and the per-atom cell / inverse / pbc tables the three
    # geometry builders read (closed-form torch).
    cell_geo = cell_geometry(data.cell, data.pbc, sample_id)
    regularized_cell_pbc = (cell_geo.cell, cell_geo.pbc)

    if uses_list:
        # the fused list path: no (P, N, N) pairwise tensors and no packing attention mask; the fused list layer
        # and the list / lattice embedding never read them (asserted at the consumers).
        dist_batched = disp_batched = None
    else:
        dist_batched, disp_batched = pairwise_disp_dist(
            data,
            atom_mask=atom_mask,
            sample_id=sample_id,
            regularized_cell_pbc=regularized_cell_pbc,
            cell_tensors=cell_geo.per_atom,
        )

    # Per-atom periodic geometry (list path): built from the SAME per-atom cell tensors as the min-image kernel, so
    # the two agree on which sample owns each atom. Gradient heads: ``pos`` is the grad leaf and ``cell`` the
    # strained cell, so the geometry carries their graph.
    lattice = None
    list_embed_groups = getattr(cfg, "embed_cutoff_caps", None) is not None
    if uses_list or list_embed_groups:
        # The fused list layer: its dense (30 A) head group
        # recomputes the minimum-image distances from the per-atom geometry, and the packing mask
        # from ``amask / sid``. And with embedding cutoff groups on the list
        # path: the layer-0 embedding runs the lattice-sum moments over this geometry (v2's embedding).
        lattice = build_lattice_geom(
            pos, atom_mask, sample_id, regularized_cell_pbc, cell_tensors=cell_geo.per_atom
        )

    # Compacted lattice-image LIST (``list_images``): the
    # torch-scatter twin of the lattice sum above, which the per-image radial gate
    # needs because it reads every image's (distance, direction) against q_i . k_j.
    from nvalchemi_models.models.chi._layers.attention.capacity import (
        list_slots_setting,
        note_width,
    )

    # ``model.list_slots`` (``list_capacity``): the builder's per-row capacity -- ``lattice_max_neighbors`` by
    # default, a fixed narrower one, or ``auto`` (the batch's maximum row count + headroom, rounded to 32)
    list_cap, list_auto = list_slots_setting(cfg)
    if uses_list and not list_auto:
        # the six_term dispatcher's REACH route (rows above ``LIST_ATTN_FIXED_WIDTH_MAX_ROWS``) needs the list at its live width: an unset
        # ``list_slots`` builds it that way for such calls (``list_capacity.list_auto_for_route``)
        from nvalchemi_models.models.chi._layers.attention.capacity import list_auto_for_route

        rows_hint = int(pos.shape[0] * pos.shape[1])
        list_auto = list_auto_for_route(cfg, rows_hint)
    nbr_disp, nbr_dist, nbr_col = lattice_pair_images(
        pos,
        atom_mask=atom_mask,
        sample_id=sample_id,
        regularized_cell_pbc=regularized_cell_pbc,
        cell_tensors=cell_geo.per_atom,
        capacity=list_cap,
        deferred_overflow=str(getattr(cfg, "lattice_overflow_check", "sync")) == "deferred",
        cutoff=_lattice_list_cutoff(cfg),
        **({"auto_capacity": True} if list_auto else {}),  # the default call keeps its signature
    )
    note_width(int(nbr_dist.shape[-1]))
    # Truncate the capacity to the batch's longest LIVE prefix, rounded up to a multiple of 64 (the
    # kernel writes live slots first and pads the tail with 2 r_c, so this is exact). ONE host sync
    # per step, here, outside every compiled region -- the per-layer gate / pair-value scatters then
    # run on the compact list (~150-250 of 512 on OMat at 6 A), and the 64-step rounding keeps the
    # compiled vjp regions (dynamic=False) to a handful of shapes.
    # The fused list layer takes the full capacity (it stops at the first padding slot itself), so the list stays
    # untruncated for it.
    c_full = nbr_dist.shape[-1]
    if not uses_list:
        live_any = nbr_dist < 2.0 * _lattice_list_cutoff(cfg)
        last = int((live_any * torch.arange(c_full, device=nbr_dist.device)).amax().item()) + 1
        c_live = min(c_full, ((last + 63) // 64) * 64)
        if c_live < c_full:
            nbr_disp, nbr_dist, nbr_col = (
                nbr_disp[..., :c_live, :],
                nbr_dist[..., :c_live],
                nbr_col[..., :c_live],
            )

    # Autograd-stress path: the strained pos/cell have been consumed by the
    # pairwise geometry above — restore the original
    # leaves so the batch the trainer keeps is unmutated. The strained copies
    # live on inside the autograd graph; the gradient head differentiates the
    # energy wrt ``data.pos`` (leaf) and the returned ``displacement``.
    if displacement is not None or wrapped:
        data.pos = orig_pos
    if displacement is not None:
        data.cell = orig_cell

    if uses_list:
        valid_mask = attn_mask = None
    else:
        valid_mask, attn_mask = get_attn_mask(atom_mask, sample_id=sample_id)

    # charge/spin are per-sample (S,); broadcast per-atom via sample_id,
    # clamping -1 padding ids to 0 for the gather.
    sample_id_clamped = sample_id.clamp(min=0)
    # Follow the positions' float dtype (fp32 in production; fp64 under a double() model).
    scalar_dt = (
        pos.dtype if torch.is_floating_point(pos) and pos.dtype != torch.bfloat16 else torch.float32
    )
    charge = data.charge.to(scalar_dt)[sample_id_clamped] * atom_mask
    spin = data.spin.to(scalar_dt)[sample_id_clamped] * atom_mask
    # Optional per-atom inputs (ChiBatch.atom_charge / atom_spin, (P, N)): each atom's OWN fragment charge / spin replaces
    # the broadcast system total (absent: the broadcast above, bitwise).
    atom_charge, atom_spin = getattr(data, "atom_charge", None), getattr(data, "atom_spin", None)
    if atom_charge is not None:
        charge = atom_charge.to(scalar_dt) * atom_mask
    if atom_spin is not None:
        spin = atom_spin.to(scalar_dt) * atom_mask
    dataset_id = dataset_id_per_sample[sample_id_clamped] * atom_mask

    input_ids = ChiData(
        atomic_numbers=atomic_numbers,
        charge=charge,
        spin=spin,
        pos=pos,
        dist_pairwise=dist_batched,
        disp_pairwise=disp_batched,
        valid_mask=valid_mask,
        atom_mask=atom_mask,
        dataset_id=dataset_id,
        sample_id=sample_id,
        lattice=lattice,
        nbr_disp=nbr_disp,
        nbr_dist=nbr_dist,
        nbr_col=nbr_col,
    )
    return input_ids, attn_mask, displacement, orig_cell


def get_attn_mask(
    atom_mask: torch.Tensor, sample_id: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-diagonal attention mask for packed batches: atoms attend only
    within their own sample. Returns ``(valid_mask, attn_mask)``."""
    num_packs, max_packed_atoms = atom_mask.shape

    valid_mask = atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2)

    sample_id_i = sample_id.unsqueeze(1)  # (P, 1, N)
    sample_id_j = sample_id.unsqueeze(2)  # (P, N, 1)
    same_sample = (sample_id_i == sample_id_j) & (sample_id_i >= 0)
    valid_mask = valid_mask & same_sample

    neg_inf = torch.finfo(torch.float32).min
    attn_mask = torch.zeros(
        (num_packs, 1, max_packed_atoms, max_packed_atoms),
        dtype=torch.float32,
        device=atom_mask.device,
    )
    attn_mask = attn_mask.masked_fill(~valid_mask.unsqueeze(1), neg_inf)
    return valid_mask, attn_mask


def _cell_closed_form(cell64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``cell64 (S, 3, 3)`` fp64 -> ``(adj (S, 3, 3), det (S,), scale (S,))``: the adjugate's rows ``b x c, c x a, a x b``
    (``adj^T / det`` is the inverse), the determinant ``a . (b x c)`` and the product of the row lengths -- closed form,
    every multiply / add / square root its own elementwise op in a fixed order, so the rounding is IEEE-defined and
    the CuTe DSL kernel (``_kernels/<arch>/cell_geometry``) reproduces it bit for bit. Replaces the batched LAPACK LU
    (``linalg.det`` / ``inv_ex``: ``getrf`` + ``trsm`` + ``gemm`` launches, and fp32) of a 3x3."""
    u = torch.roll(cell64, -1, dims=-2)  # rows b, c, a
    v = torch.roll(cell64, -2, dims=-2)  # rows c, a, b
    adj = torch.roll(u, -1, dims=-1) * torch.roll(v, -2, dims=-1) - torch.roll(
        u, -2, dims=-1
    ) * torch.roll(v, -1, dims=-1)
    p = cell64[:, 0] * adj[:, 0]
    det = (p[:, 0] + p[:, 1]) + p[:, 2]
    sq = cell64 * cell64
    nrm = torch.sqrt((sq[..., 0] + sq[..., 1]) + sq[..., 2])  # (S, 3) lattice-vector lengths
    scale = (nrm[:, 0] * nrm[:, 1]) * nrm[:, 2]
    return adj, det, scale


def _singular_from(det: torch.Tensor, scale: torch.Tensor, singular_tol: float) -> torch.Tensor:
    return (det.abs() / scale.clamp(min=singular_tol)) < singular_tol


def cell_is_singular(cell: torch.Tensor, *, singular_tol: float = 1e-6) -> torch.Tensor:
    """``(S,)`` bool: which cells are rank-deficient (no usable volume).

    Scale-INVARIANT test: ``|det|`` normalized by the product of lattice-vector
    lengths. An absolute ``|det| < tol`` misses rank-deficient LARGE cells (float
    error inflates their ``|det| >> tol``), which would then have no usable inverse.
    ``clamp()`` keeps the all-zero cell -> ratio 0. Evaluated in fp64 in closed form
    (:func:`_cell_closed_form`), the same arithmetic as :func:`cell_geometry`.

    Molecular samples carry an all-zero cell (``pack_batch``'s default fill), so
    this is also "sample is non-periodic". Shared by ``_regularize_cell_and_pbc``
    (identity sentinel for the geometry path) and the gradient heads' stress
    (``nvalchemi_models.models.chi._heads.stacked.stress_from_virial`` zeroes these samples).
    """
    _adj, det, scale = _cell_closed_form(cell.detach().to(torch.float64))
    return _singular_from(det, scale, singular_tol)


def _regularize_cell_and_pbc(
    cell: torch.Tensor,
    pbc: torch.Tensor,
    *,
    singular_tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace singular (zero-volume, non-PBC) cells with an identity sentinel
    so the shared inverse-based geometry path stays safe; PBC flags still drive
    wrapping for non-singular cells. (The sample-level half of :func:`cell_geometry`.)"""
    eye = torch.eye(3, device=cell.device, dtype=cell.dtype).unsqueeze(0)
    singular = cell_is_singular(cell, singular_tol=singular_tol)
    cell = torch.where(singular[:, None, None], eye.expand_as(cell), cell)
    pbc = pbc & ~singular.unsqueeze(-1)
    return cell, pbc


@dataclasses.dataclass
class CellGeometry:
    """Everything the geometry builders need from the per-sample cells, computed ONCE per forward
    (:func:`cell_geometry`): the regularized ``cell (S, 3, 3)`` / ``pbc (S, 3)`` bool, and per ATOM (padding: identity
    cell and inverse, no PBC) ``cell_pa / inv_pa (P, N, 3, 3)`` and ``pbc_pa (P, N, 3)`` float."""

    cell: torch.Tensor
    pbc: torch.Tensor
    cell_pa: torch.Tensor
    inv_pa: torch.Tensor
    pbc_pa: torch.Tensor

    @property
    def per_atom(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.cell_pa, self.inv_pa, self.pbc_pa

    def detached(self) -> CellGeometry:
        return CellGeometry(
            *(t.detach() for t in (self.cell, self.pbc, self.cell_pa, self.inv_pa, self.pbc_pa))
        )


def cell_geometry(
    cell: torch.Tensor, pbc: torch.Tensor, sample_id: torch.Tensor, *, singular_tol: float = 1e-6
) -> CellGeometry:
    """The per-step cell glue, ONCE per forward: the singular-cell sentinel (``_regularize_cell_and_pbc``), the
    regularized cells' inverses, and the per-atom ``cell / inv / pbc`` tables every geometry builder reads
    (``_per_atom_cell_tensors``) -- closed-form 3x3 arithmetic in fp64 (:func:`_cell_closed_form`), not batched LU. Autograd
    through the cell (the stress leaf); any device and float dtype."""
    dt = cell.dtype
    adj, det, scale = _cell_closed_form(cell.to(torch.float64))
    singular = _singular_from(det, scale, singular_tol)
    sing3 = singular[:, None, None]
    eye = torch.eye(3, device=cell.device, dtype=dt).unsqueeze(0)
    reg_cell = torch.where(sing3, eye.expand_as(cell), cell)
    reg_pbc = pbc & ~singular.unsqueeze(-1)
    # the inverse of the REGULARIZED cell: identity for the sentinel; ``where`` on det keeps a singular cell's 0 out of
    # the division (and its NaN out of the backward)
    inv = adj.transpose(-1, -2) / torch.where(singular, torch.ones_like(det), det)[:, None, None]
    inv = torch.where(sing3, eye.to(torch.float64).expand_as(inv), inv).to(dt)
    cell_pa, inv_pa, pbc_pa = _broadcast_cell_tables(reg_cell, inv, reg_pbc, sample_id)
    return CellGeometry(reg_cell, reg_pbc, cell_pa, inv_pa, pbc_pa)


def pairwise_disp_dist(
    data: ChiBatch,
    atom_mask: torch.Tensor,
    sample_id: torch.Tensor,
    regularized_cell_pbc: tuple[torch.Tensor, torch.Tensor] | None = None,
    cell_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PBC-aware pairwise distance + displacement over a packed batch: the dense torch minimum-image reference
    . Materialises
        ``(P, N, N, 27, 3)``: the torch path only -- the fused list kernels never read it. Differentiable (twice) in ``pos`` and ``cell`` through autograd. The collator guarantees ``cell (S, 3, 3)``
        and ``pbc (S, 3)`` sentinels. Returns ``dist (P, N, N)`` and ``disp (P, N, N, 3)``; ``sample_id`` is ``-1`` at
        padding. ``regularized_cell_pbc`` / ``cell_tensors``: the per-forward ``cell_geometry`` results (recomputed when
        None)."""
    pos = data.pos
    pbc = data.pbc

    if regularized_cell_pbc is None:
        cell, pbc = _regularize_cell_and_pbc(data.cell, pbc)
    else:
        cell, pbc = regularized_cell_pbc

    if cell_tensors is None:
        cell_tensors = _per_atom_cell_tensors(cell, pbc, sample_id)
    cell_per_atom, inv_cell_per_atom, pbc_per_atom = cell_tensors
    # in the positions' dtype (an fp32 model may carry fp64 cell tables; the Warp kernel cast them likewise)
    dt = pos.dtype
    return _pairwise_disp_dist_dense(
        pos,
        cell_per_atom.to(dt),
        inv_cell_per_atom.to(dt),
        pbc_per_atom.to(dt),
        atom_mask,
        sample_id,
    )


def _broadcast_cell_tables(
    reg_cell: torch.Tensor, inv: torch.Tensor, reg_pbc: torch.Tensor, sample_id: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-atom ``(cell (P,N,3,3), inv_cell (P,N,3,3), pbc (P,N,3) float)`` from the per-sample regularized tables.
    Index 0 of the padded tables is identity / no-PBC so padding atoms (``sample_id = -1``) map to a safe no-op entry."""
    device = reg_cell.device
    eye = torch.eye(3, device=device, dtype=reg_cell.dtype).unsqueeze(0)
    padded_cell = torch.cat([eye, reg_cell], dim=0)  # (S+1, 3, 3)
    padded_inv_cell = torch.cat([eye.to(inv.dtype), inv], dim=0)
    padded_pbc = torch.cat([torch.zeros(1, 3, dtype=reg_pbc.dtype, device=device), reg_pbc], dim=0)

    # Map sample_id to per-atom cell/pbc; shift by 1 so -1 -> 0 (identity).
    shifted_id = (sample_id + 1).clamp(min=0)
    cell_per_atom = broadcast_per_sample(padded_cell, shifted_id)  # (P, N, 3, 3)
    inv_cell_per_atom = broadcast_per_sample(padded_inv_cell, shifted_id)  # (P, N, 3, 3)
    # pbc stays a plain gather: it is bool (no one-hot matmul) and carries no
    # gradient, so there is no atomic scatter to avoid.
    pbc_per_atom = padded_pbc[shifted_id].float()  # (P, N, 3)
    return cell_per_atom, inv_cell_per_atom, pbc_per_atom


def _per_atom_cell_tensors(
    cell: torch.Tensor, pbc: torch.Tensor, sample_id: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-atom ``(cell (P,N,3,3), inv_cell (P,N,3,3), pbc (P,N,3) float)`` from the per-sample REGULARIZED cell (the
    standalone form of :func:`cell_geometry`'s per-atom half; the inverse is the closed-form fp64 one)."""
    adj, det, _scale = _cell_closed_form(cell.to(torch.float64))
    inv = (adj.transpose(-1, -2) / det[:, None, None]).to(cell.dtype)
    return _broadcast_cell_tables(cell, inv, pbc, sample_id)


def build_lattice_geom(
    pos: torch.Tensor,
    atom_mask: torch.Tensor,
    sample_id: torch.Tensor,
    regularized_cell_pbc: tuple[torch.Tensor, torch.Tensor],
    cell_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    """``lattice_geom.LatticeGeom`` for the lattice-summed kernels.

    ``pos`` and ``cell`` keep their autograd graph when they carry one (gradient heads: the
    position leaf and the strained cell; ``inv`` is then ``inverse(cell)`` in the graph
    too, though the lattice kernels treat it as the constant that decides the integer
    wrap). Direct heads hand in graph-free tensors and nothing changes for them. ``cell_tensors`` = the per-atom
    tables of :func:`cell_geometry` (computed once per forward), else they are built here.
    """
    cell, pbc = regularized_cell_pbc
    if cell_tensors is None:
        cell_tensors = _per_atom_cell_tensors(
            cell if cell.requires_grad else cell.detach(), pbc, sample_id
        )
    cell_pa, inv_pa, pbc_pa = cell_tensors
    dt = pos.dtype
    return LatticeGeom(
        pos=pos.detach() if not pos.requires_grad else pos,
        cell=cell_pa.to(dt).contiguous(),
        inv=inv_pa.to(dt).contiguous(),
        pbc=pbc_pa.to(dt).contiguous(),
        amask=atom_mask.to(torch.int32).contiguous(),
        sid=sample_id.to(torch.int32).contiguous(),
        differentiable=bool(pos.requires_grad or cell.requires_grad),
    )


def _lattice_list_cutoff(cfg) -> float:
    """Radius the compacted image list must cover: the envelope ceiling ``envelope_cutoff_max``."""
    return float(cfg.envelope_cutoff_max)


def lattice_pair_images(
    pos: torch.Tensor,
    atom_mask: torch.Tensor,
    sample_id: torch.Tensor,
    regularized_cell_pbc: tuple[torch.Tensor, torch.Tensor],
    *,
    capacity: int,
    cutoff: float,
    deferred_overflow: bool = False,
    row_range: tuple[int, int] | None = None,
    cell_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    auto_capacity: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compacted per-row list of every periodic image inside ``cutoff``
    ``(nbr_disp (P,N,C,3), nbr_dist (P,N,C), nbr_col (P,N,C))``.
    ``row_range = (row0, n_rows)`` restricts the ROWS to ``[row0, row0 + n_rows)`` (the outputs then have
    ``n_rows`` rows; columns stay every atom): a row window.

    ``cutoff`` must be >= every consumer envelope's cutoff, which is what
    ``config.envelope_cutoff_max`` guarantees (the envelopes clamp to it), so no layer
    can ask about a distance the list does not carry. Raises
    ``list_images.LatticeOverflowError`` when a row needs more than ``capacity``
    images rather than truncating. Built from the same per-atom cell tensors as the
    min-image kernel so the two agree on which sample owns each atom. ``cell_tensors`` = the per-atom tables of
    :func:`cell_geometry` (computed once per forward), else they are built here. ``auto_capacity``: ``capacity`` is the
    ceiling and the width is chosen per call (``model.list_slots: auto``, ``list_capacity``).
    """
    from nvalchemi_models.models.chi._geometry.list_images import (
        lattice_neighbors,
    )

    cell, pbc = regularized_cell_pbc
    differentiable = bool(pos.requires_grad or cell.requires_grad)
    if cell_tensors is None:
        cell_tensors = _per_atom_cell_tensors(
            cell if differentiable else cell.detach(), pbc, sample_id
        )
    cell_pa, inv_pa, pbc_pa = cell_tensors
    dt = pos.dtype
    nbr_disp, nbr_dist, nbr_col = lattice_neighbors(
        pos.detach(),
        cell_pa.detach().to(dt),
        inv_pa.detach().to(dt),
        pbc_pa.to(dt),
        atom_mask,
        sample_id,
        capacity=capacity,
        cutoff=cutoff,
        deferred_overflow=deferred_overflow,
        row_range=row_range,
        auto_capacity=auto_capacity,
    )
    # Row-window lists: the rows are ``pos[:, row0:row0 + n_rows]``, the columns every atom.
    r0, nr = (0, pos.shape[1]) if row_range is None else (int(row_range[0]), int(row_range[1]))
    pos_cols_nd = None
    if _wider_than_builder(dt):
        # fp64 model: the builder's VALUES may be fp32-precise (the builders compute in fp32 and cast
        # back) -- recompute them in the model dtype from the positions and each slot's integer image shift
        pd = pos.detach()
        p_, n_, c_ = nbr_col.shape
        pos_cols_nd = torch.gather(
            pd, 1, nbr_col.reshape(p_, n_ * c_, 1).expand(-1, -1, 3)
        ).reshape(p_, n_, c_, 3)
        nbr_disp, nbr_dist = _list_values_in_dtype(
            nbr_disp, nbr_dist, pd[:, r0 : r0 + nr], pos_cols_nd, inv_pa[:, r0 : r0 + nr].detach().to(dt),
            cell_pa[:, r0 : r0 + nr].detach().to(dt), float(cutoff),
        )  # fmt: skip
    if not differentiable:
        return nbr_disp, nbr_dist, nbr_col
    live = nbr_dist < 2.0 * float(cutoff)
    # Zero-VALUED, gradient-carrying position offsets (see ``_rebuild_list``): the rows a slice of them, the columns
    # their gather through ``gather_list_columns`` -- the live slots only, reduced into the column atoms by a sorted
    # segmented sum instead of the gather's atomic scatter (the padding slots all pointed at column 0).
    zpos = pos - pos.detach()
    z_cols = gather_list_columns(zpos, nbr_col, live)
    cell_rows = cell_pa[:, r0 : r0 + nr]
    z_shift = None
    if cell_rows.requires_grad:
        pd = pos.detach()
        if pos_cols_nd is None:
            p_, n_, c_ = nbr_col.shape
            pos_cols_nd = torch.gather(
                pd, 1, nbr_col.reshape(p_, n_ * c_, 1).expand(-1, -1, 3)
            ).reshape(p_, n_, c_, 3)
        z_shift = _strain_shift(
            nbr_disp,
            pd[:, r0 : r0 + nr],
            pos_cols_nd,
            inv_pa[:, r0 : r0 + nr].detach().to(dt),
            cell_rows.to(dt),
        )
    return _rebuild_list(
        nbr_disp, nbr_dist, zpos[:, r0 : r0 + nr], z_cols, z_shift, float(cutoff)
    ) + (nbr_col,)


def _wider_than_builder(dtype: torch.dtype) -> bool:
    """Whether a model of ``dtype`` needs the image list's values recomputed (:func:`_list_values_in_dtype`): every
    production builder computes fp32 values; wider (fp64) models must not see fp32-precise geometry."""
    return dtype.is_floating_point and torch.finfo(dtype).bits > 32


def _list_values_in_dtype(
    nbr_disp: torch.Tensor,
    nbr_dist: torch.Tensor,
    pos_rows_nd: torch.Tensor,
    pos_cols_nd: torch.Tensor,
    inv_rows: torch.Tensor,
    cell_rows: torch.Tensor,
    cutoff: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The list's ``(disp, dist)`` VALUES recomputed in the positions' dtype: ``r_i - r_j + n @ cell`` with each live
    slot's integer image shift ``n = round((disp_builder - (r_i - r_j)) @ inv)`` (the builder only fixes WHICH image a
    slot is), ``dist = |disp|``. Padding slots keep the ``2 r_c`` sentinel, the self image its exact 0. Constants (no
    autograd): the gradient still rides on :func:`_rebuild_list`'s zero-valued offsets."""
    dt = pos_rows_nd.dtype
    disp_b, dist_b = nbr_disp.to(dt), nbr_dist.to(dt)
    rel = pos_rows_nd.unsqueeze(2) - pos_cols_nd  # (P, R, C, 3)
    n_int = torch.round(torch.einsum("pncd,pnde->pnce", disp_b - rel, inv_rows))
    disp = rel + torch.einsum("pnce,pnef->pncf", n_int, cell_rows)
    live = nbr_dist < 2.0 * float(cutoff)
    m = live & (nbr_dist > 0)
    dist = torch.linalg.vector_norm(torch.where(m.unsqueeze(-1), disp, 1.0), dim=-1)
    return torch.where(live.unsqueeze(-1), disp, disp_b), torch.where(m, dist, dist_b)


class _ZeroStrainShift(torch.autograd.Function):
    """``n @ (cell - cell.detach())`` for the CONSTANT integer image shifts ``n (P, R, C, 3)``: exactly zero in value,
    its adjoint ``dcell[e, f] = sum_c n[c, e] g[c, f]`` per row. The forward is a zero fill instead of a ``(C, 3) x
    (3, 3)`` batched matmul, the adjoint one broadcast multiply and reduction instead of the ``(3, C) x (C, 3)``
    batched matmul (a ``K = C`` product that torch routes to MAGMA's 3 x 3 sgemm); the backward is written in torch ops,
    so the double backward of the force loss differentiates it."""

    @staticmethod
    def forward(ctx, n_int: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(n_int)
        return torch.zeros_like(n_int)

    @staticmethod
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        (n_int,) = ctx.saved_tensors
        return None, (n_int.unsqueeze(-1) * g.unsqueeze(-2)).sum(dim=2)


def _strain_shift(
    nbr_disp: torch.Tensor,
    pos_rows_nd: torch.Tensor,
    pos_cols_nd: torch.Tensor,
    inv_rows: torch.Tensor,
    cell_rows: torch.Tensor,
) -> torch.Tensor:
    """Zero-valued ``n @ (cell - cell.detach())`` ``(P, R, C, 3)``: the strain derivative of every slot's lattice
    shift. The builder carries no autograd, so its output only fixes WHICH image each slot is: the integer shift ``n``,
    recovered from the slot's displacement, the constant positions and the inverse cell (``round`` makes the inverse's
    last bits irrelevant; the 3 x 3 product is three fused multiply-adds, not a batched matmul)."""
    dt = nbr_disp.dtype
    shift = nbr_disp - (pos_rows_nd.unsqueeze(2) - pos_cols_nd)  # (P, R, C, 3) = n @ cell, constant
    inv = inv_rows.to(dt)
    n_int = shift[..., 0:1] * inv[:, :, None, 0, :]
    n_int = torch.addcmul(n_int, shift[..., 1:2], inv[:, :, None, 1, :])
    n_int = torch.round(torch.addcmul(n_int, shift[..., 2:3], inv[:, :, None, 2, :]))
    return _ZeroStrainShift.apply(n_int, cell_rows.to(dt))


def _rebuild_list(
    nbr_disp: torch.Tensor,
    nbr_dist: torch.Tensor,
    z_rows: torch.Tensor,
    z_cols: torch.Tensor,
    z_shift: torch.Tensor | None,
    cutoff: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(disp, dist)`` of the image list with the builder's VALUES and the rebuild's GRADIENT.

    ``z_rows (P, R, 3)`` / ``z_cols (P, R, C, 3)`` are ``x - x.detach()`` of the row / column positions and ``z_shift``
    (or None: no strain) the strain term of :func:`_strain_shift`: all exactly zero, carrying the derivatives of
    ``r_i``, ``r_j`` and ``n @ cell``. So ``disp = nbr_disp + z_rows - z_cols (+ z_shift)`` IS the builder's
    displacement, bit for bit (the builder ran on these very positions and cell: the precondition), and its derivative
    is that of ``r_i - r_j + n @ cell`` -- the linear map, with no batched 3x3 matmul or round per slot. The distance likewise keeps the builder's value with ``|disp|``'s gradient
    (``nbr_dist + (d - d.detach())``), so a gradient-head forward equals the no-grad forward exactly. Padding slots
    keep the builder's ``2 r_c`` sentinel and no gradient; the self image (d = 0) keeps an exact constant 0 so its
    envelope value 1 has no NaN norm gradient."""
    live = nbr_dist < 2.0 * float(cutoff)
    m = live & (nbr_dist > 0)
    disp = nbr_disp + z_rows.unsqueeze(2) - z_cols
    if z_shift is not None:
        disp = disp + z_shift
    disp = torch.where(live.unsqueeze(-1), disp, nbr_disp)
    d = torch.linalg.vector_norm(torch.where(m.unsqueeze(-1), disp, 1.0), dim=-1)
    return disp, torch.where(m, nbr_dist + (d - d.detach()), nbr_dist)


def rebuild_list_rows(
    nbr_disp: torch.Tensor,
    nbr_dist: torch.Tensor,
    *,
    pos_rows_nd: torch.Tensor,
    pos_cols_nd: torch.Tensor,
    inv_rows: torch.Tensor,
    cell_rows: torch.Tensor,
    pos_rows: torch.Tensor,
    pos_cols: torch.Tensor,
    cutoff: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The image list's ``(nbr_disp, nbr_dist)`` made DIFFERENTIABLE in graph-carrying positions (gradient heads):
    ``pos_rows (P, R, 3)``, ``pos_cols (P, R, C, 3)`` (each slot's column position) and the (strained) per-row cell
    ``cell_rows (P, R, 3, 3)``; ``pos_*_nd`` are their constant (detached) values and ``inv_rows`` the inverse cell.
    The values stay the builder's bit for bit (fp32 / bf16 models; an fp64 model gets them recomputed in fp64,
    :func:`_list_values_in_dtype`), the gradient is that of ``r_i - r_j + n @ cell`` (:func:`_rebuild_list`;
    precondition: the builder ran on these positions and cell). Padding slots keep the builder's ``2 r_c`` sentinel;
    the self image (d = 0) keeps an exact constant 0. :func:`lattice_pair_images` builds the same from one zero-valued position offset."""
    dt = pos_rows_nd.dtype
    if _wider_than_builder(dt):  # fp64: the values in the model dtype (see lattice_pair_images)
        nbr_disp, nbr_dist = _list_values_in_dtype(
            nbr_disp, nbr_dist, pos_rows_nd, pos_cols_nd.to(dt), inv_rows.detach().to(dt), cell_rows.detach().to(dt),
            cutoff,
        )  # fmt: skip
    dt = nbr_disp.dtype
    z_shift = None
    if cell_rows.requires_grad:
        z_shift = _strain_shift(
            nbr_disp, pos_rows_nd.to(dt), pos_cols_nd.to(dt), inv_rows, cell_rows
        )
    return _rebuild_list(
        nbr_disp, nbr_dist, pos_rows - pos_rows_nd, pos_cols - pos_cols_nd, z_shift, cutoff
    )


def _pairwise_disp_dist_dense(
    pos: torch.Tensor,
    cell_per_atom: torch.Tensor,
    inv_cell_per_atom: torch.Tensor,
    pbc_per_atom: torch.Tensor,
    atom_mask: torch.Tensor,
    sample_id: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense 27-image reference for :func:`pairwise_disp_dist`.

     Materialises
    ``(P,N,N,27,3)``: the torch path and the reference only; the fused list kernels never need it.
    """
    device = pos.device

    # 27 image offsets: {-1, 0, 1}^3
    rng = torch.arange(-1, 2, device=device, dtype=pos.dtype)
    image_offsets = torch.stack(torch.meshgrid(rng, rng, rng, indexing="ij"), dim=-1).reshape(
        -1, 3
    )  # (27, 3)

    # Displacement **to** row atom ``i`` **from** column atom ``j`` (i - j),
    # then convert to fractional coords. This direction is load-bearing and has
    # to stay the image list's (``pos_i - pos_j``): ``disp`` is antisymmetric and SiLU is not
    # sign-symmetric, so an embedding built on the opposite convention is a
    # different function. Flipping only one of the two paths would make
    # the reference route silently disagree with the fused path.
    disp = pos[:, :, None, :] - pos[:, None, :, :]  # (P, N, N, 3)

    frac = torch.einsum("bijd,bidk->bijk", disp, inv_cell_per_atom)  # (P, N, N, 3)

    # Round to nearest lattice point (only PBC dims).
    frac_wrapped = frac - torch.round(frac) * pbc_per_atom[:, :, None, :]

    # Per-atom Cartesian shift vectors for all 27 images.
    pbc_offsets = image_offsets[None, None, :, :] * pbc_per_atom[:, :, None, :]  # (P, N, 27, 3)
    shift_vecs = torch.einsum("bisk,bikd->bisd", pbc_offsets, cell_per_atom)  # (P, N, 27, 3)

    # Base Cartesian displacement from wrapped fractional coords.
    disp_base = torch.einsum("bijk,bikd->bijd", frac_wrapped, cell_per_atom)  # (P, N, N, 3)

    # Add all 27 shifts: (P, N, N, 1, 3) + (P, N, 1, 27, 3) -> (P, N, N, 27, 3)
    disp_all = disp_base.unsqueeze(3) + shift_vecs.unsqueeze(2)

    # Find minimum-distance image.
    dist_all_sq = disp_all.square().sum(dim=-1)  # (P, N, N, 27)
    min_idx = dist_all_sq.argmin(dim=-1)  # (P, N, N)

    # Gather minimum-image displacement.
    min_idx_expanded = min_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 1, 3)
    disp_pbc = torch.gather(disp_all, 3, min_idx_expanded).squeeze(3)  # (P, N, N, 3)

    # Two-step zero-handling: the diagonal [i, i] is NOT masked by ``valid``
    # below, so clamp_min keeps sqrt's grad bounded at zero and ``where`` then
    # forces self-distances back to exact zero (forward and grad).
    dist_sq_min = torch.gather(dist_all_sq, -1, min_idx.unsqueeze(-1)).squeeze(-1)
    eps = 1e-12
    dist = dist_sq_min.clamp_min(eps).sqrt()
    dist = torch.where(dist_sq_min <= eps, torch.zeros_like(dist), dist)

    # Mask invalid pairs (padding and cross-sample).
    valid = atom_mask[:, None, :] & atom_mask[:, :, None]  # (P, N, N)
    same_sample = (sample_id[:, :, None] == sample_id[:, None, :]) & (sample_id[:, :, None] >= 0)
    valid = valid & same_sample

    dist = dist * valid.float()
    disp_pbc = disp_pbc * valid.unsqueeze(-1).float()

    return dist, disp_pbc
