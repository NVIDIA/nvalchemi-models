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

"""``geom_prep``: the four geometry builders behind ONE call (design doc, section 2 "merge": one internal, one launch
chain, outputs the geometry dict of ``contracts``).

Chain (native, sm100): sample-id / mask prep -> ``cell_geometry`` (singular-cell sentinel + per-atom cell / inverse / pbc
tables) -> per-atom dataset gathers (``head_mask``, embedding ``group_mask``, dense-live flag) -> ``tile_csr`` (dense head
group's tile CSR, one launch for every pack) -> ``list_images`` (compacted periodic-image list, one launch per pack) ->
per-sample overflow bitmask The kernels are the installed ones, unmodified;
the glue between them is a handful of destination-passing torch ops over arena slices. Outside the native envelope (no
sm_100+ kernel for the arch, more than 512 samples, ``N % 4`` with several packs, a missing DSL) the same outputs come
from the torch reference (``reference.embedding``), copied into the caller's buffers.

Geometry dict (``contracts.GEOM_BASE_KEYS``, plus the bundle extras the backward / layers read so no extra input is
needed)::

    nbr_disp (P,N,C,3) f32   nbr_dist (P,N,C) f32 [2 r_c in unused slots]   nbr_col (P,N,C) int32 [0 in unused slots]
    amask (P,N) bool         head_mask (P,N,H) f32                          tile_rowptr (P,T+1) / tile_cols (P,T*T) int32
    extras: sid (P,N) int32 (raw ids, -1 = padding)   pos (P,N,3) f32   group_mask (P,N,G) f32 (embedding group mask x amask)

The overflow bitmask (``int32``, ``ceil(S/32)`` words; bit ``s`` = sample ``s``) names every sample with a row that counted more
than ``C`` images (the builder writes TRUE counts); the other samples' lists are complete.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from nvalchemi_models.models.chi._backends.cute.embedding.torch_stages import (
    cell_geometry_reference,
    lattice_neighbors_reference,
    overflow_words_reference,
    tile_csr_reference,
)
from nvalchemi_models.models.chi._backends.cute.planning.arena import Arena
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    BundleUnsupported,
    overflow_mask_words,
)
from nvalchemi_models.models.chi._backends.cute.planning.dag import Dag
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    Internal,
    device_arch,
    file_module,
    internal_spec,
    native_ok,
    registry_module,
)

__all__ = [
    "GEOM_EXTRA_KEYS",
    "GeomPrepConfig",
    "geom_prep_dag",
    "geom_prep_outputs",
    "geom_prep_requests",
    "geom_prep_run",
    "measure_live_images",
]

GEOM_EXTRA_KEYS = ("sid", "pos", "group_mask")
TILE = 128
_S_MAX = (
    1 << 20
)  # cell_geometry: <= 512 samples use the shared-memory tables, more the global-table path (``tab`` scratch)
_ROW = 22  # cell_geometry's per-sample table row


@dataclass(frozen=True)
class GeomPrepConfig:
    """Plan-time facts of one ``geom_prep`` instance (all host numbers)."""

    rows: int
    packs: int
    samples: int
    slots: int
    heads: int
    groups: int  # embedding cutoff groups (width of group_mask)
    dense_heads_from: int | None  # first dense head, None = a single head group (empty dense CSR)
    list_cutoff: float
    dense_cutoff: float
    native: bool

    @property
    def n(self) -> int:
        return self.rows // self.packs

    @property
    def tiles(self) -> int:
        return (self.n + TILE - 1) // TILE

    @property
    def words(self) -> int:
        return overflow_mask_words(self.samples)


def native_reason(device, rows: int, packs: int, samples: int, slots: int) -> str | None:
    """Why ``geom_prep`` cannot run its kernels for these facts (None = it can): a pure host test."""
    if not native_ok(Internal.GEOM_PREP, device):
        return "no native geom_prep kernels for this device (arch / DSL)"
    if samples > _S_MAX:
        return f"samples={samples} > {_S_MAX}"
    spec = internal_spec(Internal.GEOM_PREP, device_arch(device))
    if spec is not None and spec.max_slots is not None and slots > spec.max_slots:
        return f"slots={slots} exceeds the {spec.arch} limit {spec.max_slots} of the ported list_images routes"
    n = rows // packs
    if spec is not None and spec.max_pack_rows is not None and n > spec.max_pack_rows:
        return f"N={n} rows per pack exceeds the {spec.arch} limit {spec.max_pack_rows} of the ported list_images routes"
    if packs > 1 and n % 4:
        return f"N={n} % 4 != 0 with {packs} packs (per-pack kernel views need 16-byte alignment)"
    if (n + TILE - 1) // TILE > 4096:
        return "more than 4096 tiles per pack (tile_csr)"
    return None


def geom_prep_requests(c: GeomPrepConfig) -> dict[str, int]:
    """Arena bytes of the scratch (named ``geom_*``)."""
    m, s, p, t = c.rows, c.samples, c.packs, c.tiles
    r = {
        "geom_sid64": m * 8,
        "geom_dsid": m
        * 8,  # the readout's per-atom dataset id / [charge, spin] (written by the atoms glue kernel)
        "geom_atomf": m * 2 * 4,
        "geom_zmask": m
        * 8,  # the FUSED_EMBEDDING forward's Z * amask (int64) and its int32 dataset ids
        "geom_ds32": s * 4,
        "geom_am32": m * 4,
        "geom_hmm": m * c.heads * 4,
        "geom_tab": (s * _ROW * 4)
        if s > 512
        else 4,  # cell_geometry many-sample path (S > 512) per-sample global table
        "geom_cell_pa": m * 9 * 4,
        "geom_inv_pa": m * 9 * 4,
        "geom_pbc_pa": m * 3 * 4,
        "geom_cell_reg": s * 9 * 4,
        "geom_pbc_reg": s * 3,
        "geom_cnt": m * 4,
        "geom_dl32": m * 4,
        "geom_fbox": p * t * 6 * 4,
        "geom_ibox": p * t * 2 * 4,
        "geom_bits": p * t * ((t + 31) // 32) * 4,
    }
    return r


def geom_prep_outputs(
    c: GeomPrepConfig, device: torch.device | str
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Allocate the caller-owned outputs: ``(geom dict, overflow words)`` (the dict of the module docstring)."""
    p, n, cap = c.packs, c.n, c.slots
    f32, i32 = torch.float32, torch.int32
    g = {
        "nbr_disp": torch.empty((p, n, cap, 3), dtype=f32, device=device),
        "nbr_dist": torch.empty((p, n, cap), dtype=f32, device=device),
        "nbr_col": torch.empty((p, n, cap), dtype=i32, device=device),
        "amask": torch.empty((p, n), dtype=torch.bool, device=device),
        "head_mask": torch.empty((p, n, c.heads), dtype=f32, device=device),
        "tile_rowptr": torch.empty((p, c.tiles + 1), dtype=i32, device=device),
        "tile_cols": torch.empty((p, c.tiles * c.tiles), dtype=i32, device=device),
        "sid": torch.empty((p, n), dtype=i32, device=device),
        "pos": torch.empty((p, n, 3), dtype=f32, device=device),
        "group_mask": torch.empty((p, n, c.groups), dtype=f32, device=device),
    }
    return g, torch.zeros(c.words, dtype=i32, device=device)


LIST_STREAMS = 4  # side streams the per-pack image-list builds spread over


def md_finish(
    forces, f2p, forces_out, energy, slot, energy_out, overflow=None, sid=None, slot_a=None
) -> None:
    """The step's outputs in the caller's layout, ONE launch (``geom_glue.finish``): ``forces_out[i] = forces.reshape(-1, 3)[f2p[i]]`` and
    ``energy_out[s] = energy[s, slot[s]]`` (the inference wrapper's MD binding; bitwise the torch gathers). With ``overflow`` (the call's
    image-list overflow words) and ``sid`` (the packed rows' sample ids) the energy and forces of an overflowed sample are NaN, so a
    truncated step is never a valid result (the guard of a deferred overflow check). ``slot_a`` (P N,) int: the direct heads' stacked
    per-slot forces ``(P, N, K, 3)``, each row read at its owning slot."""
    file_module("geometry_prep/geom_glue.py").finish(
        forces, f2p, forces_out, energy, slot, energy_out, overflow, sid, slot_a
    )


def owned_outputs(
    forces,
    slot_a,
    mask,
    energy,
    slot_s,
    stress,
    overflow,
    sid,
    per_slot: bool,
    stress_3x3: bool = False,
):
    """``OptimizedRuntime._owned`` in ONE launch (``geom_glue.owned``): ``(energy (S,) fp64, forces (P, N, 3) fp32, stress (S, 6) | None)``, bitwise the
    torch gathers; with ``overflow`` / ``sid`` an overflowed sample's energy, forces and stress are NaN (the guard of a deferred overflow check).
    ``stress_3x3``: the stress as the symmetric ``(S, 3, 3)`` (the 3 x 3 layout), from the same launch."""
    return file_module("geometry_prep/geom_glue.py").owned(
        forces, slot_a, mask, energy, slot_s, stress, overflow, sid, per_slot, stress_3x3=stress_3x3
    )


def stress_3x3(stress: torch.Tensor) -> torch.Tensor:
    """Voigt ``(S, 6)`` fp32 -> a new symmetric ``(S, 3, 3)`` fp32 in ONE launch (``geom_glue.stress_3x3``; bitwise ``voigt_to_matrix``)."""
    return file_module("geometry_prep/geom_glue.py").stress_3x3(stress)


def geom_prep_dag(
    c: GeomPrepConfig,
    arena: Arena | None,
    *,
    pos: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    sample_id: torch.Tensor,
    dataset_id: torch.Tensor,
    head_mask_table: torch.Tensor,
    group_mask_table: torch.Tensor,
    geom: dict[str, torch.Tensor],
    overflow: torch.Tensor,
    am32_out: torch.Tensor | None = None,
    hm_masked_out: torch.Tensor | None = None,
    charge: torch.Tensor | None = None,
    spin: torch.Tensor | None = None,
    atomic_numbers: torch.Tensor | None = None,
    glue_out: dict | None = None,
    src_pos: torch.Tensor | None = None,
    src_map: torch.Tensor | None = None,
    ovf_acc: torch.Tensor | None = None,
    src_cell: torch.Tensor | None = None,
    src_cell_mode: int = 0,
) -> Dag:
    """The chain as a :class:`~.dag.Dag` (node names ``geom.*``). Native: ``atoms`` (the glue kernel) -> ``cell`` (cell_geometry,
    branch ``cell``) -> ``list{b}`` (one image-list build per pack, branches ``list0..``) with ``tile`` (the dense tile CSR,
    branch ``tile``) concurrent with the cell / list chain -> ``over`` (overflow bitmask). ``am32_out`` /
    ``hm_masked_out`` (optional ``(P, N)`` int32 / ``(P, N, H)`` fp32): the int32 atom mask and ``head_mask * amask`` the
    pipeline's layers read, written by the glue kernel (otherwise they are arena scratch / not produced). ``charge`` / ``spin`` (S,) fp32
    (native only): the ``atoms`` node also writes the readout's per-atom ``dsid`` (M,) int64 and ``atomf`` (2, M) fp32 into arena
    slices, and ``glue_out`` (a dict, filled at BUILD time) receives the tensors the later nodes may reuse -- ``am32``, ``sid32``,
    ``dsid``, ``atomf`` -- so the stage after the DAG sinks needs no cast / gather torch ops (no new node, edge or branch). Non-native: ONE node
    running the torch reference."""
    dag = Dag()
    if not c.native:

        def ref() -> None:
            _run_reference(c, pos, cell, pbc, sample_id, dataset_id, head_mask_table, group_mask_table, geom, overflow)  # fmt: skip
            if am32_out is not None:
                am32_out.copy_(geom["amask"])
            if hm_masked_out is not None:
                torch.mul(geom["head_mask"], geom["amask"].unsqueeze(-1), out=hm_masked_out)

        dag.add("geom.ref", ref)
        return dag
    if arena is None:
        raise ValueError("geom_prep native route needs the plan's arena")
    if not (
        cell.dtype == torch.float32
        and cell.is_contiguous()
        and pbc.dtype == torch.bool
        and pbc.is_contiguous()
    ):
        # the release layout only (the runtime and the packer build it): a torch copy-in here would be a torch op on the native path
        raise BundleUnsupported(
            f"geom_prep: cell {cell.dtype} contiguous={cell.is_contiguous()} / pbc {pbc.dtype} contiguous={pbc.is_contiguous()};"
            " the native chain takes a contiguous float32 cell and a contiguous bool pbc",
            "cell_layout",
        )
    m, p, n, s, cap, h = c.rows, c.packs, c.n, c.samples, c.slots, c.heads
    dev = pos.device
    f32 = torch.float32
    glue = file_module("geometry_prep/geom_glue.py")
    sid64 = arena.tensor("geom_sid64", torch.int64, (m,))
    am32 = am32_out if am32_out is not None else arena.tensor("geom_am32", torch.int32, (p, n))
    hmm = hm_masked_out if hm_masked_out is not None else arena.tensor("geom_hmm", f32, (p, n, h))
    dl32 = arena.tensor("geom_dl32", torch.int32, (m,))
    cnt = arena.tensor("geom_cnt", torch.int32, (m,))
    dense_from = (
        c.dense_heads_from if (c.dense_heads_from is not None and c.dense_heads_from < h) else h
    )
    cell_reg = arena.tensor("geom_cell_reg", f32, (s, 9))
    pbc_reg = arena.tensor("geom_pbc_reg", torch.bool, (s, 3))
    cell_pa = arena.tensor("geom_cell_pa", f32, (m, 9))
    inv_pa = arena.tensor("geom_inv_pa", f32, (m, 9))
    pbc_pa = arena.tensor("geom_pbc_pa", f32, (m, 3))
    t = c.tiles

    gkw: dict = {}
    if glue_out is not None:
        glue_out.update(am32=am32.view(-1), sid32=geom["sid"].view(-1))
    if charge is not None and spin is not None:  # the readout's per-atom dataset id / charge / spin
        dsid = arena.tensor("geom_dsid", torch.int64, (m,))
        atomf = arena.tensor("geom_atomf", f32, (2, m))
        gkw.update(charge=charge, spin=spin, dsid=dsid, atomf=atomf)
        if glue_out is not None:
            glue_out.update(dsid=dsid, atomf=atomf)
    if (
        atomic_numbers is not None
    ):  # the FUSED_EMBEDDING forward's per-atom Z * amask and its int32 dataset ids
        zmask = arena.tensor("geom_zmask", torch.int64, (m,))
        ds32 = arena.tensor("geom_ds32", torch.int32, (s,))
        gkw.update(z=atomic_numbers.reshape(-1), zmask=zmask, ds32=ds32)
        if glue_out is not None:
            glue_out.update(zmask=zmask.view(p, n), ds32=ds32)
    if (
        src_pos is not None
    ):  # the MD glue fold: ``atoms`` gathers the caller's positions (and writes ``pos``, the static input, too)
        gkw.update(src_pos=src_pos, src_map=src_map)

    def atoms() -> None:
        args = (
            sample_id, dataset_id, pos, head_mask_table, group_mask_table, geom["amask"], am32, geom["sid"], sid64,
            geom["pos"], geom["head_mask"], hmm, geom["group_mask"], dl32, overflow, dense_from,
        )  # fmt: skip
        glue.atoms(*args, **gkw)

    def cell_geometry() -> None:
        file_module("cell_geometry/cell_geometry.py").run(
            cell.reshape(s, 9),
            pbc.view(torch.uint8),
            sid64,
            cell_reg,
            pbc_reg.view(torch.uint8),
            cell_pa,
            inv_pa,
            pbc_pa,
            tab=arena.tensor("geom_tab", f32, (s * _ROW,)) if s > 512 else None,
            **cell_fold,
        )

    # the MD cell fold (``cell_geometry`` reads the caller's cell and writes ``cell`` rows < B); absent = the static cell as given
    cell_fold = (
        {"src_cell": src_cell, "src_mode": int(src_cell_mode)}
        if src_cell is not None and src_cell_mode
        else {}
    )

    def tile_csr() -> None:
        file_module("tile_csr/tile_csr.py").run(
            geom["pos"], am32.view(p, n), geom["sid"], dl32.view(p, n), float(c.dense_cutoff), geom["tile_rowptr"],
            geom["tile_cols"], arena.tensor("geom_fbox", f32, (p, t, 6)), arena.tensor("geom_ibox", torch.int32, (p, t, 2)),
            arena.tensor("geom_bits", torch.int32, (p, t, (t + 31) // 32)), TILE,
        )  # fmt: skip

    cell3, inv3, pbc3 = cell_pa.view(p, n, 3, 3), inv_pa.view(p, n, 3, 3), pbc_pa.view(p, n, 3)
    am2, sid2, cnt2 = am32.view(p, n), geom["sid"], cnt.view(p, n)
    build = _list_images_build(dev, cell3, inv3, pbc3, am2, sid2, float(c.list_cutoff), cap, n)

    def list_pack(b: int):
        def fn() -> None:
            build(geom["pos"][b], cell3[b], inv3[b], pbc3[b], am2[b], sid2[b], float(c.list_cutoff), cap, 0, n,
                  geom["nbr_disp"][b], geom["nbr_dist"][b], geom["nbr_col"][b], cnt2[b])  # fmt: skip

        return fn

    def over() -> None:
        glue.overflow(cnt, sample_id, overflow, cap, s, acc=ovf_acc)

    dag.add("geom.atoms", atoms)
    dag.add("geom.cell", cell_geometry, deps=("geom.atoms",), branch="geom_cell")
    list_dep = "geom.cell"
    dag.add("geom.tile", tile_csr, deps=("geom.atoms",), branch="geom_tile")
    lists = []
    for b in range(p):
        dag.add(
            f"geom.list{b}", list_pack(b), deps=(list_dep,), branch=f"geom_list{b % LIST_STREAMS}"
        )
        lists.append(f"geom.list{b}")
    dag.add("geom.over", over, deps=tuple(lists))
    return dag


def _list_images_build(dev, cell3, inv3, pbc3, am2, sid2, cutoff, cap, n):
    """The per-pack image-list builder ``build(pos, cell, inv, pbc, amask, sid, cutoff, C, row0, NR, disp, dist, col, cnt)``: the
    ``list_images`` bundle on every arch (its per-arch code lives inside the bundle; the shapes it does not serve on an arch are
    refused by the registry row's ``max_slots`` at plan time, not here)."""
    return registry_module("list_images", dev).run


def geom_prep_run(c: GeomPrepConfig, arena: Arena | None, **kw) -> None:
    """Run the chain eagerly (:func:`geom_prep_dag`, insertion order, one stream), writing ``geom`` and ``overflow`` in place
    (see the module docstring). ``arena`` may be None only on the reference route (it allocates freely)."""
    geom_prep_dag(c, arena, **kw).run()


def _run_reference(c, pos, cell, pbc, sample_id, dataset_id, head_tab, group_tab, geom, overflow):
    sid = sample_id
    amask = sid >= 0
    sid_c = sid.clamp(min=0)
    _reg_cell, _reg_pbc, cell_pa, inv_pa, pbc_pa = cell_geometry_reference(
        cell.to(torch.float32), pbc, sid
    )
    dt = pos.dtype
    nd, ndist, ncol, ncnt = lattice_neighbors_reference(
        pos, cell_pa.to(dt), inv_pa.to(dt), pbc_pa.to(dt), amask.to(dt), sid, c.slots, float(c.list_cutoff)
    )  # fmt: skip
    dsid = (dataset_id.long()[sid_c] * amask).long()
    hm = head_tab[dsid]
    gm = group_tab[dsid].to(torch.float32) * amask.unsqueeze(-1).to(torch.float32)
    h = hm.shape[-1]
    if c.dense_heads_from is None or c.dense_heads_from >= h:
        dl = torch.zeros_like(amask, dtype=torch.int32)
    else:
        dl = (hm[..., c.dense_heads_from :] > 0).any(-1).to(torch.int32)
    if gm.shape[-1] > 1:
        dl = dl | (gm[..., 1:] > 0).any(-1).to(torch.int32)
    rp, cols = tile_csr_reference(pos.to(torch.float32), amask, sid, dl, float(c.dense_cutoff))
    geom["nbr_disp"].copy_(nd)
    geom["nbr_dist"].copy_(ndist)
    geom["nbr_col"].copy_(ncol)
    geom["amask"].copy_(amask)
    geom["head_mask"].copy_(hm)
    geom["tile_rowptr"].copy_(rp)
    geom["tile_cols"].copy_(cols)
    geom["sid"].copy_(sid)
    geom["pos"].copy_(pos)
    geom["group_mask"].copy_(gm)
    overflow.copy_(overflow_words_reference(ncnt, sid, c.slots, c.samples))


def measure_live_images(
    pos: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    sample_id: torch.Tensor,
    list_cutoff: float,
    *,
    native: bool,
) -> int:
    """The largest true image count of any live row (``max over rows of`` the periodic images inside ``list_cutoff``): what
    the list capacity must hold. Plan-time probe (ONE host sync, never per step): the same cell glue and list builder as the
    chain, run once at the smallest capacity (the builders write the TRUE count whatever the capacity, which is also how the
    overflow bitmask is made), so the scratch is a few words per row. ``native`` selects the kernels (the pipeline's
    ``geom_prep`` route) or the torch reference."""
    p, n = pos.shape[:2]
    m, s = p * n, int(cell.shape[0])
    cap = 32  # SLOT_GRANULE: the smallest capacity the builder takes
    if not native:
        amask = sample_id >= 0
        _rc, _rp, cell_pa, inv_pa, pbc_pa = cell_geometry_reference(
            cell.to(torch.float32), pbc, sample_id
        )
        dt = pos.dtype
        *_, cnt = lattice_neighbors_reference(
            pos, cell_pa.to(dt), inv_pa.to(dt), pbc_pa.to(dt), amask.to(dt), sample_id, cap, float(list_cutoff)
        )  # fmt: skip
        live = cnt[amask]
        return int(live.max()) if live.numel() else 0
    dev, f32, i32 = pos.device, torch.float32, torch.int32
    sid64 = sample_id.reshape(-1).to(torch.int64)
    cell_in = cell.reshape(s, 9).to(f32).contiguous()
    pbc_in = pbc.to(torch.bool).contiguous()
    cell_reg = torch.empty((s, 9), dtype=f32, device=dev)
    pbc_reg = torch.empty((s, 3), dtype=torch.bool, device=dev)
    cell_pa = torch.empty((m, 9), dtype=f32, device=dev)
    inv_pa = torch.empty((m, 9), dtype=f32, device=dev)
    pbc_pa = torch.empty((m, 3), dtype=f32, device=dev)
    file_module("cell_geometry/cell_geometry.py").run(
        cell_in,
        pbc_in.view(torch.uint8),
        sid64,
        cell_reg,
        pbc_reg.view(torch.uint8),
        cell_pa,
        inv_pa,
        pbc_pa,
        tab=torch.empty(s * _ROW, dtype=f32, device=dev) if s > 512 else None,
    )
    am32 = (sample_id.reshape(-1) >= 0).to(i32)
    cnt = torch.zeros((m,), dtype=i32, device=dev)
    sid32 = sample_id.to(i32).contiguous()
    posc = pos.to(f32).contiguous()
    cell3, inv3, pbc3 = cell_pa.view(p, n, 3, 3), inv_pa.view(p, n, 3, 3), pbc_pa.view(p, n, 3)
    am2, cnt2 = am32.view(p, n), cnt.view(p, n)
    nd = torch.empty((n, cap, 3), dtype=f32, device=dev)
    ndist = torch.empty((n, cap), dtype=f32, device=dev)
    ncol = torch.empty((n, cap), dtype=i32, device=dev)
    build = _list_images_build(
        dev, cell3, inv3, pbc3, am2, sid32.view(p, n), float(list_cutoff), cap, n
    )
    for b in range(p):
        build(
            posc[b],
            cell3[b],
            inv3[b],
            pbc3[b],
            am2[b],
            sid32[b],
            float(list_cutoff),
            cap,
            0,
            n,
            nd,
            ndist,
            ncol,
            cnt2[b],
        )
    live = cnt[am32.bool()]
    return int(live.max()) if live.numel() else 0
