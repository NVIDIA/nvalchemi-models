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

"""``embedding_fwd`` / ``embedding_bwd`` (contracts: design doc 1.1 / 1.2).

Forward DAG: ``geom_prep`` (the list build: the global barrier) -> ``moments`` (``dm_fwd`` over the image list + the dense
group's tile CSR) -> ``readout`` (the embedding's torch fp32 readout, the atomic / charge / spin / dataset embeddings, the
sum, layer 0's input RMSNorm = ``xn0``). Backward DAG: ``readout`` dgrad -> ``moments_bwd`` (``dm_bwd``) -> ``col_segsum`` (the
list's column gradient, deterministic sorted segmented sum) -> ``dpos (P, N, 3)`` and the per-sample ``virial (S, 3, 3)``.

STAGE TABLE. Every stage is a row of :data:`FWD_IMPLS` / :data:`BWD_IMPLS` (``stage -> [StageImpl]``, first available row wins at
plan time, the choice is recorded in ``Plan.options["impl"]``). Today: ``geom_prep`` native | reference, ``moments`` dm native |
reference, ``readout`` six_term | torch. The backward with layer 0's norm backward,
the dgrads, the moments backward and the strain chain) are ONE row each (stage ``"fused_embedding"`` in front of ``moments`` + ``readout``,
stage ``"fused_embedding_bwd"`` in front of the three backward stages): :mod:`.fused`, registered at the bottom of this module, with the plan
option ``fused_embedding=False`` as the unfused arm.

Batched (P >= 1): raw ``sample_id`` with -1 padding, per-sample overflow bitmask, per-sample virial by sample id (padding
dropped). Arena: every native kernel's scratch and the geometry intermediates are arena slices; the readout (torch fp32,
``gemm_core`` v1) still allocates its activations from torch's caching allocator, which is CUDA-graph capture safe (graph
private pool) and goes away when the readout moves onto ``gemm_core`` hooks.
Weights: the plain dict of :mod:`.weights`. Plan options (besides ``route_plan``'s): ``embed_groups`` (2), ``rbf_count`` (128),
``readout_hidden`` (512), ``list_cutoff`` (default ``spec.cutoff_caps[0]``), ``dense_cutoff`` (``spec.cutoff_caps[-1]``), ``eps``
(1e-6), ``device``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from nvalchemi_models.models.chi._backends.cute import gemm as gc
from nvalchemi_models.models.chi._backends.cute.embedding import fused as _fused_embedding
from nvalchemi_models.models.chi._backends.cute.embedding import torch_stages as ref
from nvalchemi_models.models.chi._backends.cute.gemm import six_term as SIX_TERM
from nvalchemi_models.models.chi._backends.cute.geometry import prep as geometry_prep
from nvalchemi_models.models.chi._backends.cute.planning.arena import Arena, ArenaLayout
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    Bundle,
    BundleUnsupported,
    EmbeddingBwdInputs,
    EmbeddingBwdOutputs,
    EmbeddingFwdInputs,
    EmbeddingFwdOutputs,
    EmbeddingSaved,
    ModelSpec,
    Plan,
    PrecisionClass,
    StagePlan,
    route_plan,
    validate_geom,
)
from nvalchemi_models.models.chi._backends.cute.planning.dag import Dag
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    Arch,
    Internal,
    file_module,
    native_ok,
    registry_module,
)
from nvalchemi_models.models.chi._kernels._operations import cute_available

__all__ = [
    "BWD_IMPLS",
    "FWD_IMPLS",
    "StageImpl",
    "embedding_arena",
    "embedding_bwd_outputs",
    "embedding_bwd_plan",
    "embedding_bwd_run",
    "embedding_fwd_dag",
    "embedding_fwd_outputs",
    "embedding_fwd_plan",
    "embedding_fwd_run",
    "register_impl",
]

DM_SLOTS = 1024  # the moment kernels are compiled for 1024 list slots
DM_INT32_MAX = (
    1 << 31
) - 1  # the dm bundles bind the flattened image list as an int32 extent (chi_contract.INT32_MAX)
DM_GROUPS, DM_NB = 2, 128
_OPTION_DEFAULTS = {
    "embed_groups": 2, "rbf_count": 128, "readout_hidden": 512, "eps": 1e-6,
    # the fused FUSED_EMBEDDING rows (``fused.py``): ``fused_embedding`` False keeps the unfused route (A/B arms); the zero flags reserve a zero ``dxn0`` /
    # ``dpos_acc`` in the arena for standalone callers of the backward that have none
    "fused_embedding": True, "fused_embedding_zero_dxn0": False, "fused_embedding_zero_dpos_acc": False,
    # graph parallelism: the backward of an OWNED-ROW embedding (rows = NR) whose image lists point at ``n_cols`` local columns (owned rows first,
    # then the halo): the column cotangent ``-colsum`` comes back column-sized in ``outs.dpos_col`` (the caller reverse-exchanges it); 0 = square
    "n_cols": 0,
    # the wide-group SHORTCUT (graph parallelism, non-periodic molecules; ``disp_basis.dm_long_range_shortcut_admitted``): every embedding group past 0 is
    # computed by the LIST group's math over the image list with that group's grid / widths / envelope swapped into slot 0 (exact when the group's clamped
    # cutoff is <= the list cutoff and the list holds every pair inside it); no rect / square column sweep, so the gradient runs on the installed kernels
    "long_range_via_list": False,
    # the FUSED_EMBEDDING kernels' own wide-group-over-the-list mode (``long_range_from_list`` of ``embed_{fwd,bwd}_fused_embedding``): groups past 0 sum over the list group's image list inside the
    # fused rows (periodic cells; no tile-CSR sweep, nothing swapped); needs ``fused_embedding`` and Blackwell, P = 1 and M > 16 in the backward
    "fused_embedding_long_range_from_list": False,
    # an ORACLE / A-B opt-in (never a release default): a native CUDA plan off the fused x6 readout keeps the unfused readout (torch E4 glue /
    # torch reference) instead of refusing it (``readout_torch_glue``); the FUSED_EMBEDDING parity oracles set it
    "reference_readout": False,
}  # fmt: skip


def _long_range_swap(w: dict, geom: dict, g: int) -> tuple[dict, dict]:
    """``(weights, geom)`` with group ``g``'s RBF grid / widths / envelope in slot 0 and only slot 0 live in ``group_mask`` (the shortcut's per-group call)."""
    w2 = dict(w)
    for k in ("rbf_centers", "rbf_widths", "env_params"):
        t = w[k].clone()
        t[0] = w[k][g]
        w2[k] = t
    g2 = dict(geom)
    gm = torch.zeros_like(geom["group_mask"])
    gm[..., 0] = geom["group_mask"][..., g]
    g2["group_mask"] = gm
    return w2, g2


def _group0_only(geom: dict) -> dict:
    g2 = dict(geom)
    gm = geom["group_mask"].clone()
    gm[..., 1:] = 0
    g2["group_mask"] = gm
    return g2


def _moments_long_range_via_list(run, f, arena, geom, w, occ_out, moment_out) -> None:
    """Forward of the shortcut: one moments call for group 0 (groups past 0 masked), then one per wide group with its tables in slot 0; slot 0 of
    each wide call is that group's moments."""
    run(f, arena, _group0_only(geom), w, occ_out, moment_out)
    g_count = int(moment_out.shape[2])
    for g in range(1, g_count):
        occ_g, mom_g = torch.empty_like(occ_out), torch.empty_like(moment_out)
        w2, g2 = _long_range_swap(w, geom, g)
        run(f, arena, g2, w2, occ_g, mom_g)
        occ_out[:, :, g].copy_(occ_g[:, :, 0])
        moment_out[:, :, g].copy_(mom_g[:, :, 0])


def _moments_bwd_long_range_via_list(run, f, arena, inputs, geom, w, d_moment, d_occ):
    """Backward of the shortcut: the group-0 call (cotangents of groups past 0 zeroed) plus one call per wide group with its cotangent in slot 0; the
    list cotangent ``d_nbr_disp`` and the row ``dpos`` add."""
    d_m0, d_o0 = d_moment.clone(), d_occ.clone()
    d_m0[:, :, 1:] = 0
    d_o0[:, :, 1:] = 0
    dnd, dpos = run(f, arena, inputs, _group0_only(geom), w, d_m0, d_o0)
    dnd, dpos = (
        dnd.clone(),
        dpos.clone(),
    )  # the arena's output slices are rewritten by the next call
    for g in range(1, int(d_moment.shape[2])):
        d_mg, d_og = torch.zeros_like(d_moment), torch.zeros_like(d_occ)
        d_mg[:, :, 0] = d_moment[:, :, g]
        d_og[:, :, 0] = d_occ[:, :, g]
        w2, g2 = _long_range_swap(w, geom, g)
        dnd_g, dpos_g = run(f, arena, inputs, g2, w2, d_mg, d_og)
        dnd.add_(dnd_g)
        dpos.add_(dpos_g)
    return dnd, dpos


# --------------------------------------------------------------------------------------------------------------------
# stage table
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StageImpl:
    """One implementation row of a stage.

    Attributes:
        stage: Stage name (``geom_prep``, ``moments``, ``readout``, ``fused_embedding``, ``moments_bwd``, ``col_segsum``, ``readout_bwd``,
            ``fused_embedding_bwd``).
        name: Impl name.
        available: ``(facts) -> reason | None``: None = usable (host facts only).
        layout: ``(facts) -> {slice name: bytes}`` arena requests.
        run: The stage body (signature per stage, see the runners below).
    """

    stage: str
    name: str
    available: Callable[[dict], str | None]
    layout: Callable[[dict], dict[str, int]]
    run: Callable[..., Any]


FWD_IMPLS: dict[str, list[StageImpl]] = {
    "geom_prep": [],
    "moments": [],
    "readout": [],
    "fused_embedding": [],
}
BWD_IMPLS: dict[str, list[StageImpl]] = {
    "readout_bwd": [],
    "moments_bwd": [],
    "col_segsum": [],
    "fused_embedding_bwd": [],
}


def register_impl(
    table: dict[str, list[StageImpl]], impl: StageImpl, *, first: bool = True
) -> None:
    """Add a row to a stage table; ``first`` puts it ahead of the existing rows."""
    rows = table.setdefault(impl.stage, [])
    rows.insert(0, impl) if first else rows.append(impl)


def _pick(
    table: dict[str, list[StageImpl]], stage: str, facts: dict
) -> tuple[StageImpl, str | None]:
    """The first available row of ``stage``; the reason the preferred (first) row was skipped is returned with it."""
    rows = table[stage]
    skipped: str | None = None
    for row in rows:
        why = row.available(facts)
        if why is None:
            return row, skipped
        skipped = skipped or f"{row.name}: {why}"
    raise BundleUnsupported(f"no usable implementation for stage {stage!r}", "no_impl")


# --------------------------------------------------------------------------------------------------------------------
# facts
# --------------------------------------------------------------------------------------------------------------------


def _facts(
    plan_like: dict, spec: ModelSpec, rows: int, packs: int, samples: int, slots: int, device
) -> dict:
    f = dict(plan_like)
    f.update(
        spec=spec, rows=rows, packs=packs, samples=samples, slots=slots, n=rows // packs, device=device,
        d=spec.hidden, h=spec.heads,
    )  # fmt: skip
    f["hl"] = spec.group_heads[0] if spec.num_groups > 1 else None
    f.setdefault("precision_is_high_precision", False)
    return f


def _split_options(spec: ModelSpec, options: dict) -> tuple[dict, dict]:
    own = {}
    for k, fallback in _OPTION_DEFAULTS.items():
        own[k] = options.pop(k, fallback)
    own["list_cutoff"] = float(options.pop("list_cutoff", spec.cutoff_caps[0]))
    own["dense_cutoff"] = float(options.pop("dense_cutoff", spec.cutoff_caps[-1]))
    own["device"] = options.pop("device", None)
    return own, options


def _geom_cfg(f: dict, native: bool) -> geometry_prep.GeomPrepConfig:
    return geometry_prep.GeomPrepConfig(
        rows=f["rows"], packs=f["packs"], samples=f["samples"], slots=f["slots"], heads=f["h"], groups=f["embed_groups"],
        dense_heads_from=f["hl"], list_cutoff=f["list_cutoff"], dense_cutoff=f["dense_cutoff"], native=native,
    )  # fmt: skip


def _device_ok(f: dict, internal: Internal) -> str | None:
    dev = f["device"]
    if dev is None:
        return "no device given to the plan"
    if not cute_available():
        return "the CuTe DSL does not import"
    if not native_ok(internal, dev):
        return f"no native {internal.value} kernel for {dev}"
    return None


# ---- geom_prep rows
def _geom_native_avail(f: dict) -> str | None:
    return _device_ok(f, Internal.GEOM_PREP) or geometry_prep.native_reason(
        f["device"], f["rows"], f["packs"], f["samples"], f["slots"]
    )


def _geom_layout(native: bool):
    def layout(f: dict) -> dict[str, int]:
        return geometry_prep.geom_prep_requests(_geom_cfg(f, True)) if native else {}

    return layout


def _geom_run(native: bool):
    def run(f, arena, inputs: EmbeddingFwdInputs, w: dict, outs: EmbeddingFwdOutputs) -> None:
        cfg = _geom_cfg(f, native)
        geometry_prep.geom_prep_run(
            cfg, arena, pos=inputs.pos, cell=inputs.cell, pbc=inputs.pbc, sample_id=inputs.sample_id,
            dataset_id=inputs.dataset_id, head_mask_table=w["dataset_head_mask"],
            group_mask_table=w["dataset_embed_group_mask"], geom=outs.geom, overflow=outs.overflow,
        )  # fmt: skip

    return run


# ---- moments rows
def _dm_native_avail(f: dict) -> str | None:
    if f["embed_groups"] != DM_GROUPS or f["rbf_count"] != DM_NB:
        return f"the dm kernels are compiled for G={DM_GROUPS}, NB={DM_NB} (got {f['embed_groups']}, {f['rbf_count']})"
    if f["slots"] > DM_SLOTS:
        return f"slots={f['slots']} > {DM_SLOTS} (compiled capacity)"
    if f["rows"] * f["slots"] * 3 > DM_INT32_MAX:
        return f"rows * slots * 3 = {f['rows'] * f['slots'] * 3} > 2^31 - 1: the dm kernels bind the flattened image list as an int32 extent"
    return _device_ok(f, Internal.MOMENTS_FWD)


from nvalchemi_models.models.chi._backends.cute.embedding.displacement_moments import (  # noqa: E402  (the route witness, host side)
    _note_route,
)

DM_BOX_MIN_N = 1024  # dm_fwd's box pre-pass runs from this many columns per pack (bundle ``dm_fwd_kernel.BOX_MIN_N``)


def dm_fwd_workspace_floats(p: int, n: int) -> int:
    """Floats of dm_fwd's box pre-pass workspace for ``p`` packs of ``n`` columns, 0 below the pre-pass threshold: the same formula as the bundle's ``workspace_floats`` (kept here so planning needs no CUDA / cutlass
    import; test_dm_fwd_workspace.py asserts the two agree)."""
    if n < DM_BOX_MIN_N:
        return 0
    return p * (
        ((n + 31) // 32) * 8 + n * 4 + ((n + 127) // 128) * 8
    )  # 32-column box records + packed atoms (x, y, z, sid) + 128-column tile boxes


def _moments_layout(native: bool):
    def layout(f: dict) -> dict[str, int]:
        m, g, nb = f["rows"], f["embed_groups"], f["rbf_count"]
        r = {"mo_moment": m * g * nb * 3 * 4, "mo_occ": m * g * nb * 4}
        if native:
            r["mo_am32"] = (
                m * 4
            )  # the list tensors are read at their own capacity C (no padded copies: dm_fwd takes C at run time)
            gb = dm_fwd_workspace_floats(f["packs"], f["n"])
            if gb:
                r["mo_gbox"] = gb * 4  # dm_fwd's box pre-pass workspace (run() never allocates)
        return r

    return layout


def _pad_list(f: dict, arena: Arena, geom: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The image list for ``dm_fwd``: the geometry's own tensors at the plan's capacity C (any multiple of 32 up to
    ``DM_SLOTS``; the kernel reads C from the list shape, and its result at C is bitwise the one on the same list padded to
    1024 slots, measured on GB300). No padded copy, no arena slices."""
    return geom["nbr_disp"], geom["nbr_dist"], geom["nbr_col"]


def _moments_native(f, arena, geom, w, occ_out, moment_out) -> None:
    p, n, m = f["packs"], f["n"], f["rows"]
    am32 = f.get("glue", {}).get(
        "am32"
    )  # the geometry glue kernel's int32 atom mask (geom.atoms): no cast copy
    if am32 is None:
        am32 = arena.tensor("mo_am32", torch.int32, (m,))
        am32.copy_(geom["amask"].view(-1))
    disp, dist, col = _pad_list(f, arena, geom)
    gb = dm_fwd_workspace_floats(p, n)
    gbox = (
        arena.tensor("mo_gbox", torch.float32, (gb,)) if gb else None
    )  # the session arena's workspace: run() allocates nothing
    _note_route("kernel", "displacement_moments_forward")
    registry_module("displacement_moments_forward", f["device"]).run(
        disp, dist, col, geom["pos"], am32.view(p, n), geom["sid"], w["rbf_centers"], w["rbf_widths"], w["env_params"],
        geom["group_mask"], float(f["list_cutoff"]), 0, 0, geom["tile_rowptr"], geom["tile_cols"], occ_out, moment_out, *(() if gbox is None else (gbox,)),
    )  # fmt: skip


_ENV_CUTOFFS: dict = {}


def _env_cutoffs(ep: torch.Tensor) -> list[float]:
    """The groups' clamped cutoffs (``env_params[:, 0]``) as host floats, read ONCE per weight tensor and version (the first, eager call; keyed by the live tensor
    object, dropped when it is freed) and reused under CUDA-graph capture, where the host read is illegal."""
    ent = _ENV_CUTOFFS.get(id(ep))
    if ent is not None and ent[0]() is ep and ent[1] == ep._version:
        return ent[2]
    if ep.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "env cutoffs first read under capture: the eager call must precede the capture"
        )
    cut = [float(c) for c in ep[:, 0].tolist()]
    _ENV_CUTOFFS[id(ep)] = (
        weakref.ref(ep, lambda _r, k=id(ep): _ENV_CUTOFFS.pop(k, None)),
        ep._version,
        cut,
    )
    return cut


def _moments_reference(f, arena, geom, w, occ_out, moment_out) -> None:
    mom, occ = ref.moments_reference(
        geom["nbr_disp"], geom["nbr_dist"], geom["pos"], geom["amask"], geom["sid"].long(), w["rbf_centers"],
        w["rbf_widths"], w["env_params"], geom["group_mask"], float(f["list_cutoff"]), cutoffs=_env_cutoffs(w["env_params"]),
    )  # fmt: skip
    moment_out.copy_(mom)
    occ_out.copy_(occ)


# ---- readout row
def _readout_layout(f: dict) -> dict[str, int]:
    r = ref.readout_requests(
        f["rows"], f["d"], f["embed_groups"], f["rbf_count"], f["readout_hidden"], True
    )
    r["rd_s64"] = f["samples"] * 8
    r["rd_s32"] = f["samples"] * 2 * 4
    return r


class _ReadoutGemm:
    """The readout's GEMMs as :mod:`..gemm` instances: embedding_readout_in (``post.0`` + SiLU), embedding_readout_out (``post.2`` + SiLU), embedding_node_linear (the node linear:
    P1 atom gather | P2 norm of ``p2`` -> GEMM -> SiLU). ``only`` pins the x6 row (``None`` = the table's order); the occ / moment /
    charge / spin linears (not instances: their 128-wide inputs fold into embedding_readout_in's ``W'`` at a later ``prepare``) use ``linear``."""

    def __init__(
        self, f: dict, w: dict, inputs, amask: torch.Tensor, only: str | None, linear
    ) -> None:
        m, d = f["rows"], f["d"]
        hd = int(w["disp_basis.occ_linears.0.weight"].shape[0])
        g = f["embed_groups"]
        self.linear = linear
        self.w, self.m, self.d = w, m, d
        dev = inputs.pos.device
        k0 = g * 4 * hd
        key = (m, d, hd, g, str(dev), only, bool(f["want_saved"]), float(f["eps"]))
        plans = _READOUT_PLANS.get(key)
        if plans is None:
            specs = {
                "embedding_readout_in": gc.instances.embedding_readout_in(
                    k0, 2 * hd, want_save=True
                ),
                "embedding_readout_out": gc.instances.embedding_readout_out(
                    2 * hd, d, want_save=True, stats=False
                ),
                "embedding_node_linear": gc.instances.embedding_node_linear(
                    d,
                    want_save=True,
                    stats=False,
                    atoms=int(w["atomic_embedding.weight"].shape[0]),
                    eps=float(f["eps"]),
                ),
            }
            plans = _READOUT_PLANS[key] = {
                k: gc.plan(sp, m, None, dev, only=only) for k, sp in specs.items()
            }
        self.plans = plans
        self.packs = {
            "embedding_readout_in": _six_term_pack(w["disp_basis.post.0.weight"]),
            "embedding_readout_out": _six_term_pack(w["disp_basis.post.2.weight"]),
            "embedding_node_linear": _six_term_pack(w["node_linear.0.weight"]),
        }
        glue = f.get("glue") or {}
        self.sid = (
            glue["sid32"]
            if "sid32" in glue
            else inputs.sample_id.reshape(-1).to(torch.int32).contiguous()
        )
        self.mask = glue["am32"] if "am32" in glue else amask.reshape(-1).to(torch.int32)
        self.table = _atom_table(w, float(f["eps"]))
        self.eps = f["eps"]

    def post0(self, feat, h, hs) -> None:
        gc.run(self.plans["embedding_readout_in"], {"feat": feat}, self.packs["embedding_readout_in"], {"bias": self.w["disp_basis.post.0.bias"], "sid": self.sid},
               {"hsil": hs, "h_pre": h}, None)  # fmt: skip

    def post2(self, hs, p2, p2s) -> None:
        gc.run(
            self.plans["embedding_readout_out"],
            {"hsil": hs},
            self.packs["embedding_readout_out"],
            {"sid": self.sid},
            {"p2": p2s, "p2_pre": p2},
            None,
        )

    def node(self, p2s, z, nd, npre, nps) -> None:
        side = {
            "an_table": self.table,
            "g_b": self.w["disp_norm.weight"],
            "sid": self.sid,
            "row_mask": self.mask,
        }
        gc.run(self.plans["embedding_node_linear"], {"x_res": p2s, "z": z}, self.packs["embedding_node_linear"], side,
               {"a_norm": nd, "node": nps, "node_pre": npre}, None)  # fmt: skip


_READOUT_PLANS: dict[tuple, dict] = {}
_PACKS: dict[tuple, tuple] = {}
_TABLES: dict[tuple, tuple] = {}


def _six_term_pack(master: torch.Tensor):
    """The cached x6 :class:`~..gemm.WeightPack` of an fp32 master (one resident plane set per weight, strong reference)."""
    key = (master.data_ptr(), tuple(master.shape), tuple(master.stride()), master.device)
    hit = _PACKS.get(key)
    if hit is None or hit[0] is not master:
        hit = _PACKS[key] = (master, gc.prepare(master, gc.Precision.SIX_TERM))
    return hit[1]


def _atom_table(w: dict, eps: float) -> torch.Tensor:
    from nvalchemi_models.models.chi._backends.cute.gemm.six_term_runners import atom_table

    emb = w["atomic_embedding.weight"]
    key = (emb.data_ptr(), tuple(emb.shape), eps, emb.device)
    hit = _TABLES.get(key)
    if hit is None or hit[0] is not emb:
        hit = _TABLES[key] = (emb, atom_table(emb, w["atomic_norm.weight"], eps))
    return hit[1]


def _readout_run(
    f,
    arena,
    inputs: EmbeddingFwdInputs,
    w: dict,
    geom: dict,
    moment,
    occ,
    outs,
    linear=None,
    only: str | None = "",
) -> None:
    p, n, m, s = f["packs"], f["n"], f["rows"], f["samples"]
    amask = geom["amask"]
    i64, f32 = torch.int64, torch.float32
    glue = f.get("glue") or {}
    if (
        "dsid" in glue
    ):  # written by geom.atoms (geom_glue): the per-atom dataset id / charge / spin, mask-zeroed
        dsid, atomf = glue["dsid"], glue["atomf"]
    else:
        atoms = arena.tensor("rd_atoms", i64, (2, m))
        atomf = arena.tensor("rd_atomf", f32, (2, m))
        sidc, dsid = atoms[0], atoms[1]
        torch.clamp(inputs.sample_id.reshape(-1), min=0, out=sidc)
        ds64 = arena.tensor("rd_s64", i64, (s,))
        ds64.copy_(inputs.dataset_id)
        torch.index_select(ds64, 0, sidc, out=dsid)
        dsid.mul_(amask.view(-1))
        cs32 = arena.tensor("rd_s32", f32, (2, s))
        cs32[0].copy_(inputs.charge)
        cs32[1].copy_(inputs.spin)
        torch.index_select(cs32[0], 0, sidc, out=atomf[0])
        torch.index_select(cs32[1], 0, sidc, out=atomf[1])
        atomf.mul_(amask.view(1, m))
    saved = None
    if outs.saved is not None:
        saved = {
            "h_pre": outs.saved.h_pre,
            "p2_pre": outs.saved.p2_pre,
            "node_pre": outs.saved.node_pre,
        }

    def buf(name, shape, dtype=f32):
        return arena.tensor(name, dtype, tuple(shape))

    gemm = None if only == "" else _ReadoutGemm(f, w, inputs, amask, only, linear)
    x0 = ref.embed_nodes(
        w, moment, occ, inputs.atomic_numbers, atomf[0].view(p, n), atomf[1].view(p, n), dsid.view(p, n), amask,
        f["eps"], buf=buf, out=outs.x0.view(p, n, -1), saved_out=saved, linear=linear, gemm=gemm,
    )  # fmt: skip
    outs.xn0.copy_(ref.rms_norm(x0, w["input_norm.weight"], f["eps"]).reshape(m, -1))


def _always(_f: dict) -> str | None:
    return None


def _six_term_avail(f: dict) -> str | None:
    """The model's own readout: six_term on the pre-split pair kernel (fp32 class in BOTH precision classes)."""
    return (
        None
        if SIX_TERM.pair_available(f["device"] or "cpu")
        else "no six_term pair kernel (CPU / no DSL / not sm_100)"
    )


def _readout_run_six_term(f, arena, inputs, w, geom, moment, occ, outs) -> None:
    _readout_run(
        f, arena, inputs, w, geom, moment, occ, outs, linear=SIX_TERM.linear, only="six_term-pair"
    )


def _x6core_avail(f: dict) -> str | None:
    """The gemm_core fused x6 act entries (``gemm.six_term.ENABLED`` False turns them off)."""
    return SIX_TERM.core_available(f["device"] or "cpu")


def _readout_run_x6core(f, arena, inputs, w, geom, moment, occ, outs) -> None:
    _readout_run(f, arena, inputs, w, geom, moment, occ, outs, linear=SIX_TERM.linear, only=None)


def _readout_run_torch(f, arena, inputs, w, geom, moment, occ, outs) -> None:
    _readout_run(f, arena, inputs, w, geom, moment, occ, outs, linear=None, only="torch-fp32")


def _empty(_f: dict) -> dict[str, int]:
    return {}


FWD_IMPLS["geom_prep"] += [
    StageImpl("geom_prep", "native", _geom_native_avail, _geom_layout(True), _geom_run(True)),
    StageImpl("geom_prep", "reference", _always, _geom_layout(False), _geom_run(False)),
]
FWD_IMPLS["moments"] += [
    StageImpl("moments", "native", _dm_native_avail, _moments_layout(True), _moments_native),
    StageImpl("moments", "reference", _always, _moments_layout(False), _moments_reference),
]
FWD_IMPLS["readout"] += [
    StageImpl("readout", "gemm-core-x6", _x6core_avail, _readout_layout, _readout_run_x6core),
    StageImpl("readout", "six_term", _six_term_avail, _readout_layout, _readout_run_six_term),
    StageImpl("readout", "torch", _always, _readout_layout, _readout_run_torch),
]


# --------------------------------------------------------------------------------------------------------------------
# forward: plan / outputs / run
# --------------------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def _fp32_highest():
    """True fp32 GEMMs for the backward's torch matmuls (TF32 off): the geometry cotangent must not inherit a global TF32
    switch (relative error 1e-3 on the virial's sums). Host state only: nothing is launched here."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.set_float32_matmul_precision(prev_prec)


def _stage_plan(plan: Plan, internal: Internal, impl: str, why: str | None) -> StagePlan:
    return StagePlan(
        internal, "native" if impl == "native" else "reference", why if impl != "native" else None
    )


def _refuse_unchunked_extent(arch: Arch | None, rows: int, slots: int, what: str) -> None:
    """Plan-time refusal past the dm bundles' int32 extent: the alternative is the test-scale torch reference (tens of GB at millions of rows)."""
    if arch is None or rows * slots * 3 <= DM_INT32_MAX:
        return
    raise BundleUnsupported(
        f"{what}: rows={rows} * {slots} * 3 = {rows * slots * 3} > 2^31 - 1 (the dm kernels bind the flattened list as an int32 extent) and the"
        f" torch reference is test-scale only; run the call chunked: set layer_chunk_rows (inference) or plan per chunk"
        f" so that rows * {slots} * 3 <= 2^31 - 1 (about {DM_INT32_MAX // (slots * 3)} rows)",
        "rows",
    )


def embedding_fwd_plan(
    spec: ModelSpec,
    precision: PrecisionClass,
    arch: Arch | None,
    *,
    rows: int,
    packs: int = 1,
    samples: int = 1,
    slots: int,
    want_saved: bool = False,
    **options: Any,
) -> Plan:
    """Plan ``embedding_fwd``: batch -> x0, xn0, geometry dict (+ saved state, overflow bitmask).

    Args:
        spec: The model.
        precision: default (``xn0`` bf16) or high_precision (``xn0`` fp32).
        arch: Compute capability, ``None`` = no device.
        rows: Padded atoms ``M = P * N`` of the bucket.
        packs: ``P``.
        samples: ``S_max`` output slots.
        slots: List slot capacity ``C`` (multiple of 32; 8192 at module scope, the release pipeline refuses above
            ``contracts.RELEASE_MAX_SLOTS`` = 1024).
        want_saved: Grad step: write the saved state.
        **options: The module's plan options and ``contracts.route_plan``'s (``require_native``, ...).

    Returns:
        The plan: stages with their impl, ``workspace`` (arena requests) and ``options`` (impl names, dims).

    Raises:
        BundleUnsupported: Outside the release scope (see ``route_plan``).
    """
    own, rest = _split_options(spec, dict(options))
    if own["embed_groups"] == DM_GROUPS and own["rbf_count"] == DM_NB and slots <= DM_SLOTS:
        _refuse_unchunked_extent(arch, rows, slots, "embedding_fwd")
    f = _facts(
        {**own, "want_saved": want_saved},
        spec,
        rows,
        packs,
        samples,
        slots,
        own["device"],
    )
    f["precision"] = PrecisionClass(precision)
    f["precision_is_high_precision"] = f["precision"] is PrecisionClass.HIGH_PRECISION

    def route(**extra):
        return route_plan(
            Bundle.EMBEDDING_FWD, spec, precision, arch, rows=rows, packs=packs, samples=samples, slots=slots,
            want_saved=want_saved, **{**rest, **extra},
        )  # fmt: skip

    plan = route()
    chosen: dict[str, StageImpl] = {}
    notes = list(plan.notes)
    require_native = bool(rest.get("require_native", False))
    for stage in ("geom_prep", "moments", "readout"):
        row, skipped = _pick(FWD_IMPLS, stage, f)
        if require_native and row.name == "reference":
            raise BundleUnsupported(skipped or f"{stage}: no native implementation", "native")
        chosen[stage] = row
        if skipped:
            notes.append(f"{stage}: {skipped}")
    stages = []
    for st in plan.stages:
        if st.internal is Internal.GEOM_PREP:
            nat = chosen["geom_prep"].name == "native" and st.impl == "native"
            stages.append(
                _stage_plan(
                    plan,
                    st.internal,
                    "native" if nat else "reference",
                    st.reason or _reason(notes, "geom_prep"),
                )
            )
        elif st.internal is Internal.MOMENTS_FWD:
            nat = chosen["moments"].name == "native" and st.impl == "native"
            stages.append(
                _stage_plan(
                    plan,
                    st.internal,
                    "native" if nat else "reference",
                    st.reason or _reason(notes, "moments"),
                )
            )
        else:
            stages.append(st)
    # a stage the registry routed to the reference (arch / limits) must not run native, whatever the row says
    for st in stages:
        if st.internal is Internal.GEOM_PREP and st.impl != "native":
            chosen["geom_prep"] = FWD_IMPLS["geom_prep"][-1]
        if st.internal is Internal.MOMENTS_FWD and st.impl != "native":
            chosen["moments"] = FWD_IMPLS["moments"][-1]
    fused_embedding, fused_embedding_why = _pick_fused_embedding(FWD_IMPLS["fused_embedding"], f)
    if (
        f.get("fused_embedding_long_range_from_list") and fused_embedding is None
    ):  # the unfused routes would sweep group 1 by plain distances (wrong for periodic cells): refuse at plan time
        raise ValueError(
            f"fused_embedding_long_range_from_list: the FUSED_EMBEDDING forward row cannot serve this call ({fused_embedding_why})"
        )
    if fused_embedding is not None:
        chosen = {"geom_prep": chosen["geom_prep"], "fused_embedding": fused_embedding}
        notes.append(f"fused_embedding: {fused_embedding.name} replaces moments + readout")
    else:
        if fused_embedding_why:
            notes.append(f"fused_embedding: {fused_embedding_why}")
        notes.append(
            "readout: gemm_core embedding_readout_in / embedding_readout_out / embedding_node_linear (rows per the x6 table); the occ / moment / charge / spin linears and transient activations from the caching allocator"
        )
        stages = _readout_route(stages, chosen["readout"], f, notes, arch)
    ws: dict[str, int] = {}
    for row in chosen.values():
        ws.update(row.layout(f))
    impl = {k: v.name for k, v in chosen.items()}
    opts = {k: v for k, v in own.items() if k != "device"}
    opts.update(impl=impl)
    if fused_embedding is None and fused_embedding_why is not None:
        opts["fused_embedding_miss"] = (
            fused_embedding_why.code
        )  # structured: the route report classifies on this, not on the note text
    return dataclasses.replace(
        plan, stages=tuple(stages), notes=tuple(notes), workspace=ws, options=opts
    )


def _readout_route(
    stages: list, row: StageImpl, f: dict, notes: list[str], arch: Arch | None = None
) -> list:
    """The unfused readout of a NATIVE plan (``arch`` given) on a CUDA device off its fused x6 row (``gemm-core-x6``) is REFUSED at plan time
    (:class:`BundleUnsupported`, code ``readout_torch_glue``): the ``six_term`` pair row would run E4 (bias + SiLU) as torch glue and the ``torch``
    row is the torch reference. On Blackwell that is every unfused call (no fused act engine there:
    ``six_term_act_not_on_blackwell``); no shipped export reaches it (the fused FUSED_EMBEDDING serves). A reference plan (``arch`` None) and CPU facts keep their
    row: the reference by construction."""
    dev = f.get("device")
    if (
        row.name == "gemm-core-x6"
        or arch is None
        or dev is None
        or torch.device(dev).type != "cuda"
    ):
        return stages
    if f.get(
        "reference_readout"
    ):  # asked for (an oracle / A-B tool), not a fallback: keep the row and say so
        notes.append(
            f"readout: {row.name!r} by request (reference_readout, an oracle / A-B opt-in)"
        )
        return stages
    why = _reason(notes, "readout") or "readout: gemm-core-x6 unavailable"
    text = f"{why} -> readout row {row.name!r} ({'E4 as torch glue' if row.name == 'six_term' else 'torch reference'})"
    raise BundleUnsupported(f"{text}: no torch route inside a native plan", "readout_torch_glue")


class FusedEmbeddingMiss(str):
    """Why no fused FUSED_EMBEDDING row was usable, with the structured ``code`` the route report classifies on (``out_of_gated_range``: the call is outside
    the shapes the kernels were compiled and validated for; ``unavailable``: anything else). Never classify on the text."""

    code: str = "unavailable"

    def __new__(cls, text: str, code: str = "unavailable"):
        o = super().__new__(cls, text)
        o.code = code
        return o


def _pick_fused_embedding(rows: list[StageImpl], f: dict) -> tuple[StageImpl | None, str | None]:
    """The first available fused row (or ``None`` and the first row's reason for skipping it)."""
    why = None
    for row in rows:
        r = row.available(f)
        if r is None:
            return row, None
        if why is None:
            why = FusedEmbeddingMiss(
                f"{row.name}: {r}",
                "out_of_gated_range"
                if isinstance(r, _fused_embedding.OutOfGatedRange)
                else "unavailable",
            )
    return None, why


def _reason(notes: list[str], stage: str) -> str | None:
    for n in notes:
        if n.startswith(stage + ": "):
            return n
    return None


def _plan_facts(plan: Plan, device) -> dict:
    f = _facts(
        {**plan.options, "want_saved": plan.want_saved}, plan.spec, plan.max_rows,
        plan.max_packs, plan.max_samples, plan.slots, device,
    )  # fmt: skip
    f["precision"] = plan.precision
    f["precision_is_high_precision"] = plan.precision is PrecisionClass.HIGH_PRECISION
    return f


# Lifetimes of the readout scratch (``reference.embed_nodes``), in call order:
# oc / o / min / m temporaries -> feat), hs), p2s), np, nps),
# branch and the dataset / sum (ce, se, cat, cs, ds, acc). Group 1 is dead before group 2 is first written;
# and stay in the main placement, as does ``mo_gbox`` (dm_fwd's box pre-pass workspace, live for the whole moments call: never a member).
# The region of the two groups costs the larger one.
_READOUT_OVERLAY = (
    (
        "mo_moment",
        "mo_occ",
        "rd_agg",
        "rd_oc",
        "rd_o",
        "rd_min",
        "rd_m",
        "rd_feat",
        "rd_h",
        "rd_hs",
    ),
    ("rd_nd", "rd_np", "rd_nps", "rd_ce", "rd_se", "rd_cat", "rd_cs", "rd_acc", "rd_ds"),
)


def embedding_overlay(workspace: dict[str, int]) -> tuple[tuple[str, ...], ...]:
    """The stage-lifetime overlay groups of a forward plan's workspace (empty for the fused / small routes, which have no ``rd_*`` scratch)."""
    if "rd_feat" not in workspace:
        return ()
    groups = tuple(tuple(n for n in g if n in workspace) for g in _READOUT_OVERLAY)
    return groups if all(groups) else ()


def embedding_arena(plan: Plan, device: torch.device | str) -> Arena:
    """The plan's one workspace allocation (a plan owns its arena for its life; CUDA graphs bake its addresses)."""
    overlay = (
        embedding_overlay(plan.workspace) if plan.options.get("impl", {}).get("readout") else ()
    )  # forward plans only
    return Arena(ArenaLayout.from_requests(plan.workspace, overlay=overlay), device)


def embedding_fwd_outputs(plan: Plan, device: torch.device | str) -> EmbeddingFwdOutputs:
    """Allocate the caller-owned outputs of ``embedding_fwd_run`` for ``plan`` (shapes pinned by the bucket)."""
    f = _plan_facts(plan, device)
    cfg = _geom_cfg(f, False)
    geom, overflow = geometry_prep.geom_prep_outputs(cfg, device)
    m, d = plan.max_rows, plan.spec.hidden
    xn_dt = torch.bfloat16 if plan.precision is PrecisionClass.DEFAULT else torch.float32
    saved = None
    if plan.want_saved:
        g, nb, hd = f["embed_groups"], f["rbf_count"], f["readout_hidden"]
        saved = EmbeddingSaved(
            occ=torch.empty((plan.max_packs, f["n"], g, nb), dtype=torch.float32, device=device),
            h_pre=torch.empty((m, 2 * hd), dtype=torch.float32, device=device),
            p2_pre=torch.empty((m, d), dtype=torch.float32, device=device),
            node_pre=torch.empty((m, d), dtype=torch.float32, device=device),
        )
    return EmbeddingFwdOutputs(
        x0=torch.empty((m, d), dtype=torch.float32, device=device),
        xn0=torch.empty((m, d), dtype=xn_dt, device=device),
        geom=geom,
        overflow=overflow,
        saved=saved,
        lattice=True,
    )


def embedding_fwd_run(
    plan: Plan,
    inputs: EmbeddingFwdInputs,
    outs: EmbeddingFwdOutputs,
    weights: dict[str, torch.Tensor],
    arena: Arena,
) -> None:
    """Run ``embedding_fwd``. Destination passing: writes into ``outs`` and ``arena``, no host sync, graph-capture safe.

    Args:
        plan: From :func:`embedding_fwd_plan`.
        inputs: Typed plain tensors (fp32 ``pos`` / ``cell``, raw ``sample_id`` with -1 padding).
        outs: From :func:`embedding_fwd_outputs`.
        weights: The pack of :func:`.weights.embedding_weights_from_state_dict` (a plain dict).
        arena: ``embedding_arena(plan, device)``.
    """
    embedding_fwd_dag(plan, inputs, outs, weights, arena).run()


_GROUPS_LIVE: dict = {}


def _groups_past_0_live(gmt: torch.Tensor) -> bool:
    """Whether any embedding group past 0 is live in the (constant) group mask table: ONE device read per table, cached (a per-step read is a host sync inside the step)."""
    key = (gmt.data_ptr(), tuple(gmt.shape), gmt._version)
    hit = _GROUPS_LIVE.get(key)
    if (
        hit is None or hit[0] is not gmt
    ):  # the entry holds the table: a freed table's address (and version 0) can be reused by another model's
        if len(_GROUPS_LIVE) > 64:
            _GROUPS_LIVE.clear()
        hit = _GROUPS_LIVE[key] = (gmt, None, bool((gmt[..., 1:] != 0).any()))
    return hit[2]


def _groups_past_0_live_for(gmt: torch.Tensor, dataset_id: torch.Tensor) -> bool:
    """Whether any embedding group past 0 is live for the DATASETS of this call (one host read of the gathered rows when eager; under capture the eager warm-up's cached answer). A table-level check would refuse every dataset the moment ANY dataset of a mixture (a molecule set) has a wide group."""
    key = (
        gmt.data_ptr(),
        tuple(gmt.shape),
        gmt._version,
        dataset_id.data_ptr(),
        tuple(dataset_id.shape),
        dataset_id._version,
    )
    capturing = gmt.is_cuda and torch.cuda.is_current_stream_capturing()
    if capturing:  # a captured step (the MD epoch graph) must not read the device: the eager warm-up of the same tensors filled the cache
        hit = _GROUPS_LIVE.get(key)
        if hit is not None and (hit[0] is not gmt or hit[1] is not dataset_id):
            hit = None  # an entry of another (freed) tensor pair at the same address
        if hit is None:
            raise RuntimeError(
                "embedding group-mask check under CUDA-graph capture without an eager warm-up of the same dataset-id tensor"
            )
        return hit[2]
    rows = gmt.index_select(0, dataset_id.reshape(-1).clamp(min=0).to(gmt.device))
    ans = bool(
        (rows[..., 1:] != 0).any()
    )  # eager: always re-read (a freed tensor's address can be reused)
    if len(_GROUPS_LIVE) > 64:
        _GROUPS_LIVE.clear()
    _GROUPS_LIVE[key] = (gmt, dataset_id, ans)
    return ans


def embedding_fwd_dag(
    plan: Plan,
    inputs: EmbeddingFwdInputs,
    outs: EmbeddingFwdOutputs,
    weights: dict[str, torch.Tensor],
    arena: Arena,
    *,
    am32_out: torch.Tensor | None = None,
    hm_masked_out: torch.Tensor | None = None,
    external_geom: dict | None = None,
) -> Dag:
    """``embedding_fwd`` as a :class:`~.dag.Dag` (``geom.*`` geometry nodes with their parallel branches, then ``emb.rest``:
    moments / readout / FUSED_EMBEDDING). :func:`embedding_fwd_run` runs it eagerly in insertion order; the pipeline extends its own DAG with it
    so :func:`~.dag.capture_dag` records the geometry branches. ``am32_out`` / ``hm_masked_out``: see
    :func:`.geom_prep.geom_prep_dag` (the pipeline's int32 atom mask and ``head_mask * amask``; written by the geometry glue)."""
    impl = plan.options["impl"]
    dev = inputs.pos.device
    f = _plan_facts(plan, dev)
    dag = Dag()

    def norm_extras() -> None:  # routes whose geometry glue does not write the extras
        if am32_out is not None:
            am32_out.copy_(outs.geom["amask"])
        if hm_masked_out is not None:
            torch.mul(outs.geom["head_mask"], outs.geom["amask"].unsqueeze(-1), out=hm_masked_out)

    row = {s: next(r for r in FWD_IMPLS[s] if r.name == impl[s]) for s in impl}
    if external_geom is not None:
        # an external geometry (the periodic dense step's square geometry, ``periodic_dense.build_home_geometry``) replaces ``geom_prep``. The plan is for
        # ``rows = NR`` (N := NR): ``nbr_*`` hold the rows' image list with their column ids, ``pos`` / ``sid`` the rows' own. Periodic list group only:
        # the dense embedding groups (plain distances over all columns) need the rect moments kernels (GPU-verified bitwise against the dense reference for group 0),, so every group past 0 must be masked off (checked here on the host-side table: no device sync).
        gmt = weights["dataset_embed_group_mask"]
        if (
            gmt.shape[-1] > 1
            and _groups_past_0_live_for(gmt, inputs.dataset_id)
            and not (f.get("long_range_via_list") or f.get("fused_embedding_long_range_from_list"))
        ):
            raise NotImplementedError(
                "external_geom: embedding groups past 0 are live and the plan does not take them over the image list (plan the embedding with long_range_via_list / "
                "fused_embedding_long_range_from_list)"
            )

        def _cp(
            dst, src
        ) -> None:  # destination passing: a caller that built its geometry in ``outs.geom`` (same storage) needs no copy
            if (
                dst.data_ptr() != src.data_ptr()
                or dst.shape != src.shape
                or dst.stride() != src.stride()
            ):
                dst.copy_(src)

        def ext() -> None:
            n = f["n"]
            g = outs.geom
            for k in ("nbr_disp", "nbr_dist", "nbr_col"):
                _cp(g[k], external_geom[k])
            _cp(g["amask"], external_geom["amask"])
            _cp(g["head_mask"], external_geom["head_mask"])
            _cp(g["pos"], external_geom["pos"][:, :n])
            _cp(g["sid"], external_geom["sid"][:, :n])
            if not external_geom.get(
                "static_tail"
            ):  # a caller that owns these buffers wrote the structure-static tail once (CapturedTableStep)
                g["tile_rowptr"].zero_()
                g["tile_cols"].fill_(-1)
                ds = inputs.dataset_id[g["sid"].long().clamp(min=0)]
                gm = gmt[ds] * g["amask"].unsqueeze(-1)
                g["group_mask"].copy_(gm)
                outs.overflow.zero_()
            norm_extras()

        if external_geom.get(
            "glue"
        ):  # a caller's persistent int32 mask / Z * mask / dataset ids (CapturedTableStep): FUSED_EMBEDDING / moments skip their casts
            f["glue"] = dict(external_geom["glue"])
        dag.add("geom.external", ext)
        sinks = ("geom.external",)
    elif impl["geom_prep"] in ("native", "reference"):
        glue_kw: dict = {}
        if impl["geom_prep"] == "native":
            f[
                "glue"
            ] = {}  # filled at build time by geom_prep_dag; read by the stages of ``emb.rest`` (moments, readout, FUSED_EMBEDDING)
            glue_kw["glue_out"] = f["glue"]
            if (
                inputs.charge.dtype == torch.float32
                and inputs.spin.dtype == torch.float32
                and inputs.charge.is_contiguous()
                and inputs.spin.is_contiguous()
                and int(inputs.charge.numel()) == f["samples"] == int(inputs.spin.numel())
            ):
                glue_kw.update(
                    charge=inputs.charge, spin=inputs.spin
                )  # the readout's per-atom dsid / atomf
            if (
                inputs.atomic_numbers.dtype in (torch.int32, torch.int64)
                and inputs.atomic_numbers.is_contiguous()
                and int(inputs.dataset_id.numel()) == f["samples"]
            ):
                glue_kw["atomic_numbers"] = (
                    inputs.atomic_numbers
                )  # the FUSED_EMBEDDING forward's Z * amask and int32 dataset ids
            if (
                getattr(inputs, "src_pos", None) is not None
            ):  # the MD glue fold: positions gathered from the caller's tensor in-kernel
                glue_kw.update(src_pos=inputs.src_pos, src_map=inputs.src_map)
            if (
                getattr(inputs, "src_cell", None) is not None
            ):  # the MD cell fold: cell_geometry reads the caller's cell in-kernel
                glue_kw.update(src_cell=inputs.src_cell, src_cell_mode=int(inputs.src_cell_mode))
            if getattr(inputs, "ovf_acc", None) is not None:
                glue_kw["ovf_acc"] = inputs.ovf_acc
        gdag = geometry_prep.geom_prep_dag(
            _geom_cfg(f, impl["geom_prep"] == "native"), arena, pos=inputs.pos, cell=inputs.cell, pbc=inputs.pbc,
            sample_id=inputs.sample_id, dataset_id=inputs.dataset_id, head_mask_table=weights["dataset_head_mask"],
            group_mask_table=weights["dataset_embed_group_mask"], geom=outs.geom, overflow=outs.overflow,
            am32_out=am32_out, hm_masked_out=hm_masked_out, **glue_kw,
        )  # fmt: skip
        sinks = dag.extend(gdag, after=())
    else:

        def custom_geom() -> None:
            row["geom_prep"].run(f, arena, inputs, weights, outs)
            norm_extras()

        dag.add("geom.custom", custom_geom)
        sinks = ("geom.custom",)

    def rest() -> None:
        validate_geom(outs.geom)
        if (
            "fused_embedding" in impl
        ):  # moments + readout + norm in one call (its own scratch; no moment / occ hand-over)
            row["fused_embedding"].run(f, arena, inputs, weights, outs)
            return
        p, n, g, nb = plan.max_packs, f["n"], f["embed_groups"], f["rbf_count"]
        moment = arena.tensor("mo_moment", torch.float32, (p, n, g, nb, 3))
        occ = (
            outs.saved.occ
            if outs.saved is not None
            else arena.tensor("mo_occ", torch.float32, (p, n, g, nb))
        )
        if f.get("long_range_via_list"):
            _moments_long_range_via_list(
                row["moments"].run, f, arena, outs.geom, weights, occ, moment
            )
        else:
            row["moments"].run(f, arena, outs.geom, weights, occ, moment)
        row["readout"].run(f, arena, inputs, weights, outs.geom, moment, occ, outs)

    dag.add("emb.rest", rest, deps=sinks)
    return dag


# --------------------------------------------------------------------------------------------------------------------
# backward
# --------------------------------------------------------------------------------------------------------------------


def _dm_bwd_avail(f: dict) -> str | None:
    if f["embed_groups"] != DM_GROUPS or f["rbf_count"] != DM_NB:
        return f"the dm kernels are compiled for G={DM_GROUPS}, NB={DM_NB}"
    if f["slots"] > DM_SLOTS:
        return f"slots={f['slots']} > {DM_SLOTS} (compiled capacity)"
    if (
        f["rows"] * DM_SLOTS * 3 > DM_INT32_MAX
    ):  # the backward's list gradient dnd is (rows, DM_SLOTS, 3) whatever the plan's slots
        return f"rows * {DM_SLOTS} * 3 = {f['rows'] * DM_SLOTS * 3} > 2^31 - 1: the dm backward binds its (rows, {DM_SLOTS}, 3) list gradient as an int32 extent"
    return _device_ok(f, Internal.MOMENTS_BWD)


def _segsum_avail(f: dict) -> str | None:
    return _device_ok(f, Internal.COL_SEGSUM)


def _bwd_common_layout(f: dict) -> dict[str, int]:
    m, c, s, p = f["rows"], f["slots"], f["samples"], f["packs"]
    g, nb = f["embed_groups"], f["rbf_count"]
    return {
        "bw_gocc": m * g * nb * 4,
        "bw_gmom": m * g * nb * 3 * 4,
        "bw_live": m * c,
        "bw_dead": m * c,
        "bw_neg": m,
        "bw_gml": m * c * 3 * 4,
        "bw_dpos_dm": m * 3 * 4,
        "bw_rowsum": m * 3 * 4,
        "bw_colsum": (f["n_cols"] or m) * 3 * 4,
        "bw_vi": m * 9 * 4,
        "bw_tmp9": m * 9 * 4,
        "bw_vsym": m * 9 * 4,
        "bw_vd": m * 9 * 8,
        "bw_vacc": (s + 1) * 9 * 8,
        "bw_oidx": m * 8,
        "bw_deparams": p * DM_GROUPS * 3 * 4,
    }


def _moments_bwd_layout(native: bool):
    def layout(f: dict) -> dict[str, int]:
        m, c = f["rows"], f["slots"]
        r = _bwd_common_layout(f)
        if native:
            r["bw_am32"] = m * 4
            r["bw_dnd"] = m * DM_SLOTS * 3 * 4
            if c < DM_SLOTS:
                r.update(
                    bw_disp=m * DM_SLOTS * 3 * 4, bw_dist=m * DM_SLOTS * 4, bw_col=m * DM_SLOTS * 4
                )
        return r

    return layout


def _segsum_layout(native: bool):
    def layout(f: dict) -> dict[str, int]:
        m, c = f["rows"], f["slots"]
        r = {"bw_poff": f["packs"] * 4}
        if native:
            r.update(bw_keys=m * c * 4, bw_keys_s=m * c * 4, bw_perm=m * c * 8)
        return r

    return layout


def _readout_bwd_run(f, w: dict, inputs: EmbeddingBwdInputs, amask: torch.Tensor, dgrad=None):
    p, n = f["packs"], f["n"]
    saved = inputs.saved
    sv = {
        "occ": saved.occ,
        "h_pre": saved.h_pre.view(p, n, -1),
        "p2_pre": saved.p2_pre.view(p, n, -1),
        "node_pre": saved.node_pre.view(p, n, -1),
    }
    return ref.backward_readout(
        w,
        inputs.dx0.view(p, n, -1),
        sv,
        amask,
        f["eps"],
        f["embed_groups"],
        f["rbf_count"],
        dgrad=dgrad,
    )


def _readout_bwd_run_six_term(f, w: dict, inputs: EmbeddingBwdInputs, amask: torch.Tensor):
    """The data gradient of the model's six_term readout: six_term as well (the op's backward), weight pieces reused."""

    def dgrad(g, wt):
        return SIX_TERM.dgrad(g.reshape(-1, g.shape[-1]), wt).reshape(*g.shape[:-1], wt.shape[1])

    return _readout_bwd_run(f, w, inputs, amask, dgrad=dgrad)


def _moments_bwd_native(f, arena, inputs, geom, w, d_moment, d_occ):
    """``dm_bwd`` into arena buffers: returns ``(d_nbr_disp (P, N, 1024, 3), dpos (P, N, 3))``."""
    p, n, m, g, nb = f["packs"], f["n"], f["rows"], f["embed_groups"], f["rbf_count"]
    gocc = arena.tensor("bw_gocc", torch.float32, (p, n, g, nb))
    gmom = arena.tensor("bw_gmom", torch.float32, (p, n, g, nb, 3))
    gocc.copy_(d_occ)
    gmom.copy_(d_moment)
    am32 = arena.tensor("bw_am32", torch.int32, (m,))
    am32.copy_(geom["amask"].view(-1))
    if f["slots"] == DM_SLOTS:
        disp, dist, col = geom["nbr_disp"], geom["nbr_dist"], geom["nbr_col"]
    else:
        c = f["slots"]
        disp = arena.tensor("bw_disp", torch.float32, (m, DM_SLOTS, 3))
        dist = arena.tensor("bw_dist", torch.float32, (m, DM_SLOTS))
        col = arena.tensor("bw_col", torch.int32, (m, DM_SLOTS))
        disp[:, :c].copy_(geom["nbr_disp"].view(m, c, 3))
        disp[:, c:].zero_()
        dist[:, :c].copy_(geom["nbr_dist"].view(m, c))
        dist[:, c:].fill_(2.0 * f["list_cutoff"])
        col[:, :c].copy_(geom["nbr_col"].view(m, c))
        col[:, c:].zero_()
        disp, dist, col = (
            disp.view(p, n, DM_SLOTS, 3),
            dist.view(p, n, DM_SLOTS),
            col.view(p, n, DM_SLOTS),
        )
    dnd = arena.tensor("bw_dnd", torch.float32, (p, n, DM_SLOTS, 3))
    dpos = arena.tensor("bw_dpos_dm", torch.float32, (p, n, 3))
    deparams = arena.tensor("bw_deparams", torch.float32, (p, DM_GROUPS, 3))
    registry_module("displacement_moments_backward", f["device"]).run(
        disp, dist, col, geom["pos"], am32.view(p, n), geom["sid"], w["rbf_centers"], w["rbf_widths"], w["env_params"],
        geom["group_mask"], float(f["list_cutoff"]), 1, 0, geom["tile_rowptr"], geom["tile_cols"], gocc, gmom, deparams,
        dnd, dpos,
    )  # fmt: skip
    return dnd, dpos


def _moments_bwd_reference(f, arena, inputs, geom, w, d_moment, d_occ):
    """The torch reference moments' backward by autograd: ``(d_nbr_disp (P, N, C, 3), dpos)`` (test scale)."""
    with torch.enable_grad():
        nd = geom["nbr_disp"].detach().clone().requires_grad_(True)
        pos = geom["pos"].detach().clone().requires_grad_(True)
        mom, occ = ref.moments_reference(
            nd, geom["nbr_dist"], pos, geom["amask"], geom["sid"].long(), w["rbf_centers"], w["rbf_widths"],
            w["env_params"], geom["group_mask"], float(f["list_cutoff"]),
        )  # fmt: skip
        d_nd, d_pos = torch.autograd.grad(
            (mom, occ), (nd, pos), (d_moment, d_occ), allow_unused=True
        )
    z = torch.zeros_like
    return (z(nd) if d_nd is None else d_nd), (z(pos) if d_pos is None else d_pos)


def _segsum_native(
    f, arena, geom, g_masked: torch.Tensor, live: torch.Tensor, out: torch.Tensor
) -> None:
    """``out[p N + j] = sum of g over the live slots whose column is j`` (sorted segmented sum, no atomics)."""
    p, n, m, c = f["packs"], f["n"], f["rows"], f["slots"]
    mc = (
        f["n_cols"] or m
    )  # the output (and dead-key) extent: the local columns of an owned-row call
    keys = arena.tensor("bw_keys", torch.int32, (p, n, c))
    keys_s = arena.tensor("bw_keys_s", torch.int32, (m * c,))
    perm = arena.tensor("bw_perm", torch.int64, (m * c,))
    poff = arena.tensor("bw_poff", torch.int32, (p, 1, 1))
    torch.arange(0, m, n, out=poff.view(p))
    torch.add(geom["nbr_col"], poff, out=keys)
    dead = arena.tensor("bw_dead", torch.bool, (p, n, c))
    torch.logical_not(live.view(p, n, c), out=dead)
    keys.masked_fill_(
        dead, mc
    )  # dead slots sort to the end (key = the column extent, left out of the sum)
    torch.sort(keys.view(-1), stable=True, out=(keys_s, perm))
    file_module("list_column_gradient/list_col_segsum.py").run(
        keys_s, perm, g_masked.view(m * c, 3), out
    )


def _segsum_reference(f, arena, geom, g_masked, live, out) -> None:
    p, n, m, c = f["packs"], f["n"], f["rows"], f["slots"]
    mc = f["n_cols"] or m
    keys = (
        geom["nbr_col"].long() + torch.arange(p, device=out.device).view(p, 1, 1) * n
    ).masked_fill(~live.view(p, n, c), mc)
    acc = torch.zeros(mc + 1, 3, dtype=torch.float32, device=out.device)
    acc.index_add_(0, keys.view(-1), g_masked.reshape(m * c, 3))
    out.copy_(acc[:mc])


BWD_IMPLS["readout_bwd"] += [
    StageImpl("readout_bwd", "six_term", _six_term_avail, _empty, _readout_bwd_run_six_term),
    StageImpl("readout_bwd", "torch", _always, _empty, _readout_bwd_run),
]
BWD_IMPLS["moments_bwd"] += [
    StageImpl(
        "moments_bwd", "native", _dm_bwd_avail, _moments_bwd_layout(True), _moments_bwd_native
    ),
    StageImpl(
        "moments_bwd", "reference", _always, _moments_bwd_layout(False), _moments_bwd_reference
    ),
]
BWD_IMPLS["col_segsum"] += [
    StageImpl("col_segsum", "native", _segsum_avail, _segsum_layout(True), _segsum_native),
    StageImpl("col_segsum", "reference", _always, _segsum_layout(False), _segsum_reference),
]


def embedding_bwd_plan(
    spec: ModelSpec,
    precision: PrecisionClass,
    arch: Arch | None,
    *,
    rows: int,
    packs: int = 1,
    samples: int = 1,
    slots: int,
    **options: Any,
) -> Plan:
    """Plan ``embedding_bwd``: (dx0, summed geometry cotangent, saved) -> dpos, per-sample virial.

    Args:
        spec: The model.
        precision: default or high_precision (the backward is the same fp32 readout dgrad + moment kernels in both).
        arch: Compute capability, ``None`` = no device.
        rows: Padded atoms ``M = P * N`` of the bucket.
        packs: ``P``.
        samples: ``S_max`` output slots.
        slots: List slot capacity ``C`` (multiple of 32; 8192 at module scope, the release pipeline refuses above
            ``contracts.RELEASE_MAX_SLOTS`` = 1024).
        **options: As :func:`embedding_fwd_plan`.
    """
    own, rest = _split_options(spec, dict(options))
    if own["embed_groups"] == DM_GROUPS and own["rbf_count"] == DM_NB and slots <= DM_SLOTS:
        _refuse_unchunked_extent(arch, rows, DM_SLOTS, "embedding_bwd")
    f = _facts(
        {**own, "want_saved": False},
        spec,
        rows,
        packs,
        samples,
        slots,
        own["device"],
    )
    f["precision"] = PrecisionClass(precision)

    def route(**extra):
        return route_plan(
            Bundle.EMBEDDING_BWD, spec, precision, arch, rows=rows, packs=packs, samples=samples, slots=slots,
            **{**rest, **extra},
        )  # fmt: skip

    if own["n_cols"]:
        if packs != 1 or own["n_cols"] < rows:
            raise BundleUnsupported(
                f"n_cols={own['n_cols']}: one pack and n_cols >= rows ({rows})", "n_cols"
            )
        # the FUSED_EMBEDDING backward row serves owned rows on the archs it is installed for (fused._reason; with long_range_via_list), the unfused route elsewhere
    plan = route()
    notes = list(plan.notes)
    chosen: dict[str, StageImpl] = {}
    require_native = bool(rest.get("require_native", False))
    for stage in ("readout_bwd", "moments_bwd", "col_segsum"):
        row, skipped = _pick(BWD_IMPLS, stage, f)
        if require_native and row.name == "reference":
            raise BundleUnsupported(skipped or f"{stage}: no native implementation", "native")
        chosen[stage] = row
        if skipped:
            notes.append(f"{stage}: {skipped}")
    stages = []
    for st in plan.stages:
        if st.internal is Internal.MOMENTS_BWD:
            nat = chosen["moments_bwd"].name == "native" and st.impl == "native"
            stages.append(
                _stage_plan(
                    plan,
                    st.internal,
                    "native" if nat else "reference",
                    st.reason or _reason(notes, "moments_bwd"),
                )
            )
        elif st.internal is Internal.COL_SEGSUM:
            nat = chosen["col_segsum"].name == "native" and st.impl == "native"
            stages.append(
                _stage_plan(
                    plan,
                    st.internal,
                    "native" if nat else "reference",
                    st.reason or _reason(notes, "col_segsum"),
                )
            )
        else:
            stages.append(st)
    for st in stages:
        if st.internal is Internal.MOMENTS_BWD and st.impl != "native":
            chosen["moments_bwd"] = BWD_IMPLS["moments_bwd"][-1]
        if st.internal is Internal.COL_SEGSUM and st.impl != "native":
            chosen["col_segsum"] = BWD_IMPLS["col_segsum"][-1]
    e2b, e2b_why = _pick_fused_embedding(BWD_IMPLS["fused_embedding_bwd"], f)
    if (
        f.get("fused_embedding_long_range_from_list") and e2b is None
    ):  # the unfused routes would sweep group 1 by plain distances (wrong for periodic cells): refuse at plan time
        raise ValueError(
            f"fused_embedding_long_range_from_list: the FUSED_EMBEDDING backward row cannot serve this call ({e2b_why})"
        )
    _refuse_unfused_bwd(e2b, e2b_why, f, arch)
    if (
        e2b is not None
    ):  # the fused backward replaces the readout dgrads, the moments backward and the column sum
        chosen = {"fused_embedding_bwd": e2b}
        notes.append(
            f"fused_embedding_bwd: {e2b.name} replaces readout_bwd + moments_bwd + col_segsum (+ layer 0's norm backward)"
        )
    else:
        if e2b_why:
            notes.append(f"fused_embedding_bwd: {e2b_why}")
        notes.append(
            "readout dgrad: torch fp32 (gemm_core trans_w v1); transient activations from the caching allocator"
        )
    ws: dict[str, int] = {}
    for row in chosen.values():
        for k, v in row.layout(f).items():
            ws[k] = max(ws.get(k, 0), v)
    opts = {k: v for k, v in own.items() if k != "device"}
    opts.update(impl={k: v.name for k, v in chosen.items()})
    if e2b is None and e2b_why is not None:
        opts["fused_embedding_miss"] = e2b_why.code
    return dataclasses.replace(
        plan, stages=tuple(stages), notes=tuple(notes), workspace=ws, options=opts
    )


FUSED_EMBEDDING_BWD_TORCH_GLUE = "fused_embedding_bwd_torch_glue"  # BundleUnsupported.code of the refused unfused single-GPU backward


def _refuse_unfused_bwd(e2b: StageImpl | None, why: str | None, f: dict, arch: Arch | None) -> None:
    """A NATIVE single-GPU backward plan (``arch`` given, a CUDA device, no owned rows) that misses the fused FUSED_EMBEDDING backward row is REFUSED at
        plan time (:class:`BundleUnsupported`, code ``fused_embedding_bwd_torch_glue``; the runtime maps it to ``RuntimeRefused``): the unfused chain of
        :func:`embedding_bwd_run` is torch glue (the fp32 readout dgrad, the live mask, the row / column sums, the virial), no torch fallback
    . Kept: a reference plan (``arch`` None) and CPU facts (the reference by construction), the explicit ``fused_embedding=False``
        opt-out (an oracle / A-B arm, as ``reference_readout`` on the forward) and the owned-row (``n_cols``) plans, whose
        callers route their own misses."""
    dev = f.get("device")
    if e2b is not None or arch is None or dev is None or torch.device(dev).type != "cuda":
        return
    if not f.get("fused_embedding", True) or f.get("n_cols"):
        return
    raise BundleUnsupported(
        f"embedding_bwd: the fused FUSED_EMBEDDING backward cannot serve this call ({why}) and the unfused backward is torch glue: no torch route "
        "inside a native plan",
        FUSED_EMBEDDING_BWD_TORCH_GLUE,
    )


def embedding_bwd_outputs(plan: Plan, device: torch.device | str) -> EmbeddingBwdOutputs:
    """Allocate the caller-owned outputs of ``embedding_bwd_run``."""
    return EmbeddingBwdOutputs(
        dpos=torch.zeros(
            (plan.max_packs, plan.rows_per_pack, 3), dtype=torch.float32, device=device
        ),
        virial=torch.zeros((plan.max_samples, 3, 3), dtype=torch.float32, device=device),
        dpos_col=torch.zeros((int(plan.options["n_cols"]), 3), dtype=torch.float32, device=device)
        if plan.options.get("n_cols")
        else None,
    )


def embedding_bwd_run(
    plan: Plan,
    inputs: EmbeddingBwdInputs,
    outs: EmbeddingBwdOutputs,
    weights: dict[str, torch.Tensor],
    arena: Arena,
) -> None:
    """Run ``embedding_bwd``: ``dpos = d(sum x0 . dx0 + <list cotangent>)/d pos`` and the per-sample virial.

    The geometry cotangent is the moments' own list gradient (``dm_bwd``) PLUS ``inputs.d_nbr_disp_acc`` (the layers' summed
    list cotangents; **the moments' part is accumulated into ``d_nbr_disp_acc`` in place**, so the buffer holds the total
    afterwards). With ``g`` the total over the LIVE slots (``nbr_dist < 2 r_c``; dead slots carry no gradient)::

        dpos_i   = sum_c g[i, c] - sum_{(i', c): col = i} g[i', c] + dpos_moments_direct_i + dpos_acc_i
        G_s      = sum_{i in s} ( sum_c disp[i, c] (x) g[i, c] + pos_i (x) (dpos_moments_direct_i + dpos_acc_i) )
        virial_s = (G_s + G_s^T) / 2

    which is the autograd strain cotangent of ``_get_displacement_and_cell`` (``pos' = pos (I + sym)``, ``cell' = cell (I + sym)``,
    r' = r (x) over every consumer; gate E-bwd-2): the list's displacement scales as a whole (``disp' = disp (I + sym)``), a
    direct position consumer through its position. Padding ids are dropped. The column sum is the deterministic sorted
    segmented sum; the virial's per-sample reduction accumulates in fp64.

    Args:
        plan: From :func:`embedding_bwd_plan`.
        inputs: ``dx0``, ``d_nbr_disp_acc``, the forward's saved state and geometry dict (``pos`` / ``sid`` / ``group_mask`` ride in it).
        outs: From :func:`embedding_bwd_outputs`.
        weights: The embedding pack.
        arena: ``embedding_arena(plan, device)``.
    """
    impl = plan.options["impl"]
    dev = inputs.dx0.device
    f = _plan_facts(plan, dev)
    row = {s: next(r for r in BWD_IMPLS[s] if r.name == impl[s]) for s in impl}
    if (
        "fused_embedding_bwd" in impl
    ):  # layer 0's norm backward + readout dgrads + moments backward + strain chain in one call
        row["fused_embedding_bwd"].run(f, arena, inputs, weights, outs)
        return
    geom = inputs.geom
    p, n, m, c, s = plan.max_packs, f["n"], f["rows"], f["slots"], plan.max_samples
    amask = geom["amask"]
    with _fp32_highest():
        d_moment, d_occ = row["readout_bwd"].run(f, weights, inputs, amask)
    if f.get("long_range_via_list"):
        dnd, dpos_dm = _moments_bwd_long_range_via_list(
            row["moments_bwd"].run, f, arena, inputs, geom, weights, d_moment, d_occ
        )
    else:
        dnd, dpos_dm = row["moments_bwd"].run(f, arena, inputs, geom, weights, d_moment, d_occ)
    acc = inputs.d_nbr_disp_acc
    acc.add_(dnd[:, :, :c])  # the moments' list gradient joins the layers' (live slots only below)
    live = arena.tensor("bw_live", torch.bool, (p, n, c))
    torch.lt(geom["nbr_dist"], 2.0 * f["list_cutoff"], out=live)
    gml = arena.tensor("bw_gml", torch.float32, (p, n, c, 3))
    torch.mul(acc, live.unsqueeze(-1), out=gml)
    mc = f["n_cols"] or m
    colsum = arena.tensor("bw_colsum", torch.float32, (mc, 3))
    row["col_segsum"].run(f, arena, geom, gml, live, colsum)
    rowsum = arena.tensor("bw_rowsum", torch.float32, (m, 3))
    torch.sum(gml.view(m, c, 3), dim=1, out=rowsum)
    dpos = outs.dpos.view(m, 3)
    direct = dpos_dm.view(m, 3)
    if inputs.dpos_acc is not None:
        direct = torch.add(
            direct,
            inputs.dpos_acc.view(m, 3),
            out=arena.tensor("bw_dpos_dm", torch.float32, (m, 3)),
        )
    torch.add(direct, rowsum, out=dpos)
    if f[
        "n_cols"
    ]:  # owned-row call: the column part is a separate, column-sized output (reverse-exchanged by the caller)
        outs.dpos_col.copy_(colsum).neg_()
    else:
        dpos.sub_(colsum)
    # ---- virial: per-atom G_i, symmetrised, reduced per sample by id (fp64)
    vi = arena.tensor("bw_vi", torch.float32, (m, 3, 3))
    pos = geom["pos"].view(m, 3)
    with _fp32_highest():
        torch.bmm(geom["nbr_disp"].view(m, c, 3).transpose(1, 2), gml.view(m, c, 3), out=vi)
    tmp = arena.tensor("bw_tmp9", torch.float32, (m, 3, 3))
    torch.mul(pos.view(m, 3, 1), direct.view(m, 1, 3), out=tmp)
    vi.add_(tmp)
    vsym = arena.tensor("bw_vsym", torch.float32, (m, 3, 3))
    torch.add(vi, vi.transpose(1, 2), out=vsym)
    vsym.mul_(0.5)
    vd = arena.tensor("bw_vd", torch.float64, (m, 9))
    vd.copy_(vsym.view(m, 9))
    oidx = arena.tensor("bw_oidx", torch.int64, (m,))
    neg = arena.tensor("bw_neg", torch.bool, (m,))
    oidx.copy_(geom["sid"].view(-1))
    torch.lt(oidx, 0, out=neg)
    oidx.masked_fill_(neg, s)  # padding ids (and nothing else) go to the dump row
    torch.clamp(oidx, max=s, out=oidx)
    vacc = arena.tensor("bw_vacc", torch.float64, (s + 1, 9))
    vacc.zero_()
    vacc.index_add_(0, oidx, vd)
    outs.virial.copy_(vacc[:s].view(s, 3, 3))


#  ``fused.py``): first in line, fall back to the rows above
_fused_embedding.register(FWD_IMPLS, BWD_IMPLS, StageImpl)
