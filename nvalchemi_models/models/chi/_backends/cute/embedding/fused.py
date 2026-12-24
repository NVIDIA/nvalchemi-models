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

"""The fused FUSED_EMBEDDING rows of the embedding bundles.

Two stage-table rows (``embedding.FWD_IMPLS["fused_embedding"]`` / ``embedding.BWD_IMPLS["fused_embedding_bwd"]``, see :func:`register`):

* ``fused_embedding`` forward (bundle ``embedding_forward``): everything after the image list in ONE ``run(...)``: the two-group moments, the
  six_term readout (own tcgen05 GEMMs, no torch / cuBLAS / vendored-GEMM call), the atomic / charge / spin / dataset embeddings,
  ``x0`` and layer 0's input norm ``xn0`` (``high_precision`` = the precision class: ``xn0`` bf16 or fp32) and the saved state
  (``occ``, ``h_pre``, ``p2_pre``, ``node_pre``). REPLACES the ``moments`` + ``readout`` stages (``geom_prep`` stays).
* ``fused_embedding_bwd`` backward (bundle ``embedding_backward``): layer 0's input-norm backward, the readout dgrads, the moments backward, the
  list's column scatter and the per-sample strain chain in ONE ``run(...)``: ``dpos`` and the per-sample ``virial``.
  REPLACES ``readout_bwd`` + ``moments_bwd`` + ``col_segsum`` and the pipeline's ``norm0_bwd`` stage (the bundle's input is
  the layers' ``dx`` residual cotangent PLUS ``dxn0``, the norm cotangent; :attr:`EmbeddingBwdInputs.dxn0`).

Selection (host facts only; anything outside falls back to the unchanged route, the reason lands in ``Plan.notes``): a CUDA
sm100 device with the DSL; ``fused_embedding`` option not False; G = 2 groups, NB = 128 Gaussians, HD = 512; ``D`` a multiple of 128 in
[256, 4096]; ``M`` a multiple of 16 in [16, 131072] with ``N = M / P`` a multiple of 16; list capacity ``C`` a multiple of 32 in
[32, 1024]; ``S`` <= 2**24; ``num_elements >= 110``; dense cutoff <= 30 A. Both precision classes. The small P = S = 1 fast
paths (``emb_small*``) take precedence where they are selected.

The kernels write EVERY output of both classes on every call (the entry pins ``ec = 1``): the other class's ``xn0`` and the
saved state of a class that does not keep it go to arena scratch.

Not in the bundles' contract and handled here: the dataset-embedding table (``w_ds (ND, D)`` = ``dataset_embedding.weight``
gathered by ``dataset_to_group``, a per-call arena gather), int32 / int64 / bool dtypes of the batch tensors (arena
conversions), padding ``Z`` forced to 0, the workspaces the kernels cache per shape class in torch tensors (pinned here so a
CUDA graph never outlives them). Imports only torch and ``nvalchemi_models.models.chi._cute``.
"""

from __future__ import annotations

import threading
import weakref
from types import ModuleType

import torch

from nvalchemi_models.models.chi._backends.cute.planning.arena import Arena
from nvalchemi_models.models.chi._backends.cute.planning.contracts import _stage
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    ARCH_SM80,
    ARCH_SM90,
    ARCH_SM100A,
    ARCH_SM103A,
    Internal,
    device_arch,
    native_ok,
)
from nvalchemi_models.models.chi._kernels._layout import resolve_kernel_dir
from nvalchemi_models.models.chi._kernels._loading import import_bundle
from nvalchemi_models.models.chi._kernels._operations import (  # noqa: F401 -- BUNDLES: re-exported (tests)
    BUNDLES,
    cute_available,
)

__all__ = [
    "BWD_BUNDLE",
    "FWD_BUNDLE",
    "FUSED_EMBEDDING_FWD_ARGS",
    "FUSED_EMBEDDING_BWD_ARGS",
    "bwd_available",
    "bwd_layout",
    "bwd_run",
    "fwd_available",
    "fwd_layout",
    "fwd_run",
    "invalidate_weight_caches",
    "register",
]

_LAZY_SIBLINGS = {
    "embedding_backward": (
        "direct",
        "owned_mode",  # sm90 / sm80: the owned-row entry, imported by kernel.run at call time (it imports own_readout / owned_queue / fold_pruned)
    )
}  # imported inside functions at call time by the r2b backends (bare names, the directory is off sys.path then)
FWD_BUNDLE = "embedding_forward"
BWD_BUNDLE = "embedding_backward"
G, NB, HD, ZMAX = (
    2,
    128,
    512,
    110,
)  # the compiled group count, Gaussians per group, readout hidden; atomic-table rows

# the run(...) signatures of the two bundles (the problem contracts; test_fused_embedding.py reads the
# vendored sources and compares)
FUSED_EMBEDDING_FWD_ARGS = (
    "nbr_disp", "nbr_dist", "pos", "amask", "sid", "Z", "group_mask", "tile_rowptr", "tile_cols", "charge", "spin",
    "dataset_id", "w_atom", "g_atom", "w_mom0", "w_occ0", "w_mom1", "w_occ1", "w_post1", "b_post1", "w_post2", "g_disp",
    "w_node", "g_node", "w_charge", "b_charge", "g_charge", "w_spin", "b_spin", "g_spin", "w_cs", "g_cs", "w_ds",
    "rbf_centers", "rbf_widths", "env_params", "g_in0", "eps", "list_cutoff", "hp", "x0", "xn0_default", "xn0_hp", "occ",
    "h_pre", "p2_pre", "node_pre",
)  # fmt: skip
FUSED_EMBEDDING_BWD_ARGS = (
    "dx0", "dxn0", "d_nbr_disp", "dpos_acc", "x0", "occ", "h_pre", "p2_pre", "node_pre", "pos", "cell", "amask", "sid",
    "group_mask", "nbr_disp", "nbr_dist", "nbr_col", "tile_rowptr", "tile_cols", "w_mom0", "w_occ0", "w_mom1", "w_occ1",
    "w_post1", "w_post2", "g_disp", "w_node", "g_node", "g_in0", "rbf_centers", "rbf_widths", "env_params", "eps",
    "list_cutoff", "dpos", "virial", "forces", "stress",
)  # fmt: skip

# weights-pack key of each weight argument
_FWD_W = {
    "w_atom": "atomic_embedding.weight", "g_atom": "atomic_norm.weight",
    "w_mom0": "disp_basis.moment_linears.0.weight", "w_occ0": "disp_basis.occ_linears.0.weight",
    "w_mom1": "disp_basis.moment_linears.1.weight", "w_occ1": "disp_basis.occ_linears.1.weight",
    "w_post1": "disp_basis.post.0.weight", "b_post1": "disp_basis.post.0.bias", "w_post2": "disp_basis.post.2.weight",
    "g_disp": "disp_norm.weight", "w_node": "node_linear.0.weight", "g_node": "node_linear_norm.weight",
    "w_charge": "charge_embedding.weight", "b_charge": "charge_embedding.bias", "g_charge": "charge_norm.weight",
    "w_spin": "spin_embedding.weight", "b_spin": "spin_embedding.bias", "g_spin": "spin_norm.weight",
    "w_cs": "charge_spin_linear.0.weight", "g_cs": "charge_spin_norm.weight", "rbf_centers": "rbf_centers",
    "rbf_widths": "rbf_widths", "env_params": "env_params", "g_in0": "input_norm.weight",
}  # fmt: skip
_BWD_W = {
    k: v for k, v in _FWD_W.items()
    if k in {"w_mom0", "w_occ0", "w_mom1", "w_occ1", "w_post1", "w_post2", "g_disp", "w_node", "g_node", "g_in0",
             "rbf_centers", "rbf_widths", "env_params"}
}  # fmt: skip

_LOCK = threading.RLock()
_MODS: dict[str, ModuleType] = {}


# ---------------------------------------------------------------------------------------------------------- loading
def bundle_module(name: str) -> ModuleType:
    """The entry module of ``_kernels/<arch>/<op>/kernel`` (siblings isolated), loaded once per process."""
    with _LOCK:
        mod = _MODS.get(name)
        if mod is None:
            if not cute_available():
                raise RuntimeError(f"{name}: the CuTe DSL does not import")
            kdir, extras = resolve_kernel_dir(name)  # <arch>/<op>/ (+ common/<op>/)
            lazy = tuple(
                x
                for x in _LAZY_SIBLINGS.get(name, ())
                if any((d / f"{x}.py").is_file() for d in (kdir, *extras))
            )
            mod = _MODS[name] = import_bundle(name, lazy_siblings=lazy)
            if not callable(getattr(mod, "run", None)):
                raise RuntimeError(f"{name}: the entry has no run(...)")
        return mod


# The FUSED_EMBEDDING bundles hold their device workspaces themselves: row buffers are views of one grow-only
# power-of-two buffer per (name, device) shared by every shape (the module's ``_ARENA``), weight-derived buffers one bounded entry
# per weight set, and whatever growth / eviction / invalidation displaces goes to the module's ``_retired`` list, which
# ``bundle_state`` frees only when no counted CUDA graph is live. A session therefore pins nothing per shape any more: before, every
# call pinned every cached per-shape workspace into the session arena's keepalive, which the runtime's session budget did not see
# (the unbounded growth of a long multi-size evaluation).


# the bundles' weight-derived caches: keyed on (id, ``_version``) of every weight input, so a ``copy_`` / in-place op (version bump) or new tensors
# are picked up on the next host-side call; a RAW write that bypasses the version counter (``.data`` / a foreign pointer write / an external
# framework writing the storage) is NOT seen: call :func:`invalidate_weight_caches` after it (embedding_backward README "Weight caches")
_WEIGHT_CACHES = (
    "_WPC",
    "_LONG_RANGE_CUT",
    "_WEIGHT_PLANES",
    "_MODEL_STATE",
    "_PRUNED",
    "_WPL",
    "_WS",
    "_WEIGHTS",
)


def weight_cache_modules():
    """Every module of the loaded FUSED_EMBEDDING bundles that can hold a weight-derived cache: the entry, its siblings, and the per-arch kernel modules an
    ``arch_entry`` loads on first run (kept only in its ``_ENTRY = {cc: (module, fn)}``)."""
    for mod in list(_MODS.values()):
        yield mod
        yield from getattr(mod, "_chi_bundle_siblings", {}).values()
        for entry in list(getattr(mod, "_ENTRY", {}).values()):
            yield entry[0]


def invalidate_weight_caches() -> int:
    """Drop every weight-derived cache entry of the loaded FUSED_EMBEDDING bundles (all arch entries and siblings): the next host-side call re-prepares from the
    current weights. A CUDA graph captured before keeps replaying the old preparation: re-capture after this (the release runtime does it on a new
    structure / session). Returns the number of entries dropped. Host only."""
    n = 0
    with _LOCK:
        for m in weight_cache_modules():
            retired = getattr(m, "_retired", None)
            for name in _WEIGHT_CACHES:
                d = getattr(m, name, None)
                if isinstance(d, dict):
                    n += len(d)
                    if isinstance(
                        retired, list
                    ):  # a captured graph may still read them: bundle_state frees them at no live graph
                        retired.extend(d.values())
                    d.clear()
    return n


# ---------------------------------------------------------------------------------------------------------- selection
class OutOfGatedRange(str):
    """The ``why not`` text of an FUSED_EMBEDDING shape / range gate miss (the call is outside the shapes the fused kernels were compiled and validated for).
    The plan builders record the code ``out_of_gated_range`` from this type (``Plan.options['fused_embedding_miss']``); the route report classifies on the code,
    never on the text."""


def _reason(f: dict, internal: Internal) -> str | None:
    """Why the FUSED_EMBEDDING kernel of ``internal`` (``FUSED_EMBEDDING_EMBED_FWD`` / ``FUSED_EMBEDDING_EMBED_BWD``) cannot serve this call (None = it can). The registry row of
    ``(internal, arch)`` decides availability and the shape scope (rows, rows per pack): no device test in this module; the checks below are the
    kernels' own compile-time limits (G / NB / HD, D, slots, samples, tables)."""
    if not f.get("fused_embedding", True):
        return "disabled (plan option fused_embedding=False)"
    dev = f["device"]
    if dev is None:
        return "no device given to the plan"
    if not native_ok(internal, dev):
        return f"no native kernels for {dev}"
    arch = device_arch(torch.device(dev))
    st = _stage(
        internal,
        arch,
        {"rows": f["rows"], "packs": f["packs"], "samples": f["samples"], "pack_rows": f["n"]},
    )
    if st.impl != "native":
        return st.reason
    if (f["embed_groups"], f["rbf_count"], f["readout_hidden"]) != (G, NB, HD):
        return OutOfGatedRange(
            f"compiled for G={G}, NB={NB}, HD={HD} (got {f['embed_groups']}, {f['rbf_count']}, {f['readout_hidden']})"
        )
    d, m, n, c = f["d"], f["rows"], f["n"], f["slots"]
    if not (256 <= d <= 4096 and d % 128 == 0):
        return OutOfGatedRange(f"D={d} outside the multiples of 128 in [256, 4096]")
    if not (16 <= m <= 131072 and m % 16 == 0 and n % 16 == 0):
        return OutOfGatedRange(f"rows={m} / N={n} outside the multiples of 16 in [16, 131072]")
    if not (32 <= c <= 1024 and c % 32 == 0):
        return OutOfGatedRange(f"slots={c} outside the multiples of 32 in [32, 1024]")
    if f["samples"] > 1 << 24:
        return OutOfGatedRange(f"samples={f['samples']} > 2**24")
    if f["spec"].num_elements < ZMAX:
        return OutOfGatedRange(
            f"num_elements={f['spec'].num_elements} < {ZMAX} (the kernel reads the first {ZMAX} rows of the table)"
        )
    if f["dense_cutoff"] > 30.0:
        return OutOfGatedRange(f"dense cutoff {f['dense_cutoff']} A > 30 A")
    if f.get("fused_embedding_long_range_from_list") and arch not in (
        ARCH_SM100A,
        ARCH_SM103A,
        ARCH_SM90,
        ARCH_SM80,
    ):
        return OutOfGatedRange(f"wide-group-over-the-list mode is not ported to {arch}")
    if (
        f.get("fused_embedding_long_range_from_list")
        and internal == Internal.FUSED_EMBEDDING_EMBED_BWD
        and not (f["packs"] == 1 and m > 16)
    ):
        return OutOfGatedRange(
            f"wide-from-list backward needs P=1 and M > 16 (got P={f['packs']}, M={m})"
        )
    nc = int(f.get("n_cols") or 0)
    # the M-row kernels sweep the wide group by its square geometry, not the list
    if f.get("long_range_via_list") and not nc:
        return "long_range_via_list: the M-row FUSED_EMBEDDING rows take the square group-1 geometry (use fused_embedding_long_range_from_list)"
    # owned-row backward (graph parallelism): both groups over the image list, exact while every group past 0 is dead or inside the list
    # cutoff (the caller's shortcut admission, signalled by long_range_via_list)
    if nc and internal == Internal.FUSED_EMBEDDING_EMBED_BWD:
        if arch not in (ARCH_SM100A, ARCH_SM103A, ARCH_SM90, ARCH_SM80):
            return OutOfGatedRange(f"owned-row backward (n_cols) is not installed on {arch}")
        if not f.get("long_range_via_list"):
            return "owned-row backward sums every group over the image list: plan it with long_range_via_list"
        if (
            f.get("fused_embedding_long_range_from_list")
            or f["packs"] != 1
            or nc < m
            or 3 * nc > 2**31 - 1
        ):
            return OutOfGatedRange(
                f"owned-row backward needs P=1, rows <= n_cols, 3 n_cols < 2**31 (got P={f['packs']}, M={m}, NC={nc})"
            )
    return None


def fwd_available(f: dict) -> str | None:
    return _reason(f, Internal.FUSED_EMBEDDING_EMBED_FWD)


def bwd_available(f: dict) -> str | None:
    return _reason(f, Internal.FUSED_EMBEDDING_EMBED_BWD)


# ---------------------------------------------------------------------------------------------------------- helpers
def _w(w: dict[str, torch.Tensor], keys: dict[str, str]) -> dict[str, torch.Tensor]:
    out = {}
    for arg, key in keys.items():
        t = w[key]
        if t.dtype != torch.float32 or not t.is_contiguous():
            raise ValueError(
                f"FUSED_EMBEDDING weights: {key!r} must be contiguous fp32, got {t.dtype} {tuple(t.shape)}"
            )
        out[arg] = t
    return out


def _as(arena: Arena, name: str, t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``t`` itself when it already is a contiguous ``dtype`` tensor, else a converted copy in the arena slice ``name``."""
    if t.dtype == dtype and t.is_contiguous():
        return t
    out = arena.tensor(name, dtype, tuple(t.shape))
    out.copy_(t)
    return out


def _cs_row(s: int) -> int:
    """Floats of one charge / spin row of ``fused_embedding_cs32``: ``s`` rounded up to 4, so the spin row starts on a 16-byte boundary (an odd
    ``s`` put it 4 bytes off, which the sm80 kernel's 16-byte pointer declaration refuses at compile time)."""
    return -(-int(s) // 4) * 4


def _as_into(t: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
    """``t`` itself when it is a contiguous fp32 tensor, else its fp32 copy in ``scratch``."""
    if t.dtype == torch.float32 and t.is_contiguous():
        return t
    scratch.copy_(t)
    return scratch


def _nd(f: dict) -> int:
    return max(int(f["spec"].num_datasets), 1)


# One entry per live weight set: key -> (weakref to the embedding table, weakref to the group map, their versions, the gathered rows).
# The rows tensor is OWNED here and is what a captured CUDA graph points into, so it is never freed or replaced while its weights
# live (clearing the dict at a second model's first call would let the first model's graph replay reused memory). A newer
# version of the same weights re-gathers INTO the same rows buffer (``copy_``), so a captured graph sees the update; an entry goes
# when its weights are freed (the weakref dies) or when its address is reused by another tensor.
_DS_ROWS: dict = {}


def _drop_dead_dataset_rows() -> None:
    for k in [k for k, e in _DS_ROWS.items() if e[0] is not None and e[0]() is None]:
        del _DS_ROWS[k]


def _dataset_rows(w: dict, nd: int, d: int, device) -> torch.Tensor:
    """The embedding row of each dataset id (grouped datasets share a row): a pure function of the WEIGHTS, so it is gathered once per weight
    set (keyed by the tensors' storage; a new version re-gathers in place) instead of one ``index_select`` per call; zeros when the model has
    no per-dataset embedding. The first call must not be inside a CUDA-graph capture (the pipeline warms up eagerly first). Any number of
    weight sets may be live in one process (two models, two exports): their rows never alias or free each other."""
    emb = w.get("dataset_embedding.weight")
    if emb is None:
        key = ("zeros", nd, d, device)
        hit = _DS_ROWS.get(key)
        if hit is None:
            hit = _DS_ROWS[key] = (
                None,
                None,
                0,
                0,
                torch.zeros((nd, d), dtype=torch.float32, device=device),
            )
        return hit[4]
    to_row = w["dataset_to_group"]
    if to_row.shape[0] > nd:
        raise ValueError(
            f"FUSED_EMBEDDING forward: dataset_to_group has {to_row.shape[0]} entries, the plan reserved {nd} (spec.num_datasets)"
        )
    key = (emb.data_ptr(), tuple(emb.shape), to_row.data_ptr(), tuple(to_row.shape), device)
    hit = _DS_ROWS.get(key)
    if hit is not None and (hit[0]() is not emb or hit[1]() is not to_row):
        hit = (
            None  # the address was reused by another tensor (the old weights are gone): a new entry
        )
    if hit is None:
        _drop_dead_dataset_rows()
        hit = _DS_ROWS[key] = (
            weakref.ref(emb),
            weakref.ref(to_row),
            emb._version,
            to_row._version,
            torch.index_select(emb, 0, to_row),
        )
    elif hit[2] != emb._version or hit[3] != to_row._version:
        hit[4].copy_(
            torch.index_select(emb, 0, to_row)
        )  # in place: a captured graph keeps pointing at these rows
        hit = _DS_ROWS[key] = (hit[0], hit[1], emb._version, to_row._version, hit[4])
    return hit[4]


# ---------------------------------------------------------------------------------------------------------- forward
def fwd_layout(f: dict) -> dict[str, int]:
    m, d, s = f["rows"], f["d"], f["samples"]
    r = {
        "fused_embedding_am32": m * 4, "fused_embedding_z": m * 8, "fused_embedding_cs32": 2 * _cs_row(s) * 4, "fused_embedding_ds32": s * 4,
    }  # fmt: skip
    if f["precision_is_high_precision"]:
        r["fused_embedding_xn"] = m * d * 2  # the kernels write both classes' xn0
    else:
        r["fused_embedding_xn_high_precision"] = m * d * 4
    if not f["want_saved"]:  # the kernels write the saved state on every call
        nb, hd = f["rbf_count"], f["readout_hidden"]
        r.update(
            fused_embedding_occ=m * G * nb * 4,
            fused_embedding_hpre=m * 2 * hd * 4,
            fused_embedding_p2=m * d * 4,
            fused_embedding_np=m * d * 4,
        )
    return r


def _kernel_class(high_precision: bool, saved) -> int:
    """The kernels' ``high_precision`` argument: 1 = high-precision class (``xn0`` fp32 + the saved state), 0 = default class without a backward
    (``xn0`` bf16, no saved state), 2 = default class WITH the saved state (a gradient step of the default class: ``xn0`` bf16 AND
    ``occ`` / ``h_pre`` / ``p2_pre`` / ``node_pre``, which the backward reads). The class-aware stores skip what a call's mode does not
    need, so the mode must say what the caller keeps."""
    if high_precision:
        return 1
    return 2 if saved is not None else 0


def fwd_run(f, arena: Arena, inputs, w: dict, outs) -> None:
    """The FUSED_EMBEDDING forward: writes ``outs.x0`` / ``outs.xn0`` / ``outs.saved`` (``outs.geom`` is filled by ``geom_prep``)."""
    p, n, m, d, s = f["packs"], f["n"], f["rows"], f["d"], f["samples"]
    geom = outs.geom
    glue = (
        f.get("glue") or {}
    )  # written by the geometry node (geom.atoms): no cast / mask / dataset-id torch ops here
    if "am32" in glue:
        am32 = glue["am32"].view(p, n)
    else:
        am32 = arena.tensor("fused_embedding_am32", torch.int32, (p, n))
        am32.copy_(geom["amask"])
    if "zmask" in glue:
        z = glue["zmask"]
    else:
        z = arena.tensor("fused_embedding_z", torch.int64, (p, n))
        torch.mul(
            inputs.atomic_numbers, geom["amask"], out=z
        )  # padding Z = 0 (the kernel reads w_atom[Z])
    cs = arena.tensor("fused_embedding_cs32", torch.float32, (2, _cs_row(s)))
    charge, spin = _as_into(inputs.charge, cs[0, :s]), _as_into(inputs.spin, cs[1, :s])
    dsid = (
        glue["ds32"]
        if "ds32" in glue
        else _as(arena, "fused_embedding_ds32", inputs.dataset_id, torch.int32)
    )
    nd = _nd(f)
    w_ds = _dataset_rows(w, nd, d, geom["amask"].device)
    high_precision = f["precision_is_high_precision"]
    saved = outs.saved
    if high_precision:
        xn_default, xn_high_precision = (
            arena.tensor("fused_embedding_xn", torch.bfloat16, (m, d)),
            outs.xn0,
        )
    else:
        xn_default, xn_high_precision = (
            outs.xn0,
            arena.tensor("fused_embedding_xn_high_precision", torch.float32, (m, d)),
        )
    if saved is not None:
        occ, h_pre, p2_pre, node_pre = saved.occ, saved.h_pre, saved.p2_pre, saved.node_pre
    else:
        nb, hd = f["rbf_count"], f["readout_hidden"]
        occ = arena.tensor("fused_embedding_occ", torch.float32, (p, n, G, nb))
        h_pre = arena.tensor("fused_embedding_hpre", torch.float32, (m, 2 * hd))
        p2_pre = arena.tensor("fused_embedding_p2", torch.float32, (m, d))
        node_pre = arena.tensor("fused_embedding_np", torch.float32, (m, d))
    ws = _w(w, _FWD_W)
    args = {
        "nbr_disp": geom["nbr_disp"], "nbr_dist": geom["nbr_dist"], "pos": geom["pos"], "amask": am32, "sid": geom["sid"],
        "Z": z, "group_mask": geom["group_mask"], "tile_rowptr": geom["tile_rowptr"], "tile_cols": geom["tile_cols"],
        "charge": charge, "spin": spin, "dataset_id": dsid, **ws, "w_ds": w_ds, "eps": float(f["eps"]),
        "list_cutoff": float(f["list_cutoff"]), "hp": _kernel_class(high_precision, saved), "x0": outs.x0, "xn0_default": xn_default, "xn0_hp": xn_high_precision,
        "occ": occ, "h_pre": h_pre, "p2_pre": p2_pre, "node_pre": node_pre,
    }  # fmt: skip
    for k, v in args.items():
        if torch.is_tensor(v) and not v.is_contiguous():
            raise ValueError(
                f"FUSED_EMBEDDING forward: argument {k!r} must be contiguous {tuple(v.shape)} {v.stride()}"
            )
    mod = bundle_module(FWD_BUNDLE)
    kw = {"long_range_from_list": True} if f.get("fused_embedding_long_range_from_list") else {}
    mod.run(*(args[k] for k in FUSED_EMBEDDING_FWD_ARGS), **kw)


# ---------------------------------------------------------------------------------------------------------- backward
def bwd_layout(f: dict) -> dict[str, int]:
    m = f["rows"]
    r = {
        "e2b_am32": m * 4,
        "e2b_forces": m * 3 * 4,
        "e2b_stress": f["samples"] * 6 * 4,
    }  # scratch for the folded finish when the caller passes none
    if f.get(
        "fused_embedding_zero_dxn0"
    ):  # a caller that folded layer 0's input-norm backward into dx0 itself (standalone use)
        r["e2b_dn0"] = m * f["d"] * 4
    if f.get("fused_embedding_zero_dpos_acc"):
        r["e2b_pacc"] = m * 3 * 4
    return r


def bwd_run(f, arena: Arena, inputs, w: dict, outs) -> None:
    """The FUSED_EMBEDDING backward: writes ``outs.dpos`` / ``outs.virial`` and, folded into the bundle's tail kernels, the release step's finish
    (``outs.forces = -dpos``, ``outs.stress`` = Voigt ``virial / |det cell|``, 0 for a singular cell; arena scratch when ``outs`` has none). Needs ``inputs.x0``, ``inputs.cell`` and the saved state;
    ``inputs.dxn0`` (the layer-0 input-norm cotangent; ``None`` needs the ``fused_embedding_zero_dxn0`` plan option = zeros)."""
    p, n, m, d = f["packs"], f["n"], f["rows"], f["d"]
    if inputs.x0 is None or inputs.cell is None:
        raise ValueError("FUSED_EMBEDDING backward needs EmbeddingBwdInputs.x0 and .cell")
    geom, sv = inputs.geom, inputs.saved
    if inputs.am32 is not None:  # the forward's glue-written int32 mask: no cast copy
        am32 = inputs.am32.view(p, n)
    else:
        am32 = arena.tensor("e2b_am32", torch.int32, (p, n))
        am32.copy_(geom["amask"])
    dxn0 = inputs.dxn0
    if dxn0 is None:
        if not f.get("fused_embedding_zero_dxn0"):
            raise ValueError(
                "FUSED_EMBEDDING backward: EmbeddingBwdInputs.dxn0 is required (or plan with fused_embedding_zero_dxn0=True for zeros)"
            )
        dxn0 = arena.tensor("e2b_dn0", torch.float32, (m, d))
        dxn0.zero_()
    pacc = inputs.dpos_acc
    if pacc is None:
        if not f.get("fused_embedding_zero_dpos_acc"):
            raise ValueError(
                "FUSED_EMBEDDING backward: EmbeddingBwdInputs.dpos_acc is required (or plan with fused_embedding_zero_dpos_acc=True)"
            )
        pacc = arena.tensor("e2b_pacc", torch.float32, (p, n, 3))
        pacc.zero_()
    args = {
        "dx0": inputs.dx0, "dxn0": dxn0, "d_nbr_disp": inputs.d_nbr_disp_acc, "dpos_acc": pacc, "x0": inputs.x0,
        "occ": sv.occ, "h_pre": sv.h_pre, "p2_pre": sv.p2_pre, "node_pre": sv.node_pre, "pos": geom["pos"],
        "cell": inputs.cell, "amask": am32, "sid": geom["sid"], "group_mask": geom["group_mask"],
        "nbr_disp": geom["nbr_disp"], "nbr_dist": geom["nbr_dist"], "nbr_col": geom["nbr_col"],
        "tile_rowptr": geom["tile_rowptr"], "tile_cols": geom["tile_cols"], **_w(w, _BWD_W), "eps": float(f["eps"]),
        "list_cutoff": float(f["list_cutoff"]), "dpos": outs.dpos, "virial": outs.virial,
        "forces": outs.forces if outs.forces is not None else arena.tensor("e2b_forces", torch.float32, (p, n, 3)),
        "stress": outs.stress if outs.stress is not None else arena.tensor("e2b_stress", torch.float32, (f["samples"], 6)),
    }  # fmt: skip
    for k, v in args.items():
        if torch.is_tensor(v) and (
            not v.is_contiguous() or (v.dtype != torch.float32 and k in _F32_ARGS)
        ):
            raise ValueError(
                f"FUSED_EMBEDDING backward: argument {k!r} must be contiguous fp32, got {v.dtype} {tuple(v.shape)}"
            )
    mod = bundle_module(BWD_BUNDLE)
    kw = {"long_range_from_list": True} if f.get("fused_embedding_long_range_from_list") else {}
    if f.get("n_cols"):  # owned rows: -colsum to dpos_col (NC, 3), dpos = direct + row sum
        kw = {"dpos_col": outs.dpos_col}
    mod.run(*(args[k] for k in FUSED_EMBEDDING_BWD_ARGS), **kw)


_F32_ARGS = frozenset(
    {"dx0", "dxn0", "d_nbr_disp", "dpos_acc", "x0", "occ", "h_pre", "p2_pre", "node_pre", "pos", "cell", "group_mask",
     "nbr_disp", "nbr_dist", "dpos", "virial", "forces", "stress"}
)  # fmt: skip


# ---------------------------------------------------------------------------------------------------------- registration
def register(fwd_table: dict, bwd_table: dict, stage_impl: type) -> None:
    """Put the two rows in front of their stages (``embedding.register_impl`` semantics: first available row wins)."""
    fwd_table.setdefault("fused_embedding", []).insert(
        0,
        stage_impl("fused_embedding", "fused_embedding_fused", fwd_available, fwd_layout, fwd_run),
    )
    bwd_table.setdefault("fused_embedding_bwd", []).insert(
        0,
        stage_impl(
            "fused_embedding_bwd", "fused_embedding_fused", bwd_available, bwd_layout, bwd_run
        ),
    )
