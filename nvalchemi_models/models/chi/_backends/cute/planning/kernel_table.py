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

"""The release registry: ``(internal, arch) -> InternalSpec`` and ``internal -> bundles``.

The release bundles (``contracts.Bundle``) are hand-wired DAGs of *internals* (section 2c / 7: nine core internals plus
optional fast paths). Each internal has one implementation per architecture behind one contract; an ``(internal, arch)``
pair with no native kernel runs its torch reference and reports it in the ``Plan`` (section 3). This module is DATA plus
two predicates: it imports nothing heavy, loads no kernel, and does not touch the global ``cute_kernels.registry``.

Every row names where the implementation lives (``bundle_dirs`` under ``_kernels/`` and the wrapper ``module``,
relative to ``nvalchemi_models.models.chi._cute``).
"""

from __future__ import annotations

import importlib.util
import re
import sys
import threading
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import ModuleType

import torch

from nvalchemi_models.models.chi._kernels._layout import (
    KERNELS_ROOT,
    op_present,
    resolve_bundle_file,
)
from nvalchemi_models.models.chi._kernels._operations import (
    BUNDLES,
    CUTE_SPECS,
    _load_cute,
    cute_available,
    require_bundle_arch,
)

# Kernel loading for the release wrappers.
#
# Two kinds of kernel code are reached here, both gated by the RELEASE registry's ``(internal, arch)`` table
# (``registry.kernel_usable``) instead of the global ``cute_kernels.registry`` capability constant:
#
# * registry bundles (``list_images``, ``dm_fwd``, ``dm_bwd``): the entry module of the bundle, imported once through
#   the global loader's private importer (it isolates the bundle's sibling files);
# * file-loaded bundles (``cell_geometry``, ``tile_csr``, ``list_col_segsum``): one module object per file.
#
# Modules are cached per process. Nothing here launches a kernel.


_LOCK = threading.RLock()
_MODS: dict[str, ModuleType] = {}


def native_ok(internal: Internal, device: torch.device | str | None) -> bool:
    """Whether ``internal`` has a native kernel for ``device`` and the CuTe DSL imports (a pure table lookup + import test)."""
    dev = torch.device(device) if device is not None else None
    if dev is None or dev.type != "cuda" or not cute_available():
        return False
    return kernel_usable(internal, device_arch(dev))


def registry_module(name: str, device: torch.device | str | None = None) -> ModuleType:
    """The entry module (``.run(...)``) of the global-registry bundle ``name`` (cached)."""
    if name not in CUTE_SPECS:
        raise KeyError(name)
    with _LOCK:
        mod = _MODS.get("reg:" + name)
        if mod is None:
            mod = _MODS["reg:" + name] = _load_cute(name, device).module
        return mod


def file_module(rel: str) -> ModuleType:
    """The module of ``_kernels/<arch>/<rel>`` (e.g. ``"tile_csr/tile_csr.py"``), loaded once as a private module."""
    with _LOCK:
        mod = _MODS.get("file:" + rel)
        if mod is None:
            # "<op>/<file>" -> <arch>/<op>/<file> or common/<op>/<file> (bundle_layout)
            path = resolve_bundle_file(rel, root=Path(BUNDLES))
            require_bundle_arch(
                path
            )  # a shipped bundle loads only on its declared archs (registry.bundle_capabilities)
            # private + unique per bundle file (two bundles' kernel.py must not share a module), registered for Dynamo
            spec = importlib.util.spec_from_file_location(
                "_chi_" + re.sub(r"\W", "_", rel.removesuffix(".py")), str(path)
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(spec.name, None)
                raise
            _MODS["file:" + rel] = mod
        return mod


__all__ = [
    "Arch",
    "arch_listed",
    "arch_name",
    "ARCH_SM100A",
    "ARCH_SM103A",
    "ARCH_SM80",
    "ARCH_SM90",
    "Bundle",
    "BUNDLE_INTERNALS",
    "bundles_of",
    "device_arch",
    "file_module",
    "Internal",
    "internal_spec",
    "InternalSpec",
    "kernel_usable",
    "native_internals",
    "native_ok",
    "registry_module",
    "RELEASE_ARCHS",
    "SPECS",
]

Arch = tuple[
    int, int
]  # CUDA compute capability (major, minor); the ``a`` feature suffix is implied for Blackwell

ARCH_SM103A: Arch = (10, 3)  # B300 / GB300
ARCH_SM100A: Arch = (10, 0)  # B200 / GB200: the same sm100 kernels and rows
ARCH_SM90: Arch = (
    9,
    0,
)  # Hopper: native rows for every internal (the reference rows stay as the fallback)
ARCH_SM80: Arch = (8, 0)  # Ampere: native rows for every internal (as Hopper)

_ARCH_NAMES = {
    ARCH_SM103A: "sm_103a",
    ARCH_SM100A: "sm_100a",
    ARCH_SM90: "sm_90a",
    ARCH_SM80: "sm_80",
}
_BUNDLE_ROOT = KERNELS_ROOT


def arch_name(arch: Arch) -> str:
    return _ARCH_NAMES.get(arch, f"sm_{arch[0]}{arch[1]}")


def device_arch(device: object = None) -> Arch | None:
    """The compute capability of ``device`` (default current), or ``None`` without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    try:
        return tuple(torch.cuda.get_device_capability(device))  # type: ignore[return-value]
    except (RuntimeError, AssertionError, ValueError):
        return None


class Bundle(StrEnum):
    """The five release bundles."""

    EMBEDDING_FWD = "embedding_fwd"
    EMBEDDING_BWD = "embedding_bwd"
    LAYER_FWD = "layer_fwd"
    LAYER_BWD = "layer_bwd"
    HEAD_FWD = "head_fwd"


class Internal(StrEnum):
    """The internal kernels. Core nine: ``gemm_core``, four reach attentions, four geometry; the rest are optional."""

    GEMM_CORE = "gemm_core"
    ATTN_FWD = "attn_fwd"
    ATTN_FWD_HIGH_PRECISION = "attn_fwd_high_precision"
    ATTN_BWD = "attn_bwd"
    ATTN_BWD_HIGH_PRECISION = "attn_bwd_high_precision"
    GEOM_PREP = "geom_prep"
    MOMENTS_FWD = "moments_fwd"
    MOMENTS_BWD = "moments_bwd"
    COL_SEGSUM = "col_segsum"
    # optional: the FUSED_EMBEDDING embedding stage's whole-stage native kernels (one internal per installed FUSED_EMBEDDING kernel; ``_backends/cute/embedding/fused.py`` is their dispatcher)
    FUSED_EMBEDDING_EMBED_FWD = "fused_embedding_embed_fwd"
    FUSED_EMBEDDING_EMBED_BWD = "fused_embedding_embed_bwd"
    # optional: the head's whole-head native kernel (its own internal: the head is not ``gemm_core``)
    POSTLAYER_MID = "postlayer_mid"
    # folds into ``gemm_core`` hooks
    ROWS = "rows"


CORE_INTERNALS = (
    Internal.GEMM_CORE,
    Internal.ATTN_FWD,
    Internal.ATTN_FWD_HIGH_PRECISION,
    Internal.ATTN_BWD,
    Internal.ATTN_BWD_HIGH_PRECISION,
    Internal.GEOM_PREP,
    Internal.MOMENTS_FWD,
    Internal.MOMENTS_BWD,
    Internal.COL_SEGSUM,
)

# Chain members of each bundle in execution-class order (fast-path alternatives listed last; ``contracts.route_plan``
# picks between the chain and the fast path and drops the other precision class's attention).
BUNDLE_INTERNALS: dict[Bundle, tuple[Internal, ...]] = {
    Bundle.EMBEDDING_FWD: (
        Internal.GEOM_PREP,
        Internal.MOMENTS_FWD,
        Internal.GEMM_CORE,
        Internal.FUSED_EMBEDDING_EMBED_FWD,
    ),
    Bundle.EMBEDDING_BWD: (
        Internal.GEMM_CORE,
        Internal.MOMENTS_BWD,
        Internal.COL_SEGSUM,
        Internal.FUSED_EMBEDDING_EMBED_BWD,
    ),
    Bundle.LAYER_FWD: (
        Internal.GEMM_CORE,
        Internal.ATTN_FWD,
        Internal.ATTN_FWD_HIGH_PRECISION,
        Internal.ROWS,
    ),
    Bundle.LAYER_BWD: (
        Internal.GEMM_CORE,
        Internal.ATTN_BWD,
        Internal.ATTN_BWD_HIGH_PRECISION,
        Internal.ROWS,
    ),
    Bundle.HEAD_FWD: (Internal.GEMM_CORE, Internal.POSTLAYER_MID),
}


@dataclass(frozen=True)
class InternalSpec:
    """One ``(internal, arch)`` row.

    Attributes:
        internal: Which internal.
        arch: Compute capability the row is for.
        available: A native kernel exists for this arch (False = the torch reference runs).
        validated: Gated on this arch.
        status: ``"installed"`` (a bundle ships it), ``"none"`` (no native kernel on this arch).
        bundle_dirs: Directories under ``_kernels/`` that implement it today (not moved).
        module: Wrapper module implementing it today, relative to ``nvalchemi_models.models.chi._cute`` (``None`` = bundles only).
        reference_module: Torch reference module inside ``nvalchemi_models.models.chi._cute`` (``None`` = the oracle is model-side).
        reference_note: Where the oracle lives when it is not importable from the kernel package.
        max_rows / max_packs / max_samples / max_slots / max_pack_rows: Hard shape limits of the native kernel (``None`` = none;
            ``max_pack_rows`` = rows per pack ``N = rows / packs``).
        note: Provenance.
    """

    internal: Internal
    arch: Arch
    available: bool
    validated: bool = True
    status: str = "installed"
    bundle_dirs: tuple[str, ...] = ()
    module: str | None = None
    reference_module: str | None = None
    reference_note: str = ""
    max_rows: int | None = None
    max_packs: int | None = None
    max_samples: int | None = None
    max_slots: int | None = None
    max_pack_rows: int | None = None
    bundles: tuple[Bundle, ...] | None = (
        None  # ported rows: the bundles whose stage this row serves natively (None = every bundle that has the internal)
    )
    note: str = ""
    native_ops: tuple[str, ...] | None = (
        None  # PER-OP rows (``Internal.ROWS`` on sm_90 / sm_80): the entries that run a kernel; every other entry of the internal runs its torch twin (None = all native)
    )

    @property
    def native_dirs_exist(self) -> bool:
        """Every ``bundle_dirs`` entry is present in this checkout (a table sanity check, no import)."""
        return all(op_present(d, _BUNDLE_ROOT) for d in self.bundle_dirs)


# (bundle_dirs, module, reference_module, reference_note, limits, status, note) per internal, sm100 native.
_NATIVE: dict[Internal, dict] = {
    Internal.GEMM_CORE: {
        "bundle_dirs": (
            "layer_gemm_forward",
            "layer_gemm_backward",
            "layer_gemm_forward_high_precision",
            "layer_gemm_backward_high_precision",
            "mlp_down_backward_high_precision_large",
            "embedding_gemm_six_term",
        ),
        "module": "_backends/cute/embedding/six_term_gemm",
        "reference_note": "the ported TorchGemmPhases of _backends/cute/gemm/torch_rows.py (cast + bf16 mm), StackedHeadGroup (head)",
        "note": "the gemm_core impl table (_backends/cute/gemm/tables.py): small-M default / high_precision three_term bundles, high_precision mlp_down_backward large-M, the x6 head / embed GEMM",
    },
    Internal.ATTN_FWD: {
        "bundle_dirs": ("list_attention_forward",),
        "module": "_backends/cute/attention/list_attention",
        "reference_note": "the torch reference nvalchemi_models.models.chi._layers.attention.list_attention",
        "max_slots": 8192,
        "note": "reach forward, bf16; dense heads live: faults past ~6.3M local columns (README 'Known fault'; capped by list_cols_limit: LIST_ATTN_FWD_REACH_DENSE_MAX_COLS)",
    },
    Internal.ATTN_FWD_HIGH_PRECISION: {
        "bundle_dirs": ("list_attention_forward_high_precision",),
        "module": "_backends/cute/attention/list_attention",
        "reference_note": "the torch reference nvalchemi_models.models.chi._layers.attention.list_attention",
        "max_slots": 8192,
        "note": "reach forward, six_term",
    },
    Internal.ATTN_BWD: {
        "bundle_dirs": ("list_attention_backward",),
        "module": "_backends/cute/attention/list_attention",
        "reference_note": "the torch reference nvalchemi_models.models.chi._layers.attention.list_attention",
        "max_slots": 8192,
        "note": "bf16 backward: one kernel, any multiple of 32 up to 8192 slots",
    },
    Internal.ATTN_BWD_HIGH_PRECISION: {
        "bundle_dirs": ("list_attention_backward_high_precision",),
        "module": "_backends/cute/attention/list_attention",
        "reference_note": "the torch reference nvalchemi_models.models.chi._layers.attention.list_attention",
        "max_slots": 8192,
        "note": "reach backward, six_term",
    },
    Internal.GEOM_PREP: {
        "bundle_dirs": ("cell_geometry", "list_images", "tile_csr"),
        "module": "_backends/cute/geometry/tile_csr",
        "reference_module": "_backends/cute/geometry/tile_csr",
        "reference_note": "model-side: geometry.preprocess.cell_geometry / list_images torch builders",
        "max_samples": 1
        << 20,  # cell_geometry: shared tables to 512 samples, a global per-sample table above
        "note": "four hand-written builders chained behind one call (_backends/cute/geometry/prep.py)",
    },
    Internal.MOMENTS_FWD: {
        "bundle_dirs": ("displacement_moments_forward",),
        "module": "_backends/cute/embedding/displacement_moments",
        "reference_module": "_backends/cute/embedding/displacement_moments",
        "max_rows": 699050,
        "max_slots": 1024,  # the host limit (forward moments read the list at its own capacity C, a multiple of 32; a wider list runs the reference)
        "note": "P*N <= 699050; C <= 1024 (padded to 1024)",
    },
    Internal.MOMENTS_BWD: {
        "bundle_dirs": ("displacement_moments_backward",),
        "module": "_backends/cute/embedding/displacement_moments",
        "reference_module": "_backends/cute/embedding/displacement_moments",
        "max_slots": 1024,  # as ``dm_fwd``
        "note": "disp-moments full backward",
    },
    Internal.COL_SEGSUM: {
        "bundle_dirs": ("list_column_gradient",),
        "module": "_backends/cute/attention/list_column_gradient",
        "reference_module": "_backends/cute/attention/list_column_gradient",
        "note": "deterministic segmented column sum (gather backward)",
    },
    Internal.FUSED_EMBEDDING_EMBED_FWD: {
        "bundle_dirs": ("embedding_forward",),
        "reference_note": "the FUSED_EMBEDDING stage's unfused chain (moments + readout + embeddings: _backends/cute/embedding/torch_stages.py)",
        "note": "the FUSED_EMBEDDING embedding forward as one kernel set (moments + readout GEMMs + atomic / node / charge / spin / dataset embeddings + x0 + xn0); sm_103a / sm_100a",
    },
    Internal.FUSED_EMBEDDING_EMBED_BWD: {
        "bundle_dirs": ("embedding_backward",),
        "reference_note": "the FUSED_EMBEDDING stage's unfused backward (readout dgrads + moments backward + column sum + strain chain)",
        "note": "the FUSED_EMBEDDING embedding backward as one kernel set (norm backward + readout dgrads + moments backward + strain chain); kernel/<arch>/ layout",
    },
    Internal.POSTLAYER_MID: {
        "bundle_dirs": ("output_heads",),
        "max_rows": 131072,  # the head contract (output_heads/stage.py: 48 <= rows <= 131072); a whole owned set above it (GP direct head / unchunked gradient) runs the reference
        "reference_module": "_backends/cute/output_heads/torch_stages",
        "reference_note": "the torch unit-seed chain of _backends/cute/output_heads/torch_stages.py (true-fp32 GEMMs)",
        "note": "the whole-head native kernel (final norm + K-slot SwiGLU head + energy / forces / stress or the unit-seed dEdh); kernel/<arch>/ layout",
    },
    Internal.ROWS: {
        "bundle_dirs": ("layer_gemm_forward_high_precision", "layer_gemm_backward_high_precision"),
        "reference_note": "the ported TorchRowPhases of _backends/cute/gemm/torch_rows.py",
        "note": "the row kernels live in the fused gemm bundles (rows_shared); standalone only for the last layer / recompute / norm0_bwd",
    },
}

_NATIVE_ARCHS = (ARCH_SM103A, ARCH_SM100A)
_REFERENCE_ARCHS = (ARCH_SM90, ARCH_SM80)
# Port phase 0 (Hopper / Ampere): only the FROZEN class-a geometry internals have a native row on sm_90 / sm_80
# ; every other internal stays on its torch reference there.
_PORTED_PHASE0 = (
    Internal.GEOM_PREP,
    Internal.MOMENTS_FWD,
    Internal.MOMENTS_BWD,
    Internal.COL_SEGSUM,
)
# The ported ``list_images`` routes serve list capacities up to 2048 on sm_90 / sm_80.
# Evidence: nbl exact at C 512 .. 2048 for N 2048 .. 65536 (sampled rows against an fp64
# brute force; the only differences are fp32 boundary ties within 1.3e-6 A of the cutoff), multi-pack (P 2 / 3), small_rows (N 300) and a row window exact,
# NaN-filled outputs identical, memcheck / initcheck clean. Not covered: C above 2048. large_rows's bulk variant serves C >= 512 on every
# arch.
_PORTED_MAX_SLOTS = 2048
# Hopper / Ampere ports installed per arch (the registry row IS the decision; the bundle's ``kernel/<arch>/`` folder is the code):
# ``fused_embedding_embed_fwd`` (the FUSED_EMBEDDING forward, sm_90 and sm_80), ``fused_embedding_embed_bwd`` (the FUSED_EMBEDDING backward, sm_90 and sm_80) and ``postlayer_mid`` serve the rows
# below per arch (M rows, N rows per pack); larger shapes run the torch reference. Add an arch here in the SAME change that adds its
# ``kernel/<arch>/`` folder.
# sm_90 / sm_80 serve the Blackwell rows (no H / A cap beyond them: FUSED_EMBEDDING has no max_rows, postlayer_mid 131072).
_PORTED_MID_ARCHS: dict[Internal, tuple[Arch, ...]] = {
    Internal.FUSED_EMBEDDING_EMBED_FWD: (ARCH_SM90, ARCH_SM80),
    Internal.FUSED_EMBEDDING_EMBED_BWD: (ARCH_SM90, ARCH_SM80),
    Internal.POSTLAYER_MID: (ARCH_SM90, ARCH_SM80),
}
# Port phase 2: ``gemm_core`` has a native row on the arch, and the
# plan's per-instance table (``GemmImpl.archs``) says which instances / phases run a kernel there; every other instance runs its torch row.
_PORTED_ROWS = (
    (Internal.GEMM_CORE, ARCH_SM90),
    (Internal.GEMM_CORE, ARCH_SM80),
    (Internal.ATTN_FWD, ARCH_SM90),
    (Internal.ATTN_FWD, ARCH_SM80),
    (Internal.ATTN_BWD, ARCH_SM90),
    (Internal.ATTN_BWD, ARCH_SM80),
    (Internal.ATTN_FWD_HIGH_PRECISION, ARCH_SM90),
    (
        Internal.ATTN_FWD_HIGH_PRECISION,
        ARCH_SM80,
    ),  # The sm_80 fwd; serves as a pair with the sm_80 bwd below
    (Internal.ATTN_BWD_HIGH_PRECISION, ARCH_SM90),
    (
        Internal.ATTN_BWD_HIGH_PRECISION,
        ARCH_SM80,
    ),  # the sm_80 high_precision bwd
    # the standalone ROW PHASES: native per OP (``SharedRows``:
    # an op the bundle lacks or a shape outside its contract is the typed refusal ``rows_not_native``, counted in ``SharedRows.route_summary()``). Before this row the planner skipped "cute-rows" on H/A and
    # the first_layer_input_norm_backward kernel never ran in the model (probe: shared_native 0, p3_in_launches 0).
    (Internal.ROWS, ARCH_SM90),
    (Internal.ROWS, ARCH_SM80),
)
# ... and only for the bundles whose gemm_core instances were ported (the layer phases); the head / embedding GEMM
# chains stay on their torch route list capacities the default attention ports are gated for on sm_90 / sm_80; larger
# capacities run the reference. 1024 = the training class: P58 / P29 / P8 x C 512 / 768 / 1024 x H8-H32, seeds 200-209,
# default fwd + bwd on H100 and A100 36 / 36 rows within max(2x Blackwell, 1.5x torch fp32, 1e-4) (worst 0.60 of the cap),
# 376-3336x vs the torch route, untailed params in a NaN tail as a call sequence, memcheck / initcheck clean at P58
# C1024 H24.
_PORTED_ATTN_MAX_SLOTS = 1024
# the high_precision reach attention pair on sm_90 / sm_80: the release install rows): 36 / 36 rows on H100 and A100, worst 0.046 /
# 0.038 of the cap, 958-1137x, memcheck / initcheck clean at P58 C1024 H24) next to the bwds' training rows.
_PORTED_HIGH_PRECISION_ATTN_MAX_SLOTS = 1024
# the standalone row ops (``SharedRows``) and the ones an H/A bundle carries a kernel for today; the rest are refused typed (``rows_not_native``)
ROWS_OPS = ("run_input_norm", "run_residual_norms", "run_input_norm_bwd", "run_residual_norms_bwd")
_ROWS_NATIVE_OPS = {
    ARCH_SM90: ROWS_OPS,
    ARCH_SM80: ROWS_OPS,
}  # every row op: rows_last (``run_input_norm`` / ``run_residual_norms``: the one plain kernel in small_m_gemm_three_term_fwd/kernel/common), ``input_norm_bwd_rows`` (``run_input_norm_bwd`` / ``run_residual_norms_bwd``: small_m_gemm_three_term_bwd/kernel/common)
_PORTED_ROW_BUNDLES = {
    Internal.GEMM_CORE: (
        Bundle.LAYER_FWD,
        Bundle.LAYER_BWD,
        Bundle.EMBEDDING_FWD,
        Bundle.EMBEDDING_BWD,
        Bundle.HEAD_FWD,
    ),  # + the x6 embedding / head entries (gemm_core_head_embed_x6)
    Internal.ATTN_FWD: None,
    Internal.ATTN_BWD: None,
    Internal.ATTN_FWD_HIGH_PRECISION: None,
    Internal.ATTN_BWD_HIGH_PRECISION: None,
    Internal.ROWS: None,
}  # None: every bundle that has the internal
# ... and the bundle directories those instances load there (the small-M families' kernel/sm90 + kernel/sm80 folders); the large-M and the
# head / embed x6 bundles are Blackwell-only (registry.bundle_capabilities: a row's bundle_dirs must declare its arch, test_bundle_arch_gate).
# The attention rows keep the Blackwell row's bundle_dirs (the bundles carry kernel/arch_entry.py).
_PORTED_ROW_DIRS = {
    Internal.GEMM_CORE: (
        "layer_gemm_forward",
        "layer_gemm_backward",
        "layer_gemm_forward_high_precision",
        "layer_gemm_backward_high_precision",
        "embedding_gemm_six_term",  # the x6 family:
    ),
    Internal.ROWS: ("layer_gemm_forward_high_precision", "layer_gemm_backward_high_precision"),
}


def _build() -> dict[tuple[Internal, Arch], InternalSpec]:
    table: dict[tuple[Internal, Arch], InternalSpec] = {}
    for internal, kw in _NATIVE.items():
        for arch in _NATIVE_ARCHS:
            table[(internal, arch)] = InternalSpec(
                internal, arch, available=True, validated=True, **kw
            )
        for arch in _REFERENCE_ARCHS:
            if arch in _PORTED_MID_ARCHS.get(internal, ()):
                table[(internal, arch)] = InternalSpec(
                    internal,
                    arch,
                    available=True,
                    validated=True,
                    **{**kw, "note": kw["note"] + f"; {arch_name(arch)}: ported (Blackwell rows)"},
                )
                continue
            if internal in _PORTED_PHASE0 or (internal, arch) in _PORTED_ROWS:
                table[(internal, arch)] = InternalSpec(
                    internal,
                    arch,
                    available=True,
                    validated=True,
                    **{
                        **kw,
                        **(
                            {"max_slots": _PORTED_MAX_SLOTS}
                            if internal is Internal.GEOM_PREP
                            else {}
                        ),
                        **(
                            {"max_slots": _PORTED_ATTN_MAX_SLOTS}
                            if internal in (Internal.ATTN_FWD, Internal.ATTN_BWD)
                            else {}
                        ),
                        **(
                            {"max_slots": _PORTED_HIGH_PRECISION_ATTN_MAX_SLOTS}
                            if internal
                            in (Internal.ATTN_FWD_HIGH_PRECISION, Internal.ATTN_BWD_HIGH_PRECISION)
                            else {}
                        ),
                        **(
                            {"bundle_dirs": _PORTED_ROW_DIRS[internal]}
                            if (internal, arch) in _PORTED_ROWS and internal in _PORTED_ROW_DIRS
                            else {}
                        ),
                        "note": kw["note"] + f"; {arch_name(arch)}: ported",
                    },
                    **(
                        {"bundles": _PORTED_ROW_BUNDLES[internal]}
                        if (internal, arch) in _PORTED_ROWS
                        else {}
                    ),
                    **({"native_ops": _ROWS_NATIVE_OPS[arch]} if internal is Internal.ROWS else {}),
                )
                continue
            # no native kernel yet: the reference runs (section 3). The reference fields stay so a plan can name it.
            table[(internal, arch)] = InternalSpec(
                internal,
                arch,
                available=False,
                status="none",
                bundle_dirs=(),
                module=None,
                reference_module=kw.get("reference_module"),
                reference_note=kw.get("reference_note", ""),
                note=f"no {arch_name(arch)} kernel yet (native ports: section 3 order)",
            )
    return table


SPECS: dict[tuple[Internal, Arch], InternalSpec] = _build()


# every arch the release table has rows for (native or reference); a GPU outside it (sm_86, sm_89 L4 / L40, sm_120, ...) has no release kernels at all
RELEASE_ARCHS: tuple[Arch, ...] = (*_NATIVE_ARCHS, *_REFERENCE_ARCHS)


def arch_listed(arch: Arch | None) -> bool:
    """Whether the release table has rows for ``arch`` (``(major, minor)``); ``False`` for ``None``. The runtime refuses an unlisted GPU at load
    (typed, code ``arch_unsupported``) instead of planning every stage on its torch reference."""
    return arch is not None and tuple(int(a) for a in arch) in RELEASE_ARCHS


def internal_spec(internal: Internal | str, arch: Arch | None) -> InternalSpec | None:
    """The row of ``(internal, arch)``; ``None`` for an arch the table does not list."""
    if arch is None:
        return None
    return SPECS.get((Internal(internal), tuple(arch)))  # type: ignore[arg-type]


def kernel_usable(internal: Internal | str, arch: Arch | None = None) -> bool:
    """Whether ``internal`` has a native kernel on ``arch`` (default: the current CUDA device).

    Pure table lookup (no kernel is loaded, no DSL imported): ``False`` for an unknown arch, a row marked unavailable
    (sm_90 / sm_80 today) and when there is no device. The caller then takes the internal's torch reference.
    """
    if arch is None:
        arch = device_arch()
    spec = internal_spec(internal, arch)
    return bool(spec is not None and spec.available)


def bundles_of(internal: Internal | str) -> tuple[Bundle, ...]:
    """The release bundles an internal can serve (the internal -> bundle table)."""
    internal = Internal(internal)
    return tuple(b for b, members in BUNDLE_INTERNALS.items() if internal in members)


def native_internals(arch: Arch) -> tuple[Internal, ...]:
    """Internals with a native kernel on ``arch``."""
    return tuple(i for i in Internal if kernel_usable(i, arch))
