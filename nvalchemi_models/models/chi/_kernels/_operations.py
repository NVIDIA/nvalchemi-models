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

"""The registry and loader. CuTe DSL only: no Warp, no nvcc / C++ build.

Every bundle under ``cute/`` is ``cutlass.cute`` Python (``@cute.kernel`` / ``@cute.jit``), JIT-compiled by the DSL on
first call per shape class, with a destination-passing ``run(...)`` (inputs, then the pre-allocated outputs,
positionally). :data:`CUTE_SPECS` names them; :func:`kernel` returns a :class:`_CuteKernel` shim (contiguity guard)
around the bundle's entry module, cached per process; :func:`kernel_usable` says whether a bundle loads here (B300 +
``nvidia-cutlass-dsl`` :data:`CUTE_DSL_REQUIRED`.x), and callers take their torch reference where it does not.

Integration points (``model.cute_kernels`` in the run config -> ``ChiSettings.cute_kernels``):

* ``list_attn`` -- the fused v3 list attention (``list_fused_attention``);
* ``disp_moments`` -- the layer-0 embedding's cutoff-group moments on the list (``disp_basis``, the kernels
  dm_fwd / dm_bwd).

``model.kernel_impl`` / :func:`set_kernel_impl`: ``auto`` (default) or ``reference``.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from nvalchemi_models.models.chi._kernels._layout import (
    COMMON_DIR,
    KERNELS_ROOT,
    entry_name,
    resolve_kernel_dir,
)
from nvalchemi_models.models.chi._layers.attention.cutoff import (
    note_bundle_loaded as _note_cutoff_loaded,
)
from nvalchemi_models.models.chi._layers.attention.gate_clamp import note_bundle_loaded

__all__ = [
    "ARCH_REFUSALS",
    "BUNDLES",
    "CUTE_SPECS",
    "FLAT_BUNDLE_CAPS",
    "BundleArchUnsupported",
    "CuteDslVersionUnsupported",
    "dsl_unaccepted_reason",
    "CuteSpec",
    "KERNEL_NAMES",
    "bundle_arch_refusal",
    "bundle_capabilities",
    "cute_kernels_supported",
    "kernel",
    "kernel_impl",
    "kernel_impl_for",
    "kernel_usable",
    "require_bundle_arch",
    "register_specs",
    "set_kernel_impl",
]

_CUTE = KERNELS_ROOT  # the CuTe DSL kernels: <root>/<arch>/<op>/
BUNDLES = _CUTE  # public: the kernels root (file-loaded ops: tile_csr, ...)

# The sm100 kernels use only the bf16 matrix path (no block-scaled low-precision formats): B300 / GB300 (compute capability
# 10.3) and B200 / GB200 (10.0) run the same kernels. Any other Blackwell capability must fail loudly instead of compiling a binary
# that dies at first launch.
_ACCEPTED_CAPABILITIES = ((10, 3), (10, 0))
_HOPPER_AMPERE = (
    (9, 0),
    (8, 0),
)  # A100 / H100 / H200; ``CuteSpec.extra_capabilities`` of the ported bundles
# bundles whose Blackwell source runs unchanged on sm_90 (clusters / bulk copies / PDL are sm_90+) but not on sm_80
_HOPPER_ONLY = ((9, 0),)


# ---- the declared architectures of every bundle (the ONE capability gate of every loader; README "Arch gate") ----
# Every bundle is on the arch layout (``kernel/sm100|sm90|sm80/`` + ``kernel/common/``). A bundle with arch folders declares its archs by
# the folders present. A ``common/``-only bundle (one single-source kernel compiled for several archs through constexpr switches) is
# declared here, by bundle directory; a ``"<bundle>/<file>.py"`` key narrows one file-loaded entry of a bundle (a GP-only kernel of a
# ported bundle that is not ported itself). A bundle in both is an error (the CPU test checks it). A new bundle needs arch folders
# (or an entry here).
_BW = _ACCEPTED_CAPABILITIES  # Blackwell: sm100 (B300 / GB300) + sm_100a (B200 / GB200)
_ARCH_DIR_CAPS: dict[str, tuple[tuple[int, int], ...]] = {
    "sm100": _BW,
    "sm90": ((9, 0),),
    "sm80": ((8, 0),),
}
FLAT_BUNDLE_CAPS: dict[str, tuple[tuple[int, int], ...]] = {
    # ported
    "cell_geometry": _BW + _HOPPER_AMPERE,
    "geometry_prep": _BW + _HOPPER_AMPERE,
    "list_images": _BW + _HOPPER_AMPERE,
    "displacement_moments_forward": _BW + _HOPPER_AMPERE,
    "displacement_moments_backward": _BW + _HOPPER_AMPERE,
    "list_column_gradient": _BW + _HOPPER_AMPERE,
    "tile_csr": _BW
    + _HOPPER_AMPERE,  # the square builder + the rect builder, one source for every arch
    # the periodic tiles build + its tables backward (SIMT, no sm100 feature; PDL guarded off on Ampere by kernel/common/arch_gate.py); the tiles fwd / bwd carry kernel/sm100 | sm90 | sm80 folders of their own.
    "periodic_dense_geometry": _BW + _HOPPER_AMPERE,  # the geometry glue only (kernel/common)
    "periodic_pair_tiles_build": _BW + _HOPPER_AMPERE,
    "periodic_pair_tiles_build_backward": _BW + _HOPPER_AMPERE,
    # the H / A tiles glue's copies + the tiles route's per-step virial
    "strided_copy": _BW + _HOPPER_AMPERE,
    "list_column_gradient/list_col_scatter.py": _BW
    + _HOPPER_AMPERE,  # the GP chunk column scatter-add (plain loads / stores, no sm100 feature): gated on H100 / A100 in the install
}
# Route data of the periodic dense RELEASE route (``nvalchemi_models.models.chi._backends.cute.periodic_dense.route``: the TILES route on every arch, _kernels/<arch>/periodic_pair_tiles_build{,_bwd}
# + attn_dense_periodic_tiles_*): where it was gated. Elsewhere a periodic sample with live dense heads keeps the release
# refusal (``check_dense_not_periodic``). sm100 serves both Blackwell capabilities (10.3 and 10.0) with the same rows.
PERIODIC_DENSE_RELEASE_ARCHS: frozenset = frozenset(
    {(10, 3), (10, 0), (9, 0), (8, 0)}
)  # sm_90 / sm_80: kernel/sm80), gate dirs in the commit message


ARCH_REFUSALS: dict[
    str, int
] = {}  # refusal message -> count (every refusal of this process; the GP audit / inventory reads it)


class CuteDslVersionUnsupported(RuntimeError):
    """The installed nvidia-cutlass-dsl is not the :data:`CUTE_DSL_REQUIRED` release: :func:`cute_usable` raises it (a typed refusal of the
    optimized execution, never a silent torch fallback) unless the torch reference was asked for explicitly."""


class BundleArchUnsupported(RuntimeError):
    """A bundle entry asked to load on an architecture the bundle does not declare (:func:`bundle_capabilities`). Raised BEFORE
    any import or compile; the callers' loader error handling takes their torch reference."""


def _cap_name(cap: tuple[int, int]) -> str:
    return f"sm_{cap[0]}{cap[1]}" + ("a" if cap[0] >= 9 else "")


def _bundle_key(bundle: str | os.PathLike) -> tuple[str, str | None]:
    """``(op, file name or None)`` of an op name / ``"<op>/<file>"`` / any path under :data:`_CUTE` (``<root>/<arch>/<op>/...``)."""
    p = Path(bundle)
    if p.is_absolute():
        try:
            parts = p.resolve().relative_to(_CUTE.resolve()).parts
        except ValueError:
            return "", None  # not a shipped op (a candidate dir given by path): not gated here
        if len(parts) < 2:
            return "", None
        parts = parts[1:]  # drop the arch folder
    else:
        parts = p.parts
    if not parts:
        raise ValueError("bundle arch gate: empty bundle name")
    return parts[0], (parts[-1] if len(parts) > 1 and parts[-1].endswith(".py") else None)


def bundle_capabilities(bundle: str | os.PathLike) -> tuple[tuple[int, int], ...]:
    """The capabilities bundle ``bundle`` (a name, ``"<bundle>/<file>.py"`` or a path under the bundle root) declares: its
    ``kernel/<arch>/`` folders (arch layout) or its :data:`FLAT_BUNDLE_CAPS` entry (a file key narrows the bundle's). ``()`` for a
    bundle declared nowhere (it loads nowhere; the CPU test fails on it)."""
    b, f = _bundle_key(bundle)
    if not b:
        return ()
    folders = tuple(
        c for d, caps in _ARCH_DIR_CAPS.items() if (_CUTE / d / b).is_dir() for c in caps
    )
    if folders:
        return folders
    if f is not None and f"{b}/{f}" in FLAT_BUNDLE_CAPS:
        return FLAT_BUNDLE_CAPS[f"{b}/{f}"]
    return FLAT_BUNDLE_CAPS.get(b, ())


def bundle_arch_refusal(
    bundle: str | os.PathLike,
    device: torch.device | int | str | None = None,
    cap: tuple[int, int] | None = None,
    extra: tuple[tuple[int, int], ...] = (),
) -> str | None:
    """``None`` when ``bundle`` may load on ``device`` (or capability ``cap``), else the refusal reason. Stable format (tests match it):
    ``bundle <b>[/<file>]: no kernel for sm_<xy> (declared: sm_..., ...)``. ``extra``: the archs
    a :class:`CuteSpec` declares on top of the bundle's own (``extra_capabilities``: the switch-compiled ports, flat sources with no ``kernel/<arch>/``)."""
    if cap is None:
        if not torch.cuda.is_available():
            return None  # no device: nothing compiles here; the loaders' own CUDA checks apply
        dev = torch.device(device) if isinstance(device, str) else device
        cap = tuple(torch.cuda.get_device_capability(dev))
    cap = (int(cap[0]), int(cap[1]))
    if not _bundle_key(bundle)[0]:
        return None  # a path outside the bundle root (a candidate under test): its caller owns the arch check
    caps = bundle_capabilities(bundle) + tuple(
        c for c in extra if c not in bundle_capabilities(bundle)
    )
    if cap in caps and (cap not in _BW or cap in _ACCEPTED_CAPABILITIES):
        return None
    b, f = _bundle_key(bundle)
    key = f"{b}/{f}" if f is not None and f"{b}/{f}" in FLAT_BUNDLE_CAPS else b
    declared = ", ".join(_cap_name(c) for c in caps) or "nothing"
    return f"bundle {key}: no kernel for {_cap_name(cap)} (declared: {declared})"


def require_bundle_arch(
    bundle: str | os.PathLike,
    device: torch.device | int | str | None = None,
    cap: tuple[int, int] | None = None,
    extra: tuple[tuple[int, int], ...] = (),
) -> None:
    """Raise :class:`BundleArchUnsupported` (counted in :data:`ARCH_REFUSALS`) when ``bundle`` does not declare this device's arch.
    Every file-loaded bundle entry calls it before importing (the registry's :func:`kernel` through :func:`_check_device`)."""
    why = bundle_arch_refusal(bundle, device, cap, extra)
    if why is not None:
        ARCH_REFUSALS[why] = ARCH_REFUSALS.get(why, 0) + 1
        raise BundleArchUnsupported(why)


# Public names of the switchable integrations (``model.cute_kernels``).
KERNEL_NAMES = ("disp_moments", "list_attn")

_LOCK = threading.Lock()
_MODULES: dict[str, Any] = {}


def cute_kernels_supported(device: torch.device | int | None = None) -> bool:
    """``True`` on a GPU the kernels run on (B300 / GB300 10.3, B200 / GB200 10.0)."""
    if not torch.cuda.is_available():
        return False
    try:
        return tuple(torch.cuda.get_device_capability(device)) in _ACCEPTED_CAPABILITIES
    except (RuntimeError, AssertionError):
        return False


def _check_device(name: str, device: torch.device | int | None) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(f"cute_kernels[{name}]: CUDA is not available")
    cap = tuple(torch.cuda.get_device_capability(device))
    why = (
        bundle_arch_refusal(
            CUTE_SPECS[name].subdir, cap=cap, extra=CUTE_SPECS[name].extra_capabilities
        )
        if name in CUTE_SPECS
        else None
    )
    if why is not None:
        ARCH_REFUSALS[why] = ARCH_REFUSALS.get(why, 0) + 1
        raise BundleArchUnsupported(
            f"cute_kernels[{name}]: {why}; the kernels are Blackwell (sm_103a / sm_100a) CuTe DSL bundles unless "
            f"ported, this device has compute capability {cap[0]}.{cap[1]}. Disable model.cute_kernels here."
        )


def kernel(name: str, device: torch.device | int | None = None) -> Any:
    """The CuTe DSL shim of bundle ``name`` (``.run(...)``), loaded on first use. Thread-safe and process-cached."""
    if name not in CUTE_SPECS:
        raise KeyError(name)
    mod = _MODULES.get(name)
    if (
        mod is not None
    ):  # lock-free hit: Dynamo cannot trace `with _LOCK` (the compiled vjp region reaches this lookup)
        return mod
    with _LOCK:
        mod = _MODULES.get(name)
        if mod is not None:
            return mod
        _check_device(name, device)
        mod = _load_cute(name, device)
        _MODULES[name] = mod
        return mod


@dataclass(frozen=True)
class CuteSpec:
    """One CuTe DSL bundle: where it lives under ``cute/``, its entry file (``run(...)``) and a provenance note."""

    name: str
    subdir: str  # under cute/
    entry: str  # file with run(...)
    note: str = ""
    # Strided list-attention contract: the port reads every operand's strides itself (bf16 q / k / v / gq / gk / go
    # in the caller's layout, bf16 o / dq / dk / dv WRITTEN into caller-provided strided buffers), so the shim must
    # not coerce anything to contiguous -- a copied output would silently drop the kernel's writes.
    strided: bool = False
    # (the archs a bundle loads on: :func:`bundle_capabilities` of ``subdir``, the one capability gate)
    # Capabilities beyond the bundle's own folders / table entry that this spec is ported to: the switch-compiled bundles (flat sources, no kernel/<arch>/
    # folders; Hopper / Ampere class-a internals, port phase 0). The gate (:func:`require_bundle_arch`) takes them as ``extra``.
    extra_capabilities: tuple[tuple[int, int], ...] = ()

    @property
    def kernel_dir(self) -> Path:
        """The op's ``common/<op>/`` directory (its README; the per-arch dispatcher ``entry.py`` of an arch-entry op)."""
        return _CUTE / COMMON_DIR / self.subdir

    @property
    def directory(self) -> Path:
        """The directory the entry is imported from: ``<arch>/<op>/`` for the current device, or ``common/<op>/``
        (:mod:`.bundle_layout`)."""
        return resolve_kernel_dir(self.subdir, root=_CUTE)[0]

    @property
    def extra_dirs(self) -> tuple[Path, ...]:
        """Sibling directories importable beside :attr:`directory` (``common/<op>/`` beside an arch folder)."""
        return resolve_kernel_dir(self.subdir, root=_CUTE)[1]

    @property
    def path(self) -> Path:
        """The entry file: the directory's :data:`.bundle_layout.ENTRIES` row when it has one, else :attr:`entry`."""
        try:
            d = self.directory
        except (
            FileNotFoundError
        ):  # no folder for this device's arch: a path that does not exist (not usable)
            return _CUTE / "__no_kernel_for_this_arch__" / self.subdir / self.entry
        return d / (entry_name(d, _CUTE) or self.entry)


CUTE_SPECS: dict[str, CuteSpec] = {
    c.name: c
    for c in (
        # --- v3 LIST attention (``cute_kernels: [list_attn]``; ``list_fused_attention``), DSL only: the bf16 line's
        # FORWARD, the rectangular contract: rows = a 128-aligned slice [row0, row0 + NR) of the N columns
        # (graph-parallel: this rank's owned atoms), run(<20 inputs>, row0, gen_code, o, o32, D, lse) (gen_code never
        # read); any slot capacity C % 32 == 0 in [32, 8192], no column cap, P > 1 with non-monotone sample ids / empty
        # packs. ONE forward for training and release:
        # the f3a reach forward + the training-shape class ``mid_n_long_list``),
        CuteSpec(
            "list_attention_forward",
            "list_attention_forward",
            "entry.py",
            "bf16 list-attention forward: one forward for training and release shapes, any C to 8192, no column cap",
            strided=True,
            extra_capabilities=_HOPPER_AMPERE,  # sm_90 / sm_80: kernel/sm90 + kernel/sm80, picked by kernel/arch_entry.py
        ),
        # WINDOWED rows against one pack of LOCAL columns with 64-bit extents, run(pos, cell, inv, pbc, amask, sid,
        # cutoff, C, row0, NR, nbr_disp, nbr_dist, nbr_col, nbr_cnt) with (N...) inputs and (NR, C...) outputs. Lifts
        # the builder's P * N * C < 2^31 extent (the 10M-atom LIMIT of the four-tray ladder). NOT through the hang
        # detector.
        CuteSpec(
            "list_images",
            "list_images",
            "entry.py",
            "image-list window builder: windowed rows, local columns, 64-bit extents",
        ),
        # --- v3 layer-0 DISP-MOMENTS, list form, dm_fwd (fwd, variant e) / dm_bwd (bwd_full, KARMA repair): the
        # embedding cutoff groups' l=0 / l=1 moments, group 0 over the image list, group 1 (30 A, molecules) over the
        # plain distances with the tile CSR hint; G = 2, M = 128, C = 1024 (``DispBasisEmbedding.moments_groups``).
        # CuTe everywhere, no Warp at release. NOT through the hang detector.
        CuteSpec(
            "displacement_moments_forward",
            "displacement_moments_forward",
            "chi_dispatch.py",
            "disp-moments forward (list form)",
        ),
        CuteSpec(
            "displacement_moments_backward",
            "displacement_moments_backward",
            "dispatch.py",
            "disp-moments full backward (list form; deparams / d_nbr_disp / dpos)",
        ),
        # --- v3 LIST attention, the ONE bf16 backward (``list_fused_attention.LIST_ATTN_BWD_BUNDLE``):
        #   1.583x the route,
        # PLACE of the backward and of its reach twin ``list_attn_bwd_bf16_reach``, both deleted).
        # (33 arguments, or 35 with the geometry accumulators): run(<20 inputs>, row0, o32, lse, go, dD, [d_nbr_disp_acc, dpos_acc,] dq, dk,
        # dv, dgq, dgk, dparams, d_nbr_disp, dpos); square AND rectangular calls at any column count and slot capacity (any multiple of 32
        # up to 8192), tile_cols (P, W) read at its own width; writes every output cell.
        # the forward on large rows, NOT through the hang detector.
        CuteSpec(
            "list_attention_backward",
            "list_attention_backward",
            "entry.py",
            "bf16 list-attention backward: any rect width, any slot capacity",
            strided=True,
            extra_capabilities=_HOPPER_AMPERE,  # sm_90 / sm_80: kernel/sm90 + kernel/sm80, picked by kernel/arch_entry.py
        ),
        # --- v3 LIST attention, the six_term line's REACH pair:
        # run(<20 inputs>, row0, gen_code, o32, D; the bwd_full signature). Slot capacity any C % 32 == 0 <= 8192, no column cap, raw sample ids, any q / go memory
        # order. The double backward is the bundle below, fed the reach forward's o32 / lse.
        CuteSpec(
            "list_attention_forward_high_precision",
            "list_attention_forward_high_precision",
            "entry.py",
            "six_term list-attention forward (smooth cutoff only); the six_term line's only forward",
            strided=True,
            extra_capabilities=_HOPPER_ONLY,  # sm_90: kernel/sm90, sm_80: kernel/sm80, picked by kernel/arch_entry.py
        ),
        CuteSpec(
            "list_attention_backward_high_precision",
            "list_attention_backward_high_precision",
            "entry.py",
            "six_term list-attention full backward (smooth cutoff only); "
            "the six_term line's only backward",
            strided=True,
            extra_capabilities=_HOPPER_AMPERE,  # sm_90: kernel/sm90 + sm_80: kernel/sm80, picked by kernel/arch_entry.py
        ),
    )
}


def register_specs(specs: tuple[CuteSpec, ...] | list[CuteSpec]) -> None:
    """Add :class:`CuteSpec` entries to :data:`CUTE_SPECS` for ops whose specs are declared outside this module. A spec already
    registered with a different value raises ``ValueError``."""
    for spec in specs:
        if CUTE_SPECS.get(spec.name, spec) != spec:
            raise ValueError(
                f"spec {spec.name!r} is already registered as {CUTE_SPECS[spec.name]!r}, not {spec!r}"
            )
        CUTE_SPECS[spec.name] = spec


_USABLE: dict[tuple[str, int], bool] = {}


class KernelUnavailable(RuntimeError):
    """No eager fallback: a CUDA kernel call whose bundle does not run on this GPU / install, outside an explicit reference
    run (``route_report.strict``). ``code`` ``kernel_unavailable``; the message names the op, the GPU and the remedy ``kernel_impl='reference'``
    (the explicit torch reference run). Training keeps its torch reference (``route_report.set_torch_fallback_allowed``)."""

    code = "kernel_unavailable"


def set_torch_fallback_allowed(on: bool) -> None:
    """TRAINING exemption of the no-eager-fallback rule: the trainers' entry points call it with ``True`` (a training step on a
    GPU a kernel does not cover keeps its torch reference, warned once). Process-global (``route_report.set_torch_fallback_allowed``)."""
    from nvalchemi_models.models.chi._backends.cute.planning.route_report import (
        set_torch_fallback_allowed as _set,
    )

    _set(on)


def refuse_unavailable(op: str, why: str, device: torch.device | int | None = None) -> None:
    """Raise :class:`KernelUnavailable` for ``op`` unless this is an explicit reference run (``route_report.strict(device)`` is False)."""
    from nvalchemi_models.models.chi._backends.cute.planning.route_report import strict

    if strict(device):
        dev = torch.device("cuda") if device is None else torch.device(device)
        cap = (
            tuple(torch.cuda.get_device_capability(*(() if dev.index is None else (dev,))))
            if dev.type == "cuda"
            else None
        )
        raise KernelUnavailable(
            f"{op}: no kernel for this call on {dev} (sm_{cap[0]}{cap[1]}) ({why}); no torch fallback behind a kernel call: run the torch "
            "reference explicitly with kernel_impl='reference'"
            if cap is not None
            else f"{op}: no kernel for this call ({why}); run the torch reference explicitly with kernel_impl='reference'"
        )


def kernel_usable(name: str, device: torch.device | int | None = None) -> bool:
    """Whether bundle ``name`` loads on ``device`` (B300-class GPU + the CuTe DSL): tried once per (bundle, device),
    the failure reason warned once. The CuTe kernels are the production path; callers fall back to their torch reference
    only where this is False (CPU, other GPUs, missing DSL, ``kernel_impl=reference``)."""
    if kernel_impl() == "reference" or not torch.cuda.is_available():
        return False
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    key = (name, dev.index if dev.index is not None else torch.cuda.current_device())
    hit = _USABLE.get(key)
    if hit is None:
        try:
            kernel(name, dev)
            hit = True
        except Exception as e:  # noqa: BLE001 -- any load failure means "not here"
            hit = False
            tag = f"usable:{name}"
            if tag not in _WARNED:
                _WARNED.add(tag)
                warnings.warn(
                    f"cute_kernels[{name}] unavailable here ({type(e).__name__}: {str(e)[:120]}); using the fallback path",
                    stacklevel=2,
                )
        _USABLE[key] = hit
    return hit


_IMPL_MODES = ("auto", "reference")
_KERNEL_IMPL = "auto"


_AUTO_REFERENCE = False  # install fact (sticky): no bundle loads on this process's CUDA device, so ``auto`` runs the reference


def kernel_impl() -> str:
    """The EFFECTIVE implementation every route reads: ``auto`` (the CuTe DSL kernels wherever they load) or ``reference``
    (every kernel's torch reference: :func:`kernel_usable` says no, and the file-loaded bundles' callers take torch). A configured ``auto``
    on a device no bundle loads on reads ``reference`` (:func:`resolve_auto_impl`)."""
    return "reference" if _AUTO_REFERENCE and _KERNEL_IMPL == "auto" else _KERNEL_IMPL


def configured_kernel_impl() -> str:
    """The configured mode (what the model asked for; the switch snapshot records this, so a bundle-less ``auto`` stays ``auto`` there)."""
    return _KERNEL_IMPL


def set_kernel_impl(mode: str) -> None:
    """Select the kernel implementation for this process (the model init applies ``model.kernel_impl``)."""
    global _KERNEL_IMPL
    if mode not in _IMPL_MODES:
        raise ValueError(f"kernel_impl must be one of {_IMPL_MODES}, got {mode!r}")
    _KERNEL_IMPL = mode


_WARNED: set[str] = set()

_NO_BUNDLE_CODE = "kernel_impl_auto_reference"
_FILE_PRESENT: dict[
    str, bool
] = {}  # bundle entry file exists: filled at model build (eager), read by compiled regions (no stat there)


def bundle_file_present(name: str) -> bool:
    """Whether bundle ``name``'s entry file is installed (cached at the first :func:`resolve_auto_impl`; ``True`` before that: the old behaviour)."""
    return _FILE_PRESENT.get(name, True)


def no_bundle_reason(device: torch.device | int | None = None) -> str | None:
    """Why NO bundle loads on this CUDA device (the bundle directories are absent, or none declares the device's arch), else ``None``.
    ``None`` without a CUDA device too (CPU has its own typed route). One bundle that loads here is enough for ``None``."""
    if not torch.cuda.is_available():
        return None
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    cap = tuple(torch.cuda.get_device_capability(*(() if dev.index is None else (dev,))))
    for spec in CUTE_SPECS.values():
        if (
            spec.path.is_file()
            and bundle_arch_refusal(spec.subdir, cap=cap, extra=spec.extra_capabilities) is None
        ):
            return None
    return f"no CuTe bundle is installed for sm_{cap[0]}{cap[1]} ({_CUTE})"


def resolve_auto_impl(device: torch.device | int | None = None) -> str:
    """``kernel_impl='auto'`` on a CUDA device no bundle loads on runs the plain-torch reference (``kernel_impl='reference'``; the configured mode stays ``auto`` in the switch snapshot), logged ONCE
    (typed ``kernel_impl_auto_reference``); an explicit ``reference`` is untouched. Returns the process mode afterwards. Called by the optimized
    load (``_backends.cute.loader.bind_own_switches``) right after the mode is set; a kernel-only entry still raises ``KernelUnavailable`` /
    ``BundleArchUnsupported``."""
    for n, spec in CUTE_SPECS.items():
        _FILE_PRESENT[n] = spec.path.is_file()
    global _AUTO_REFERENCE
    if _KERNEL_IMPL == "auto":
        why = no_bundle_reason(device)
        if why is not None:
            _AUTO_REFERENCE = True
            if _NO_BUNDLE_CODE not in _WARNED:
                _WARNED.add(_NO_BUNDLE_CODE)
                import logging

                logging.getLogger(__name__).warning(
                    "chi: %s: kernel_impl='auto' -> the plain-torch reference (%s)",
                    _NO_BUNDLE_CODE,
                    why,
                )
    return kernel_impl()


def kernel_impl_for(name: str) -> str:
    """``"cute"`` for every registered bundle; ``KeyError`` otherwise."""
    if name not in CUTE_SPECS:
        raise KeyError(name)
    return "cute"


# The nvidia-cutlass-dsl release the bundles are gated on (any 4.9.x). Another release: CuteDslVersionUnsupported (the torch
# reference only when asked for explicitly).
CUTE_DSL_REQUIRED = "4.9"


def _dsl_release_ok(version: str) -> bool:
    return version.startswith(CUTE_DSL_REQUIRED + ".")


def _dsl_flavor_reason() -> str | None:
    """Why the CuTe DSL's CUDA flavor does not match the torch build, else ``None``. ``nvidia-cutlass-dsl`` ships one build per CUDA major
    (``nvidia-cutlass-dsl-libs-cu12`` always, ``-cu13`` with the ``[cu13]`` extra) and loads the newest one its driver takes; next to a CUDA 13
    torch an install without ``-cu13`` compiles the kernels with the CUDA 12 flavor, which gives wrong results for some routes (the default
    class's periodic dense forces). ``cutlass.CUDA_VERSION.major`` is the loaded flavor; a DSL newer than torch, a CPU torch and a DSL
    that does not report the attribute are not this check's refusal."""
    try:
        import cutlass
        import torch
    except Exception:  # noqa: BLE001 -- no DSL / no torch here: not this check's refusal
        return None
    cuda = getattr(torch.version, "cuda", None)
    flavor = getattr(getattr(cutlass, "CUDA_VERSION", None), "major", None)
    if not cuda or flavor is None:
        return None
    torch_major = int(str(cuda).split(".")[0])
    if int(flavor) >= torch_major:
        return None
    return (
        f"nvidia-cutlass-dsl runs its CUDA {flavor} build under a CUDA {torch_major} torch: install nvidia-cutlass-dsl-libs-cu{torch_major} "
        f"(`pip install 'nvalchemi-models[cu{torch_major}]'`), or run the torch reference with kernel_impl='reference'"
    )


_CUTE_USABLE: bool | None = None
_CUTE_UNACCEPTED: str | None = (
    None  # the installed DSL's refusal message (an importable release other than CUTE_DSL_REQUIRED)
)


def _reference_requested() -> bool:
    """An EXPLICIT torch-reference run: ``kernel_impl='reference'`` or an active ``route_report.reference_allowed`` context."""
    from nvalchemi_models.models.chi._backends.cute.planning import route_report

    return kernel_impl() == "reference" or bool(route_report._REFERENCE_OK)


def cute_usable() -> bool:
    """Importable AND the targeted release (cached per process). An importable release other than :data:`CUTE_DSL_REQUIRED` raises
    :class:`CuteDslVersionUnsupported` (never a silent fallback to the reference); inside an explicit reference run it is False."""
    global _CUTE_USABLE, _CUTE_UNACCEPTED
    if _CUTE_USABLE is None:
        ok = cute_available()
        if ok:
            import cutlass

            version = str(getattr(cutlass, "__version__", ""))
            ok = _dsl_release_ok(version)
            if not ok:
                _CUTE_UNACCEPTED = (
                    f"cute_kernels: nvidia-cutlass-dsl {version} is not the release the bundles were gated on "
                    f"({CUTE_DSL_REQUIRED}.x): no silent torch fallback; run the torch "
                    "reference explicitly with kernel_impl='reference'"
                )
            else:
                why = _dsl_flavor_reason()
                if why is not None:
                    ok = False
                    _CUTE_UNACCEPTED = f"cute_kernels: {why}"
        _CUTE_USABLE = ok
    if _CUTE_UNACCEPTED is not None and not _reference_requested():
        raise CuteDslVersionUnsupported(_CUTE_UNACCEPTED)
    return _CUTE_USABLE


def dsl_unaccepted_reason() -> str | None:
    """Why the INSTALLED CuTe DSL may not serve the release kernels: an importable nvidia-cutlass-dsl other than :data:`CUTE_DSL_REQUIRED`
    (the bundles were gated on that release only; on another one part of the pipeline would compile and part would take torch: a mixed
    pipeline). ``None`` for an accepted release or no importable DSL (that case is the loader's own refusal). ``load_release`` refuses
    with it at load (code ``dsl_version_unsupported``) unless the torch reference is asked for; no environment variable needed."""
    try:
        import cutlass
    except Exception:  # noqa: BLE001 -- no DSL here: not this check's refusal
        return None
    version = str(getattr(cutlass, "__version__", ""))
    if _dsl_release_ok(version):
        return _dsl_flavor_reason()
    return f"nvidia-cutlass-dsl {version or '(unknown version)'} is not the release the kernels were gated on ({CUTE_DSL_REQUIRED}.x)"


def cute_available() -> bool:
    """Whether the CuTe DSL (``cutlass.cute``) can be imported in this process (the release check is :func:`cute_usable`)."""
    try:
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401
    except Exception:  # noqa: BLE001 -- any import failure means no DSL here
        return False
    return True


def _import_cute_module(spec: CuteSpec) -> Any:
    """Import the bundle's entry file as a private module (sibling files importable while it loads)."""
    require_bundle_arch(
        spec.subdir, extra=spec.extra_capabilities
    )  # every registry load (kernel(), release._kernels.registry_module): the declared archs only
    if not spec.path.is_file():
        raise FileNotFoundError(
            f"cute_kernels[{spec.name}]: CuTe port entry {spec.path} is missing"
        )
    if not cute_available():
        raise RuntimeError(
            f"cute_kernels[{spec.name}]: the CuTe DSL port needs the `cutlass.cute` package (nvidia-cutlass-dsl "
            f"{CUTE_DSL_REQUIRED}.x + nvidia-cutlass-dsl-libs-cu13, apache-tvm-ffi, cuda-python); install it or disable "
            "model.cute_kernels"
        )
    modname = f"chi_cute_{spec.name}"
    mod = sys.modules.get(modname)
    if mod is not None:
        return mod
    # the radial-gate saturation is compiled into the gate bundles: refuse a bundle without the soft clamp, check its knee
    note_bundle_loaded(spec.name)
    # so is the attention cutoff mode: refuse unported bundles
    _note_cutoff_loaded(spec.name)
    mspec = importlib.util.spec_from_file_location(modname, str(spec.path))
    mod = importlib.util.module_from_spec(mspec)
    dirs = [str(spec.directory), *(str(d) for d in spec.extra_dirs)]
    sys.path[:0] = dirs
    before = set(sys.modules)
    try:
        sys.modules[modname] = mod
        mspec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(modname, None)
        raise
    finally:
        # Bundles import their sibling files by BARE name (``chi_contract``, ``opt_small``, ...), and several bundles
        # ship files of the same name in different versions. Leaving those in ``sys.modules`` made the first-loaded
        # the image-list builder's ``chi_contract`` lacked the
        # rectangular checks the attention bundle imports -> ImportError at the first attention layer). The
        # entry module keeps references to what it imported; the global namespace is cleaned after each load.
        siblings = {}
        for name in set(sys.modules) - before:
            m = sys.modules.get(name)
            file = getattr(m, "__file__", None) or ""
            if name != modname and any(file.startswith(d) for d in dirs):
                siblings[name] = sys.modules.pop(name)
        mod._chi_bundle_siblings = siblings  # keep them alive with the entry
        for d in dirs:
            if d in sys.path:
                sys.path.remove(d)
    if not hasattr(mod, "run"):
        raise AttributeError(f"cute_kernels[{spec.name}]: {spec.path} has no run(...)")
    note_bundle_loaded(spec.name, mod)
    _note_cutoff_loaded(spec.name, mod)
    _prewarm_param_tails(mod)
    return mod


def _prewarm_param_tails(mod: Any) -> None:
    """Build the bundle's cached ``params`` tail ([delta, 0 x 7], ``cm_params_tail``) at load, outside any cudagraph pool.

    The tail is cached on its first (non-capturing) call. A bundle first called in a cudagraph-trees WARMUP run (the
    first call of a compiled region under ``CHI_VJP_CUDAGRAPH``) allocated it inside the graph pool, and the tree
    then failed with "tensor(s) in the cudagraph pool not tracked as outputs". The pool redirect is per thread, so the
    tail is built on a side thread (same device, synchronised before it is read)."""
    if not torch.cuda.is_available():
        return
    mods = [mod, *getattr(mod, "_chi_bundle_siblings", {}).values()]
    todo = [
        m
        for m in mods
        if callable(getattr(m, "cm_params_tail", None))
        and isinstance(getattr(m, "_CM_TAILS", None), dict)
    ]
    # the (dev, dtype, nd) dummy operands of the x6 GEMM impls: created on a kernel's first non-split call, which a
    # compiled region's cudagraph warmup can be the first to make (rank-dependent: it depends on the rank's plan)
    dummies = [
        m
        for m in mods
        if callable(getattr(m, "_dummy", None))
        and isinstance(getattr(m, "_DUMMY", None), dict)
        and m not in todo
    ]
    if not todo and not dummies:
        return
    dev = torch.cuda.current_device()

    def work() -> None:
        with torch.cuda.device(dev):
            params = torch.zeros(2, 4, dtype=torch.float32, device="cuda")
            for m in todo:
                m.cm_params_tail(params)
            d = torch.device("cuda", dev)
            for m in dummies:
                with contextlib.suppress(TypeError):  # another signature: left lazy
                    for dt in (torch.float32, torch.bfloat16, torch.int32):
                        for nd in (1, 2):
                            m._dummy(d, dt, nd)
            torch.cuda.synchronize(dev)

    import threading

    t = threading.Thread(target=work, name="chi-prewarm-tails")
    t.start()
    t.join()


class _CuteKernel:
    """``.run(*args)`` shim over a CuTe DSL bundle: every tensor made contiguous unless the bundle reads strides itself
    (:attr:`CuteSpec.strided`; several bundles flatten with ``stride[-1]`` only)."""

    def __init__(self, spec: CuteSpec, module: Any, device: torch.device | int | None):
        self.spec = spec
        self.module = module
        self._device = device

    def run(self, *args: Any, **kw: Any) -> None:
        args = list(args)
        if (
            not self.spec.strided
        ):  # a strided-contract bundle addresses the caller's layout itself (see CuteSpec)
            for i, a in enumerate(args):
                if torch.is_tensor(a) and not a.is_contiguous():
                    args[i] = (
                        a.contiguous()
                    )  # inputs: a copy is harmless; outputs are always fresh contiguous tensors
        return self.module.run(*args, **kw)


def _load_cute(name: str, device: torch.device | int | None) -> _CuteKernel:
    spec = CUTE_SPECS[name]
    return _CuteKernel(spec, _import_cute_module(spec), device)
