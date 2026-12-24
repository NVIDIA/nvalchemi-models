# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The periodic dense GEOMETRY GLUE bundle (``_kernels/<arch>/periodic_dense_geometry/kernel/common/periodic_tables_glue.py``): the CuTe ``prep`` launch (wrap +
the per-atom ``pos / cell / inv / pbc / amask / sid`` layout + the flag / virial zeroing) and the stress / gradient finish of the periodic dense
TILES route (``_backends/cute/periodic_dense/route.py``: ``glue_layout``, ``CapturedTableStep``), one arch-agnostic source compiled per device (sm100 / sm90 /
sm80), plus the package workspaces (:func:`_ws`) of the tiles backward.

A kernel-mode CUDA call whose glue did not load is the typed refusal of
:func:`note_missing_kernel` (``periodic_dense_kernel_unavailable``).
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path
from typing import Any

import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT, resolve_bundle_file

GLUE_FILE = KERNELS_ROOT / "common" / "periodic_dense_geometry" / "periodic_tables_glue.py"

_LOCK = threading.Lock()
_MOD: dict[str, Any] = {}


@torch._dynamo.disable  # host-side loader: Dynamo must not trace the bundle loads
def _load(
    which: str,
    path: Path,
    label: str,
    arch: int | None = None,
    extra: tuple[tuple[int, int], ...] = (),
) -> Any:
    """``arch``: the compute-capability major whose kernel file to load (None: the device's); a value other than the device's loads that arch's file.
    ``extra``: capabilities declared for THIS file on top of the bundle's ``kernel/<arch>/`` folders (``require_bundle_arch``'s ``extra``)."""
    if arch is not None and arch != torch.cuda.get_device_capability()[0]:
        which = f"{which}@sm{arch}0"
    with _LOCK:
        mod = _MOD.get(which)
        if mod is None and f"{which}_error" not in _MOD:
            try:
                if not torch.cuda.is_available():
                    raise RuntimeError("no CUDA device")
                from nvalchemi_models.models.chi._kernels._operations import (
                    cute_available,
                    require_bundle_arch,
                )

                if not cute_available():
                    raise RuntimeError("the CuTe DSL (cutlass.cute) does not import")
                require_bundle_arch(
                    path, cap=(arch, 0) if arch is not None else None, extra=extra
                )  # the table arch (H100 -> sm80) decides, not the device
                real = resolve_bundle_file(path, (arch, 0) if arch is not None else None)
                if not real.is_file():  # the arch layout has no <file> for this device (e.g. no H100 backward yet): the torch stand-in
                    raise FileNotFoundError(
                        f"{path.name}: no kernel for this architecture in _kernels/<arch>/{path.parent.name}/"
                    )
                spec = importlib.util.spec_from_file_location(f"_chi_{label}", str(real))
                loaded = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = loaded
                try:
                    spec.loader.exec_module(loaded)
                except BaseException:
                    sys.modules.pop(spec.name, None)
                    raise
                _MOD[f"{which}_file"] = f"{real.parent.name}/{real.name}"
                mod = _MOD[which] = loaded
            except Exception as e:  # noqa: BLE001 -- no DSL / no GPU / wrong arch: the caller keeps its torch stand-in
                _MOD[f"{which}_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return mod


def load_glue_backend(arch: int | None = None) -> Any:
    """The glue bundle module (the CuTe ``prep`` / finish launches) or None. ``arch``: default :func:`table_arch` of the current device (H100 loads
    the bundle under the sm80 declaration, as it always did)."""
    if arch is None and torch.cuda.is_available():
        arch = table_arch(torch.device("cuda", torch.cuda.current_device()), True)
    from nvalchemi_models.models.chi._kernels._operations import _BW

    # The glue is one arch-agnostic source under kernel/common (CUDA cores only), compiled natively per arch; its archs are declared in
    # registry.FLAT_BUNDLE_CAPS (the bundle has no kernel/<arch> folder).
    return _load("glue", GLUE_FILE, "periodic_tables_glue", arch, extra=_BW)


def loaded_file(which: str, arch: int | None = None) -> str | None:
    """The bundle file ``which`` ("glue") was loaded from, as ``kernel/<arch>/<name>`` (the engagement proof of the arch layout), or None."""
    if (
        arch is None and torch.cuda.is_available()
    ):  # the table arch, as the loaders use it (H100: the sm80 file)
        arch = table_arch(torch.device("cuda", torch.cuda.current_device()), True)
    if arch is not None and arch != torch.cuda.get_device_capability()[0]:
        which = f"{which}@sm{arch}0"
    return _MOD.get(f"{which}_file")


def backend_error(which: str, arch: int | None = None) -> str | None:
    """Why ``which`` ("glue") did not load (None: loaded or not tried yet); ``arch`` as in :func:`loaded_file`."""
    if (
        arch is None and torch.cuda.is_available()
    ):  # the table arch, as the loaders use it (H100: the sm80 file)
        arch = table_arch(torch.device("cuda", torch.cuda.current_device()), True)
    if (
        arch is not None
        and torch.cuda.is_available()
        and arch != torch.cuda.get_device_capability()[0]
    ):
        which = f"{which}@sm{arch}0"
    return _MOD.get(f"{which}_error")


# BundleUnsupported.code of a kernel-mode CUDA call whose periodic tables bundle did not load (the release runtime raises it as the typed
# ``PeriodicDenseRouteRefused`` with this code)
PERIODIC_DENSE_KERNEL_UNAVAILABLE = "periodic_dense_kernel_unavailable"


def note_missing_kernel(which: str, where: str, arch: int | None = None) -> None:
    """A CUDA call in kernel mode (``kernel_impl`` not ``reference``) whose bundle module ``which`` did not load: the TYPED refusal
    ``BundleUnsupported(code="periodic_dense_kernel_unavailable")`` naming the seam and the load error, never the torch stand-in behind an installed
    seam (the stand-ins stay the CPU / ``kernel_impl: reference`` route and the tests' oracle)."""
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

    raise BundleUnsupported(
        f"{where}: periodic_dense_geometry {which} bundle did not load ({backend_error(which, arch) or 'not loaded'}); no torch stand-in "
        "behind a kernel-mode call",
        PERIODIC_DENSE_KERNEL_UNAVAILABLE,
    )


def _native_mode() -> bool:
    from nvalchemi_models.models.chi._kernels._operations import kernel_impl

    return kernel_impl() != "reference"


# H100 loads the glue under the sm80 declaration (unchanged since the table kernels: one source, compiled for the device it runs on)
_TABLE_ARCH = {9: 8}


def table_arch(dev, high_precision: bool) -> int | None:
    """The compute-capability major the glue is loaded under for ``dev`` (both precision classes load the same file); None off CUDA."""
    if torch.device(dev).type != "cuda":
        return None
    cc = torch.cuda.get_device_capability(dev)[0]
    return _TABLE_ARCH.get(cc, cc)


_WS: dict = {}  # (kind, key, device) -> one flat buffer, grown to a power of two (bundle_state.PACKAGE_ARENAS: freed by release_all)
_WS_RETIRED: list = []  # displaced by growth / drop_ws: a captured graph may still read them (bundle_state.PACKAGE_RETIRED)


def _ws(kind: str, key, shape, dev) -> torch.Tensor:
    """A ``shape`` view of the (kind, key, device) workspace: one flat buffer per name, grown to a power of two and reused by every call that
    fits (a CUDA-graph replay reads the same storage; no per-call allocation on the release path). ``kind`` / ``key`` separate the tensors
    that are alive at the same time (the forward tables of one step are keyed by envelope). The per-SHAPE dict kept every atom count's N^2 tables for the process (A100, auto route = tables: 28.4 GiB after six
    sizes); growth moves the old buffer to ``_WS_RETIRED``."""
    numel = 1
    for s in shape:
        numel *= int(s)
    k = (kind, key, str(dev))
    dt = torch.int32 if kind in ("maxcount", "amask", "sid") else torch.float32
    buf = _WS.get(k)
    if buf is None or buf.numel() < numel or buf.dtype != dt:
        if buf is not None:
            _WS_RETIRED.append(buf)
        buf = _WS[k] = torch.empty(
            (1 << max(int(numel) - 1, 1).bit_length(),), dtype=dt, device=dev
        )
    return buf[:numel].view(*shape)


def drop_ws(kinds: tuple[str, ...] | None = None) -> None:
    """Move the workspaces of ``kinds`` (all when None) to ``_WS_RETIRED``: the next call re-allocates them; the memory goes back at
    ``bundle_state.release_retired`` once no counted CUDA graph is live (a captured step may still read them)."""
    for k in [k for k in _WS if kinds is None or k[0] in kinds]:
        _WS_RETIRED.append(_WS.pop(k))  # noqa: PERF401  pops while it retires: kept as the loop (codegen-neutral rule)
