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

"""Loader of multi-file bundles by path.

A bundle is a directory with an ``ENTRY`` / ``kernel.py`` entry file and sibling modules it imports by bare name (``kernel/``, or in
the arch layout ``kernel/<sm100|sm90|sm80>/`` with ``kernel/common/`` importable beside it: :mod:`nvalchemi_models.models.chi._kernels._layout`). The entry
is imported with its directory on ``sys.path`` under a path-unique module name (two bundles never share state), a
same-named module of another bundle is shadowed while it imports, and the sibling modules are kept out of the global
``sys.modules`` afterwards (``mod._chi_bundle_siblings``). The routing constants of the GEMM engines are checked after the
import against the values the bundles were gated with (:data:`_PHASE_CONSTANTS`). Imports only stdlib, torch (not at all
here) and ``nvalchemi_models.models.chi._cute``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from pathlib import Path
from typing import Any

from nvalchemi_models.models.chi._kernels._layout import (
    DEFAULT_ARCH,
    ENTRY_FILE,
    entry_name,
    is_arch_layout,
    resolve_kernel_dir,
)
from nvalchemi_models.models.chi._kernels._operations import BUNDLES, require_bundle_arch
from nvalchemi_models.models.chi._layers.attention.gate_clamp import note_bundle_loaded

__all__ = [
    "BUNDLES",
    "LOCK",
    "import_bundle",
    "import_entry",
]

LOCK = threading.RLock()

# (sibling module, constant) -> the value the gated routing reads (checked after the import)
_PHASE_CONSTANTS = {
    ("ge_main", "EARLY_DEFAULT"): 4,
    ("ge_narrow", "MIN_KT_PER_CTA"): 3,
    ("ge_narrow", "EARLY_DEFAULT"): 0,
    ("ge_narrow", "RAW_DEFAULT"): 1,
    ("ge_narrow", "MAX_STAGES"): 12,
    ("attn_list", "_MINBLK"): True,
}
_SIBLING_PREFIXES = ("", "sv_")


def import_entry(path: str | os.PathLike) -> Any:
    """Import a bundle's entry file (a directory with ``ENTRY`` / ``kernel.py``, or a ``.py``) by path, its directory on
    ``sys.path`` while it executes (sibling imports), under a module name unique to the path."""
    op = _op_name(path)
    path = Path(path).resolve() if op is None else path
    require_bundle_arch(
        path
    )  # a shipped op loads only on its declared archs (registry.bundle_capabilities), before any resolve / import
    extras: tuple[Path, ...] = ()
    if op is not None or path.is_dir():
        path, extras = resolve_kernel_dir(
            path, root=BUNDLES
        )  # an op: <arch>/<op>/ (+ common/<op>/) or common/<op>/; a candidate directory: itself
        path = path / (entry_name(path, BUNDLES) or "kernel.py")
    if not path.is_file():
        raise FileNotFoundError(f"release bundle: no entry file {path}")
    name = f"_chi_release_{abs(hash(str(path))):x}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    dirs = [str(path.parent), *(str(e) for e in extras)]
    sys.path[:0] = dirs
    try:
        spec.loader.exec_module(mod)
    finally:
        for d in dirs:
            if d in sys.path:
                sys.path.remove(d)
    return mod


def _op_name(path: str | os.PathLike) -> str | None:
    """``path`` itself when it is an op name (a plain string without a separator), else ``None``."""
    return (
        path if isinstance(path, str) and path and "/" not in path and os.sep not in path else None
    )


def _sibling(siblings: dict, name: str) -> Any | None:
    for prefix in _SIBLING_PREFIXES:
        mod = siblings.get(prefix + name)
        if mod is not None:
            return mod
    return None


def import_bundle(
    path: str | os.PathLike, *, gate_bundle: str | None = None, lazy_siblings: tuple = ()
) -> Any:
    """Import a bundle with its siblings ISOLATED and its lazy sibling imports resolved NOW (while its directory is on
    ``sys.path``); the imported routing constants checked. Sibling
    names are removed from ``sys.modules`` afterwards (``mod._chi_bundle_siblings``), a same-named module of another
    bundle is shadowed during the import. ``gate_bundle``: the bundle name for the radial-gate clamp loader hook
    (default: the name of a shipped ``_kernels/<arch>/<op>/kernel`` directory). ``lazy_siblings``: sibling modules the bundle imports INSIDE
    functions at call time (``from backend721_tc2 import ...``): they are imported now and stay in ``sys.modules``."""
    op = _op_name(path)
    if op is None:
        path = Path(path).expanduser().resolve()
        kdir = path if path.is_dir() else path.parent
        if is_arch_layout(kdir, BUNDLES):  # an op directory or a file in one: <root>/<arch>/<op>/
            op = kdir.name
            root, extras = resolve_kernel_dir(kdir, root=BUNDLES)
        else:  # a candidate directory / file outside the root
            root, extras = resolve_kernel_dir(kdir) if path.is_dir() else (path.parent, ())
    else:
        root, extras = resolve_kernel_dir(op, root=BUNDLES)
    if gate_bundle is None and op is not None:
        gate_bundle = op
    if gate_bundle is not None:
        note_bundle_loaded(gate_bundle)
    dirs = (root, *extras)
    names = {p.stem for d in dirs for p in d.glob("*.py")} | (
        {p.stem for p in (Path(BUNDLES) / DEFAULT_ARCH / op).glob("*.py")}
        if op is not None and (root / ENTRY_FILE).is_file()
        else set()
    )  # an op with a per-arch common/<op>/entry.py imports its Blackwell siblings from sm100/<op>/
    shadowed = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    before = set(sys.modules)
    sys.path[:0] = [str(d) for d in dirs]
    mod = None
    siblings: dict = {}
    try:
        mod = import_entry(path)
        for lazy in lazy_siblings:
            importlib.import_module(lazy)
    finally:
        for name in set(sys.modules) - before:
            file = getattr(sys.modules.get(name), "__file__", None) or ""
            if any(file.startswith(str(d) + os.sep) for d in dirs):
                if name in lazy_siblings:
                    siblings[name] = sys.modules[name]  # stays resident (see ``lazy_siblings``)
                else:
                    siblings[name] = sys.modules.pop(name)
        sys.modules.update(shadowed)
        for d in dirs:
            if str(d) in sys.path:
                sys.path.remove(str(d))
    mod._chi_bundle_siblings = siblings
    if gate_bundle is not None:
        note_bundle_loaded(gate_bundle, mod)
    for (sib, const), want in _PHASE_CONSTANTS.items():
        got = getattr(_sibling(siblings, sib), const, want)
        if got != want:
            raise RuntimeError(
                f"release bundle {root}: {sib}.{const} = {got!r}, the gated routing needs {want!r}"
            )
    return mod
