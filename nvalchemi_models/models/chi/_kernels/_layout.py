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

"""Where the CuTe DSL kernels live: ``_kernels/<arch>/<op>/`` (stdlib only; ``torch`` is imported lazily, for the device capability).

* ``<arch>`` is a backend folder (:data:`ARCH_CAPS`: ``sm100`` / ``sm90`` / ``sm80``) or ``common`` (single-source files compiled for
  several archs through constexpr switches, importable beside the arch folder). An op WITHOUT the device's folder has no kernel for
  that arch (callers take their torch reference through their usual availability checks).
* ``<op>`` is the operation's directory (no ``__init__.py``): kernel files import their siblings by bare name, the loaders put the
  entry directory (and ``common/<op>/``) on ``sys.path`` and keep the siblings out of the global ``sys.modules``.
* The entry file of each ``(arch, op)`` directory is the :data:`ENTRIES` table (``"file.py"`` or ``"file.py::run"``). An op with a
  per-arch host dispatcher keeps it as ``common/<op>/entry.py``; it picks ``<arch>/<op>/`` itself.
* A flat kernel directory given by path outside :data:`KERNELS_ROOT` keeps the flat layout: its own ``ENTRY`` (or ``kernel.py``) and its
  sources directly in the directory.

:func:`resolve_kernel_dir` maps an op (or an op directory) to the directory its entry is imported from plus the extra sibling
directories; :func:`resolve_bundle_file` maps ``"<op>/<file>"`` to the arch folder that holds it for a capability.

:data:`ARCH_CAPS` (the capabilities each backend folder serves) and :data:`ENTRIES` (the entry file of every folder / op) are tables.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "ARCH_CAPS",
    "ARCH_DIRS",
    "COMMON_DIR",
    "DEV_ONLY_BUNDLES",
    "ENTRIES",
    "ENTRY_FILE",
    "KERNELS_ROOT",
    "arch_dir_name",
    "entry_name",
    "entry_row",
    "has_arch_kernel",
    "is_arch_layout",
    "is_kernel_file",
    "op_archs",
    "op_dir",
    "op_dirs",
    "op_present",
    "register_entries",
    "resolve_bundle_file",
    "resolve_kernel_dir",
]

KERNELS_ROOT = Path(__file__).resolve().parents[1] / "_kernels"  # <family>/_kernels
COMMON_DIR = "common"
ENTRY_FILE = "entry.py"  # an op's per-arch host dispatcher (common/<op>/entry.py)
DEFAULT_ARCH = "sm100"  # no CUDA device: the arch every kernel is built for

# BEGIN GENERATED (mr_layout_kernels.py): backend arch folder -> the capabilities it serves
ARCH_CAPS: dict[str, tuple[tuple[int, int], ...]] = {
    "sm100": ((10, 0), (10, 3)),
    "sm90": ((9, 0),),
    "sm80": ((8, 0), (8, 6), (8, 9)),
}
# END GENERATED
ARCH_DIRS: dict[int, str] = {
    c[0]: d for d, caps in ARCH_CAPS.items() for c in caps
}  # compute-capability major -> folder

# BEGIN GENERATED (mr_layout_kernels.py): (arch folder, op) -> the entry file of that directory ("file.py" or "file.py::run")
ENTRIES: dict[tuple[str, str], str] = {
    ("common", "displacement_moments_backward"): "dispatch.py::run",
    ("common", "displacement_moments_forward"): "chi_dispatch.py::run",
    ("sm100", "embedding_backward"): "kernel.py",
    ("sm90", "embedding_backward"): "kernel.py::run",
    ("sm80", "embedding_backward"): "kernel.py::run",
    ("sm90", "embedding_forward"): "kernel.py::run",
    ("sm80", "embedding_forward"): "kernel.py::run",
    ("common", "embedding_forward"): "entry.py::run",
    ("sm100", "embedding_gemm_six_term"): "entry.py",
    ("sm90", "embedding_gemm_six_term"): "entry.py",
    ("sm80", "embedding_gemm_six_term"): "entry.py",
    ("sm100", "layer_gemm_backward"): "entry.py",
    ("sm90", "layer_gemm_backward"): "entry.py",
    ("sm80", "layer_gemm_backward"): "entry.py",
    ("sm100", "layer_gemm_backward_high_precision"): "entry.py",
    ("sm90", "layer_gemm_backward_high_precision"): "entry.py",
    ("sm80", "layer_gemm_backward_high_precision"): "entry.py",
    ("sm100", "layer_gemm_forward"): "entry.py",
    ("sm90", "layer_gemm_forward"): "entry.py",
    ("sm80", "layer_gemm_forward"): "entry.py",
    ("sm100", "layer_gemm_forward_high_precision"): "entry.py",
    ("sm90", "layer_gemm_forward_high_precision"): "entry.py",
    ("sm80", "layer_gemm_forward_high_precision"): "entry.py",
    ("sm90", "list_attention_backward"): "kernel.py::run",
    ("sm80", "list_attention_backward"): "entry.py::run",
    ("common", "list_attention_backward"): "entry.py::run",
    ("sm90", "list_attention_backward_high_precision"): "entry.py::run",
    ("sm80", "list_attention_backward_high_precision"): "entry.py::run",
    ("common", "list_attention_backward_high_precision"): "entry.py::run",
    ("sm90", "list_attention_forward"): "kernel.py::run",
    ("sm80", "list_attention_forward"): "kernel.py::run",
    ("common", "list_attention_forward"): "entry.py::run",
    ("sm90", "list_attention_forward_high_precision"): "kernel.py::run",
    ("sm80", "list_attention_forward_high_precision"): "kernel.py::run",
    ("common", "list_attention_forward_high_precision"): "entry.py::run",
    ("common", "list_images"): "entry.py",
    ("sm100", "mlp_down_backward_high_precision_large"): "entry.py",
    ("sm90", "mlp_down_backward_high_precision_large"): "entry.py::run",
    ("sm80", "mlp_down_backward_high_precision_large"): "entry.py::run",
    ("common", "mlp_down_backward_high_precision_large"): "entry.py",
    ("sm100", "output_heads"): "kernel.py::run",
    ("sm90", "output_heads"): "kernel.py::run",
    ("sm80", "output_heads"): "kernel.py::run",
    ("common", "output_heads"): "entry.py",
    ("sm100", "periodic_dense_attention_backward"): "entry.py::run",
    ("sm90", "periodic_dense_attention_backward"): "entry.py::run",
    ("sm80", "periodic_dense_attention_backward"): "entry.py::run",
    ("sm100", "periodic_dense_attention_backward_high_precision"): "dispatch.py::run",
    ("sm100", "periodic_dense_attention_forward"): "dispatch.py::run",
    ("common", "periodic_pair_tiles_build"): "periodic_tiles_build.py::run",
    ("common", "periodic_pair_tiles_build_backward"): "periodic_tiles_build_bwd.py::run",
}
# END GENERATED


def register_entries(rows: dict[tuple[str, str], str]) -> None:
    """Add ``(arch folder, op) -> entry file`` rows to :data:`ENTRIES` for ops whose rows are
    declared outside this module. A row already present with another value raises ``ValueError``."""
    for key, row in rows.items():
        if ENTRIES.get(key, row) != row:
            raise ValueError(
                f"entry row {key} is already registered as {ENTRIES[key]!r}, not {row!r}"
            )
        ENTRIES[key] = row


# Ops that are NOT shipped in the wheel (none: the D3 / D4 dispersion kernels are not in this tree). ``test_release_rules.py`` reads
# this tuple as a literal.
DEV_ONLY_BUNDLES = ()

_DIRS = (*ARCH_CAPS, COMMON_DIR)


def _capability(cap: tuple[int, int] | None) -> tuple[int, int] | None:
    if cap is not None:
        return cap
    try:
        import torch  # noqa: PLC0415 -- lazy: the layout helpers are stdlib-only otherwise

        if torch.cuda.is_available():
            return torch.cuda.get_device_capability(torch.cuda.current_device())
    except Exception:  # noqa: BLE001 -- no CUDA runtime: the default below
        return None
    return None


def arch_dir_name(cap: tuple[int, int] | None = None) -> str | None:
    """The arch folder of capability ``cap`` (default: the current CUDA device; no device -> :data:`DEFAULT_ARCH`), from
    :data:`ARCH_CAPS`. ``None`` for a capability no backend folder serves (e.g. sm_120)."""
    c = _capability(cap)
    if c is None:
        return DEFAULT_ARCH
    c = (int(c[0]), int(c[1]))
    for d, caps in ARCH_CAPS.items():
        if c in caps:
            return d
    return ARCH_DIRS.get(
        c[0]
    )  # any other capability of a served major uses that major's folder (as before the move)


def _is_op_name(kernel: str | os.PathLike) -> bool:
    return isinstance(kernel, str) and bool(kernel) and "/" not in kernel and os.sep not in kernel


def _locate(
    path: str | os.PathLike, root: Path | None = None
) -> tuple[str, str, tuple[str, ...]] | None:
    """``(arch folder, op, rest)`` of a path under ``root`` (default :data:`KERNELS_ROOT`), else ``None``."""
    p = Path(path)
    r = Path(root) if root is not None else KERNELS_ROOT
    try:
        parts = p.resolve().relative_to(r.resolve()).parts
    except ValueError:
        return None
    if len(parts) < 2 or parts[0] not in _DIRS:
        return None
    return parts[0], parts[1], tuple(parts[2:])


def op_dir(op: str, arch: str, root: Path | None = None) -> Path:
    """``<root>/<arch>/<op>`` (it may not exist)."""
    return (Path(root) if root is not None else KERNELS_ROOT) / arch / op


def op_dirs(op: str, root: Path | None = None) -> tuple[Path, ...]:
    """Every existing directory of ``op`` (arch folders, then ``common``)."""
    return tuple(d for d in (op_dir(op, a, root) for a in _DIRS) if d.is_dir())


def op_archs(op: str, root: Path | None = None) -> tuple[str, ...]:
    """The arch folders (not ``common``) ``op`` has."""
    return tuple(a for a in ARCH_CAPS if op_dir(op, a, root).is_dir())


def op_present(op: str, root: Path | None = None) -> bool:
    """Whether ``op`` has any directory in this package."""
    return bool(op_dirs(op, root))


def is_kernel_file(path: str | os.PathLike, root: str | os.PathLike | None = None) -> bool:
    """Whether ``path`` is a file inside an op directory under ``root`` (not a module of the ``_kernels`` package itself)."""
    r = str(root if root is not None else KERNELS_ROOT)
    s = str(path or "")
    if not s.startswith(r.rstrip(os.sep) + os.sep):
        return False
    parts = Path(s[len(r.rstrip(os.sep)) + 1 :]).parts
    return len(parts) >= 3 and parts[0] in _DIRS


def entry_name(d: str | os.PathLike, root: Path | None = None) -> str | None:
    """The entry file name of directory ``d``: its :data:`ENTRIES` row (an op directory), its ``ENTRY`` file (a flat kernel directory
    given by path), else ``None``."""
    loc = _locate(d, root)
    if loc is not None and not loc[2]:
        row = ENTRIES.get((loc[0], loc[1]))
        return row.split("::")[0].strip() if row else None
    e = Path(d) / "ENTRY"
    return e.read_text().strip().split("::")[0].strip() if e.is_file() else None


def entry_row(d: str | os.PathLike, root: Path | None = None) -> str | None:
    """The whole :data:`ENTRIES` row of op directory ``d`` (``"file.py"`` or ``"file.py::run"``), else ``None``."""
    loc = _locate(d, root)
    return ENTRIES.get((loc[0], loc[1])) if loc is not None and not loc[2] else None


def _has_entry(d: Path, root: Path | None) -> bool:
    return entry_name(d, root) is not None or (d / "kernel.py").is_file()


def is_arch_layout(kernel: str | os.PathLike, root: Path | None = None) -> bool:
    """``kernel`` is an op (a name, or a directory under the kernels root) rather than a flat kernel directory."""
    return _is_op_name(kernel) or _locate(kernel, root) is not None


def resolve_kernel_dir(
    kernel: str | os.PathLike, cap: tuple[int, int] | None = None, root: Path | None = None
) -> tuple[Path, tuple[Path, ...]]:
    """``(entry dir, extra sibling dirs)`` for capability ``cap``.

    ``kernel`` is an op name (resolved for ``cap``: ``common/<op>/`` when it holds the per-arch dispatcher :data:`ENTRY_FILE`, else
    ``<arch>/<op>/`` with ``common/<op>/`` as an extra sibling directory when present, else ``common/<op>/`` alone for a single-source
    op), an op directory ``<root>/<arch>/<op>`` (that directory, plus ``common/<op>/`` beside an arch folder), or a flat kernel directory
    outside the root (itself, no extras). Raises ``FileNotFoundError`` when the op has no kernel for the arch."""
    r = Path(root) if root is not None else KERNELS_ROOT
    if not _is_op_name(kernel):
        d = Path(kernel)
        loc = _locate(d, r)
        if loc is None:
            return d, ()
        arch, op, rest = loc
        if rest:
            return d, ()
        common = op_dir(op, COMMON_DIR, r)
        return d, ((common,) if arch != COMMON_DIR and common.is_dir() else ())
    op = str(kernel)
    common = op_dir(op, COMMON_DIR, r)
    if (common / ENTRY_FILE).is_file():  # a per-arch host dispatcher picks <arch>/<op>/ itself
        return common, ()
    name = arch_dir_name(cap)
    if name is not None and op_dir(op, name, r).is_dir():
        return op_dir(op, name, r), ((common,) if common.is_dir() else ())
    if common.is_dir() and (_has_entry(common, r) or not op_archs(op, r)):
        return (
            common,
            (),
        )  # a common-only op: its single-source kernel serves every arch it declares
    raise FileNotFoundError(
        f"kernel op {op}: no kernel for {name or cap} (no {op_dir(op, str(name), r)} folder)"
    )


def has_arch_kernel(
    kernel: str | os.PathLike, cap: tuple[int, int] | None = None, root: Path | None = None
) -> bool:
    """Whether ``kernel`` has a kernel for ``cap`` (a flat kernel directory: always True; the callers' own arch checks apply)."""
    try:
        resolve_kernel_dir(kernel, cap, root)
    except FileNotFoundError:
        return False
    return True


def resolve_bundle_file(
    path: str | os.PathLike, cap: tuple[int, int] | None = None, root: Path | None = None
) -> Path:
    """Where a kernel file lives for capability ``cap``: ``"<op>/<file>"`` -> ``<arch>/<op>/<file>``, then ``common/<op>/<file>`` (the
    arch folder's path when neither exists). A path under the root that exists, or any path outside it, is returned unchanged; a
    missing one under the root is searched by its op and file name."""
    r = Path(root) if root is not None else KERNELS_ROOT
    if isinstance(path, str) and not os.path.isabs(path) and len(Path(path).parts) == 2:
        op, f = Path(path).parts
    else:
        p = Path(path)
        loc = _locate(p, r)
        if loc is None or p.is_file() or len(loc[2]) != 1:
            return p
        op, f = loc[1], loc[2][0]
    name = arch_dir_name(cap)
    for sub in (name, COMMON_DIR):
        if sub is not None and (op_dir(op, sub, r) / f).is_file():
            return op_dir(op, sub, r) / f
    return op_dir(op, name or COMMON_DIR, r) / f
