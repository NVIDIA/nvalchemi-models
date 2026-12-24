# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The module-level GPU state of the loaded kernel bundles, and its release.

Bundle modules keep scratch workspaces / plans at module level (shared by every runtime of the process). The convention:

* ``_ARENA`` (dict): the LIVE cached workspaces / plans, at most one per (name, device), replaced when a call needs another shape or more room;
* ``_retired`` (list): what a replacement displaced. A captured CUDA graph may still reference it, so it is never freed on replacement.

:func:`release_retired` frees every ``_retired`` list, :func:`release_all` also every ``_ARENA``, both only when no counted CUDA graph is live
(:func:`.graph_count.live` == 0). ``reset_periodic_dense`` / ``close`` call :func:`release_all`, so a runtime that is reset gives its memory back.

The loaders keep a bundle's sibling modules out of ``sys.modules`` and a bundle may import a sibling by name only (``from periodic_bwd_six_term_large_n import run``), so
:func:`bundle_module_dicts` reaches the module dicts transitively: from every loaded module, every module-typed global under ``_kernels/`` and
every bundle-defined function's ``__globals__`` (through functools wrappers).
"""

from __future__ import annotations

import inspect
import logging
import sys
import weakref
from pathlib import Path

import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT, is_kernel_file

# The process-wide count of live CUDA graphs.
#
# A captured graph records the device addresses of every buffer its kernels touch, including the scratch workspaces the kernel bundles keep at
# module level and share across every runtime of the process. Such a workspace may be freed only when no graph that could have recorded it is
# alive. Every ``torch.cuda.CUDAGraph`` constructed in ``chi`` is counted here for the graph object's lifetime (:func:`count_graph`, right after
# the construction; ``test_graph_count.py`` fails a construction site without it), and :mod:`.bundle_state` frees retired /
# cached bundle workspaces only at :func:`live` == 0.

_log = logging.getLogger(__name__)
_LIVE = [0]  # a list, so a test can monkeypatch one object that every alias reads
_WARNED: list[bool] = []


def held() -> None:
    """One more live graph (prefer :func:`count_graph`, which also schedules the decrement)."""
    _LIVE[0] += 1


def dropped() -> int:
    """One live graph fewer; at 0 the retired bundle workspaces are freed. Returns the bytes freed."""
    _LIVE[0] = max(0, _LIVE[0] - 1)
    if _LIVE[0]:
        return 0

    return release_retired()


def count_graph(g) -> None:
    """Count ``g`` (a just-constructed ``torch.cuda.CUDAGraph``) as live until the object is collected, on every path that drops it (a replaced
    or evicted capture, a failed capture, a caller letting it go). A graph that cannot be weak-referenced stays counted for the process (memory
    only, the safe direction), logged once."""
    held()
    try:
        weakref.finalize(g, dropped)
    except TypeError:
        if not _WARNED:
            _WARNED.append(True)
            _log.warning(
                "graph_count: a CUDA graph is not weak-referenceable; the bundles' retired workspaces stay held for the process"
            )


_HELD_FOR_PROCESS: set[str] = set()


def hold_for_process(reason: str) -> None:
    """Count one graph for the rest of the process, once per ``reason``: for CUDA graphs this module cannot watch (Inductor cudagraph
    trees: ``torch.compile`` with ``triton.cudagraphs`` / ``mode="reduce-overhead"``; they live in Inductor's tree manager). The bundles'
    retired / cached workspaces are then never freed in this process (still bounded by their power-of-two growth)."""
    if reason not in _HELD_FOR_PROCESS:
        _HELD_FOR_PROCESS.add(reason)
        held()


def foreign_graphs() -> bool:
    """CUDA graphs recorded by a training framework (for example Megatron's) record buffers too and are not constructed through ``chi``."""
    import sys

    if "megatron.core.transformer.cuda_graphs" not in sys.modules:
        return False
    try:
        return bool(
            sys.modules[
                "megatron.core.transformer.cuda_graphs"
            ]._CudagraphGlobalRecord.cudagraph_created
        )
    except Exception:  # noqa: BLE001 - a megatron without that record: assume graphs exist (the safe direction)
        return True


def live() -> int:
    """The number of live counted CUDA graphs."""
    return _LIVE[0]


_SIDE: dict = {}


def side_stream(device):
    """The process's one side stream per device for capture warmups. A NEW ``torch.cuda.Stream`` per capture leaks: the first cuBLAS call on a
    stream allocates a workspace PyTorch caches per (handle, stream) and never frees with the stream. Captures are serial within a process, so one stream serves them all."""
    import torch

    dev = torch.device(device)
    key = (dev.type, torch.cuda.current_device() if dev.index is None else dev.index)
    s = _SIDE.get(key)
    if s is None:
        s = _SIDE[key] = torch.cuda.Stream(dev)
    return s


BUNDLES = KERNELS_ROOT
# the package this kernel package ships in, from this module's own name (the family root, so a renamed or
# re-rooted package still matches: a literal prefix would match nothing and release_all would miss the bundle modules the package holds;
_ROOT = __name__.rsplit("._backends.", 1)[
    0
]  # the family package (this module is <family>._backends.cute.planning.kernel_state)


def _in_bundles(path, root: str) -> bool:
    return bool(path) and is_kernel_file(
        path, root
    )  # a file of an op directory, not a _kernels package module


def bundle_module_dicts(root: Path | str | None = None) -> list[dict]:
    """Every module dict of a LOADED bundle (a file under ``root``, default the kernel package's ``_kernels/``), found from ``sys.modules``: the
    bundle modules registered there, the bundle modules / functions held by any loaded ``chi`` module's globals and, transitively, by each
    bundle module's globals; both two levels into dict / list / tuple values (the loaders' ``_MOD`` registries, arch_entry's
    ``_ENTRY = {cc: (module, fn)}``) and through functions' ``__globals__``."""
    root = str(root or BUNDLES)
    stack: list[dict] = []

    def seed(v, depth: int = 0) -> None:
        if isinstance(v, type(sys)):
            if _in_bundles(getattr(v, "__file__", ""), root):
                stack.append(vars(v))
            return
        if isinstance(v, (dict, list, tuple)):
            if depth < 2:
                for x in list(v.values() if isinstance(v, dict) else v):
                    seed(x, depth + 1)
            return
        f = (
            inspect.unwrap(v) if callable(v) else None
        )  # functools wrappers -> the defining function
        code = getattr(f, "__code__", None)
        if code is not None and _in_bundles(code.co_filename, root):
            stack.append(f.__globals__)

    for name, m in list(sys.modules.items()):
        if m is None:
            continue
        if _in_bundles(getattr(m, "__file__", ""), root):
            stack.append(vars(m))
        elif name == _ROOT or name.startswith((_ROOT + ".", "_chi")):
            for v in list(vars(m).values()):
                seed(v)
    out, seen = [], set()
    while stack:
        d = stack.pop()
        if id(d) in seen:
            continue
        seen.add(id(d))
        out.append(d)
        for v in list(d.values()):
            seed(v)
    return out


def _tensor_bytes(x, seen: set, depth: int = 0, cuda_only: bool = False) -> int:
    """The bytes of the distinct tensor storages in ``x`` (tensors, nested dict / list / tuple values, objects' attributes; depth-limited;
    ``cuda_only``: CUDA storages only)."""
    if torch.is_tensor(x):
        if cuda_only and not x.is_cuda:
            return 0
        s = x.untyped_storage()
        if s.data_ptr() in seen:
            return 0
        seen.add(s.data_ptr())
        return s.nbytes()
    if depth > 4:
        return 0
    if isinstance(x, dict):
        return sum(_tensor_bytes(v, seen, depth + 1, cuda_only) for v in list(x.values()))
    if isinstance(x, (list, tuple)):
        return sum(_tensor_bytes(v, seen, depth + 1, cuda_only) for v in list(x))
    d = getattr(x, "__dict__", None)
    if (
        isinstance(d, dict)
        and not isinstance(x, type)
        and not callable(x)
        and not isinstance(x, type(sys))
    ):
        return sum(_tensor_bytes(v, seen, depth + 1, cuda_only) for v in list(d.values()))
    return 0


# retired lists of the kernel package's own modules (not bundle files): (module name, global)
PACKAGE_RETIRED = (
    (
        "nvalchemi_models.models.chi._backends.cute.embedding.displacement_moments",
        "_DM_FWD_WS_RETIRED",
    ),
    ("nvalchemi_models.models.chi._backends.cute.periodic_dense.geometry", "_WS_RETIRED"),
    ("nvalchemi_models.models.chi._backends.cute.periodic_dense.tiles", "_retired"),
)
# list-typed weight-entry caches of the bundles (most recent last), cleared by release_all with the dict ones of ``fused_embedding._WEIGHT_CACHES``
WEIGHT_CACHE_LISTS = ("_PREP",)
# dict-typed row caches of the bundles outside _ARENA (shape-keyed, zeroed once: kernel sm100 _NC0), freed by release_all with _ARENA
ROW_CACHE_DICTS = ("_NC0",)
# live arenas of the kernel package's own modules, freed by release_all: (module name, global)
PACKAGE_ARENAS = (
    ("nvalchemi_models.models.chi._backends.cute.periodic_dense.geometry", "_WS"),
    ("nvalchemi_models.models.chi._backends.cute.periodic_dense.tiles", "_ARENA"),
)


def _package_retired() -> list[list]:
    out = []
    for mod, name in PACKAGE_RETIRED:
        m = sys.modules.get(mod)
        lst = getattr(m, name, None) if m is not None else None
        if isinstance(lst, list):
            out.append(lst)
    return out


def release_retired(root: Path | str | None = None) -> int:
    """Free every loaded bundle module's ``_retired`` list when no counted CUDA graph is live; the bytes freed (0 while graphs are live)."""
    if live() > 0 or foreign_graphs():
        return 0
    freed, seen = 0, set()
    for ret in [d.get("_retired") for d in bundle_module_dicts(root)] + _package_retired():
        if isinstance(ret, list):
            freed += _tensor_bytes(ret, seen)
            ret.clear()
    return freed


def release_all(root: Path | str | None = None) -> int:
    """:func:`release_retired` plus every loaded bundle module's ``_ARENA`` (the live cached workspaces / plans, rebuilt on the next call), when
    no counted CUDA graph is live; the bytes freed (0 while graphs are live). Called by ``reset_periodic_dense`` / ``close``. The FUSED_EMBEDDING bundles'
    weight-derived caches go too (``embedding.fused.invalidate_weight_caches`` moves them to ``_retired``; the next call rebuilds them)."""
    if live() > 0 or foreign_graphs():
        return 0
    fused_embedding = sys.modules.get("nvalchemi_models.models.chi._backends.cute.embedding.fused")
    if fused_embedding is not None and hasattr(fused_embedding, "invalidate_weight_caches"):
        fused_embedding.invalidate_weight_caches()
    # the weight-derived caches by name in EVERY walked module too (invalidate_weight_caches covers the FUSED_EMBEDDING bundles, their siblings and
    # the per-arch modules their arch_entry loaded; this walk reaches every other bundle): rebuilt by the next call
    weight_names = (*getattr(fused_embedding, "_WEIGHT_CACHES", ()), *WEIGHT_CACHE_LISTS)
    freed, seen = 0, set()
    for d in bundle_module_dicts(root):
        for name in ("_retired", "_ARENA", *ROW_CACHE_DICTS, *weight_names):
            c = d.get(name)
            if isinstance(c, (list, dict)):
                freed += _tensor_bytes(c, seen)
                c.clear()
    for ret in _package_retired():
        freed += _tensor_bytes(ret, seen)
        ret.clear()
    for mod, name in PACKAGE_ARENAS:
        m = sys.modules.get(mod)
        arena = getattr(m, name, None) if m is not None else None
        if isinstance(arena, dict):
            freed += _tensor_bytes(arena, seen)
            arena.clear()
    # PyTorch's per-(handle, stream) cuBLAS workspaces (32 MiB each on sm90+), recorded by any captured GEMM: safe to drop only here, no graph live
    clear = getattr(
        getattr(sys.modules.get("torch"), "_C", None), "_cuda_clearCublasWorkspaces", None
    )
    if clear is not None:
        clear()
    return freed


def held_cuda(root: Path | str | None = None, min_bytes: int = 0) -> dict[str, int]:
    """``{"<bundle file>:<global>": bytes}`` of the CUDA tensors reachable from the loaded bundle modules' module-level state (dict / list / tuple
    globals and objects held in them), at least ``min_bytes`` each."""
    out, seen = {}, set()
    r = str(root or BUNDLES)
    for d in bundle_module_dicts(root):
        f = str(d.get("__file__", "") or "?").replace(r, "").lstrip("/")
        for name, v in list(d.items()):
            if name.startswith("__") or isinstance(v, type(sys)) or callable(v):
                continue
            b = _tensor_bytes(v, seen, cuda_only=True)
            if b >= max(1, min_bytes):
                out[f"{f}:{name}"] = b
    return out


def package_held_cuda(
    min_bytes: int = 0, prefixes: tuple[str, ...] | None = None
) -> dict[str, int]:
    """``{"<module>:<global>": bytes}`` of the CUDA tensors held at module level by loaded ``chi`` modules (not bundle files): the caches
    of the wrappers / release driver."""
    prefixes = prefixes or (_ROOT + ".",)
    out, seen = {}, set()
    for mname, m in list(sys.modules.items()):
        if (
            m is None
            or not mname.startswith(prefixes)
            or _in_bundles(getattr(m, "__file__", ""), str(BUNDLES))
        ):
            continue
        for name, v in list(vars(m).items()):
            if (
                name.startswith("__")
                or isinstance(v, type(sys))
                or callable(v)
                or isinstance(v, type)
            ):
                continue
            b = _tensor_bytes(v, seen, cuda_only=True)
            if b >= max(1, min_bytes):
                out[f"{mname}:{name}"] = b
    return out
