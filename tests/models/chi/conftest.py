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

"""Shared test fixtures and helpers for the Chi test suite."""

from __future__ import annotations

import copy
import functools
import hashlib
import importlib.abc
import json
import os
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

# torch.multiprocessing IPC of the multi-process tests: ``file_descriptor``, not chi's ``file_system`` default (chi/__init__.py).
# Under file_system a spawned rank that puts a tensor on a Queue starts a ``torch_shm_manager`` daemon; it inherits the rank's fds,
# among them the multiprocessing resource tracker's pipe, and outlives the rank (re-parented to init). The tracker then never reads
# EOF, and CPython 3.13's ResourceTracker.__del__ waits for it at interpreter exit: the pytest process finished its tests and never
# exited. Spawned
# ranks inherit this variable before they import chi.
os.environ.setdefault("CHI_MP_SHARING_STRATEGY", "file_descriptor")
# the init-param guard (tests/_v3_builders.require_init_opt_in): unit tests build random-weight models on purpose (correctness only);
# set for the session so the subprocesses they launch (scripts under test) inherit the opt-in
os.environ.setdefault("CHI_INIT_PARAMS", "1")


def find_ptxas() -> str | None:
    """The ``ptxas`` Triton (torch inductor) should use, or None when the machine has none. ``TRITON_PTXAS_PATH`` when it
    names an existing file, else ``$CHI_TRITON_BIN`` / ``$CUDA_HOME`` / ``$CHI_CUDA_HOME`` ``/bin``, ``PATH``, and the
    newest ``/usr/local/cuda*/bin``. A container image's triton wheel may ship no ``ptxas`` of its own, and a job that does not
    run through the training launcher otherwise dies
    with ``RuntimeError: Cannot find ptxas`` in every test that compiles a CUDA graph with inductor."""
    import glob
    import shutil

    given = os.environ.get("TRITON_PTXAS_PATH")
    if given and os.path.isfile(given):
        return given
    dirs = [os.environ.get(k) for k in ("CHI_TRITON_BIN",)]
    dirs += [f"{os.environ[k]}/bin" for k in ("CUDA_HOME", "CHI_CUDA_HOME") if os.environ.get(k)]
    for d in dirs:
        if d and os.path.isfile(os.path.join(d, "ptxas")):
            return os.path.join(d, "ptxas")
    found = shutil.which("ptxas")
    if found:
        return found
    cands = sorted(glob.glob("/usr/local/cuda*/bin/ptxas"), reverse=True)
    return cands[0] if cands else None


if not os.environ.get("TRITON_PTXAS_PATH") or not os.path.isfile(os.environ["TRITON_PTXAS_PATH"]):
    _ptxas = find_ptxas()
    if _ptxas:
        os.environ["TRITON_PTXAS_PATH"] = _ptxas


def find_cuda_include() -> str | None:
    """A directory holding ``cuda.h`` for Triton's driver build (``triton/backends/nvidia/driver.py``: ``cuda_utils.c``
        ``#include "cuda.h"``, compiled with gcc at the first CUDA kernel of a process). A container image's triton wheel may ship no
        ``cuda.h`` in its own include dir, so a FRESH build fails (``fatal error: cuda.h: No such file or directory``); a process
        that finds the built ``cuda_utils`` in its Triton cache never notices. Inductor's compile workers respawn after the pool
        quiesces on idle with a new cache dir and must build: every compile after an idle gap died
    . ``$CPATH`` entries,
        ``$CUDA_HOME`` / ``$CHI_CUDA_HOME`` ``/include``, next to :func:`find_ptxas`, the newest ``/usr/local/cuda*/include``."""
    import glob

    cands = [p for p in os.environ.get("CPATH", "").split(os.pathsep) if p]
    cands += [
        f"{os.environ[k]}/include" for k in ("CUDA_HOME", "CHI_CUDA_HOME") if os.environ.get(k)
    ]
    ptxas = find_ptxas()
    if ptxas:
        cands.append(os.path.join(os.path.dirname(os.path.dirname(ptxas)), "include"))
    cands += sorted(glob.glob("/usr/local/cuda*/include"), reverse=True)
    for d in cands:
        if os.path.isfile(os.path.join(d, "cuda.h")):
            return d
    return None


_cuda_inc = find_cuda_include()
if _cuda_inc and _cuda_inc not in os.environ.get("CPATH", "").split(os.pathsep):
    # gcc reads CPATH: Triton's driver build (in this process and in every inductor compile worker, which inherits the env) finds cuda.h
    os.environ["CPATH"] = os.pathsep.join(p for p in (_cuda_inc, os.environ.get("CPATH", "")) if p)


def require_ptxas() -> None:
    """Skip, with the reason, a test that compiles CUDA code through inductor on a machine that has no ``ptxas`` at all
    (never reached on a GPU node of the clusters: the CUDA toolkit is in the image)."""
    if torch.cuda.is_available() and find_ptxas() is None:
        pytest.skip(
            "no ptxas on this machine (TRITON_PTXAS_PATH / CUDA_HOME / PATH / /usr/local/cuda*/bin): inductor cannot compile"
        )


# ---------------------------------------------------------------------------
# CLI flags
# ---------------------------------------------------------------------------


def _check_dsl_site_matches_python() -> None:
    """A ``cute_dsl_py3NN`` site on ``sys.path`` of another Python minor makes ``tvm_ffi`` resolve from it (circular-import failures of the full suite)."""
    mine = f"py{sys.version_info.major}{sys.version_info.minor}"
    bad = [p for p in sys.path if "cute_dsl_py" in p and f"cute_dsl_{mine}" not in p]
    if bad:
        pytest.exit(
            f"sys.path holds a CuTe DSL site of another Python than {mine}: {bad} (CHI_CUTE_DSL_SITE / PYTHONPATH of the job)",
            returncode=3,
        )


_NIGHTLY_ONLY = Path(__file__).with_name("nightly_only.txt")
_CUDA_NODES = Path(__file__).with_name("cuda_nodes.txt")
_FAST_CPU = Path(__file__).with_name("fast_cpu.txt")
_FAST_GPU = Path(__file__).with_name("fast_gpu.txt")

# the CI runs pytest with --import-mode=importlib and tests/models has no __init__.py: the chi test modules are named
# chi.<rel> and are not importable by that name. The graph-parallel tests' spawned workers unpickle their target by it, so
# tests/models goes on sys.path (spawn hands the parent's sys.path to the child).
_MODELS_DIR = str(Path(__file__).resolve().parent.parent)
if _MODELS_DIR not in sys.path:
    sys.path.insert(0, _MODELS_DIR)

# the GPU architecture guard
import importlib.util as _ilu  # noqa: E402  (kept next to its one use)

_GUARD_SPEC = _ilu.spec_from_file_location(
    "_chi_arch_guard", Path(__file__).with_name("_arch_guard.py")
)
_ARCH_GUARD = _ilu.module_from_spec(_GUARD_SPEC)
_GUARD_SPEC.loader.exec_module(_ARCH_GUARD)


def _ids(text: str) -> tuple:
    # ids are relative to the tests root; the export lists some as 'tests/<rel>' (the dev layout)
    return tuple(
        s.removeprefix("tests/")
        for s in (ln.split("#")[0].strip() for ln in text.splitlines())
        if s
    )


def _hit(it, ids) -> bool:
    n = it.nodeid.split("tests/models/chi/", 1)[-1]
    return it.nodeid.endswith(ids) or any(n == i or n.startswith((i + "[", i + "::")) for i in ids)


def _mark_listed(config, items) -> None:
    """Map the chi tests onto the CI markers. ``cuda_nodes.txt`` lists the tests that need a device (marked ``cuda``);
    ``nightly_only.txt`` lists the long tests (marked ``slow``); ``fast_cpu.txt`` / ``fast_gpu.txt`` are the curated fast sets, and a
    chi test outside its set (``fast_gpu`` for ``cuda`` tests, ``fast_cpu`` otherwise) is marked ``slow`` (nightly only)."""
    nightly = _ids(_NIGHTLY_ONLY.read_text()) if _NIGHTLY_ONLY.exists() else ()
    chi = [it for it in items if "tests/models/chi/" in it.nodeid]
    cuda = _ids(_CUDA_NODES.read_text()) if _CUDA_NODES.exists() else ()
    fast = {
        k: _ids(p.read_text()) if p.exists() else None
        for k, p in (("cpu", _FAST_CPU), ("gpu", _FAST_GPU))
    }
    for it in chi:
        if cuda and _hit(it, cuda):
            it.add_marker(pytest.mark.cuda)
        if nightly and _hit(it, nightly):
            it.add_marker(pytest.mark.slow)
            continue
        sel = fast["gpu" if it.get_closest_marker("cuda") else "cpu"]
        if sel is None:
            continue
        drop = tuple(
            i[1:] for i in sel if i.startswith("-")
        )  # '-<id>': a slow test inside a listed file
        if not _hit(it, tuple(i for i in sel if not i.startswith("-"))) or (
            drop and _hit(it, drop)
        ):
            it.add_marker(pytest.mark.slow)
    _ARCH_GUARD.guard(
        items, _hit
    )  # a GPU outside the release registry: [requires-arch:...] skips, arch_any.txt runs


def _deselect_nightly_only(config, items) -> None:
    """Deselect the tests listed in ``nightly_only.txt`` (each >= ~100 s, a sibling parameter keeps the behaviour in the gate) unless ``CHI_NIGHTLY=1``."""
    if os.environ.get("CHI_NIGHTLY") == "1" or not _NIGHTLY_ONLY.exists():
        return
    names = tuple(
        ln.strip()
        for ln in _NIGHTLY_ONLY.read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    )
    gone = [it for it in items if it.nodeid.endswith(names)]
    if gone:
        config.hook.pytest_deselected(items=gone)
        items[:] = [it for it in items if it not in gone]


def pytest_configure(config):
    _check_dsl_site_matches_python()
    if not any(getattr(f, "chi_switch_snapshot", False) for f in sys.meta_path):  # once per process
        sys.meta_path.insert(
            0, _SnapshotSwitchModulesOnImport()
        )  # see ``restore_process_switches``


@pytest.hookimpl(tryfirst=True)  # before the -m selection
def pytest_collection_modifyitems(config, items):
    _mark_listed(config, items)
    if config.getoption("--cuda-only", default=False):
        skip_cpu = pytest.mark.skip(reason="--cuda-only flag set")
        for item in items:
            if "cpu" in item.keywords:
                item.add_marker(skip_cpu)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Reset all RNG state before every test."""
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    yield


@pytest.fixture(autouse=True)
def exact_fp32_matmul():
    """Run every test in true fp32 — no TF32.

    ``ChiForAtomisticsBase.__init__`` calls
    ``torch.set_float32_matmul_precision("high")``, which is **process-wide**.
    So building a model anywhere in a session silently puts every subsequent
    fp32 matmul into TF32 (10-bit mantissa, ~1e-3 relative), and any test that
    compares two mathematically-equal computations then fails or passes
    depending only on whether some *earlier* test happened to construct a model.
    That has already produced three separate ordering-dependent failures: the
    dense-reference comparisons in ``test_disp_embedding`` / ``test_pbc_dist``,
    and the rotation-equivariance probe in ``test_gradient_heads`` (whose two
    ``@ R`` matmuls round differently under TF32).

    Pinning the precision is not enough on its own: the constructor runs
    *during* the test and would flip it straight back. So the setter is also
    neutered for the duration, which is what makes this hold across model
    construction. Tests that specifically want TF32 should re-enable it via the
    saved original, not by calling the patched setter.
    """
    original_setter = torch.set_float32_matmul_precision
    previous = torch.get_float32_matmul_precision()
    original_setter("highest")
    torch.set_float32_matmul_precision = lambda *_args, **_kwargs: None
    try:
        yield
    finally:
        # Restore the setter *before* using it, or the restore is a no-op.
        torch.set_float32_matmul_precision = original_setter
        original_setter(previous)


# ---------------------------------------------------------------------------
# Process-wide kernel / precision switches
# ---------------------------------------------------------------------------

_IN_PLACE = "in place"
# Every process-wide switch the model, its kernels or the trainers read, as (module, read, write). ``read`` is the
# module's own getter, or a module attribute (a leading underscore: no getter, or one that resolves "auto" / raises
# while unset); ``write`` is the module's own setter, ``None`` (``setattr``) or :data:`_IN_PLACE` (a container that code
# edits in place: cleared and refilled). Tests flip these (``set_list_attn_reference``, ``set_kernel_impl``...) and the
# optimized load sets the kernel package's from its model's config; a selector left on by
# a model construction (the double-backward one, once) sent the ``test_lattice_sum`` models and
# ``test_embed_groups`` into the tile-CSR branch (``TypeError: 'NoneType' object is not subscriptable``) once the suite
# ran in another file order. A module or name absent from this tree (no kernel package installed) is skipped. A module-scoped fixture cannot hold a switch across its tests: it is put back after every test.
_PROCESS_SWITCHES: tuple[tuple[str, str, str | None], ...] = (
    (
        "nvalchemi_models.models.chi._backends.cute.attention.list_attention",
        "kernel_precision",
        "set_kernel_precision",
    ),
    # model.attn_cutoff_delta (the runtime taper width: a module attribute the bundles read per call)
    (
        "nvalchemi_models.models.chi._layers.attention.cutoff",
        "attn_cutoff_delta",
        "set_attn_cutoff_delta",
    ),
    # the raw test flag: ``list_attn_reference`` also reads kernel_impl, restored on its own below
    ("nvalchemi_models.models.chi._backends.cute.attention.list_attention", "_REFERENCE", None),
    # the double-backward kernels the training package registers (and its once-per-reason warning record)
    (
        "nvalchemi_models.models.chi._backends.cute.attention.list_attention",
        "_DOUBLE_BACKWARD",
        _IN_PLACE,
    ),
    (
        "nvalchemi_models.models.chi._backends.cute.attention.list_attention",
        "_HA_CLASS_SETS",
        _IN_PLACE,
    ),
    ("nvalchemi_models.models.chi._backends.cute.training.double_backward", "_WARNED", _IN_PLACE),
    (
        "nvalchemi_models.models.chi._backends.cute.attention.list_attention",
        "list_capacity",
        "set_list_capacity",
    ),  # model.list_attn_capacity
    (
        "nvalchemi_models.models.chi._backends.cute.attention.list_attention",
        "list_floor_min",
        "set_list_floor_min",
    ),  # model.linear_bias_min_value
    (
        "nvalchemi_models.models.chi._backends.cute.attention.list_attention",
        "_BF16_LINE_ACT",
        None,
    ),  # the CPU plumbing tests' fp64 stand-ins
    ("nvalchemi_models.models.chi._backends.cute.attention.list_attention", "_BF16_LINE_F32", None),
    (
        "nvalchemi_models.models.chi._backends.cute.attention.list_attention",
        "_DENSE_OFF_DEPTH",
        None,
    ),  # ``dense_heads_off`` (the list-only column bound)
    (
        "nvalchemi_models.models.chi._layers.attention.list_attention",
        "_ROUND_BF16",
        "set_operand_rounding",
    ),
    (
        "nvalchemi_models.models.chi._kernels._operations",
        "configured_kernel_impl",
        "set_kernel_impl",
    ),
    # the trainers' no-eager-fallback exemption and the explicit reference contexts
    (
        "nvalchemi_models.models.chi._backends.cute.planning.route_report",
        "_TORCH_FALLBACK_ALLOWED",
        None,
    ),
    (
        "nvalchemi_models.models.chi._backends.cute.planning.route_report",
        "_REFERENCE_OK",
        _IN_PLACE,
    ),
    (
        "nvalchemi_models.models.chi._backends.cute.embedding.displacement_moments",
        "_DM_DOUBLE_BACKWARD",
        None,
    ),
    ("nvalchemi_models.models.chi._backends.cute.embedding.displacement_moments", "_DM_F32", None),
    (
        "nvalchemi_models.models.chi._backends.cute.embedding.displacement_moments",
        "_DM_DEVICE",
        None,
    ),
    (
        "nvalchemi_models.models.chi._backends.cute.geometry.tile_csr",
        "_FORCED_TCSR",
        None,
    ),  # ``_force_mode``
    (
        "nvalchemi_models.models.chi._backends.cute.attention.list_column_gradient",
        "_FORCED_SEGSUM",
        None,
    ),  # ``_force_mode``
    (
        "nvalchemi_models.models.chi._layers.rmsnorm",
        "_ENABLED",
        "set_cudnn_enabled",
    ),
    (
        "nvalchemi_models.models.chi._layers.rmsnorm",
        "_DISABLED_REASON",
        None,
    ),  # the "cuDNN refused a graph: torch for good" latch
    (
        "nvalchemi_models.models.chi._layers.attention.capacity",
        "_AUTO_STATE",
        _IN_PLACE,
    ),  # the learned ``list_slots: auto`` widths
    ("nvalchemi_models.models.chi._layers.attention.capacity", "_LAST_WIDTH", _IN_PLACE),
    # the loaded-bundle cache (``registry.kernel`` returns a cached module with NO device check) and the per-class H/A route decision: a test that faked the
    # GPU capability (``test_unsupported_gpu_degrades``) must not see bundles an earlier test loaded on the real device
    ("nvalchemi_models.models.chi._kernels._operations", "_MODULES", _IN_PLACE),
    (
        "nvalchemi_models.models.chi._backends.cute.attention.list_attention",
        "_HOPPER_PAIR",
        _IN_PLACE,
    ),
    (
        "nvalchemi_models.models.chi._layers.attention.state",
        "_KEYSIDE_DTYPE",
        "set_keyside_dtype",
    ),  # the packed key side's dtype override
    (
        "nvalchemi_models.models.chi._layers.attention.capacity",
        "slots_headroom",
        "set_slots_headroom",
    ),  # the list-slot headroom
)
# Process-wide numerics variables the code exports into os.environ (the fp32 numerics variables NVIDIA_TF32_OVERRIDE / CUBLAS_EMULATE_SINGLE_PRECISION, which a test may set):
# restored after each test, so a later test's SUBPROCESS does not inherit them
_SWITCH_ENV: tuple[str, ...] = (
    "NVIDIA_TF32_OVERRIDE",
    "CUBLAS_EMULATE_SINGLE_PRECISION",
)


def _copy_attr(mod: Any, name: str) -> Any:
    return copy.copy(getattr(mod, name))


def _refill_attr(mod: Any, name: str, saved: Any) -> None:
    obj = getattr(mod, name)
    obj.clear()
    if isinstance(obj, list):
        obj.extend(saved)
    else:
        obj.update(saved)


_SWITCH_MODULES = frozenset(mod_name for mod_name, _read, _write in _PROCESS_SWITCHES)


def _loaded_switch_module(name: str) -> Any:
    """The imported module of switch module ``name``, or None."""
    return sys.modules.get(name)


# Switch values of each switch module right after its import (:class:`_SnapshotSwitchModulesOnImport`).
_IMPORT_TIME_SWITCHES: dict[str, list[tuple[Callable[[Any], None], Any]]] = {}


@functools.cache
def _module_accessors(
    mod: Any, name: str
) -> tuple[tuple[Callable[[], Any], Callable[[Any], None], str], ...]:
    """(get, put, switch name) of the :data:`_PROCESS_SWITCHES` entries of module ``mod`` that it still has."""
    out = []
    for mod_name, read, write in _PROCESS_SWITCHES:
        if mod_name != name or not hasattr(mod, read):
            continue
        if write == _IN_PLACE:
            out.append(
                (
                    functools.partial(_copy_attr, mod, read),
                    functools.partial(_refill_attr, mod, read),
                    read,
                )
            )
            continue
        if write is not None and not hasattr(mod, write):
            continue
        get = functools.partial(getattr, mod, read) if read.startswith("_") else getattr(mod, read)
        put = functools.partial(setattr, mod, read) if write is None else getattr(mod, write)
        out.append((get, put, read))
    return tuple(out)


def _snapshot_switches(mod: Any, name: str) -> list[tuple[Callable[[Any], None], Any]]:
    return [(put, get()) for get, put, _read in _module_accessors(mod, name)]


class _SnapshotSwitchModulesOnImport(importlib.abc.MetaPathFinder):
    """Record a switch module's values right after it is executed. The fixture only snapshots the switch modules that
    are already imported (importing them all up front costs a minute on a shared filesystem); a test that imports one itself --
    model construction does, from inside the test -- gets it put back to these import-time values."""

    chi_switch_snapshot = True

    def find_spec(self, fullname, path, target=None):
        if fullname not in _SWITCH_MODULES:
            return None
        for finder in sys.meta_path:
            mine = getattr(finder, "chi_switch_snapshot", False)
            find_spec = None if mine else getattr(finder, "find_spec", None)
            spec = find_spec(fullname, path, target) if find_spec is not None else None
            if spec is not None:
                break
        else:
            return None
        exec_module = getattr(spec.loader, "exec_module", None)
        if exec_module is not None:

            def exec_and_snapshot(module):
                exec_module(module)
                _IMPORT_TIME_SWITCHES[module.__name__] = _snapshot_switches(module, module.__name__)

            spec.loader.exec_module = exec_and_snapshot
        return spec


_PATH_SNAPSHOT: dict[str, Any] = {}


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_setup(item):
    """Snapshot ``sys.path`` / ``PYTHONPATH`` before the test's fixtures are built (see :func:`pytest_runtest_teardown`)."""
    _PATH_SNAPSHOT["path"], _PATH_SNAPSHOT["pp"] = list(sys.path), os.environ.get("PYTHONPATH")
    return (yield)


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_teardown(item, nextitem):
    """Fail the test that leaves a CuTe DSL site of another Python (``cute_dsl_py3NN``) on ``sys.path`` or changes ``PYTHONPATH`` (and put both back).

    Runs after every fixture finalizer (monkeypatch's undo included), so a monkeypatched PYTHONPATH is not a leak. A DSL site of another Python
    left on the path makes ``tvm_ffi`` resolve from it for every later test of the session (circular-import failures in the full suite that pass
    alone). Other ``sys.path`` edits (script imports) are left alone; ``CHI_TEST_PATH_STRICT=1`` fails them too.
    """
    result = yield
    path_before, pp_before = _PATH_SNAPSHOT.get("path"), _PATH_SNAPSHOT.get("pp")
    if path_before is None:
        return result
    added = [p for p in sys.path if p not in path_before]
    changed = sys.path != path_before
    pp_changed = os.environ.get("PYTHONPATH") != pp_before
    mine = f"cute_dsl_py{sys.version_info.major}{sys.version_info.minor}"
    dsl = [
        p for p in added if "cute_dsl_py" in p and mine not in p
    ]  # a site of ANOTHER Python (this interpreter's own site is legitimate)
    if dsl or pp_changed or (changed and os.environ.get("CHI_TEST_PATH_STRICT") == "1"):
        sys.path[:] = path_before
        if pp_before is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = pp_before
        pytest.fail(
            f"test left the import path changed: sys.path added {added}, PYTHONPATH changed: {pp_changed}",
            pytrace=False,
        )
    return result


def snapshot_process_switches() -> tuple[dict[str, list], dict[str, str | None]]:
    """The current value of every process-wide switch (:data:`_PROCESS_SWITCHES`, :data:`_SWITCH_ENV`)."""
    saved = {
        name: _snapshot_switches(mod, name)
        for name in _SWITCH_MODULES
        if (mod := _loaded_switch_module(name)) is not None
    }
    return saved, {k: os.environ.get(k) for k in _SWITCH_ENV}


def restore_switch_values(saved: dict[str, list], env: dict[str, str | None]) -> None:
    """Put every switch back to ``saved`` (a switch module first imported since the snapshot goes back to its import-time values)."""
    for name in _SWITCH_MODULES:
        if _loaded_switch_module(name) is not None:
            for put, value in saved.get(name, _IMPORT_TIME_SWITCHES.get(name, ())):
                put(value)
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _changed_switches(saved: dict[str, list]) -> list[str]:
    """``module.switch: old -> new`` of every switch whose value now differs from ``saved`` (for the leak message)."""
    changed = []
    for name, entries in saved.items():
        mod = _loaded_switch_module(name)
        if mod is None:
            continue
        labels = [read for _get, _put, read in _module_accessors(mod, name)]
        for read, (_put, v0), (_put1, v1) in zip(
            labels, entries, _snapshot_switches(mod, name), strict=True
        ):
            if v0 != v1:
                changed.append(f"{name}.{read}: {v0!r} -> {v1!r}")
    return changed


@pytest.fixture(autouse=True)
def restore_process_switches():
    """Snapshot every process-wide switch (:data:`_PROCESS_SWITCHES`) before the test and put it back afterwards, so
    a test sees the same selectors whatever ran before it in the process (file order, shards, ``-k``, ``--lf``). A
    switch module the test imported first goes back to its import-time values. Module- and session-scoped fixtures are set up BEFORE this
    one (higher scopes first), so a switch they flip is covered by :func:`restore_process_switches_module`, not by this fixture."""
    saved, env = snapshot_process_switches()
    try:
        yield
    finally:
        restore_switch_values(saved, env)


@pytest.fixture(autouse=True, scope="module")
def restore_process_switches_module():
    """The module-scoped twin of :func:`restore_process_switches`: the values at the start of each test MODULE (its own module-scoped fixtures are
    set up after this one, torn down before it) are put back when the module ends.

    The per-test fixture snapshots after the module / session fixtures of its test have run, so a module-scoped fixture that loads a model
    (``bind_own_switches``) changed the switch for good: the per-test restore put back the
    already-flipped value, and the next module ran under it.
    ``CHI_TEST_SWITCH_STRICT=1`` also FAILS the module's last test with the switches it leaked (they are put back either way)."""
    saved, env = snapshot_process_switches()
    yield
    leaked = _changed_switches(saved) if os.environ.get("CHI_TEST_SWITCH_STRICT") == "1" else []
    restore_switch_values(saved, env)
    if leaked:
        pytest.fail(
            "a module-scoped fixture left process-wide kernel switches changed: "
            + "; ".join(leaked),
            pytrace=False,
        )


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def cpu_device():
    return "cpu"


def cuda_only(reason: str = "requires CUDA"):
    return pytest.mark.skipif(not torch.cuda.is_available(), reason=reason)


# ---------------------------------------------------------------------------
# Golden fixtures
# ---------------------------------------------------------------------------


GOLDEN_DIR = Path(__file__).parent / "fixtures" / "golden"
GOLDEN_DIR.mkdir(parents=True, exist_ok=True)


class GoldenMismatch(AssertionError):
    pass


def _golden_path(name: str) -> Path:
    return GOLDEN_DIR / f"{name}.pt"


def _stable_hash(value) -> str:
    """SHA-256 of a tensor / dict / list / scalar in a stable, dtype-aware form."""
    if isinstance(value, torch.Tensor):
        arr = value.detach().to("cpu").to(torch.float64).contiguous().numpy()
        return hashlib.sha256(arr.tobytes()).hexdigest()
    if isinstance(value, dict):
        return hashlib.sha256(
            json.dumps(
                {k: _stable_hash(v) for k, v in sorted(value.items())},
                sort_keys=True,
            ).encode()
        ).hexdigest()
    if isinstance(value, (list, tuple)):
        return hashlib.sha256(json.dumps([_stable_hash(v) for v in value]).encode()).hexdigest()
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@pytest.fixture
def golden(request):
    """Golden-fixture helper.

    Modes (precedence): ``--regenerate-goldens`` overwrites; ``--check-goldens``
    (or ``CHECK_GOLDENS=1``) compares; default skips (goldens are hardware-pinned,
    so checking is opt-in). Usage: ``golden("xyz_seed0", out, rtol=1e-5)``.
    """
    regenerate = request.config.getoption("--regenerate-goldens", default=False)
    check = request.config.getoption("--check-goldens", default=False) or os.environ.get(
        "CHECK_GOLDENS", ""
    ).lower() in (
        "1",
        "true",
        "yes",
    )

    def _check(name: str, actual, *, rtol: float = 1e-5, atol: float = 1e-6):
        if not (regenerate or check):
            pytest.skip("golden check skipped (use --check-goldens or CHECK_GOLDENS=1)")
        path = _golden_path(name)
        env = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda or "cpu",
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        }
        if regenerate:
            torch.save({"value": _to_cpu(actual), "env": env}, path)
            return
        if not path.exists():
            pytest.fail(
                f"golden {name!r} missing at {path}. Regenerate with "
                "`pytest --regenerate-goldens` on the pinned machine (a B300)."
            )

        expected = torch.load(path, weights_only=False, map_location="cpu")["value"]
        actual_cpu = _to_cpu(actual)
        _assert_match(name, expected, actual_cpu, rtol=rtol, atol=atol)

    return _check


def _to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu").contiguous()
    if isinstance(value, dict):
        return {k: _to_cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_cpu(v) for v in value)
    return value


def _assert_match(name, expected, actual, *, rtol, atol):
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor):
            raise GoldenMismatch(f"{name}: expected tensor, got {type(actual)}")
        if expected.shape != actual.shape:
            raise GoldenMismatch(f"{name}: shape {actual.shape} != golden {expected.shape}")
        if expected.dtype != actual.dtype:
            actual = actual.to(expected.dtype)
        if expected.is_floating_point():
            if not torch.allclose(expected, actual, rtol=rtol, atol=atol):
                diff = (expected - actual).abs().max().item()
                raise GoldenMismatch(
                    f"{name}: max abs diff {diff:.3e} exceeds atol={atol}, rtol={rtol}"
                )
        else:
            if not torch.equal(expected, actual):
                raise GoldenMismatch(f"{name}: integer tensor mismatch")
        return
    if isinstance(expected, dict):
        if set(expected.keys()) != set(actual.keys()):
            raise GoldenMismatch(
                f"{name}: keys differ — golden={sorted(expected)} actual={sorted(actual)}"
            )
        for k in expected:
            _assert_match(f"{name}.{k}", expected[k], actual[k], rtol=rtol, atol=atol)
        return
    if isinstance(expected, (list, tuple)):
        if len(expected) != len(actual):
            raise GoldenMismatch(f"{name}: length {len(actual)} != {len(expected)}")
        for i, (e, a) in enumerate(zip(expected, actual)):
            _assert_match(f"{name}[{i}]", e, a, rtol=rtol, atol=atol)
        return
    if expected != actual:
        raise GoldenMismatch(f"{name}: scalar {actual} != {expected}")


# ---------------------------------------------------------------------------
# Synthetic batch builders
# ---------------------------------------------------------------------------


def _tiny_chi_config_kwargs(**overrides):
    """Shared kwargs for building a small ``ChiSettings`` / ``ChiForAtomisticsBase``."""
    # ``head_init_std`` was never read by the model (a no-op knob some tests pass); keep it out of the config, whose loaders now refuse
    # unknown keys
    overrides.pop("head_init_std", None)
    base = {
        # transformer shape
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "head_dim": 16,
        # The attention cutoff is smooth (``attn_cutoff_delta`` keeps its default).
        # the v3 layer: the lattice-image list with its hard-masked bias, the
        # learnable envelope and the moment displacement embedding; CPU / fp64 run their torch references, no kernels
        "linear_bias_min_value": -23.0,
        "lattice_max_neighbors": 512,
        "envelope_cutoff_max": 6.0,
        "disp_rbf_count": 8,
        # chemistry
        "max_num_elements": 20,
        "learnable_cutoff_init": 5.0,
        "num_datasets_for_embedding": 1,
        # trainer-facing toggles
        "regress_forces": True,
        "regress_stress": False,
        "direct_forces": True,
        "dataset_list": ["test_ds"],
        "max_atoms_per_pack": 64,  # the adapter's pack size
        # runtime knobs
        "rms_norm_eps": 1e-6,
        "use_compile": False,
        "head_intermediate_scale": 2.0,
    }
    base.update(overrides)
    return base


@pytest.fixture
def tiny_chi_config():
    """A small but real ``ChiSettings`` — fast enough for unit tests."""
    from nvalchemi_models.models.chi._settings import ChiSettings

    return ChiSettings(**_tiny_chi_config_kwargs())


def make_tiny_stacked_heads(
    *,
    energy_task: str = "energy",
    forces_task: str = "forces",
    dataset_keys: tuple[str, ...] = ("test_ds",),
):
    """A 1-slot stacked-EF head spec — the standard test fixture.

    Identity ``(mean=0, std=1)`` transforms per dataset, so it behaves like a
    plain direct-EF head numerically.
    """
    return {
        "ef_stack": {
            "kind": "stacked_direct_energy_force",
            "slots": [
                {
                    "energy_task": energy_task,
                    "forces_task": forces_task,
                    "energy_normalizer": {
                        "transform": "linear",
                        "default_dataset": dataset_keys[0],
                        "dataset_stats": {ds: {"mean": 0.0, "std": 1.0} for ds in dataset_keys},
                    },
                    "forces_normalizer": {
                        "transform": "linear",
                        "default_dataset": dataset_keys[0],
                        "dataset_stats": {ds: {"mean": 0.0, "std": 1.0} for ds in dataset_keys},
                    },
                }
            ],
        }
    }


def make_tiny_gradient_heads(
    *,
    with_stress: bool = False,
    energy_task: str = "energy",
    forces_task: str = "forces",
    stress_task: str = "stress",
    dataset_keys: tuple[str, ...] = ("test_ds",),
):
    """A 1-slot gradient-EFS head spec (autograd forces/stress).

    Energy keeps an identity normalizer (like ``make_tiny_stacked_heads``);
    forces/stress carry NO normalizer by design — the gradient head predicts
    them in physical units as derivatives of the denormalized energy.
    """
    slot: dict = {
        "energy_task": energy_task,
        "forces_task": forces_task,
        "energy_normalizer": {
            "transform": "linear",
            "default_dataset": dataset_keys[0],
            "dataset_stats": {ds: {"mean": 0.0, "std": 1.0} for ds in dataset_keys},
        },
    }
    kind = "stacked_gradient_energy_force"
    if with_stress:
        slot["stress_task"] = stress_task
        kind = "stacked_gradient_energy_force_stress"
    return {"grad_stack": {"kind": kind, "slots": [slot]}}


def make_tiny_atomistics(heads: dict | None = None, **cfg_overrides):
    """Build a small ``ChiForAtomisticsBase`` with a given ``heads`` spec.

    Defaults to a 1-slot stacked-EF head over synthetic ``test_ds``; pass an
    explicit ``heads`` dict for other kinds.
    """
    from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
    from nvalchemi_models.models.chi._settings import ChiSettings

    if heads is None:
        heads = make_tiny_stacked_heads()
    cfg = ChiSettings(**_tiny_chi_config_kwargs(heads=heads, **cfg_overrides))
    return ChiForAtomisticsBase(cfg)


def make_synthetic_atomicdata(
    natoms: int,
    *,
    seed: int = 0,
    pbc: bool = False,
    cell_size: float = 10.0,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
):
    """Build one synthetic system (``_batches.system_data``) for tests.

    The RNG draw order (positions, then atomic numbers) is fixed: tests compare packed tensors across calls.
    """
    from tests.models.chi._batches import system_data

    g = torch.Generator(device="cpu").manual_seed(seed)
    pos = torch.rand((natoms, 3), generator=g, dtype=dtype) * cell_size
    atomic_numbers = torch.randint(1, 20, (natoms,), generator=g, dtype=torch.long)
    cell = torch.eye(3, dtype=dtype) * cell_size
    pbc_t = torch.tensor([pbc, pbc, pbc], dtype=torch.bool)

    data = system_data(
        positions=pos.to(device),
        atomic_numbers=atomic_numbers.to(device),
        cell=cell.unsqueeze(0).to(device),
        pbc=pbc_t.unsqueeze(0).to(device),
        charge=torch.zeros(1, 1, device=device),
        spin=torch.zeros(1, 1, device=device),
        energy=torch.zeros(1, 1, dtype=dtype, device=device),
        forces=torch.zeros((natoms, 3), dtype=dtype, device=device),
        dataset_id=torch.zeros(1, 1, dtype=torch.long, device=device),
    )
    return data


def pack_synthetic_samples(
    samples: list,
    *,
    max_atoms_per_pack: int = 16,
    fixed_num_packs: int | None = 2,
    max_num_samples: int | None = None,
    dataset_name: str = "test_ds",
):
    """Pack ``_batches.system_data`` samples into an ``ChiBatch`` via ``pack_batch``."""
    from nvalchemi_models.models.chi._inputs.packing import pack_batch
    from tests.models.chi._batches import stack_systems

    return pack_batch(
        stack_systems(samples),
        max_atoms_per_pack=max_atoms_per_pack,
        fixed_num_packs=fixed_num_packs,
        max_num_samples=max_num_samples,
        dataset_id_to_name={0: dataset_name},
    )


def make_synthetic_packed_batch(
    natoms_per_sample: tuple[int, ...] = (4, 6, 3),
    *,
    seed: int = 0,
    max_atoms_per_pack: int = 16,
    fixed_num_packs: int | None = 2,
    pbc: bool = False,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
):
    """Build a packed ``ChiBatch`` from synthetic samples."""
    samples = [
        make_synthetic_atomicdata(n, seed=seed + i, pbc=pbc, device=device, dtype=dtype)
        for i, n in enumerate(natoms_per_sample)
    ]
    return pack_synthetic_samples(
        samples,
        max_atoms_per_pack=max_atoms_per_pack,
        fixed_num_packs=fixed_num_packs,
    )


@pytest.fixture
def synthetic_packed_batch(device):
    return make_synthetic_packed_batch(device=device)


@pytest.fixture
def synthetic_pbc_batch(device):
    return make_synthetic_packed_batch(pbc=True, device=device)
