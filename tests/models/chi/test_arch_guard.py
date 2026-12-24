# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chi arch guard on a faked GPU (CPU only): on a device outside the release registry (sm_120) every chi GPU test skips with a ``[requires-arch:...]`` reason except the ``arch_any.txt`` tests, which run; on a listed device nothing is skipped."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_chi_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load("_arch_guard")
LISTED = ((8, 0), (9, 0), (10, 0), (10, 3))


class _Item:
    def __init__(self, nodeid, *marks):
        self.nodeid, self._marks, self.added = nodeid, set(marks), []

    def get_closest_marker(self, name):
        return name if name in self._marks else None

    def add_marker(self, m):
        self.added.append(m)


def _hit(it, ids):
    n = it.nodeid.split("tests/models/chi/", 1)[-1]
    return any(n == i or n.startswith((i + "[", i + "::")) for i in ids)


def _items():
    p = "tests/models/chi/"
    return [
        _Item(p + "inference/test_x_gpu.py::test_generic", "cuda"),
        _Item(p + "cute_kernels/test_y.py::test_sm100_only", "exact_capability"),
        _Item(p + "model/test_z.py::test_on_cpu"),
        _Item(p + "inference/test_keep.py::test_refuses_typed[a]", "cuda"),
        _Item("tests/models/uma/test_u.py::test_theirs", "cuda"),
    ]


def test_an_unlisted_gpu_skips_every_chi_gpu_test_but_the_arch_any_ones():
    items = _items()
    out = G.guard(
        items,
        _hit,
        cap=(12, 0),
        listed=LISTED,
        arch_any=("inference/test_keep.py::test_refuses_typed",),
    )
    assert out["run"] == ["tests/models/chi/inference/test_keep.py::test_refuses_typed[a]"]
    assert sorted(out["skip"]) == sorted(
        [
            "tests/models/chi/inference/test_x_gpu.py::test_generic",
            "tests/models/chi/cute_kernels/test_y.py::test_sm100_only",
        ]
    )
    why = items[0].added[0].kwargs["reason"]
    assert why.startswith("[requires-arch:sm80,sm90,sm100]") and "device is 12.0" in why
    assert (
        not items[2].added and not items[3].added and not items[4].added
    )  # CPU test, kept test, another family


@pytest.mark.parametrize("cap", [(8, 0), (9, 0), (10, 0), (10, 3), None])
def test_a_listed_gpu_or_no_gpu_skips_nothing(cap):
    items = _items()
    assert G.guard(items, _hit, cap=cap, listed=LISTED, arch_any=()) == {"skip": [], "run": []}
    assert not any(it.added for it in items)


def test_the_guard_reads_the_shipped_registry_and_the_fake_capability(monkeypatch):
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import RELEASE_ARCHS

    bundles = KERNELS_ROOT
    assert tuple(sorted(RELEASE_ARCHS)) == LISTED
    # the archs served are the registry's, restricted to the kernel folders this install carries (all of them once every arch ships)
    assert G._listed() == G.served(bundles, RELEASE_ARCHS)
    if all(
        any(p.is_dir() and not p.name.startswith("_") for p in bundles.glob(f"{d}/*"))
        for d in ("sm80", "sm90", "sm100")
    ):
        assert G._listed() == LISTED
    monkeypatch.setenv("CHI_FAKE_CAPABILITY", "12.0")
    assert G.device_capability() == (12, 0)


class _Missing:
    """A finder that makes one module absent the way a package that is not installed is absent (ModuleNotFoundError naming it)."""

    def __init__(self, name):
        self.name = name

    def find_spec(self, name, path=None, target=None):
        if name == self.name:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


def _absent(monkeypatch, name):
    import sys

    for m in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.setattr(sys, "meta_path", [_Missing(name), *sys.meta_path])


def test_without_the_kernel_runtime_no_arch_is_listed(monkeypatch):
    _absent(monkeypatch, "nvalchemi_models.models.chi._backends.cute.planning")
    assert G._listed() == ()


def test_a_module_missing_inside_an_installed_kernel_runtime_raises(monkeypatch):
    # a module missing INSIDE an installed release package is a real error, not "no kernels"
    _absent(monkeypatch, "nvalchemi_models.models.chi._backends.cute.planning.kernel_table")
    with pytest.raises(ModuleNotFoundError):
        G._listed()


@pytest.mark.parametrize(
    ("dirs", "want"),
    [
        ((), ()),
        (("common",), ()),
        (("common", "sm90"), ((9, 0),)),
        (("sm90", "sm100"), ((9, 0), (10, 0), (10, 3))),
        (("sm80", "sm90", "sm100"), LISTED),
    ],
)
def test_only_the_archs_with_kernel_folders_present_are_served(tmp_path, dirs, want):
    for d in dirs:
        (tmp_path / d / "some_bundle").mkdir(parents=True)
    assert G.served(tmp_path, LISTED) == want
    assert G.served(tmp_path / "absent", LISTED) == ()


def test_every_arch_any_entry_names_a_test_that_exists():
    ids = G.arch_any_ids()
    # a package without kernel folders (the canonical model alone) serves no arch: its arch_any tests need the kernels
    assert ids or not G._listed()
    for i in ids:
        path, _, name = i.partition("::")
        tree = ast.parse((HERE / path).read_text())
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert name.split("[")[0] in names, i


def test_every_arch_any_entry_is_a_gpu_test_of_the_per_pr_set():
    """A kept test that is not marked ``cuda`` never reaches a GPU job, and one outside fast_gpu.txt is ``slow`` per PR."""
    ids = G.arch_any_ids()
    assert (HERE / "cuda_nodes.txt").exists()
    for name in ("cuda_nodes.txt", "fast_gpu.txt"):
        if not (
            HERE / name
        ).exists():  # a tree built without the curated sets has no per-PR selection
            continue
        listed = G.arch_any_ids((HERE / name).read_text())
        for i in ids:
            assert any(i == x or i.startswith((x + "::", x + "[")) for x in listed), (name, i)
