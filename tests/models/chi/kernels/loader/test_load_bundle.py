# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two kernel bundles that import a sibling of the same bare name each get their own: a sibling is never answered by another
bundle's module, whatever the load order, and no bare sibling name is left in ``sys.modules``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from nvalchemi_models.models.chi._kernels import _load_bundle as lb

_ENTRY = "import kernel as _k\n\n\ndef run():\n    return _k.which()\n"
_KERNEL = (
    "import sys\n\n\ndef which():\n    assert sys.modules[__name__] is not None  # a kernel finds itself by its own name\n"
    "    return {name!r}\n\n\ndef only_{name}():\n    return 1\n"
)


def _bundle(
    root: Path, name: str, entry: str = _ENTRY, extra: dict[str, str] | None = None
) -> Path:
    d = root / name
    d.mkdir()
    (d / "entry.py").write_text(entry)
    (d / "kernel.py").write_text(_KERNEL.format(name=name))
    for fname, text in (extra or {}).items():
        (d / fname).write_text(text)
    return d


@pytest.fixture(autouse=True)
def _clean_modules():
    before = set(sys.modules)
    path = list(sys.path)
    yield
    for n in set(sys.modules) - before:
        sys.modules.pop(n, None)
    sys.path[:] = path


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")])
def test_two_bundles_with_a_sibling_of_the_same_name_each_run_their_own(tmp_path, order):
    dirs = {n: _bundle(tmp_path, n) for n in "ab"}
    mods = {n: lb.load_bundle(f"_t_{n}", dirs[n] / "entry.py", dirs[n]) for n in order}
    assert {n: mods[n].run() for n in "ab"} == {"a": "a", "b": "b"}  # even after BOTH loaded
    assert "kernel" not in sys.modules
    for n in "ab":
        assert (
            sys.modules[mods[n]._chi_bundle_siblings["kernel"].__name__]
            is mods[n]._chi_bundle_siblings["kernel"]
        )
        sib = mods[n]._chi_bundle_siblings["kernel"]
        assert Path(sib.__file__).parent == dirs[n]
        assert hasattr(sib, f"only_{n}") and not hasattr(sib, f"only_{'b' if n == 'a' else 'a'}")
    assert not [p for p in sys.path if p in map(str, dirs.values())]


def test_a_resident_module_of_the_same_name_is_neither_used_nor_lost(tmp_path):
    import types

    other = types.ModuleType("kernel")
    other.which = lambda: "stale"
    sys.modules["kernel"] = other
    d = _bundle(tmp_path, "a")
    mod = lb.load_bundle("_t_a", d / "entry.py", d)
    assert mod.run() == "a"
    assert sys.modules["kernel"] is other  # put back


def test_the_failed_load_leaves_nothing_behind(tmp_path):
    d = _bundle(tmp_path, "a", entry="import kernel\nraise RuntimeError('boom')\n")
    with pytest.raises(RuntimeError, match="boom"):
        lb.load_bundle("_t_a", d / "entry.py", d)
    assert "kernel" not in sys.modules and "_t_a" not in sys.modules and str(d) not in sys.path


def test_a_sibling_imported_inside_a_function_needs_to_be_resident(tmp_path):
    entry = (
        "import kernel\n\n\ndef late():\n    import late_sibling\n\n    return late_sibling.NAME\n"
    )
    d = _bundle(tmp_path, "a", entry=entry, extra={"late_sibling.py": "NAME = 'late'\n"})
    plain = lb.load_bundle("_t_plain", d / "entry.py", d)
    with pytest.raises(ImportError):
        plain.late()
    for n in ("kernel", "_t_plain"):
        sys.modules.pop(n, None)
    resident = lb.load_bundle("_t_res", d / "entry.py", d, resident=("late_sibling", "not_shipped"))
    assert resident.late() == "late"  # a resident name the directory does not ship is skipped


def test_a_sibling_outside_the_bundle_directories_is_refused(tmp_path):
    d = _bundle(tmp_path, "a")
    mod = lb.load_bundle("_t_a", d / "entry.py", d)
    with pytest.raises(ImportError, match="outside the bundle directories"):
        lb.check_siblings({"kernel": mod}, [str(tmp_path / "elsewhere")])


def test_every_list_attention_dispatcher_loads_through_the_helper():
    """The dispatchers found on disk (the training ones exist only in the stages that ship them) all call the helper."""
    entries = sorted((Path(lb.__file__).parent / "common").glob("list_attention_*/entry.py"))
    assert len(entries) >= 2, entries
    for entry in entries:
        src = entry.read_text()
        assert "load_bundle(" in src and "sys.modules[tag]" not in src, entry
