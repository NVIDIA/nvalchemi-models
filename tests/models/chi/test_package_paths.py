# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every filesystem path the Chi source builds into its own package exists: a module-level ``Path`` constant under the family directory
(a kernel bundle directory a wrapper globs or probes) names a real file or directory. A path that misses (a package rename the
constant did not follow) does not raise where it is used: a glob finds nothing and the route silently reports "not installed"."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import nvalchemi_models.models.chi as chi

FAMILY = Path(chi.__file__).resolve().parent


def _modules_with_path_constants() -> list[str]:
    """The family's non-bundle modules that build a ``Path`` from ``__file__`` at module level."""
    out = []
    for f in sorted(FAMILY.rglob("*.py")):
        rel = f.relative_to(FAMILY)
        if (
            rel.parts[0] == "_kernels" and len(rel.parts) >= 4
        ):  # kernel sources (_kernels/<arch>/<op>/)
            continue
        src = f.read_text()
        if "Path(__file__)" not in src:
            continue
        tree = ast.parse(src)
        if any(
            isinstance(n, (ast.Assign, ast.AnnAssign)) and "Path(__file__)" in ast.unparse(n)
            for n in tree.body
        ):
            out.append(".".join(("nvalchemi_models", "models", "chi", *rel.with_suffix("").parts)))
    return out


def _names_something(path: Path) -> bool:
    """The path exists, or it is a bundle file given by its flat-layout path that the loader resolves into the bundle's per-arch or
    ``common`` folder (``bundle_layout.resolve_bundle_file``) for at least one architecture."""
    if path.exists():
        return True
    if "_kernels" not in path.parts:
        return False
    from nvalchemi_models.models.chi._kernels._layout import ARCH_DIRS, resolve_bundle_file

    return any(resolve_bundle_file(path, (major, 0)).is_file() for major in ARCH_DIRS)


MODULES = _modules_with_path_constants()


def test_some_modules_build_paths():
    assert MODULES, "no module builds a path from __file__: the scan is broken"


@pytest.mark.parametrize("name", MODULES)
def test_module_path_constants_exist(name):
    mod = importlib.import_module(name)
    paths = {
        k: v for k, v in vars(mod).items() if isinstance(v, Path) and FAMILY in v.resolve().parents
    }
    missing = {k: str(v) for k, v in paths.items() if not _names_something(v)}
    assert not missing, f"{name}: path constants that name nothing: {missing}"
