# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A bundle that imports a sibling INSIDE a function at call time (embedding_backward r2b: ``from backend721_tc2 import _tc2_fn``) needs it resident."""

from __future__ import annotations

import sys

import pytest

from nvalchemi_models.models.chi._backends.cute.embedding import fused as fused_embedding
from nvalchemi_models.models.chi._kernels._loading import import_bundle


def _bundle(tmp_path):
    d = tmp_path / "lazybundle_kernel"
    d.mkdir()
    (d / "lazy_sib_ab12.py").write_text("VALUE = 7\n")
    (d / "kernel.py").write_text(
        "def run(*a):\n    from lazy_sib_ab12 import VALUE\n    return VALUE\n"  # the lazy, call-time import
    )
    return d


def test_a_lazy_sibling_import_fails_without_lazy_siblings(tmp_path):
    mod = import_bundle(_bundle(tmp_path))
    assert "lazy_sib_ab12" not in sys.modules
    with pytest.raises(ModuleNotFoundError):
        mod.run()


def test_lazy_siblings_stay_resident_and_resolve_at_call_time(tmp_path):
    try:
        mod = import_bundle(_bundle(tmp_path), lazy_siblings=("lazy_sib_ab12",))
        assert mod.run() == 7
        assert "lazy_sib_ab12" in mod._chi_bundle_siblings
    finally:
        sys.modules.pop("lazy_sib_ab12", None)


def _lazy_sibling_imports(kernel):
    """{sibling module: [(file, enclosing top-level function)]} of every sibling imported inside a FUNCTION of a bundle's kernel directory."""
    import ast

    names = {p.stem for p in kernel.glob("*.py")}
    out: dict = {}
    for p in kernel.glob("*.py"):
        tree = ast.parse(p.read_text())
        for top in ast.walk(tree):
            if not isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(top):
                mods = (
                    [a.name.split(".")[0] for a in node.names]
                    if isinstance(node, ast.Import)
                    else []
                )
                if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    mods = [node.module.split(".")[0]]
                for m in mods:
                    if m in names and m != p.stem:
                        out.setdefault(m, set()).add((p.name, top.name))
    return out


def test_every_registry_bundle_resolves_its_lazy_sibling_imports_at_load_time():
    """A sibling imported inside a function runs when the directory is no longer on ``sys.path`` (``import_bundle`` removes it and the sibling from
    ``sys.modules``): it must be named in ``fused._LAZY_SIBLINGS`` (kept resident) or be imported at module level (list_attn_fwd_bf16's
    lrx_tiny*: a module-level ``if`` block run at import)."""
    from pathlib import Path

    from nvalchemi_models.models.chi._kernels import _loading as bi

    bad = []
    for kernel in sorted([*Path(bi.BUNDLES).glob("sm100/*/"), *Path(bi.BUNDLES).glob("common/*/")]):
        bundle = kernel.name
        declared = set(fused_embedding._LAZY_SIBLINGS.get(bundle, ()))
        for sib, where in _lazy_sibling_imports(kernel).items():
            if sib in declared:
                continue
            if all(fn.startswith("_attn") for _f, fn in where):
                continue
            bad.append((bundle, sib, sorted(where)))
    assert not bad, (
        f"lazy sibling imports that the loader would break at call time (add to _backends/cute/embedding/fused.py::_LAZY_SIBLINGS or a hook): {bad}"
    )


def test_the_fused_embedding_backward_bundle_declares_the_siblings_its_backends_import_lazily():
    import re
    from pathlib import Path

    kernel = (
        Path(fused_embedding.BUNDLES) / "sm100" / fused_embedding.BWD_BUNDLE
    )  # the Blackwell dispatcher chain (arch layout)
    lazy = set()
    names = {p.stem for p in kernel.glob("*.py")}
    for p in kernel.glob("*.py"):
        for line in p.read_text().splitlines():
            m = re.match(r"\s{4,}(?:from|import)\s+(\w+)", line)
            if m and m.group(1) in names and m.group(1) != p.stem:
                lazy.add(m.group(1))
    assert lazy <= set(fused_embedding._LAZY_SIBLINGS[fused_embedding.BWD_BUNDLE]), lazy
