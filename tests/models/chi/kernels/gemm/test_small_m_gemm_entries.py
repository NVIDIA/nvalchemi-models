# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static contract of the four ``small_m_gemm*`` bundles' named entries (CPU, AST only)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

BUNDLES = KERNELS_ROOT

# bundle -> entry -> keyword-only arguments the production runner may pass
ENTRIES = {
    "layer_gemm_forward_high_precision": {
        "run_qkv_norm": {"pdl", "scatter", "save", "p2"},
        "run_o_dv": {"pdl"},
        "run_gate_up": {"pdl", "save", "p2"},
        "run_down": {"pdl"},
    },
    "layer_gemm_forward": {
        "run_qkv_norm": {"pdl", "scatter", "save", "p2"},
        "run_o_dv": {"pdl"},
        "run_gate_up": {"pdl", "save", "p2"},
        "run_down": {"pdl"},
    },
    "layer_gemm_backward_high_precision": {
        "run_qkv_norm_bwd": {"pdl"},
        "run_o_dv_bwd": {"pdl", "p3"},
        "run_gate_up_bwd": {"pdl", "defer_ws"},
        "run_down_bwd": {"pdl", "p3"},
    },
    "layer_gemm_backward": {
        "run_qkv_norm_bwd": {"pdl", "defer_ws"},
        "run_o_dv_bwd": {"pdl", "p3"},
        "run_gate_up_bwd": {"pdl", "defer_ws"},
        "run_down_bwd": {"pdl", "p3"},
    },
}
# helper API of the deferred split-K reduce the release plan queries (``runners._high_precision_defer_spec``)
DEFER_API = {
    "layer_gemm_backward_high_precision": ("gate_up_bwd_defer", "deferred_dn", "DeferredDn"),
    "layer_gemm_backward": ("DeferredDn", "gate_up_bwd_defer", "qkv_norm_bwd_defer"),
}


def _blackwell_dir(bundle: str) -> Path:
    """The sm100 (B200 / GB200 / B300 / GB300) entry directory: ``kernel/sm100/`` in the per-arch layout, else ``kernel/`` (the contract below is the
    production keywords of the Blackwell entries; the Hopper / Ampere ports have their own registry rows and coverage)."""
    from nvalchemi_models.models.chi._kernels._layout import resolve_kernel_dir

    return resolve_kernel_dir(bundle, (10, 3), root=BUNDLES)[0]


def _entry_dirs(bundle: str) -> list[Path]:
    """Every entry directory of the bundle (flat ``kernel/``, or each of ``kernel/sm100|sm90|sm80/`` + ``common/``)."""
    return [
        BUNDLES / n / bundle
        for n in ("sm100", "sm90", "sm80", "common")
        if any((BUNDLES / n / bundle).glob("*.py"))
    ]


def _tree(bundle: str) -> ast.Module:
    return ast.parse((_blackwell_dir(bundle) / "entry.py").read_text())


@pytest.mark.parametrize("bundle", sorted(ENTRIES))
def test_entries_keep_the_production_keywords(bundle):
    defs = {n.name: n for n in _tree(bundle).body if isinstance(n, ast.FunctionDef)}
    for entry, kws in ENTRIES[bundle].items():
        assert entry in defs, (bundle, entry)
        got = {a.arg for a in defs[entry].args.kwonlyargs}
        assert kws <= got, (bundle, entry, sorted(kws - got))


@pytest.mark.parametrize("bundle", sorted(DEFER_API))
def test_deferred_split_k_helpers_survive(bundle):
    body = _tree(bundle).body
    names = {n.name for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    names |= {
        t.id
        for n in body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    for name in DEFER_API[bundle]:
        assert name in names, (bundle, name)


@pytest.mark.parametrize("bundle", sorted(ENTRIES))
def test_no_environment_reads_and_no_function_level_sibling_imports(bundle):
    for kdir in _entry_dirs(bundle):
        _check_dir(kdir)


def _check_dir(kdir: Path) -> None:
    siblings = {p.stem for p in kdir.glob("*.py")}
    assert siblings, kdir
    for path in sorted(kdir.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("environ", "getenv"):
                pytest.fail(f"{path.relative_to(BUNDLES)}: environment read ({node.attr})")
        for fn in (
            n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ):
            for node in ast.walk(fn):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module.split(".")[0]]
                bad = [m for m in mods if m in siblings]
                assert not bad, (
                    f"{path.relative_to(BUNDLES)}:{node.lineno}: function-level sibling import {bad} "
                    "(the loader pops sibling modules after the load: ModuleNotFoundError at call time)"
                )
