# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pin of the designated-CTA end-wait form of the default attention backward."""

import ast
from pathlib import Path

import pytest

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

K = KERNELS_ROOT / "sm100/list_attention_backward"
# kernel -> (file, the set of guard chains (innermost first) of its griddepcontrol_wait calls)
EXPECTED = {
    "k_sparse_list_kv": (
        "win_list_overlap.py",
        {
            (
                "cutlass.const_expr(LATE)",
            ),  # (the else branch of this If: the unguarded start wait of the non-LATE variants)
            ("jb == gxk - 1 and p == gyk - 1 and (h == gzk - 1)", "cutlass.const_expr(LATE)"),
        },
    ),
    "k_list_bwd": (
        "win_list_overlap.py",
        {
            ("bx >= NLB", "cutlass.const_expr(FUSE_DENSE)"),
            ("bx == gxl - 1", "cutlass.const_expr(NOWAIT)", "cutlass.const_expr(FUSE_DENSE)"),
            (
                "cutlass.const_expr(not SKIPW)",
                "cutlass.const_expr(NOWAIT)",
                "cutlass.const_expr(FUSE_DENSE)",
            ),
        },
    ),
    "k_prep": ("win_dense_overlap.py", {("bx == gxw - 1", "cutlass.const_expr(LATEW)")}),
    "k_dattn": (
        "win_dense_overlap.py",
        {
            ("cutlass.const_expr(XLATE)",),
            ("bx == gxx - 1 and hd == gyx - 1 and (p == gzx - 1)", "cutlass.const_expr(XLATE)"),
        },
    ),
}


def _kernel(path: Path, name: str) -> ast.FunctionDef:
    for f in ast.walk(ast.parse(path.read_text())):
        if isinstance(f, ast.FunctionDef) and f.name == name:
            return f
    raise AssertionError(f"{path.name}: no kernel {name}")


def _wait_chains(f: ast.FunctionDef) -> set[tuple[str, ...]]:
    parents = {c: p for p in ast.walk(f) for c in ast.iter_child_nodes(p)}
    out = set()
    for n in ast.walk(f):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "griddepcontrol_wait"
        ):
            chain, c = [], n
            while c in parents:
                c = parents[c]
                if isinstance(c, ast.If):
                    chain.append(ast.unparse(c.test))
            out.add(tuple(chain))
    return out


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_designated_cta_waits_are_unconditional_and_only_guarded_as_pinned(name):
    fname, chains = EXPECTED[name]
    f = _kernel(K / fname, name)
    assert not [n.lineno for n in ast.walk(f) if isinstance(n, ast.Return)], (
        f"{name}: a return can skip the designated CTA's wait"
    )
    got = _wait_chains(f)
    # the non-LATE start wait of k_sparse_list_kv sits in the ``else`` of ``if const_expr(LATE)``: ast reports it under that If too
    assert got == chains, f"{name}: wait guards changed: {sorted(got ^ chains)}"
