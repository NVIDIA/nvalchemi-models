# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bf16 list forward's dense bodies wait their Q / geometry cp.async before the epilogue on EVERY path."""

from __future__ import annotations

import ast

import pytest

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

BUNDLE = KERNELS_ROOT
FILES = [
    BUNDLE / "sm100" / "list_attention_forward" / "list_fwd_general.py",
    BUNDLE / "sm80" / "list_attention_forward" / "list_fwd_general.py",
]


def _is_wait0(stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func).endswith("cp_async_wait_group")
        and ast.unparse(stmt.value.args[0]) == "0"
    )


def _seg_blocks(fn: ast.FunctionDef):
    """(block, index) of every ``for seg in ...`` loop in ``fn``: the statement list that holds it."""
    for node in ast.walk(fn):
        for field in ("body", "orelse"):
            block = getattr(node, field, None)
            if isinstance(block, list):
                for i, st in enumerate(block):
                    if (
                        isinstance(st, ast.For)
                        and isinstance(st.target, ast.Name)
                        and st.target.id == "seg"
                    ):
                        yield block, i


@pytest.mark.parametrize("path", FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
@pytest.mark.parametrize("body", ["body_dense", "body_dense_c"])
def test_dense_body_waits_after_segment_loop(path, body):
    tree = ast.parse(path.read_text())
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == body]
    assert len(fns) == 1, (path, body, len(fns))
    segs = list(_seg_blocks(fns[0]))
    assert segs, (
        f"{body}: no segment loop (the test's premise changed: re-check the cp.async waits by hand)"
    )
    for block, i in segs:
        assert any(_is_wait0(st) for st in block[i + 1 :]), (
            f"{path.name}:{body}: no cp_async_wait_group(0) after the segment loop at line {block[i].lineno} (nseg == 0 skips the loop's waits)"
        )
