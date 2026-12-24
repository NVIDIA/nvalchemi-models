# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pin: every PDL kernel of the default forward bundle ``list_attn_fwd_bf16`` (sm100 sources: ``list_fwd_general*.py``; sm80 / sm90 live in subdirectories) closes its PDL chain with an UNCONDITIONAL ``griddepcontrol_wait`` as its LAST statement."""

import ast
from pathlib import Path

import pytest

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

BUNDLES = KERNELS_ROOT
KERNEL_DIRS = [BUNDLES / "sm100/list_attention_forward"]
FILES = sorted(p for d in KERNEL_DIRS for p in d.glob("*.py"))


def _is_pdl_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("griddepcontrol_launch_dependents", "griddepcontrol_wait")
    )


def _is_tail_wait(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "griddepcontrol_wait"
    )


def _pdl_kernels(path: Path):
    tree = ast.parse(path.read_text())
    for f in ast.walk(tree):
        if (
            isinstance(f, ast.FunctionDef)
            and any("kernel" in ast.unparse(d) for d in f.decorator_list)
            and any(_is_pdl_call(n) for n in ast.walk(f))
        ):
            yield f


# The standard: the grid completes only when EVERY CTA exited, so ONE CTA that waits unconditionally orders the completion after the previous grid's. Two reviewed forms besides the
# all-CTA tail wait:
# * DESIGNATED_TAIL: the last statement is ``if const_expr(part == 2): if lin == nl: wait`` / ``else: if lin == 0: wait`` (the block-0 CTA of the launch waits; the others exit freely);
# * ALLOW_DESIGNATED_TILE: ``mid_n_long_list.py``'s attention ``kernel`` has no tail wait; its designated tile (b 0, qt 0, first list head) waits even when dead (``body``: ``anylive == 0`` branch) and the live list
# tiles wait under ``anylive != 0``, so every launch has a waiting CTA.
DESIGNATED_TAIL: set[tuple[str, str]] = set()
ALLOW_DESIGNATED_TILE = {("mid_n_long_list.py", "kernel")}


def _waits(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "griddepcontrol_wait"
        for n in ast.walk(node)
    )


def _is_designated_tail(stmt: ast.stmt) -> bool:
    """``if const_expr(part == 2): if lin == nl: wait`` + ``else: if lin == 0: wait``."""
    if not (isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "const_expr(part == 2)"):
        return False

    def one(body, test):
        return (
            len(body) == 1
            and isinstance(body[0], ast.If)
            and ast.unparse(body[0].test) == test
            and len(body[0].body) == 1
            and _is_tail_wait(body[0].body[0])
            and not body[0].orelse
        )

    return one(stmt.body, "lin == nl") and one(stmt.orelse, "lin == 0")


@pytest.mark.parametrize("path", FILES, ids=lambda p: f"{p.parent.parent.name}/{p.name}")
def test_every_pdl_kernel_ends_with_a_grid_dependency_wait(path):
    bad = []
    for f in _pdl_kernels(path):
        key = (path.name, f.name)
        if key in ALLOW_DESIGNATED_TILE:
            continue
        ok = (
            _is_designated_tail(f.body[-1]) if key in DESIGNATED_TAIL else _is_tail_wait(f.body[-1])
        )
        if not ok:
            bad.append(f"{f.name}:{f.lineno}")
    assert not bad, (
        f"PDL kernels without the reviewed closing wait (unconditional tail / designated CTA): {bad}"
    )


def test_designated_tile_of_the_training_attention_kernel_waits_unconditionally():
    """mid_n_long_list.py ``kernel`` is the escape hatch (no tail wait): ``body`` must keep (a) the list tiles' wait under ``anylive != 0`` and (b) the designated tile's wait in the ``anylive == 0`` branch:
    ``b == Int32(0) and qt == Int32(0) and hz == Int32(H_ - HL_)``. Removing either lets a launch complete before the gate grid."""
    tree = ast.parse((KERNEL_DIRS[0] / "mid_n_long_list.py").read_text())
    body = next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "body")
    live = dead = False
    for n in ast.walk(body):
        if isinstance(n, ast.If):
            t = ast.unparse(n.test)
            if t == "anylive != 0" and any(_is_tail_wait(s) or _waits(s) for s in n.body):
                live = True
            if t == "anylive == 0":
                for m in ast.walk(n):
                    if (
                        isinstance(m, ast.If)
                        and ast.unparse(m.test)
                        == "b == Int32(0) and qt == Int32(0) and (hz == Int32(H_ - HL_))"
                    ):
                        dead = dead or _waits(m)
    assert live, "the list tiles no longer wait under anylive != 0"
    assert dead, (
        "the designated tile (b 0, qt 0, first list head) no longer waits unconditionally when dead"
    )


def test_the_pin_sees_the_kernels():
    n = {p.name: sum(1 for _ in _pdl_kernels(p)) for p in FILES}
    #  list_fwd_general_tiny_rolesplit), 23 before the dm_dbl_bwd delete (the tiny classes),
    # 14 after the spec-cost prune (list_fwd_general_tiny256f / wu / r deleted), 13 after cleanup p3 A (list_fwd_general.py kernel_u: dgrp chain, DG_ON = False)
    assert (
        n["list_fwd_general.py"] >= 8 and n["mid_n_long_list.py"] >= 4 and sum(n.values()) >= 13
    ), n
    for key in DESIGNATED_TAIL | ALLOW_DESIGNATED_TILE:
        assert any(f.name == key[1] for f in _pdl_kernels(KERNEL_DIRS[0] / key[0])), key
