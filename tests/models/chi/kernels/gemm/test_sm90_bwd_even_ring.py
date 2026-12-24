# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guard of the sm90 three_term BACKWARD ring depth: even whenever two consumer warpgroups take alternate k blocks."""

from __future__ import annotations

import ast
import contextlib
import itertools
import math
from pathlib import Path

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

D = KERNELS_ROOT / "sm90/layer_gemm_backward_high_precision"
WIDTHS = (512, 640, 768, 1024, 1280, 1536, 2048)
ROWS = (16, 48, 64, 128, 240, 256, 384, 496, 512, 640, 1008, 1024, 2048, 2064, 4096, 16384)


def _planner(path: Path, names: set[str]) -> dict:
    """The module-level constants (UPPER / _UPPER names) and the named functions of ``path``, executed without the module's imports."""
    tree = ast.parse(path.read_text())
    ns: dict = {"math": math}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            ids = [
                e.id
                for e in (tgt.elts if isinstance(tgt, ast.Tuple) else [tgt])
                if isinstance(e, ast.Name)
            ]
            if ids and all(i.lstrip("_").isupper() for i in ids):
                with contextlib.suppress(
                    Exception
                ):  # a constant built from a CuTe type is not a planner input
                    exec(compile(ast.Module([node], []), str(path), "exec"), ns)  # noqa: S102  test executes bundle source text
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)  # noqa: S102  test executes bundle source text
    return ns


def test_x3gemm_interleaved_ring_is_even():
    ns = _planner(D / "entry.py", {"_split", "_plan", "_stages"})
    shapes = set(ns["_FORCE"])
    for d, m in itertools.product(WIDTHS, ROWS):
        i = 4 * d
        for n, k, k2 in (
            (d, i, 0),
            (2 * i, d, 0),
            (i, d, 0),
            (d, 3 * d, 0),
            (d, d, 0),
            (d, 3 * d, 288),
            (d, d, 96),
            (d, 2 * d, 192),
        ):
            shapes.add((m, n, k, k2))
    seen = 0
    for m, n, k, k2 in sorted(shapes):
        try:
            plan = ns["_plan"](m, n, k, k2)
            stages = ns["_stages"](*plan)
        except ValueError:
            continue
        if plan[1]:  # ki: K-interleaved consumer warpgroups
            seen += 1
            assert stages % 2 == 0 and stages >= 2, ((m, n, k, k2), plan, stages)
    assert seen > 100
    assert ns["_stages"](*ns["_plan"](512, 1536, 6144, 0)) == 4


def test_o_dv_two_consumer_ring_is_even():
    ns = _planner(D / "odv_bwd.py", {"_fit_stages", "_gemm_cfg", "_gemm_cfg_raw", "_split_for"})
    seen = 0
    for d, m in itertools.product(WIDTHS, ROWS):
        for n, ko, k2 in itertools.product(
            (d, 1024, 1280, 2048, 3072), (d, 1024, 2048, 3072), (0, 96, 192, 288)
        ):
            try:
                cfg = ns["_gemm_cfg"](m, n, ko, k2)
            except (ValueError, KeyError, TypeError):
                continue
            if cfg[7] == 2:
                seen += 1
                assert cfg[4] % 2 == 0 and cfg[4] >= 4, ((m, n, ko, k2), cfg)
    assert seen > 10
    assert ns["_gemm_cfg"](256, 2048, 3072, 288)[4] == 4  # the forced g24 M256 row (5 before)
