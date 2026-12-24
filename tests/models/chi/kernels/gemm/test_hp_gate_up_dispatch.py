# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The three_term gate_up_bwd engine per shipped shape (small / mid / large students, the teacher: D 768 / 1024 / 1280 / 2048, I = 4 D) is pinned: ``dispatch.gate_up_engine`` is read from the bundle source and run without the CuTe DSL (it is pure)."""

from __future__ import annotations

import ast

import pytest

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

SRC = KERNELS_ROOT / "sm100/layer_gemm_backward_high_precision/dispatch.py"
ROWS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384)
# D -> the rows that take a non-layer_bwd_three_term_small_m engine (every other row of the list runs layer_bwd_three_term_small_m). E3 GEMM noise cut: the
# The small gate_up rows (D 768 M 256, D 1024 / 1280 M 128) were route-off noise (< 3 % step) and run layer_bwd_three_term_small_m now.
NOT_BWD3 = {
    768: {},
    1024: {},
    1280: {},
    2048: {},
}


def _engine():
    tree = ast.parse(SRC.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "gate_up_engine")
    ns: dict = {}
    exec(compile(ast.Module([fn], []), str(SRC), "exec"), ns)  # noqa: S102 -- the bundle's own pure dispatch function
    return ns["gate_up_engine"]


@pytest.mark.parametrize("d", sorted(NOT_BWD3))
def test_shipped_shapes_take_the_pinned_engine(d):
    f = _engine()
    for m in ROWS:
        assert f(m, 8 * d, d) == NOT_BWD3[d].get(m, "layer_bwd_three_term_small_m"), (d, m)


def test_the_dispatch_returns_a_shipped_engine():
    """The dispatch returns a shipped engine for every (M, D), the non-shipped D (< 768, 1536) included (they run layer_bwd_three_term_small_m)."""
    f = _engine()
    kept = {"layer_bwd_three_term_small_m"}
    for d in (128, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 4096):
        for m in ROWS:
            assert f(m, 8 * d, d) in kept, (d, m)
    # the shapes the pre-prune dispatch sent to alt3 (D == 1536 at 64 <= M < 256; D < 768 at 256 <= M < 1536) run layer_bwd_three_term_small_m now
    assert (
        f(64, 8 * 1536, 1536) == "layer_bwd_three_term_small_m"
        and f(256, 8 * 640, 640) == "layer_bwd_three_term_small_m"
        and f(1024, 8 * 512, 512) == "layer_bwd_three_term_small_m"
    )
