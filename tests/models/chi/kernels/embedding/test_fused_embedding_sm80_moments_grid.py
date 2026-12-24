# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm80 FUSED_EMBEDDING forward's moments launch geometry (CPU only): the default grid (2, n, packs) puts the row-in-pack index in gridDim.y, which CUDA caps at 65535, so a pack of 65536 rows was CUDA_ERROR_INVALID_VALUE on the A100 (memcheck P2 x 65536, 5 / 5 failures at P1 x 65536)."""

import ast
import re

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

SRC = KERNELS_ROOT / "sm80/embedding_forward/kernel.py"


def _helper():
    """Compile ``GRID_Y_MAX`` and ``_moments_gmaj`` out of the kernel source (the module itself needs the CuTe DSL)."""
    tree = ast.parse(SRC.read_text())
    keep = [
        n
        for n in tree.body
        if (
            isinstance(n, ast.Assign)
            and any(getattr(t, "id", "") == "GRID_Y_MAX" for t in n.targets)
        )
        or (isinstance(n, ast.FunctionDef) and n.name == "_moments_gmaj")
    ]
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SRC), "exec"), ns)  # noqa: S102
    return ns


def test_big_packs_use_the_row_in_grid_x_layout():
    ns = _helper()
    f, y_max = ns["_moments_gmaj"], ns["GRID_Y_MAX"]
    assert y_max == 65535
    for n in (65536, 70000, 131072):
        assert f(1, 65536, n, 108) is True  # mq 1 (m > 256), P1 x 65536: the failing A100 cell
        assert f(3, 100, n, 108) is True
    for n in (16, 128, 4096, 32768, 65535):
        assert (
            f(1, n, n, 108) is False
        )  # the default layout stays for packs the launch accepts (unchanged codegen)


def test_the_scheduling_choice_for_few_rows_is_unchanged():
    f = _helper()["_moments_gmaj"]
    assert f(3, 1024, 128, 108) is True  # 2 * mp > 2 * SMs with mq 3: the existing GMAJ case
    assert f(3, 100, 100, 108) is False
    assert f(2, 1024, 256, 108) is False


def test_the_launch_uses_the_helper():
    src = SRC.read_text()
    assert re.search(r"gmaj = _moments_gmaj\(mq, mp, n, _num_sms\(\)\)", src)
    assert "grid = [npack, 2, npk] if GMAJ else [2, npack, npk]" in src
