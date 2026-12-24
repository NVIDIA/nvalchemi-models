# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guard of the sm100 ``postlayer_mid`` cluster kernels: every DSMEM data push lands in a dedicated smem slab."""

from __future__ import annotations

import ast

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

SRC = KERNELS_ROOT / "sm100/output_heads/kernel.py"
RINGS = ("pN", "pF", "pFa", "sNa0", "sNa1", "sFa", "sFt")
FUNCS = ("_k_dg", "_k_dgf", "_rfc_body")


def _funcs():
    tree = ast.parse(SRC.read_text())
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def _dsmem_data_bases(fn):
    out = []
    for c in ast.walk(fn):
        if isinstance(c, ast.Call) and ast.unparse(c.func).endswith("map_dsmem_ptr"):
            a = c.args[0]
            if ".iterator" in ast.unparse(
                a
            ):  # data tensor base; an mbarrier pointer is a bare name
                base = a
                while isinstance(base, ast.BinOp):
                    base = base.left
                out.append((c.lineno, ast.unparse(base)))
    return out


def _assigned(fn, name):
    return [
        ast.unparse(n.value)
        for n in ast.walk(fn)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name) and t.id == name
    ]


def test_every_dsmem_data_destination_is_a_dedicated_slab():
    fns = _funcs()
    seen = 0
    for name in FUNCS:
        for line, base in _dsmem_data_bases(fns[name]):
            seen += 1
            root = base.split(".")[0]
            assert root not in RINGS, (name, line, base)
            vals = _assigned(fns[name], root)
            assert any(v.startswith("smem.allocate_tensor(") for v in vals), (
                name,
                line,
                base,
                vals,
            )
            assert all(v.startswith("smem.allocate_tensor(") for v in vals), (
                name,
                line,
                base,
                vals,
            )
    assert seen >= 3  # _k_dg, _k_dgf, _rfc_body
