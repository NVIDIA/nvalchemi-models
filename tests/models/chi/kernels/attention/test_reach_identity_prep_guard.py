# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The reach forward's prep route in the identity band (CPU, source-level: ``kernel.py`` needs the CuTe DSL to import)."""

from __future__ import annotations

import ast

import pytest

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

SRC = KERNELS_ROOT / "sm100/list_attention_forward_high_precision/kernel.py"


def _tree():
    return ast.parse(SRC.read_text())


def _identity_limit_for():
    node = next(
        n for n in _tree().body if isinstance(n, ast.FunctionDef) and n.name == "identity_limit_for"
    )
    ns: dict = {}
    exec(compile(ast.Module([node], []), str(SRC), "exec"), ns)  # noqa: S102 -- one pure function of the module under test
    return ns["identity_limit_for"]


@pytest.mark.parametrize("tcw,limit", [(4, 768), (8, 640), (16, 640), (32, 640)])
def test_the_identity_band_edges(tcw, limit):
    assert _identity_limit_for()(tcw) == limit


def test_generic_union_builders_are_guarded_out_of_the_identity_band():
    src = SRC.read_text()
    body = src[src.index("def list_pass(qt0, nqc, ws0, slot, mode, defer_d=False):") :]
    for builder, anchor in (
        ("kpd3", "elif fuse3:"),
        ("k1", "        else:\n            assert N > identity_limit"),
    ):
        assert "assert N > identity_limit" in body, builder
    i_kpd163 = body.index('_cache["kpd163"]')
    i_kpd3 = body.index('_cache["kpd3"]')
    assert i_kpd163 < i_kpd3, "the identity prep must be tried before the generic builder"
    # each generic builder is preceded, in its own branch, by the guard (the text between the branch header and the call)
    for header, call in (
        ("elif fuse3:", '_cache["kpd3"]'),
        ("        else:\n", "k1[(pcfg[0], pcfg[1], P > 1, segok)]"),
    ):
        h = body.index(header, i_kpd163)
        c = body.index(call, h)
        assert "assert N > identity_limit" in body[h:c], call
