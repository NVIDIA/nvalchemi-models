# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Default-class reach backward (``list_attn_bwd_bf16``, ``win_list_overlap.py``): the route threshold per head count and the sparse-list route's size guard."""

from __future__ import annotations

import importlib.util
import sys

import pytest

pytest.importorskip("cutlass")

from nvalchemi_models.models.chi._kernels import _operations as registry  # noqa: E402

SRC = registry.BUNDLES / "sm100/list_attention_backward/win_list_overlap.py"
_MODS = {}


def _mod(H, HL):
    """The module copy of one (H, HL) geometry, loaded the way the bundle's ``kernel._bundle`` does (``_VARHEAD_GEOMETRY`` set
    before exec); nothing is compiled."""
    if (H, HL) not in _MODS:
        name = f"_test_rbwd_win_list_overlap_h{H}_hl{HL}"
        spec = importlib.util.spec_from_file_location(name, SRC)
        m = importlib.util.module_from_spec(spec)
        m._VARHEAD_GEOMETRY = (H, HL)
        m._SLOT_CAP = 256
        sys.modules[name] = m
        sys.path.insert(
            0, str(SRC.parent)
        )  # the file imports its sibling ``win_dense_overlap`` (the bundle loader puts the directory on the path while it execs a copy)
        try:
            spec.loader.exec_module(m)
        finally:
            sys.path.remove(str(SRC.parent))
            sys.modules.pop("win_dense_overlap", None)
        _MODS[(H, HL)] = m
    return _MODS[(H, HL)]


@pytest.mark.parametrize("H,HL,nw_min", [(8, 4, 65), (16, 8, 64), (24, 12, 64)])
def test_threshold_per_head_count(H, HL, nw_min):
    m = _mod(H, HL)
    assert nw_min == m.UQ_MIN_NW
    assert m.UQ_MIN_NW <= m.SPARSE_MAX_NW + 1


def test_sparse_route_guard(monkeypatch):
    m = _mod(8, 4)
    lim = m.SPARSE_MAX_NW * 32
    m._check_sparse_route(lim, True)  # in contract
    m._check_sparse_route(8192, True)  # default threshold: unique-list route
    m._check_sparse_route(8192, False)  # not the list-only entry
    monkeypatch.setattr(m, "UQ_MIN_NW", 1 << 30)  # force the sparse-list route everywhere
    m._check_sparse_route(lim, True)
    with pytest.raises(ValueError, match="sparse-list route serves"):
        m._check_sparse_route(lim + 1, True)
    with pytest.raises(ValueError, match="sparse-list route serves"):
        m._check_sparse_route(8192, True)


def test_guard_runs_before_launch():
    src = SRC.read_text()
    body = src.split("def _run_impl(", 1)[1].split("\ndef ", 1)[0]
    assert body.index("_check_sparse_route(N, list_only)") < body.index("_workspace(")
