# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The high-precision list forward's ``body_dense_rs`` (sm100 ``list_attn_fwd_six_term_reach`` ``kernel.py``) barriers before its epilogue."""

from __future__ import annotations

import ast

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

SRC = KERNELS_ROOT / "sm100/list_attention_forward_high_precision/kernel.py"


def _call_name(stmt) -> str:
    return (
        ast.unparse(stmt.value.func)
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
        else ""
    )


def test_body_dense_rs_barriers_before_its_epilogue_when_no_segment_ran():
    tree = ast.parse(SRC.read_text())
    fns = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "body_dense_rs"
    ]
    assert len(fns) == 1, len(fns)
    body = fns[0].body
    at = [i for i, st in enumerate(body) if _call_name(st).endswith("epilogue_rows16")]
    assert len(at) == 1, (
        "body_dense_rs: expected one top-level epilogue_rows16 call (the premise changed: re-check the sO / sQ alias by hand)"
    )
    # the barrier closes the anylive block (the only place sQ is read), guarded by the CTA-uniform nseg == 0
    live = [
        st
        for st in body[: at[0]]
        if isinstance(st, ast.If) and ast.unparse(st.test) == "anylive != 0"
    ]
    assert len(live) == 1, (
        "body_dense_rs: expected one top-level `if anylive != 0:` block before the epilogue"
    )
    last = live[0].body[-1]
    assert (
        isinstance(last, ast.If)
        and ast.unparse(last.test).startswith("nseg == ")
        and not last.orelse
    ), (
        "body_dense_rs: the anylive block must end with `if nseg == 0: cute.arch.barrier()` (nseg == 0 skips the segment loop's barriers)"
    )
    assert [_call_name(st) for st in last.body] == ["cute.arch.barrier"], ast.unparse(last)
    assert isinstance(live[0].body[-2], ast.For) and "nseg" in ast.unparse(live[0].body[-2].iter), (
        "body_dense_rs: the guarded barrier must follow the segment loop"
    )
