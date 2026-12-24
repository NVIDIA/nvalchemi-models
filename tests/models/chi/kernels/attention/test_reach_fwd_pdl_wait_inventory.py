# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PDL wait inventory of the default-class reach forward (``list_attn_fwd_bf16/kernel/sm100/list_fwd_general.py``), CPU only (AST)."""

from __future__ import annotations

import ast

from nvalchemi_models.models.chi._kernels import _operations as registry

KERNEL = registry.BUNDLES / "sm100/list_attention_forward/list_fwd_general.py"
TRAIN_KERNEL = registry.BUNDLES / "sm100/list_attention_forward/mid_n_long_list.py"

# (function, enclosing conditions outermost first). The entries without a condition wait unconditionally; the conditional ones are the
# prep / gate kernels' mode splits (the other branch waits too or the kernel is the first launch of the call), the list kernels' ``only`` variants (the dense-only
# companion reads only prep / dense-key / bbox outputs, which every predecessor CTA waited on before triggering) and the packrec / pdl_wait compile-time modes.
REVIEWED = [
    ("_dense_keys_kernel", ("then:const_expr(packrec)",)),
    ("_dpair_row", ("then:True", "then:const_expr(pdl_wait)")),
    ("_gate_full_smem_kernel", ()),
    ("_gate_hn_kernel", ("then:pre",)),
    ("_kmerge_d_kernel", ()),
    ("_kmerge_kernel", ()),
    (
        "_prep_kernel",
        ("then:skipf == 0", "then:const_expr(dense_range and (not OWN_BOX))", "then:mode == 0"),
    ),
    (
        "_prep_kernel",
        (
            "then:skipf == 0",
            "then:const_expr(has_pred and (not (dense_range and (not OWN_BOX))))",
            "then:mode == 0",
        ),
    ),
    ("_prep_kernel", ("then:skipf == 0", "then:mode != 0")),
    ("body16", ("then:anylive != 0", "then:const_expr(is_list)")),
    ("body8c", ("then:anylive != 0",)),
    (
        "kernel",
        (
            "else:const_expr(self.only == 2 and self.selfdense)",
            "then:const_expr(self.only == 2)",
            "then:const_expr(CMP and (not self.kpart) and (self.minb != 2))",
            "then:is_dense & (mParams[4] < Float32(DC_C1MAX)) & (mParams[4] >= Float32(LPT_C1MIN)) & (nqd <= 128 * LPT_CH)",
        ),
    ),
    ("kernel", ("then:const_expr(self.only == 2 and self.selfdense)", "else:hz < HDN_")),
    # the TAIL waits: the last statement of every PDL kernel, unconditional (see test_pdl_tail_wait_fwd.py)
    ("_bbox_kernel", ()),
    ("_dense_keys_kernel", ()),
    ("_gate_full_smem_kernel", ()),
    ("_gate_hn_kernel", ()),
    ("_kmerge_d_kernel", ()),
    ("_kmerge_kernel", ()),
    ("_prep_kernel", ()),
    ("kernel", ()),
]


def _is_wait(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "griddepcontrol_wait"
    )


def _inventory(path=KERNEL) -> list[tuple[str, tuple[str, ...]]]:
    tree = ast.parse(path.read_text())
    out: list[tuple[str, tuple[str, ...]]] = []

    def visit(stmt: ast.stmt, fn: str, conds: tuple[str, ...]) -> None:
        if _is_wait(stmt):
            out.append((fn, conds))
        elif isinstance(stmt, ast.If):
            test = ast.unparse(stmt.test)
            for s in stmt.body:
                visit(s, fn, (*conds, f"then:{test}"))
            for s in stmt.orelse:
                visit(s, fn, (*conds, f"else:{test}"))
        elif isinstance(stmt, ast.For | ast.While):
            for s in (*stmt.body, *stmt.orelse):
                visit(s, fn, (*conds, f"then:{type(stmt).__name__}"))
        elif isinstance(stmt, ast.With | ast.Try):
            for s in ast.iter_child_nodes(stmt):
                if isinstance(s, ast.stmt):
                    visit(s, fn, conds)

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for s in node.body:
                visit(s, node.name, ())
    return sorted(out)


def test_wait_inventory_is_the_reviewed_one():
    got = _inventory()
    want = sorted(REVIEWED)
    assert got == want, (
        "the griddepcontrol_wait sites of list_fwd_general.py changed: review the new / changed site against the rule in this file's docstring, then update REVIEWED\n"
        f"new: {[e for e in got if e not in want]}\nremoved: {[e for e in want if e not in got]}"
    )


# mid_n_long_list.py: four kernels. ``_prep_kernel`` is the call's first launch (non-PDL, triggers at its top; it has no
# wait). ``_dpair_kernel`` waits unconditionally at its top. The two conditional sites,
# * ``_gate2_smem_kernel``: the wait sits under ``rs < ge`` (the CTAs of the dense-split plane beyond the live splits ``ge`` have nothing to gate and exit). Everything
# before the wait is input-only (Gq / Gk / head_mask smem copies); the prep outputs (``cnt``) are read after it; the trigger follows the wait. >= 1 CTA per grid (``rs == 0``)
# waits, so the grid cannot complete before the prep grid did.
# * the attention ``body`` (list heads): the wait is under ``anylive != 0`` (a tile with no live row reads no gate output and writes only its own dead rows' zeros);
# the dense heads (``is_list`` False) never wait: they read only prep outputs and inputs, which the predecessor's every waiting CTA completed before triggering. This is
# the structure of ``list_fwd_general.py``'s ``body16`` / ``body8c`` entries above.
# * the dead-tile wait of the designated list tile (b 0, qt 0, first list head): closes the completion chain when NO list tile is live (see the entry's comment).
REVIEWED_TRAIN = [
    ("_dpair_kernel", ()),
    ("_gate2_smem_kernel", ("then:rs < ge",)),
    ("body", ("then:anylive != 0", "then:const_expr(is_list)")),
    # the completion chain of the all-dead class: the first list head's tile of pack 0 / row tile 0 waits even when it is dead, so the attention grid cannot
    # complete before the gate grid in a call with NO live list tile (nobody else waits then) and the pair-value kernel behind it (which waits for this grid only) reads the gate outputs after the gate finished
    (
        "body",
        (
            "then:anylive == 0",
            "then:const_expr(is_list)",
            "then:b == Int32(0) and qt == Int32(0) and (hz == Int32(H_ - HL_))",
        ),
    ),
    # the TAIL waits: the last statement of every PDL kernel, unconditional
    ("_dpair_kernel", ()),
    ("_gate2_smem_kernel", ()),
    ("_prep_kernel", ()),
]


def test_train_class_wait_inventory_is_the_reviewed_one():
    got = _inventory(TRAIN_KERNEL)
    want = sorted(REVIEWED_TRAIN)
    assert got == want, (
        "the griddepcontrol_wait sites of mid_n_long_list.py changed: review the new / changed site against the rule in this file's docstring, then update REVIEWED_TRAIN\n"
        f"new: {[e for e in got if e not in want]}\nremoved: {[e for e in want if e not in got]}"
    )
    assert ("_dpair_kernel", ()) in got  # the pair-value kernel waits unconditionally
