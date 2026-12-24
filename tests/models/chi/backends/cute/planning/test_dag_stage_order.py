# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``check_stage_order``: a stage-lifetime arena overlay is only valid when every node of one stage is an ANCESTOR (dependency path) of every node of the next stage; a side-stream branch that merely sits earlier in insertion order must be refused."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._backends.cute.planning.dag import Dag, check_stage_order


def _noop():
    return None


def _chain() -> Dag:
    dag = Dag()
    dag.add("emb.a", _noop)
    dag.add("emb.b", _noop, deps=("emb.a",), branch="geom")  # a side-stream branch...
    dag.add("emb.c", _noop, deps=("emb.a",))
    dag.add("l0.s1", _noop, deps=("emb.b", "emb.c"))  # ...joined before the next stage starts
    dag.add("l0.attn", _noop, deps=("l0.s1",))
    dag.add("head_fwd", _noop, deps=("l0.attn",))
    return dag


STAGES = [["emb.a", "emb.b", "emb.c"], ["l0.s1", "l0.attn"], ["head_fwd"]]


def test_a_joined_branch_dag_passes():
    check_stage_order(_chain(), STAGES)


def test_a_branch_not_joined_before_the_next_stage_is_refused():
    dag = Dag()
    dag.add("emb.a", _noop)
    dag.add("emb.geom", _noop, deps=("emb.a",), branch="geom")  # nothing waits on it
    dag.add("l0.s1", _noop, deps=("emb.a",))  # inserted later, but NOT ordered after emb.geom
    with pytest.raises(RuntimeError, match="emb.geom"):
        check_stage_order(dag, [["emb.a", "emb.geom"], ["l0.s1"]])


def test_insertion_order_alone_is_not_a_dependency_path():
    dag = Dag()
    dag.add("emb.a", _noop)
    dag.add("l0.s1", _noop)  # no deps at all: concurrent-capable with emb.a on a side stream
    with pytest.raises(RuntimeError):
        check_stage_order(dag, [["emb.a"], ["l0.s1"]])
