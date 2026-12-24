# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A dropped :class:`OptimizedPipeline` and everything it built are freed by REFERENCE COUNTING, with Python's cyclic GC disabled."""

from __future__ import annotations

import gc
import weakref
from contextlib import contextmanager

import pytest

from nvalchemi_models.models.chi._backends.cute.planning import pipeline as P
from tests.models.chi.backends.cute.planning.test_pipeline import (
    SPEC,
    _batch,
    _inputs,
    _pipe,
    _slots,
    _weights,
)


@contextmanager
def _no_gc():
    was = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


def _live(cls) -> int:
    return sum(1 for o in gc.get_objects() if type(o) is cls)


def _built():
    model, w = _weights(SPEC)
    b = _batch()
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(SPEC, w)
    plan = pipe.plan(p * n, p, 2, c, gradient=True)
    inp = _inputs(b)
    pipe.run(inp, plan)  # builds the bucket's session (arena) and its stage DAG
    (sess,) = pipe._sessions.values()
    return pipe, plan, sess


def test_dropped_pipeline_frees_its_sessions_by_refcount():
    with _no_gc():
        pipe, plan, sess = _built()
        assert sess._dag is not None, "the run did not build the session's DAG"
        refs = {
            "pipe": weakref.ref(pipe),
            "session": weakref.ref(sess),
            "arena": weakref.ref(sess.arena),
        }
        base = _live(P._Session)
        del pipe, sess
        dead = {k: r() is None for k, r in refs.items()}
        assert all(dead.values()), dead
        assert _live(P._Session) == base - 1
        del plan


def test_dag_cycle_is_broken_when_the_pipeline_dies():
    """session -> _dag -> lambdas -> session: the session (and its arena) outlives the pipeline only through this cycle; the finalizer breaks it."""
    with _no_gc():
        pipe, plan, sess = _built()
        dag_ref = weakref.ref(sess._dag[1])
        s_ref = weakref.ref(sess)
        del sess
        del pipe
        assert s_ref() is None and dag_ref() is None
        del plan


def test_plan_bound_cycle_is_dropped_when_the_pipeline_dies():
    """plan -> _bound -> _Bound(plan, arena view) -> plan: the views keep the arena storage; the finalizer drops ``_bound``."""
    with _no_gc():
        pipe, plan, sess = _built()
        lp = plan.layer_fwd
        if "_bound" not in lp.__dict__:
            pytest.skip("this plan binds no layer arena (no _bound cache)")
        bound_ref = (
            weakref.ref(lp.__dict__["_bound"])
            if hasattr(lp.__dict__["_bound"], "__weakref__")
            else None
        )
        del sess, pipe
        assert "_bound" not in lp.__dict__
        if bound_ref is not None:
            assert bound_ref() is None
        del plan, lp


def test_a_session_of_a_dropped_pipeline_raises_typed():
    with _no_gc():
        pipe, plan, sess = _built()
        sess.pins += 1  # a pinned session (a caller's captured graph) survives its pipeline whole
        del pipe
        assert sess._dag is not None  # left to its graph: not released by the finalizer
        with pytest.raises(P.PipelineDropped) as e:
            _ = sess.pipe
        assert e.value.code == "pipeline_dropped"
        sess.pins -= 1
        del sess, plan


def test_periodic_attention_holds_its_step_weakly():
    """step -> bundle -> sessions -> plan -> runtime -> attn -> step was a cycle (pbox 4096: 9.2 / 13.5 GiB of layer arenas held until a
    gc.collect): the periodic attention now references its step weakly, and a call after the step is gone raises the typed error."""
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as PD

    class _Step:
        pass

    with _no_gc():
        step = _Step()
        base = SimpleNamespace(
            native=False, is_high_precision=False, acc_in_kernel=False, name="ref"
        )
        attn = PD.PeriodicTileAttn(base, step)
        step.attn = attn  # the ownership direction of the real step
        assert attn.step is step
        ref = weakref.ref(step)
        del step
        assert ref() is None, "the attention kept its step alive"
        with pytest.raises(PD.PeriodicStepDropped) as e:
            _ = attn.step
        assert e.value.code == "periodic_step_dropped"


def test_layer_bound_views_do_not_reference_their_plan():
    """plan -> _bound -> _Bound -> plan was a cycle that kept the arena storage until a gc.collect: _Bound holds the arena views only."""
    with _no_gc():
        pipe, plan, sess = _built()
        lp = plan.layer_fwd
        cache = lp.__dict__.get("_bound") or {}
        for _arena, b in cache.values():
            assert not hasattr(b, "plan")
        del pipe, plan, sess, lp, cache
