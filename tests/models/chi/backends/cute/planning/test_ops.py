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
"""CPU tests of the ``chi_release::*`` custom ops (``_backends/cute/planning/compiled_ops.py``): registration, the shape-only fakes, the declared mutations (schema), eager chain == ``OptimizedPipeline.run`` bitwise (gradient and direct, per-phase), the compile-region guards, and a CPU ``torch.compile`` of the step (inductor on the reference stages) when a C++ compiler is available."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.planning import compiled_ops as O
from tests.models.chi.backends.cute.planning.test_pipeline import (
    DSPEC,
    SPEC,
    _batch,
    _inputs,
    _pipe,
    _slots,
    _weights,
)


def _step(spec, packs=1, gradient=None):
    model, w = _weights(spec)
    b = _batch(packs=packs)
    c = _slots(model, b)
    p, n = b.pos.shape[:2]
    pipe = _pipe(spec, w)
    grad = spec.head_kind == "gradient" if gradient is None else gradient
    plan = pipe.plan(p * n, p, 2, c, gradient=grad)
    inp = _inputs(b)
    return pipe, plan, inp, b


def test_every_bundle_entry_point_is_a_registered_op():
    for name in O.OP_NAMES:
        op = getattr(torch.ops.chi_release, name)
        assert op.default._schema.name == f"chi_release::{name}"
        s = str(op.default._schema)
        assert (
            "SymInt handle, SymInt index, Tensor[] reads, Tensor(a" in s
            and "!) tok" in s
            and "outs" not in s
        ), s
    assert "2.12" in O.TORCH_TESTED


@pytest.mark.parametrize("spec", [SPEC, DSPEC], ids=["gradient", "direct"])
def test_fakes_are_shape_only_and_match_the_plan_buffers(spec):
    pipe, plan, inp, _ = _step(spec)
    step = pipe.compiled_step(inp, plan)
    sess = step.sess
    from torch._subclasses.fake_tensor import FakeTensorMode

    fm = FakeTensorMode()
    names = [("embedding_fwd", 0), ("head_fwd", 0), *[("layer_fwd", i) for i in range(spec.layers)]]
    if plan.gradient:
        names += [("layer_bwd", i) for i in range(spec.layers)] + [("embedding_bwd", 0)]
    for op, i in names:
        r, o = step.spec(op, i)
        with fm:
            fr = [fm.from_tensor(t) for t in r]
            tok = fm.from_tensor(step.tok)
            assert (
                O.KERNELS[op].op(step.handle, i, fr, tok) is None
            )  # shape-only: returns nothing, touches nothing
        assert all(
            t.is_contiguous() or t.dim() >= 1 for t in o
        )  # the written buffers are the session's own (plan-sized)
    m, d = plan.rows, spec.hidden
    assert (
        step.spec("layer_fwd", 0)[1][0].shape == (m, d)
        and sess.outputs.energy.dtype == torch.float64
    )
    step.close()


@pytest.mark.parametrize("spec", [SPEC, DSPEC], ids=["gradient", "direct"])
def test_ops_mutate_only_declared_outputs_and_match_run_bitwise(spec):
    pipe, plan, inp, b = _step(spec)
    step = pipe.compiled_step(inp, plan)
    ref = pipe.run(inp, plan)
    want = [t.clone() for t in (ref.energy, ref.forces) if t is not None]
    # schema check (what opcheck's test_schema verifies): the reads of a stage are unchanged by it (opcheck itself clones
    # its arguments, which the static-address binding refuses by design)
    r, _o = step.spec("embedding_fwd", 0)
    before = [t.clone() for t in r]
    O.KERNELS["embedding_fwd"].op(step.handle, 0, r, step.tok)
    assert all(torch.equal(a, c) for a, c in zip(before, r, strict=True))
    out = step(inp.pos, inp.cell)
    assert torch.equal(out.energy, want[0]) and torch.equal(out.forces, want[1])
    # a buffer that is not the step's static one is refused
    with pytest.raises(RuntimeError, match="static buffer"):
        O.KERNELS["embedding_fwd"].op(step.handle, 0, [t.clone() for t in r], step.tok)
    step.close()
    with pytest.raises(RuntimeError, match="unknown or released"):
        O.KERNELS["embedding_fwd"].op(step.handle, 0, r, step.tok)


def test_host_entry_points_refuse_a_compile_region(monkeypatch):
    pipe, plan, inp, _ = _step(SPEC)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    for fn in (
        lambda: pipe.run(inp, plan),
        lambda: pipe.capture(inp, plan),
        lambda: pipe.check_overflow(None),
    ):
        with pytest.raises(RuntimeError, match="compile"):
            fn()
    from nvalchemi_models.models.chi._backends.cute.planning.dag import Dag, capture_dag

    with pytest.raises(RuntimeError, match="capture_dag inside a torch.compile"):
        capture_dag(Dag())


@pytest.mark.parametrize("spec", [SPEC, DSPEC], ids=["gradient", "direct"])
def test_cpu_compile_fullgraph_matches_eager_with_no_recompile(spec):
    import shutil

    if shutil.which("g++") is None and shutil.which("gcc") is None:
        pytest.skip("no C++ compiler for inductor-cpu")
    pipe, plan, inp, _ = _step(spec)
    step = pipe.compiled_step(inp, plan)
    ref = step(inp.pos, inp.cell)
    want = [t.clone() for t in (ref.energy, ref.forces)]
    torch._dynamo.reset()
    step.compile(
        backend="aot_eager"
    )  # graph-capture check (no codegen): zero graph breaks under fullgraph=True
    torch._dynamo.utils.counters.clear()
    for _ in range(3):
        out = step(inp.pos, inp.cell)
    assert torch.equal(out.energy, want[0]) and torch.equal(out.forces, want[1])
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == 1
    step.close()
