# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The inference entry point (``ChiModel``) runs optimized execution (``nvalchemi_models.models.chi._backends.cute``); ``ChiModel.forward`` is the canonical torch path (canonical execution) and the kernel path runs only through the optimized execution."""

from __future__ import annotations

import logging

import pytest
import torch

from tests.models.chi._release_fakes import (
    _FakePipeline,
    _model,
    _native,
    _packed,
    _runtime,
    _serve_fake,
)


def _optimized_call(native, inputs):
    """The optimized serving's call of ``native`` (what ``ChiOptimizedOwner`` runs), on the runtime ``_serve_fake`` bound."""
    from nvalchemi_models.models.chi._backends.cute.activation import OptimizedServing

    return OptimizedServing.of(native).run(inputs, "auto")


def _water(dx: float = 0.0) -> dict[str, torch.Tensor]:
    """A water molecule as the ``make_spec`` mapping (closed shell, neutral)."""
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.9, 0.1, 0.0], [-0.3, 0.8, 0.2]])
    pos[0, 0] += dx
    return {
        "atomic_numbers": torch.tensor([1, 1, 8], dtype=torch.int32),
        "positions": pos,
        "batch_idx": torch.zeros(3, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 3], dtype=torch.int32),
        "cell": torch.zeros(1, 3, 3),
        "pbc": torch.zeros(1, 3, dtype=torch.bool),
        "charge": torch.zeros(1, dtype=torch.int32),
        "spin": torch.zeros(1, dtype=torch.int32),
    }


def test_native_model_is_served_by_the_release_pipeline_and_replays_positions_only():
    model = _model()
    native = _native(model)
    fake = _FakePipeline(k=1)
    rt = _serve_fake(native, fake, cuda_graph=False)
    inp = _water()
    # the optimized owner's call (``OptimizedServing.run``) on the fake runtime bound above (a CPU test: no CUDA backend to prepare)
    _optimized_call(native, inp)
    assert rt.last_path == "release" and fake.runs == 1 and len(fake.plans) == 1
    inp["positions"][0, 0] += 0.01  # a relaxation step: same structure, new positions
    _optimized_call(native, inp)
    assert (
        rt.last_path == "release" and fake.runs == 2 and len(fake.plans) == 1
    )  # the plan / bucket is reused


def test_native_model_refuses_typed_when_the_plan_refuses():
    """A plan refusal is the typed ``RuntimeRefused`` naming the remedy, never a silent path-1 serve (there is no fallback option)."""
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    R, _ = kernel_package()
    rrm = __import__(f"{R.__name__}.route_report", fromlist=["route_report"])
    model = _model()
    native = _native(model)
    _serve_fake(native, _FakePipeline(k=1, native=False), cuda_graph=False)
    with pytest.raises(rrm.RuntimeRefused) as ei:
        _optimized_call(native, _water())
    assert ei.value.code == "native" and "canonical execution runs the torch reference" in str(
        ei.value
    )


def test_plain_call_is_the_reference_run_and_never_builds_the_pipeline_and_says_nothing(caplog):
    model = _model()
    with caplog.at_level(logging.WARNING, logger="nvalchemi_models.models.chi._backends.cute"):
        native = _native(model)
        native(_water())
    rt = native._reference.runtime
    assert rt.pipeline is None and rt.last_path == "torch" and not caplog.records
    # the same through the loader: 'reference' is a request, not a failure
    from nvalchemi_models.models.chi._backends.cute import load_release

    rt = load_release(model=model, high_precision=True, device="cpu", release_bundles="reference")
    assert rt.predict(_packed(model)).path == "torch"
    with pytest.raises(ValueError, match="release_bundles"):
        load_release(model=model, high_precision=True, device="cpu", release_bundles="kf")


def test_serving_high_precision_reaches_the_runtime():
    model = _model()
    default = _native(model, high_precision=False)
    default(_water())
    assert default._reference.runtime.options.high_precision is False
    high_precision = _native(model, high_precision=True)
    high_precision(_water())
    assert high_precision._reference.runtime.options.high_precision is True
    from nvalchemi_models.models.chi.checkpoint import ChiServing

    assert ChiServing().high_precision is False  # no class given: the fast class
    from nvalchemi_models.models.chi._backends.cute import load_release

    rt = load_release(model=model, device="cpu", release_bundles="reference", slots=2048)
    assert (
        rt.options.high_precision is False and rt.options.slots == 2048
    )  # no class given: the fast class


def test_graph_is_captured_from_the_second_call_of_a_structure(monkeypatch):
    """``capture_on_call=2``: a default-class workload (every call a new structure) never captures; a relaxation captures
    at the second call and replays after."""
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._backends.cute import OptimizedRuntime
    from nvalchemi_models.models.chi._backends.cute.runtime import _Bucket
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    model = _model()
    fake = _FakePipeline(k=1)
    captured = []

    def capture(inputs, plan=None):
        captured.append(1)
        return SimpleNamespace(replay=lambda: fake.run(inputs, plan))

    fake.capture = capture
    rt = _runtime(model, fake)  # cuda_graph=True, capture_on_call=2 (defaults)
    monkeypatch.setattr(OptimizedRuntime, "device", property(lambda self: torch.device("cuda")))
    assert rt.options.capture_on_call == 2
    batch = _packed(model)
    R, _ = kernel_package()
    b = _Bucket((1, 128, 1, 1024, False), plan=None, inputs=rt._inputs_of(batch, R))
    rt._run(b, batch)
    assert not captured and b.captured is None
    rt._run(b, batch)
    assert captured == [1] and b.captured is not None
    rt._run(b, batch)
    assert captured == [1]  # replayed, not re-captured
    rt2 = _runtime(model, fake, capture_on_call=1)
    b2 = _Bucket((1, 128, 1, 1024, False), plan=None, inputs=rt2._inputs_of(batch, R))
    rt2._run(b2, batch)
    assert captured == [1, 1]
