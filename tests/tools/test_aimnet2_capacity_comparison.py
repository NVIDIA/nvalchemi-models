# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks for AIMNet2 alpha-quartz backend evidence and padding probes."""

from __future__ import annotations

import contextlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import profiler

from tools import _aimnet2_qualification as qualification
from tools.capacity import _aimnet2, _child
from tools.capacity._common import efs_result
from tools.capacity._validation import TOLERANCES

_CUTE = tuple(
    "nvalchemi_models::aimnet2_cute_" + operation
    for operation in (
        "initial_environment",
        "paired_environment",
        "initial_geometry_adjoint",
        "projection_adjoint",
        "fused_paired_adjoint",
    )
)
_WARP = ("nvalchemi_models::conv_sv_2d_sp_fwd", "nvalchemi_models::conv_sv_2d_sp_bwd")


@pytest.mark.parametrize(
    ("mode", "operators", "width", "backend", "fallback"),
    [
        ("canonical", _WARP, 42, "canonical_warp", False),
        ("canonical", _WARP[1:], 42, "canonical_warp", False),
        ("canonical", (), 0, "empty", False),
        ("optimized", _WARP, 42, "canonical_warp", True),
        ("optimized", _CUTE, 42, "cute", False),
        (
            "optimized",
            (
                *_CUTE[:-1],
                "nvalchemi_models::aimnet2_cute_feature_adjoint",
                "nvalchemi_models::aimnet2_cute_paired_adjoint",
            ),
            42,
            "cute",
            False,
        ),
        ("optimized", (), 0, "empty", True),
        ("optimized", (), 42, None, None),
        ("optimized", _WARP[:1], 42, None, None),
        ("optimized", _CUTE + _WARP, 42, None, None),
        ("optimized", _CUTE[:-1], 42, None, None),
        (
            "optimized",
            tuple(
                op.replace("nvalchemi_models::aimnet2_cute_", "nvalchemi_models_cute::aimnet2_")
                for op in _CUTE
            ),
            42,
            None,
            None,
        ),
        ("optimized", _CUTE, 0, None, None),
        ("canonical", _CUTE, 42, None, None),
    ],
)
def test_backend_probe_requires_actual_forward_and_adjoint_operations(
    monkeypatch, mode, operators, width, backend, fallback
) -> None:
    runs = []
    replay = SimpleNamespace(key_averages=lambda: [SimpleNamespace(key=key) for key in operators])
    monkeypatch.setattr(profiler, "profile", lambda **kwargs: contextlib.nullcontext(replay))
    selected = ("cute", "cute") if mode == "optimized" else ()

    def run():
        runs.append(True)

    if backend is None:
        with pytest.raises(ValueError, match="unexpected (AIMNet2 forward/adjoint|CuTe execution)"):
            qualification.observe_backend(run, selected, mode=mode, neighbor_capacity=width)
    else:
        proof = qualification.observe_backend(run, selected, mode=mode, neighbor_capacity=width)
        assert proof["backend"] == backend
        assert proof["fallback"] == fallback
        assert proof["neighbor_capacity"] == width
        assert proof["selected_implementations"] == list(selected)
        assert proof["warp_operators"] == sorted(set(operators) & set(_WARP))
    assert runs == [True]


def test_backend_probe_reports_only_observed_interaction_operators(monkeypatch) -> None:
    interaction = "nvalchemi_models::aimnet2_portable_interaction_input"
    replay = SimpleNamespace(
        key_averages=lambda: [SimpleNamespace(key=key) for key in (*_CUTE, interaction)]
    )
    monkeypatch.setattr(profiler, "profile", lambda **kwargs: contextlib.nullcontext(replay))

    proof = qualification.observe_backend(
        lambda: None, ("cute", "cute"), mode="optimized", neighbor_capacity=42
    )

    assert proof["backend"] == "cute"
    assert proof["nse_interaction_operators"] == [interaction]


def test_comparison_runtime_reports_child_environment_and_prepared_layout(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="observed-triton"))
    monkeypatch.setitem(sys.modules, "cutlass", SimpleNamespace(__version__="observed-cutlass"))
    monkeypatch.setenv("TRITON_PTXAS_PATH", "/overridden/ptxas")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/run/cache/inductor")
    versions, runtime = qualification.aimnet2_runtime(
        nse_interaction_policy="norms_first",
    )

    assert versions["torch"] == torch.__version__
    assert versions["triton"] == "observed-triton"
    assert versions["nvidia-cutlass-dsl"] == "observed-cutlass"
    assert runtime["compiler_environment"]["TRITON_PTXAS_PATH"] == "/overridden/ptxas"
    assert runtime["compiler_environment"]["TORCHINDUCTOR_CACHE_DIR"] == "/run/cache/inductor"
    assert runtime["configured_nse_interaction_input"] == "norms_first"


@pytest.mark.parametrize(
    ("variant", "mode", "selected", "policy"),
    [
        ("aimnet2", "canonical", (), None),
        ("aimnet2", "optimized", ("cute", "cute"), None),
        ("aimnet2-nse", "canonical", (), "protected"),
        ("aimnet2-nse", "optimized", ("cute", "cute"), "norms_first"),
    ],
)
def test_interaction_policy_uses_model_variant_and_prepared_selection(
    variant, mode, selected, policy
) -> None:
    assert qualification.configured_interaction_input(variant, selected, mode=mode) == policy


@pytest.mark.parametrize(
    ("mode", "selected"),
    [("canonical", ("cute", "cute")), ("optimized", ()), ("optimized", ("cute", "warp"))],
)
def test_inconsistent_prepared_selections_fail_before_replay(mode, selected) -> None:
    with pytest.raises(ValueError, match="unexpected AIMNet2 implementation selection"):
        qualification.configured_interaction_input("aimnet2-nse", selected, mode=mode)
    with pytest.raises(ValueError, match="unexpected AIMNet2 implementation selection"):
        qualification.observe_backend(
            lambda: pytest.fail("replay must not run"), selected, mode=mode, neighbor_capacity=42
        )


@pytest.mark.parametrize("unavailable", [False, True])
def test_prepare_adapter_translates_only_unavailable_cuda_route(monkeypatch, unavailable) -> None:
    from nvalchemi_models import execution
    from nvalchemi_models.models.aimnet2._cute._dispatch import _AIMNet2OptimizedRouteUnavailable

    failure = (
        _AIMNet2OptimizedRouteUnavailable("unsupported CUDA route")
        if unavailable
        else ValueError("invalid model configuration")
    )

    def prepare(*args, **kwargs):
        raise failure

    monkeypatch.setattr(execution, "prepare_execution", prepare)
    expected = qualification.AIMNet2RouteUnavailable if unavailable else ValueError
    with pytest.raises(expected, match=str(failure)) as captured:
        qualification.prepare_aimnet2_execution(torch.nn.Module(), mode="optimized")
    assert (captured.value.__cause__ if unavailable else captured.value) is failure


def test_new_capacity_probe_preserves_topology_and_separates_first_call(monkeypatch) -> None:
    calls = []
    positions = torch.rand(2, 3)
    neighbors = torch.tensor([[1, 2], [0, 1]], dtype=torch.int32)
    shifts = torch.tensor([[[1, 0, 0], [0, 0, 0]], [[-1, 0, 0], [0, 1, 0]]], dtype=torch.int32)
    counts = torch.tensor([1, 2], dtype=torch.int32)
    batch = {
        "positions": positions,
        "neighbor_matrix": neighbors,
        "neighbor_matrix_shifts": shifts,
        "num_neighbors": counts,
    }
    timing = {"warmups": 1, "samples": 2, "min_elapsed_ms": 0.0}
    request = {"device": "cpu", "variant": "aimnet2-cute", "timing": timing}
    reference = {"energy": [1.0], "forces": [0.5], "stress": [0.25]}

    def predict(padded):
        calls.append("predict")
        assert padded["positions"] is positions
        assert padded["num_neighbors"] is counts
        assert torch.equal(padded["neighbor_matrix"][:, :2], neighbors)
        assert torch.equal(padded["neighbor_matrix_shifts"][:, :2], shifts)
        assert padded["neighbor_matrix"].shape == (2, 18)
        assert torch.all(padded["neighbor_matrix"][:, 2:] == 2)
        assert torch.all(padded["neighbor_matrix_shifts"][:, 2:] == 0)
        return {name: torch.tensor(values) for name, values in reference.items()}

    def warm(device, run, reset, atoms, sample_policy):
        calls.append("warm")
        assert (atoms, sample_policy) == (2, timing)
        run()
        return {"samples_ms": [2.0, 4.0], "median_ms": 3.0}

    predict.report = SimpleNamespace(selected_implementations=("cute", "cute"))

    def observe(run, selected, *, mode, neighbor_capacity):
        calls.append("profile")
        assert selected == ("cute", "cute")
        assert (mode, neighbor_capacity) == ("optimized", 18)
        return {"backend": "cute"}

    elapsed = iter((1.0, 1.5))
    monkeypatch.setattr(_aimnet2, "time", SimpleNamespace(perf_counter=lambda: next(elapsed)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append("synchronize"))
    monkeypatch.setattr(_aimnet2, "_time_cuda", warm)
    monkeypatch.setattr(_aimnet2, "observe_backend", observe)

    result = _aimnet2._probe_neighbor_capacity(batch, predict, request, reference)

    assert result["status"] == result["validation"]["status"] == "PASS"
    assert result["first_call_wall_ms"] == 500.0
    assert result["warm_median_ms"] == 3.0
    assert result["warm_samples_ms"] == [2.0, 4.0]
    assert result["execution_proof"] == {"backend": "cute"}
    assert (result["original_neighbor_capacity"], result["neighbor_capacity"]) == (2, 18)
    assert result["max_valid_neighbors"] == 2
    assert calls == ["synchronize", "predict", "synchronize", "warm", "predict", "profile"]


def test_capacity_child_rejects_aimnet2_parity_before_warm_events(monkeypatch, capsys) -> None:
    request = {
        "model": "test-model",
        "family": "aimnet2",
        "implementation": "native",
        "mode": "EFS",
        "execution": "compiled",
        "variant": "aimnet2-cute",
        "precision": "float32",
        "device": "cpu",
        "atom_count": 576,
    }
    reference = {"energy": [1.0], "forces": [0.5], "stress": [0.25]}
    actual = efs_result({name: torch.tensor([2.0]) for name in reference})
    session = object.__new__(_aimnet2._AIMNet2Session)
    session.seed_request = request
    session.closed = False
    session.available = True
    session.setup_failure = None
    monkeypatch.setattr(
        session, "_point_runner", lambda request: SimpleNamespace(run=lambda: actual)
    )
    monkeypatch.setattr(
        _child, "load_adapter", lambda family: SimpleNamespace(open_session=lambda seed: session)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        _aimnet2,
        "_time_cuda",
        lambda *args: pytest.fail("warm events started before parity passed"),
    )

    assert (
        _child.child_main(
            json.dumps({"requests": [request], "expected": reference, "tolerances": TOLERANCES})
        )
        == 0
    )

    (row,) = json.loads(capsys.readouterr().out)
    assert row["status"] == row["validation"]["status"] == "FAIL"
    assert "energy exceeded tolerance" in row["reason"]
    assert row["median_ms"] is None


@pytest.mark.parametrize(
    ("reference_status", "mismatch", "backend", "status", "events"),
    [
        ("PASS", False, "cute", "PASS", ["forward", "observe", "warm"]),
        ("PASS", True, "cute", "FAIL", ["forward"]),
        ("PASS", False, "canonical_warp", "UNAVAILABLE", ["forward", "observe"]),
        ("OOM", False, "cute", "UNAVAILABLE", []),
        ("INVALID", False, "cute", "UNAVAILABLE", []),
    ],
)
def test_capacity_child_qualifies_same_size_aimnet2_before_warm_events(
    monkeypatch, capsys, reference_status, mismatch, backend, status, events
) -> None:
    request = {
        "model": "test-model",
        "family": "aimnet2",
        "implementation": "native",
        "mode": "EFS",
        "execution": "compiled",
        "variant": "aimnet2-cute",
        "precision": "float32",
        "device": "cpu",
        "atom_count": 576,
        "timing": {},
    }
    reference = {"energy": [1.0], "forces": [0.5], "stress": [0.25]}
    calls = []
    session = object.__new__(_aimnet2._AIMNet2Session)
    session.seed_request = request
    session.closed = False
    session.available = True
    session.setup_failure = None
    session.predictor = SimpleNamespace(
        report=SimpleNamespace(selected_implementations=("cute", "cute"))
    )

    def evaluate():
        calls.append("forward")
        actual = {name: torch.tensor(values) for name, values in reference.items()}
        if mismatch:
            actual["energy"] += 1
        return efs_result(actual)

    def run_point(point, validation):
        if point["atom_count"] == 576:
            return {"status": "PASS", "validation": {"status": "PASS"}}
        return _aimnet2._AIMNet2Session.run_point(session, point, validation)

    def observe(*args, **kwargs):
        calls.append("observe")
        return {"backend": backend, "fallback": backend == "canonical_warp"}

    def warm(*args):
        calls.append("warm")
        return {"median_ms": 1.0}

    monkeypatch.setattr(session, "run_point", run_point)
    monkeypatch.setattr(
        session,
        "_point_runner",
        lambda request: SimpleNamespace(
            run=evaluate, batch={"neighbor_matrix": torch.empty(1, 42)}
        ),
    )
    monkeypatch.setattr(
        _child, "load_adapter", lambda family: SimpleNamespace(open_session=lambda seed: session)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(_aimnet2, "observe_backend", observe)
    monkeypatch.setattr(_aimnet2, "_time_cuda", warm)

    same_size_reference = {"status": reference_status}
    if reference_status == "PASS":
        same_size_reference["outputs"] = reference
    assert (
        _child.child_main(
            json.dumps(
                {
                    "requests": [request, {**request, "atom_count": 1125}],
                    "expected": reference,
                    "tolerances": TOLERANCES,
                    "same_size_reference": same_size_reference,
                }
            )
        )
        == 0
    )

    _, row = json.loads(capsys.readouterr().out)
    assert row["status"] == status
    assert row.get("median_ms") == (1.0 if status == "PASS" else None)
    assert calls == events
    if reference_status == "PASS":
        assert row["validation"]["kind"] == "cross_route_parity"
        assert row["validation"]["status"] == ("FAIL" if mismatch else "PASS")
    else:
        assert row["validation"]["reference_status"] == reference_status


@pytest.mark.parametrize("invalid", [None, "energy", "forces", "stress"])
@pytest.mark.parametrize(
    ("variant", "atom_count", "kind"),
    [
        ("aimnet2-cute", 2268, "accepted"),
        ("aimnet2-canonical", 1125, "canonical_reference"),
    ],
)
def test_later_comparison_checks_finite_efs_before_timing(
    monkeypatch, invalid, variant, atom_count, kind
) -> None:
    request = {
        "model": "test-model",
        "family": "aimnet2",
        "implementation": "native",
        "mode": "EFS",
        "execution": "compiled",
        "variant": variant,
        "precision": "float32",
        "device": "cpu",
        "atom_count": 576,
        "timing": {},
    }
    outputs = {name: torch.ones(3) for name in ("energy", "forces", "stress")}
    if invalid:
        outputs[invalid][-1] = torch.nan
    actual = efs_result(outputs)
    session = object.__new__(_aimnet2._AIMNet2Session)
    session.seed_request = request
    session.closed = False
    session.available = True
    session.setup_failure = None
    selected = ("cute", "cute") if variant == "aimnet2-cute" else ()
    session.predictor = SimpleNamespace(report=SimpleNamespace(selected_implementations=selected))
    runner = SimpleNamespace(run=lambda: actual, batch={"neighbor_matrix": torch.empty(1, 42)})
    monkeypatch.setattr(session, "_point_runner", lambda request: runner)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(_aimnet2, "observe_backend", lambda *args, **kwargs: {"backend": "cute"})
    if kind == "accepted":
        monkeypatch.setattr(
            _aimnet2, "_validation_outputs", lambda *args: pytest.fail("later point serialized EFS")
        )
    warm = []

    def time_cuda(*args):
        warm.append(True)
        return {"median_ms": 1.0}

    monkeypatch.setattr(_aimnet2, "_time_cuda", time_cuda)

    outcome = session.run_point({"atom_count": atom_count}, {"kind": kind})
    if invalid:
        assert outcome["status"] == "FAIL"
        assert invalid in outcome["reason"]
        assert warm == []
        assert outcome["validation_outputs"] is None
    else:
        validation = outcome["validation"]
        assert outcome["status"] == validation["status"] == "PASS"
        assert warm == [True]
        if kind == "accepted":
            assert validation["kind"] == "finite_efs"
            assert outcome["validation_outputs"] is None
        else:
            assert validation["kind"] == "canonical_reference"
            assert outcome["validation_outputs"] == {name: [1.0] * 3 for name in outputs}
