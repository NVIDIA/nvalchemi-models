# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastF32 joins the existing capacity protocol without reusing fixed bindings."""

from __future__ import annotations

import json
import weakref
from types import SimpleNamespace

import pytest
import torch

from tools.capacity import _mace, run
from tools.capacity._validation import compare_outputs


def _request(atoms: int = 576) -> dict:
    return run.BenchmarkRequest(
        "mace-mpa-0",
        "mace",
        "fixture.safetensors",
        None,
        "cpu",
        run.Timing(0, 1, 0),
        run.Execution("native", "EFS", "compiled", "fastf32"),
    ).point(atoms)


def test_fastf32_is_an_explicit_mace_capacity_variant() -> None:
    execution = run.execution_for("mace", "native", "EFS", variant="fastf32")
    assert execution == run.Execution("native", "EFS", "compiled", "fastf32")
    assert run.execution_for("mace", "native", "EFS").variant == "nvalchemi_models"
    _mace._validate(_request())


@pytest.mark.parametrize(
    "family,implementation,mode",
    (("mace", "upstream", "EFS"), ("mace", "native", "training"), ("sevennet", "native", "EFS")),
)
def test_fastf32_capacity_does_not_silently_select_other_paths(
    family, implementation, mode
) -> None:
    with pytest.raises(ValueError, match="FastF32"):
        run.execution_for(family, implementation, mode, variant="fastf32")


def test_mace_prepares_weights_once_and_binds_each_capacity_point(monkeypatch) -> None:
    import nvalchemi_models.execution as execution_api
    import nvalchemi_models.runners as runner_api

    calls = []
    released_at = []
    prepared = object()
    previous_predictor = None

    class Model(torch.nn.Linear):
        def make_predictor(self, *args, **kwargs):
            raise AssertionError("optimized capacity selected the canonical predictor")

    class Predictor:
        report = SimpleNamespace(selected_implementations=("mace.fastf32",))

    def prepare(model, *, mode, state):
        assert (mode, state) == ("optimized", "specialized")
        assert not model.training
        assert not any(parameter.requires_grad for parameter in model.parameters())
        calls.append(("prepare",))
        return prepared

    def make(execution, batch, request, *, compile_derivatives):
        if previous_predictor is not None:
            released_at.append(("bind", previous_predictor() is None))
        assert execution is prepared
        assert request == _mace.predictor_request("EFS")
        assert compile_derivatives is True
        calls.append(("bind", batch["point"]))
        return Predictor()

    def build(request):
        if previous_predictor is not None:
            released_at.append(("build", previous_predictor() is None))
        return {"point": request["atom_count"]}

    monkeypatch.setattr(execution_api, "prepare_execution", prepare)
    monkeypatch.setattr(runner_api, "make_predictor", make)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    monkeypatch.setattr(_mace, "_versions", lambda *args: {"fixture": "host-only"})
    session = object.__new__(_mace.MaceSession)
    session.seed_request = _request()
    session.model = Model(1, 1)
    session.device = torch.device("cpu")
    session.predictor = session.compiled = session.training_predictor = None
    session.optimizer = session._optimized_execution = None
    session._compatibility_context = None
    session._closed = False
    session._build_batch = build
    session._validation = lambda *args: {"energy": [1.0], "forces": [0.0], "stress": [0.0]}
    session._session_timing = lambda *args: {"median_ms": 1.0}

    session._prepare_execution({"point": 576})
    assert session.run_point(_request(576))["status"] == "PASS"
    previous_predictor = weakref.ref(session.predictor)
    assert session.run_point(_request(1125))["status"] == "PASS"
    assert released_at == [("build", True), ("bind", True)]
    assert calls == [("prepare",), ("bind", 576), ("bind", 1125)]
    session.close()
    assert session.predictor is None
    assert session._optimized_execution is None


@pytest.mark.parametrize("selected", ((), ("native",)))
def test_optimized_capacity_refuses_a_canonical_fallback(monkeypatch, selected) -> None:
    import nvalchemi_models.runners as runner_api

    session = object.__new__(_mace.MaceSession)
    session.seed_request = _request()
    session._optimized_execution = object()
    monkeypatch.setattr(
        runner_api,
        "make_predictor",
        lambda *args, **kwargs: SimpleNamespace(
            report=SimpleNamespace(selected_implementations=selected)
        ),
    )
    with pytest.raises(RuntimeError, match="did not select FastF32"):
        session._bind_optimized_predictor({"point": 576})


def test_capacity_plot_keeps_canonical_and_fastf32_curves_distinct(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    from matplotlib.axes import Axes

    from tools.capacity.plot import plot_benchmark, successful_series

    base = dict(
        schema_version=1,
        model="mace-mpa-0",
        family="mace",
        mode="EFS",
        implementation="native",
        execution="compiled",
        workload="alpha_quartz",
        status="PASS",
        atom_count=576,
        median_ms=1.0,
        incremental_allocated_bytes=0,
    )
    rows = [
        {**base, "variant": "nvalchemi_models"},
        {**base, "variant": "fastf32", "median_ms": 0.5},
    ]
    series = successful_series(rows)
    assert len(series) == 2
    assert {item["identity"] for item in series} == {("mace-mpa-0", "EFS", "compiled", "")}
    assert {item["variant"] for item in series} == {"nvalchemi_models", "fastf32"}

    line_styles = []
    path_legends = []
    original_plot = Axes.plot
    original_legend = Axes.legend

    def record_plot(self, *args, **kwargs):
        line_styles.append(kwargs["linestyle"])
        return original_plot(self, *args, **kwargs)

    def record_legend(self, *args, **kwargs):
        if kwargs.get("title") == "Execution path":
            path_legends.append(
                [(handle.get_label(), handle.get_linestyle()) for handle in kwargs["handles"]]
            )
        return original_legend(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", record_plot)
    monkeypatch.setattr(Axes, "legend", record_legend)
    input_path = tmp_path / "results.jsonl"
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    assert [path.name for path in plot_benchmark(input_path, tmp_path / "plots")] == [
        "inference_time.png",
        "inference_memory.png",
    ]
    assert line_styles == ["-.", "-", "-.", "-"]
    assert (
        path_legends == [[("Native canonical (compiled)", "-."), ("FastF32 (compiled)", "-")]] * 2
    )


def test_capacity_checks_absolute_and_relative_limits_when_both_are_requested() -> None:
    reference = {"energy": [1.0], "forces": [100.0], "stress": [1.0]}
    candidate = {**reference, "forces": [100.1]}
    tolerances = {
        "energy": {"max_abs": 0.01, "rms": 0.01},
        "forces": {"max_abs": 0.01, "rms": 0.01, "relative_rms": 0.01},
        "stress": {"max_abs": 0.01, "rms": 0.01},
    }
    with pytest.raises(ValueError, match="forces exceeded tolerance"):
        compare_outputs(reference, candidate, "EFS", tolerances)


@pytest.mark.parametrize("canonical_pass", (True, False))
def test_fastf32_curve_requires_matching_canonical_outputs(monkeypatch, canonical_pass) -> None:
    from tools._checkpoints import load_manifest

    spec = next(item for item in load_manifest() if item.model == "mace-mpa-0")
    canonical = run.BenchmarkRequest(
        spec.model,
        spec.family,
        "same.safetensors",
        spec.task,
        "cpu",
        run.Timing(0, 1, 0),
        run.execution_for("mace", "native", "EFS"),
    )
    expected = {"energy": [1.0], "forces": [0.1], "stress": [0.001]}
    outcomes = [{"status": "PASS" if canonical_pass else "FAIL", "validation_outputs": expected}]
    calls = []

    def measure(python, request, atoms, *, expected, tolerances):
        assert request.checkpoint_path == canonical.checkpoint_path
        assert request.execution.variant == "fastf32"
        assert expected is outcomes[0]["validation_outputs"]
        assert tolerances["forces"] == {
            "max_abs": 1e-5,
            "rms": 1e-5,
            "relative_rms": 5e-5,
        }
        calls.append(atoms)
        return [{"status": "PASS", "validation_outputs": expected} for _ in atoms]

    monkeypatch.setattr(run, "_measure", measure)
    monkeypatch.setattr(run, "runtime_versions", lambda *args: {"fixture": "host-only"})
    rows = run._fastf32_rows(spec, canonical, (576, 1125), outcomes, {})
    assert len(rows) == 2
    assert all(row["variant"] == "fastf32" for row in rows)
    assert all(row["status"] == ("PASS" if canonical_pass else "UNAVAILABLE") for row in rows)
    assert calls == ([(576, 1125)] if canonical_pass else [])


@pytest.mark.parametrize("mode,implementation", (("training", "native"), ("EFS", "upstream")))
def test_fastf32_plot_rejects_mislabeled_execution(mode, implementation) -> None:
    pytest.importorskip("matplotlib")
    from tools.capacity.plot import successful_series

    row = dict(
        schema_version=1,
        model="mace-mpa-0",
        mode=mode,
        implementation=implementation,
        execution="compiled",
        workload="alpha_quartz",
        status="PASS",
        atom_count=576,
        median_ms=1.0,
        incremental_allocated_bytes=0,
        variant="fastf32",
    )
    with pytest.raises(ValueError, match="FastF32"):
        successful_series([row])
