# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public model-factory use in native capacity adapters."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nvalchemi_models.potentials import PotentialRequest
from tools import _runtime_metadata
from tools.capacity import _aimnet2, _common, _mace, _sevennet, _uma, run
from tools.capacity._common import EFSResult
from tools.capacity._loss import predictor_request
from tools.capacity._protocol import BenchmarkRequest, Timing


def test_sevennet_native_batch_preserves_canonical_coo_mapping() -> None:
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    lattice_shifts = torch.zeros((2, 3), dtype=torch.int32)
    graph = SimpleNamespace(
        atomic_numbers=torch.tensor([1, 8], dtype=torch.int32),
        positions=torch.zeros((2, 3)),
        edge_index=edge_index,
        lattice_shifts=lattice_shifts,
        batch_idx=torch.zeros(2, dtype=torch.int32),
        batch_ptr=torch.tensor([0, 2], dtype=torch.int32),
        cell=torch.eye(3).unsqueeze(0),
    )
    model = SimpleNamespace(config=SimpleNamespace(task_names=()))

    inputs = _sevennet._native_batch(graph, {}, model)

    assert set(inputs) == {
        "atomic_numbers",
        "positions",
        "edge_index",
        "edge_shifts",
        "batch_idx",
        "batch_ptr",
        "cell",
    }
    assert inputs["edge_index"] is edge_index
    assert inputs["edge_shifts"] is lattice_shifts


@pytest.mark.parametrize("image_shift", (1, torch.iinfo(torch.int32).min))
def test_sevennet_upstream_boundary_reverses_endpoints_and_complete_image_vectors(
    image_shift: int,
) -> None:
    graph = SimpleNamespace(
        atomic_numbers=torch.tensor([1, 8, 1], dtype=torch.int32),
        positions=torch.tensor([[0.1, 0.2, 0.3], [1.1, -0.3, 0.2], [-0.2, 1.0, 0.4]]),
        edge_index=torch.tensor([[2, 0, 1], [0, 1, 2]], dtype=torch.int32),
        lattice_shifts=torch.tensor(
            [[image_shift, -1, 0], [0, 1, -1], [-1, 0, 1]], dtype=torch.int32
        ),
        batch_idx=torch.zeros(3, dtype=torch.int32),
        cell=torch.tensor([[[2.0, 0.2, 0.1], [0.1, 1.7, 0.3], [0.2, 0.1, 1.8]]]),
    )
    names = (
        "ATOMIC_NUMBERS",
        "POS",
        "EDGE_IDX",
        "EDGE_VEC",
        "EDGE_LENGTH",
        "CELL_SHIFT",
        "CELL",
        "CELL_VOLUME",
        "NUM_ATOMS",
        "BATCH",
        "INFO",
    )
    key = SimpleNamespace(**{name: name.lower() for name in names})
    sender, receiver = graph.edge_index
    canonical_vectors = (
        graph.positions[receiver]
        - graph.positions[sender]
        + graph.lattice_shifts.to(torch.float32) @ graph.cell[0]
    )

    upstream = _sevennet._upstream_data(graph, dict, key)

    assert upstream[key.POS] is graph.positions
    torch.testing.assert_close(upstream[key.CELL], graph.cell[0], rtol=0, atol=0)
    torch.testing.assert_close(upstream[key.ATOMIC_NUMBERS], graph.atomic_numbers.to(torch.int64))
    torch.testing.assert_close(upstream[key.BATCH], graph.batch_idx.to(torch.int64))
    torch.testing.assert_close(upstream[key.EDGE_IDX], graph.edge_index.flip(0).to(torch.int64))
    torch.testing.assert_close(upstream[key.CELL_SHIFT], -graph.lattice_shifts.to(torch.float32))
    torch.testing.assert_close(upstream[key.EDGE_VEC], -canonical_vectors)
    torch.testing.assert_close(upstream[key.EDGE_LENGTH], canonical_vectors.norm(dim=-1))
    center, neighbor = upstream[key.EDGE_IDX]
    rebuilt = (
        upstream[key.POS][neighbor]
        - upstream[key.POS][center]
        + upstream[key.CELL_SHIFT].to(torch.float32) @ upstream[key.CELL]
    )
    torch.testing.assert_close(rebuilt, upstream[key.EDGE_VEC])


def test_mace_capacity_batch_preserves_canonical_coo_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    lattice_shifts = torch.tensor([[1, 0, 0], [-1, 0, 0]], dtype=torch.int32)
    geometry = SimpleNamespace(
        atomic_numbers=torch.tensor([1, 8], dtype=torch.int32),
        positions=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        cell=torch.eye(3).unsqueeze(0),
    )
    graph = SimpleNamespace(geometry=geometry, edge_index=edge_index, lattice_shifts=lattice_shifts)
    monkeypatch.setattr(_mace, "alpha_quartz_neighbor_graph", lambda *args, **kwargs: graph)

    inputs = _mace._batch({"atom_count": 2}, torch.device("cpu"), (1, 8), torch.float32, cutoff=5.0)
    assert inputs["edge_index"] is edge_index
    assert inputs["edge_shifts"] is lattice_shifts
    assert inputs["edge_index"].shape == (2, 2)

    upstream = _mace._upstream_batch(inputs, (1, 8))
    assert upstream["edge_index"].shape == (2, 2)
    assert torch.equal(upstream["edge_index"], edge_index.to(torch.long))
    torch.testing.assert_close(upstream["unit_shifts"], lattice_shifts.to(torch.float32))


class _FactoryModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.predictor_call: tuple[Any, PotentialRequest] | None = None
        self.training_runner_call: tuple[Any, PotentialRequest] | None = None
        self.predictor = object()
        self.training_runner = object()

    def make_predictor(self, batch: Any, request: PotentialRequest) -> object:
        self.predictor_call = (batch, request)
        return self.predictor

    def make_training_runner(self, batch: Any, request: PotentialRequest) -> object:
        self.training_runner_call = (batch, request)
        return self.training_runner


def test_runtime_versions_uses_torch_logical_device_uuid_for_driver_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested_logical_indices: list[int] = []
    properties = {0: SimpleNamespace(name="visible logical GPU", uuid="GPU-physical-7")}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: requested_logical_indices.append(index) or properties[index],
    )
    commands: list[list[str]] = []

    def query_driver(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "GPU-physical-7, 570.1\n", "")

    monkeypatch.setattr(_runtime_metadata.subprocess, "run", query_driver)

    versions = _common.runtime_versions("cuda:0")

    assert requested_logical_indices == [0]
    assert commands[0][-2:] == ["--id", "GPU-physical-7"]
    assert "0" not in commands[0][-1]
    assert versions["gpu_name"] == "visible logical GPU"
    assert versions["gpu_uuid"] == "GPU-physical-7"
    assert versions["cuda_driver"] == "570.1"


def test_runtime_versions_resolves_bare_cuda_to_current_logical_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested_logical_indices: list[int] = []
    properties = {1: SimpleNamespace(name="second visible GPU", uuid="GPU-physical-3")}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: requested_logical_indices.append(index) or properties[index],
    )
    monkeypatch.setattr(
        _runtime_metadata.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, "GPU-physical-3, 570.1\n", ""
        ),
    )

    versions = _common.runtime_versions("cuda")

    assert requested_logical_indices == [1]
    assert versions["gpu_uuid"] == "GPU-physical-3"
    assert versions["cuda_driver"] == "570.1"


@pytest.mark.parametrize(
    ("device", "cuda_available"),
    (("cuda:invalid", True), ("cuda:0", False)),
)
def test_runtime_versions_tolerates_invalid_or_unavailable_cuda_device(
    device: str,
    cuda_available: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: pytest.fail(f"unexpected logical device lookup: {index}"),
    )
    monkeypatch.setattr(
        _runtime_metadata.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("driver query must not run without a valid CUDA UUID"),
    )

    versions = _common.runtime_versions(device)

    assert versions["gpu_name"] == "unavailable"
    assert versions["gpu_uuid"] == "unavailable"
    assert versions["cuda_driver"] == "unavailable"


def test_runtime_versions_keeps_partial_identity_without_a_uuid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(name="known Torch GPU", uuid=None),
    )
    monkeypatch.setattr(
        _runtime_metadata.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("driver query must use an available UUID"),
    )

    versions = _common.runtime_versions("cuda:2")

    assert versions["gpu_name"] == "known Torch GPU"
    assert versions["gpu_uuid"] == "unavailable"
    assert versions["cuda_driver"] == "unavailable"


def test_runtime_versions_preserves_torch_identity_when_driver_query_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(name="known Torch GPU", uuid="GPU-physical-8"),
    )
    monkeypatch.setattr(
        _runtime_metadata.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1, "", "driver failed"),
    )

    versions = _common.runtime_versions("cuda:0")

    assert versions["gpu_name"] == "known Torch GPU"
    assert versions["gpu_uuid"] == "GPU-physical-8"
    assert versions["cuda_driver"] == "unavailable"


def test_runtime_versions_reports_partial_identity_when_torch_name_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(name=None, uuid="GPU-physical-9"),
    )
    monkeypatch.setattr(
        _runtime_metadata.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, "GPU-physical-9, 570.1\n", ""
        ),
    )

    versions = _common.runtime_versions("cuda:0")

    assert versions["gpu_name"] == "unavailable"
    assert versions["gpu_uuid"] == "GPU-physical-9"
    assert versions["cuda_driver"] == "570.1"


def test_capacity_family_version_helpers_receive_the_requested_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_aimnet2, "runtime_versions", lambda device: {"device": device})
    aimnet_versions = _aimnet2._session_response_template("native", "cuda:3")["versions"]
    assert aimnet_versions["device"] == "cuda:3"

    monkeypatch.setattr(_mace, "runtime_versions", lambda device: {"device": device})
    assert _mace._versions("cuda:3")["device"] == "cuda:3"
    mace_failure_versions = _mace._session_failure("FAIL", "fixture", device="cuda:3")["versions"]
    assert mace_failure_versions["device"] == "cuda:3"

    monkeypatch.setattr(_sevennet, "runtime_versions", lambda device: {"device": device})
    sevennet_failure_versions = _sevennet._SevenNetSession._failure(
        "FAIL", "fixture", device="cuda:3"
    )["versions"]
    assert sevennet_failure_versions["device"] == "cuda:3"


@pytest.mark.parametrize("family", ("mace", "sevennet"))
@pytest.mark.parametrize("mode", ("E", "training"))
def test_native_capacity_adapter_uses_public_model_factories(
    family: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _FactoryModel()
    batch = {"sentinel": object()}
    seed_request = {"implementation": "native", "mode": mode, "execution": "eager"}

    if family == "mace":
        session = object.__new__(_mace.MaceSession)
        session.seed_request = seed_request
        session.model = model
        session._prepare_execution(batch)
    else:
        session = object.__new__(_sevennet._SevenNetSession)
        session.seed_request = seed_request
        session.model = model
        monkeypatch.setattr(session, "_point_inputs", lambda _request: batch)
        session._prepare_wrapper(seed_request)

    expected_request = predictor_request(mode)
    if mode == "training":
        assert model.training_runner_call == (batch, expected_request)
        assert session.training_predictor is model.training_runner
    else:
        assert model.predictor_call == (batch, expected_request)
        result = session.predictor if family == "mace" else session.wrapper
        assert result is model.predictor


@pytest.mark.parametrize("family", ("mace", "sevennet"))
def test_native_training_validation_consumes_mapping_outputs(family: str) -> None:
    model = _FactoryModel()

    def training_runner(unused: Any) -> dict[str, torch.Tensor]:
        # Native training runners return requested-output mappings.
        return {
            "energy": 2.0 * model.weight.reshape(1),
            "forces": model.weight * torch.tensor([[0.0, 1.0, 0.0]]),
            "stress": model.weight * torch.eye(3).reshape(1, 3, 3),
        }

    seed_request = {"implementation": "native", "mode": "training"}
    if family == "mace":
        session = object.__new__(_mace.MaceSession)
        session.seed_request = seed_request
        session.model = model
        session.training_predictor = training_runner
        session.optimizer = _mace._adamw(model)
        outputs = session._validation({"fixture": True}, 1)
        assert set(outputs) == {"energy", "forces", "stress", "training_loss"}
    else:
        session = object.__new__(_sevennet._SevenNetSession)
        session.seed_request = seed_request
        session.upstream_key = None
        session.model = model
        session.training_predictor = training_runner
        session.optimizer = _sevennet._make_optimizer(model, "training")
        result, loss = session._run_training({"fixture": True}, 1, validate=True)
        assert isinstance(result, EFSResult)
        assert loss > 0.0

    # The validated optimizer step updated the trainable parameter.
    assert not torch.equal(model.weight.detach(), torch.ones(()))


@pytest.mark.parametrize(
    ("family", "mode"),
    [
        (family, mode)
        for family in ("aimnet2", "mace", "sevennet", "uma")
        for mode in ("EFS", "training")
    ],
)
def test_upstream_correctness_points_skip_timing_and_allocation(
    family: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = "uma-s-1p2p1-omat" if family == "uma" else "fixture"
    request = BenchmarkRequest(
        model=model,
        family=family,
        checkpoint_path="fixture.checkpoint",
        task="omat" if family == "uma" else None,
        device="cpu",
        timing=Timing(warmups=0, samples=1, min_elapsed_ms=0.0),
        execution=run.execution_for(family, "upstream", mode),
        charge=0 if family == "uma" else None,
        spin_multiplicity=1 if family == "uma" else None,
        unpaired_spin=0 if family == "uma" else None,
        representation="unmerged" if family == "uma" else None,
    ).point(576)
    expected = {"energy": [1.0], "forces": [0.0, 0.0, 0.0], "stress": [0.0]}
    restore_events: list[str] = []

    def fail_measurement(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("upstream correctness must not enter timing or allocation measurement")

    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    for name in ("memory_allocated", "max_memory_allocated", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, fail_measurement)
    if family == "aimnet2":
        session = object.__new__(_aimnet2._AIMNet2Session)
        session.closed = False
        session.seed_request = request
        session.available = True
        session.setup_failure = None
        runner = SimpleNamespace(run=lambda: object())
        monkeypatch.setattr(_aimnet2, "_versions", lambda *_args: {"fixture": "aimnet2"})
        monkeypatch.setattr(_aimnet2._AIMNet2Session, "_point_runner", lambda self, point: runner)
        monkeypatch.setattr(
            _aimnet2._AIMNet2Session,
            "_restore_pristine",
            lambda self, selected_mode: restore_events.append(selected_mode),
        )
        monkeypatch.setattr(
            _aimnet2, "_validation_outputs", lambda selected_mode, outputs: expected
        )
        monkeypatch.setattr(
            _aimnet2,
            "_training_validation_runner",
            lambda runner, *, outputs: object(),
        )
        monkeypatch.setattr(
            _aimnet2,
            "_training_validation_outputs",
            lambda outputs, loss: expected,
        )
        monkeypatch.setattr(_aimnet2, "_time_cuda", fail_measurement)
        monkeypatch.setattr(_aimnet2, "time", SimpleNamespace(perf_counter=fail_measurement))
        outcome = session.run_point(request, {"kind": "reference"})
    elif family == "mace":
        session = object.__new__(_mace.MaceSession)
        session._closed = False
        session.seed_request = request
        session.compiled = None
        monkeypatch.setattr(session, "_build_batch", lambda point: object())
        monkeypatch.setattr(session, "_prepare_point_input", lambda batch: object())
        monkeypatch.setattr(session, "_validation", lambda point, atom_count: expected)
        monkeypatch.setattr(session, "_restore", lambda: restore_events.append("restore"))
        monkeypatch.setattr(_mace, "_versions", lambda *_args: {"fixture": "mace"})
        monkeypatch.setattr(_mace, "_time_cuda", fail_measurement)
        monkeypatch.setattr(_mace, "time", SimpleNamespace(perf_counter=fail_measurement))
        outcome = session.run_point(request, {"kind": "reference"})
    elif family == "sevennet":
        session = object.__new__(_sevennet._SevenNetSession)
        session.closed = False
        session.seed_request = request
        session.model = object()
        monkeypatch.setattr(_sevennet, "_prepare_model", lambda *_args: None)
        monkeypatch.setattr(session, "_point_inputs", lambda point: object())
        monkeypatch.setattr(session, "_restore", lambda: restore_events.append("restore"))
        monkeypatch.setattr(session, "_call", lambda inputs: object())
        monkeypatch.setattr(
            session,
            "_run_training",
            lambda inputs, atom_count, *, validate=False: (object(), 1.0),
        )
        monkeypatch.setattr(_sevennet, "_validation_outputs", lambda *args: expected)
        monkeypatch.setattr(_sevennet, "_training_validation_outputs", lambda *args: expected)
        monkeypatch.setattr(_sevennet, "runtime_versions", lambda *_args: {"fixture": "sevennet"})
        monkeypatch.setattr(_sevennet, "_time_cuda", fail_measurement)
        monkeypatch.setattr(_sevennet, "time", SimpleNamespace(perf_counter=fail_measurement))
        outcome = session.run_point(request, {"kind": "reference"})
    else:
        session = object.__new__(_uma._UMASession)
        session.seed_request = request
        session.device = torch.device("cpu")
        session.implementation = "upstream"
        session.mode = mode
        session.representation = "unmerged"
        session.closed = False
        session._representation_proof = {"active_representation": "unmerged"}
        monkeypatch.setattr(session, "_build_batch", lambda point: object())
        monkeypatch.setattr(session, "_restore_training", lambda: restore_events.append("restore"))
        monkeypatch.setattr(session, "_call", lambda batch: object())
        monkeypatch.setattr(session, "_training_validation", lambda batch, count: expected)
        monkeypatch.setattr(_uma, "_serialize_efs", lambda result: expected)
        monkeypatch.setattr(_uma, "_versions", lambda *_args: {"fixture": "uma"})
        monkeypatch.setattr(_uma, "_time_cuda", fail_measurement)
        monkeypatch.setattr(_uma, "time", SimpleNamespace(perf_counter=fail_measurement))
        outcome = session.run_point(request, {"kind": "reference"})

    assert outcome["status"] == "PASS"
    assert outcome["validation_outputs"] == expected
    assert outcome["samples_ms"] == []
    for name in (
        "median_ms",
        "throughput_atoms_per_s",
        "baseline_allocated_bytes",
        "peak_allocated_bytes",
        "incremental_allocated_bytes",
        "first_shape_wall_ms",
    ):
        assert outcome[name] is None
    assert len(restore_events) >= 2


@pytest.mark.parametrize("family", ("aimnet2", "mace", "sevennet", "uma"))
def test_upstream_session_setup_skips_wall_clock_measurement(
    family: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    checkpoint = tmp_path / "fixture.checkpoint"
    checkpoint.touch()
    model = "uma-s-1p2p1-omat" if family == "uma" else "fixture"
    request = BenchmarkRequest(
        model=model,
        family=family,
        checkpoint_path=str(checkpoint),
        task="omat" if family == "uma" else None,
        device="cuda:0" if family in {"aimnet2", "sevennet"} else "cpu",
        timing=Timing(warmups=0, samples=1, min_elapsed_ms=0.0),
        execution=run.execution_for(family, "upstream", "EFS"),
        charge=0 if family == "uma" else None,
        spin_multiplicity=1 if family == "uma" else None,
        unpaired_spin=0 if family == "uma" else None,
        representation="unmerged" if family == "uma" else None,
    ).point(576)

    def fail_measurement(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("upstream session setup must not record wall-clock or allocation metrics")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: family in {"aimnet2", "sevennet"})
    monkeypatch.setattr(torch.cuda, "set_device", fail_measurement)
    for name in (
        "synchronize",
        "memory_allocated",
        "max_memory_allocated",
        "reset_peak_memory_stats",
    ):
        monkeypatch.setattr(torch.cuda, name, fail_measurement)

    if family == "aimnet2":
        setup_events: list[str] = []
        monkeypatch.setattr(_aimnet2, "time", SimpleNamespace(perf_counter=fail_measurement))

        def make_calculator(*_args):
            setup_events.append("load")
            return SimpleNamespace(model=torch.nn.Linear(1, 1))

        monkeypatch.setattr(_aimnet2, "_make_upstream_calculator", make_calculator)

        def construct_wrapper(_session, _request):
            setup_events.append("wrapper")

        monkeypatch.setattr(_aimnet2._AIMNet2Session, "_construct_wrapper", construct_wrapper)
        monkeypatch.setattr(_aimnet2, "_make_optimizer", lambda *_args: None)
        session = _aimnet2._AIMNet2Session(request)
        assert setup_events == ["load", "wrapper"]
        assert session.setup == {"load_convert_wall_ms": None, "compile_prepare_wall_ms": None}
    elif family == "mace":
        monkeypatch.setattr(_mace, "time", SimpleNamespace(perf_counter=fail_measurement))
        source_model = torch.nn.Linear(1, 1)
        source_model.atomic_numbers = torch.tensor([8, 14])
        monkeypatch.setattr(_mace, "_load_upstream_model", lambda _path: source_model)
        monkeypatch.setattr(_mace, "_uses_upstream_cueq", lambda _request: False)
        monkeypatch.setattr(_mace, "_upstream_cutoff", lambda _model: 5.0)
        monkeypatch.setattr(_mace.MaceSession, "_build_batch", lambda *_args: object())
        monkeypatch.setattr(_mace.MaceSession, "_prepare_execution", lambda *_args: None)
        session = _mace.MaceSession(request)
        assert session.setup == {}
    elif family == "sevennet":
        monkeypatch.setattr(_sevennet, "time", SimpleNamespace(perf_counter=fail_measurement))

        def load(session, _request):
            session.model = torch.nn.Linear(1, 1)

        monkeypatch.setattr(_sevennet._SevenNetSession, "_load", load)
        monkeypatch.setattr(_sevennet._SevenNetSession, "_prepare_wrapper", lambda *_args: None)
        session = _sevennet._SevenNetSession(request)
        assert session.setup == {"load_convert_wall_ms": None, "compile_prepare_wall_ms": None}
    else:
        monkeypatch.setattr(_uma, "time", SimpleNamespace(perf_counter=fail_measurement))
        monkeypatch.setattr(
            _uma._UMASession,
            "_load_upstream",
            lambda session: setattr(session, "model", torch.nn.Linear(1, 1)),
        )
        monkeypatch.setattr(_uma._UMASession, "_build_batch", lambda *_args, **_kwargs: object())
        monkeypatch.setattr(_uma._UMASession, "_prepare_execution", lambda *_args: None)
        monkeypatch.setattr(_uma, "_versions", lambda *_args: {"fixture": "uma"})
        session = _uma._UMASession(request)
        assert session.setup == {"load_convert_wall_ms": None, "compile_prepare_wall_ms": None}

    session.close()


def test_unchecked_sevennet_training_skips_loss_diagnostics_and_parameter_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RejectDiagnostics(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (
                torch.ops.aten.isfinite.default,
                torch.ops.aten._local_scalar_dense.default,
            ):
                raise AssertionError("unchecked training performed a loss diagnostic")
            return func(*args, **(kwargs or {}))

    model = _FactoryModel()

    def training_runner(unused: Any) -> dict[str, torch.Tensor]:
        return {
            "energy": 2.0 * model.weight.reshape(1),
            "forces": model.weight * torch.tensor([[0.0, 1.0, 0.0]]),
            "stress": model.weight * torch.eye(3).reshape(1, 3, 3),
        }

    session = object.__new__(_sevennet._SevenNetSession)
    session.seed_request = {"mode": "training"}
    session.upstream_key = None
    session.model = model
    session.training_predictor = training_runner
    session.optimizer = _sevennet._make_optimizer(model, "training")
    before = model.weight.detach().clone()
    optimizer_step = session.optimizer.step

    def step_without_dispatch(*args: Any, **kwargs: Any) -> None:
        with torch._C._DisableTorchDispatch():
            optimizer_step(*args, **kwargs)

    monkeypatch.setattr(session.optimizer, "step", step_without_dispatch)

    def reject_parameter_scan(*_args: Any, **_kwargs: Any):
        raise AssertionError("unchecked training enumerated model parameters")

    monkeypatch.setattr(model, "parameters", reject_parameter_scan)
    with RejectDiagnostics():
        result, loss = session._run_training({"fixture": True}, 1)

    assert isinstance(result, EFSResult)
    assert loss is None
    assert model.weight.grad is not None
    assert not torch.equal(model.weight.detach(), before)


def test_shared_cuda_timer_uses_requested_device_stream_and_both_stopping_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[object, ...]] = []
    stream = object()
    requested = torch.device("cuda:1")

    class DeviceContext:
        def __enter__(self):
            events.append(("device_enter", requested))

        def __exit__(self, *unused):
            events.append(("device_exit", requested))

    class CudaEvent:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing
            events.append(("event_create",))

        def record(self, observed_stream) -> None:
            assert observed_stream is stream
            events.append(("record", observed_stream))

        def elapsed_time(self, other) -> float:
            return 4.0

    cuda = torch.cuda
    monkeypatch.setattr(cuda, "device", lambda device: DeviceContext())
    monkeypatch.setattr(
        cuda,
        "current_stream",
        lambda device: stream if device == requested else pytest.fail("wrong current stream"),
    )
    monkeypatch.setattr(cuda, "synchronize", lambda device: events.append(("sync", device)))
    monkeypatch.setattr(
        cuda, "reset_peak_memory_stats", lambda device: events.append(("reset_peak", device))
    )
    monkeypatch.setattr(
        cuda,
        "memory_allocated",
        lambda device: 100 if device == requested else pytest.fail("wrong memory device"),
    )
    monkeypatch.setattr(
        cuda,
        "max_memory_allocated",
        lambda device: 160 if device == requested else pytest.fail("wrong peak device"),
    )
    monkeypatch.setattr(cuda, "Event", CudaEvent)

    def reset() -> None:
        events.append(("reset",))

    def run() -> None:
        events.append(("run",))

    result = _common._time_cuda(
        requested,
        run,
        reset,
        576,
        {"warmups": 2, "samples": 2, "min_elapsed_ms": 10},
    )

    assert len([event for event in events if event[0] == "run"]) == 5
    assert len([event for event in events if event[0] == "reset"]) == 5
    assert len([event for event in events if event[0] == "sync"]) == 4
    assert result == {
        "samples_ms": [4.0, 4.0, 4.0],
        "median_ms": 4.0,
        "throughput_atoms_per_s": 144000.0,
        "baseline_allocated_bytes": 100,
        "peak_allocated_bytes": 160,
        "incremental_allocated_bytes": 60,
    }
    assert events[0] == ("device_enter", requested)
    assert all(event[1] == requested for event in events if event[0] == "sync")
    assert [event for event in events if event[0] == "reset_peak"] == [("reset_peak", requested)]
    assert events[-1] == ("device_exit", requested)
    event_names = [event[0] for event in events]
    record_positions = [index for index, name in enumerate(event_names) if name == "record"]
    resets = [index for index, name in enumerate(event_names) if name == "reset"]
    end_syncs = [index for index, name in enumerate(event_names) if name == "sync"][1:]
    for sample_index, start_position in enumerate(record_positions[::2]):
        previous_end = end_syncs[sample_index - 1] if sample_index else 0
        assert any(previous_end < position < start_position for position in resets)
        assert record_positions[2 * sample_index + 1] > start_position
        assert end_syncs[sample_index] > record_positions[2 * sample_index + 1]


def test_shared_cuda_timer_zero_warmups_snapshots_baseline_before_sample_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    requested = torch.device("cuda:0")
    stream = object()

    class DeviceContext:
        def __enter__(self):
            events.append("device_enter")

        def __exit__(self, *unused):
            events.append("device_exit")

    class CudaEvent:
        def __init__(self, *, enable_timing: bool) -> None:
            assert enable_timing
            events.append("event_create")

        def record(self, observed_stream) -> None:
            assert observed_stream is stream
            events.append("record")

        def elapsed_time(self, other) -> float:
            return 2.0

    monkeypatch.setattr(torch.cuda, "device", lambda device: DeviceContext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("sync"))
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda device: events.append("reset_peak")
    )
    monkeypatch.setattr(
        torch.cuda,
        "memory_allocated",
        lambda device: events.append("baseline") or 100,
    )
    monkeypatch.setattr(
        torch.cuda,
        "max_memory_allocated",
        lambda device: events.append("peak") or 120,
    )
    monkeypatch.setattr(torch.cuda, "Event", CudaEvent)

    result = _common._time_cuda(
        requested,
        lambda: events.append("run"),
        lambda: events.append("restore"),
        576,
        {"warmups": 0, "samples": 1, "min_elapsed_ms": 0},
    )

    assert events.index("baseline") < events.index("restore")
    assert events.index("restore") < events.index("record")
    assert events.index("record") < events.index("run")
    assert events.index("run") < events.index("peak")
    assert result["baseline_allocated_bytes"] == 100
    assert result["peak_allocated_bytes"] == 120
    assert result["incremental_allocated_bytes"] == 20


@pytest.mark.cuda
@pytest.mark.parametrize("device_index", [0, 1])
def test_shared_cuda_timer_executes_on_requested_device_and_stream(device_index: int) -> None:
    if torch.cuda.device_count() <= device_index:
        pytest.skip(f"requires visible cuda:{device_index}")
    device = torch.device("cuda", device_index)
    value = torch.zeros(4, device=device)
    producer_stream = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(producer_stream)
    current_devices: list[int] = []
    current_streams: list[int] = []

    def reset() -> None:
        value.zero_()

    def run() -> None:
        current_devices.append(torch.cuda.current_device())
        current_streams.append(torch.cuda.current_stream(device).cuda_stream)
        value.add_(1)

    with torch.cuda.stream(stream):
        timing = _common._time_cuda(
            device,
            run,
            reset,
            4,
            {"warmups": 1, "samples": 2, "min_elapsed_ms": 0},
        )

    assert current_devices == [device_index] * 3
    assert current_streams == [stream.cuda_stream] * 3
    assert len(timing["samples_ms"]) == 2
    assert all(sample > 0 for sample in timing["samples_ms"])
    assert timing["median_ms"] > 0
    assert timing["throughput_atoms_per_s"] > 0
    assert timing["baseline_allocated_bytes"] >= 0
    assert timing["peak_allocated_bytes"] >= 0
    assert timing["incremental_allocated_bytes"] >= 0
    producer_stream.wait_stream(stream)
    torch.testing.assert_close(value, torch.ones_like(value))


class _RecordingOptimizer:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def zero_grad(self, *, set_to_none: bool) -> None:
        assert set_to_none
        self.events.append("zero_grad")

    def step(self) -> None:
        self.events.append("step")


class _RecordingLoss:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def backward(self) -> None:
        self.events.append("backward")


def test_each_family_training_timing_call_clears_gradients_before_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    aimnet_events: list[str] = []
    aimnet_runner = SimpleNamespace(
        optimizer=_RecordingOptimizer(aimnet_events),
        run=lambda: aimnet_events.append("forward"),
        atom_count=1,
    )
    monkeypatch.setattr(
        _aimnet2,
        "_training_loss_float32",
        lambda outputs, *, atom_count: _RecordingLoss(aimnet_events),
    )
    _aimnet2._run_timed_step(aimnet_runner, "training")
    assert aimnet_events == ["zero_grad", "forward", "backward", "step"]

    mace_events: list[str] = []
    mace_session = object.__new__(_mace.MaceSession)
    mace_session.seed_request = {"mode": "training"}
    mace_session.optimizer = _RecordingOptimizer(mace_events)
    monkeypatch.setattr(
        mace_session,
        "_call",
        lambda inputs: mace_events.append("forward") or (None, None, None),
    )
    monkeypatch.setattr(_mace, "_training_tensors_float32", lambda values: values)
    monkeypatch.setattr(
        _mace,
        "training_loss",
        lambda *args, **kwargs: _RecordingLoss(mace_events),
    )

    def run_mace_timer(device, run, reset, atom_count, timing):
        run()
        return {}

    monkeypatch.setattr(_mace, "_time_cuda", run_mace_timer)
    mace_session._session_timing(
        {"device": "cuda:0", "atom_count": 1, "timing": {}}, {"fixture": True}
    )
    assert mace_events == ["zero_grad", "forward", "backward", "step"]

    sevennet_events: list[str] = []
    sevennet_session = object.__new__(_sevennet._SevenNetSession)
    sevennet_session.optimizer = _RecordingOptimizer(sevennet_events)
    monkeypatch.setattr(
        sevennet_session,
        "_call",
        lambda inputs: sevennet_events.append("forward") or object(),
    )
    monkeypatch.setattr(
        _sevennet,
        "_loss_tensor",
        lambda result, atom_count: (
            sevennet_events.append("loss") or _RecordingLoss(sevennet_events)
        ),
    )
    sevennet_session._run_training({"fixture": True}, 1, validate=False)
    assert sevennet_events == ["zero_grad", "forward", "loss", "backward", "step"]


@pytest.mark.parametrize("optimized", [False, True])
def test_missing_sevennet_diagnostic_loss_is_an_explicit_failure(optimized: bool) -> None:
    program = """
import json
import torch
from tools.capacity import _sevennet

session = object.__new__(_sevennet._SevenNetSession)
session.closed = False
session.seed_request = {
    "implementation": "native",
    "checkpoint_path": "fixture",
    "execution": "eager",
    "mode": "training",
    "device": "cpu",
    "variant": None,
}
session.model = object()
session.optimizer = object()
session._restore = lambda: None
session._point_inputs = lambda request: object()
session._run_training = lambda *args, **kwargs: (object(), None)
_sevennet._validate = lambda request: None
_sevennet._prepare_model = lambda model, mode: None
torch.cuda.synchronize = lambda device: None
request = {
    "implementation": "native",
    "checkpoint_path": "fixture",
    "execution": "eager",
    "mode": "training",
    "device": "cpu",
    "atom_count": 576,
    "variant": None,
}
result = session.run_point(request)
if (
    result.get("status") != "FAIL"
    or result.get("error") != "validated SevenNet training loss is missing"
):
    raise SystemExit(f"unexpected result: {result!r}")
print(json.dumps(result, sort_keys=True))
"""
    command = [sys.executable, *(["-O"] if optimized else []), "-c", program]
    completed = subprocess.run(  # noqa: S603
        command, env=os.environ.copy(), text=True, capture_output=True
    )

    assert completed.returncode == 0, completed.stderr
    assert '"error": "validated SevenNet training loss is missing"' in completed.stdout


@pytest.mark.parametrize(
    ("mode", "result", "missing"),
    (
        ("EF", (torch.ones(1), None, None), "requested forces"),
        ("EFS", (torch.ones(1), torch.ones((1, 3)), None), "requested stress"),
    ),
)
def test_mace_capacity_validation_rejects_missing_requested_outputs(
    mode: str,
    result: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    missing: str,
) -> None:
    with pytest.raises(ValueError, match=missing):
        _mace._outputs(result, mode, atom_count=1)


def test_mace_native_training_session_rejects_missing_predictor() -> None:
    session = object.__new__(_mace.MaceSession)
    session.seed_request = {"implementation": "native", "mode": "training"}
    session.training_predictor = None

    with pytest.raises(RuntimeError, match="training predictor is unavailable"):
        session._call({})


def _assert_nested_equal(actual: object, expected: object) -> None:
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    elif isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _assert_nested_equal(actual[key], value)
    elif isinstance(expected, (tuple, list)):
        assert isinstance(actual, type(expected))
        assert len(actual) == len(expected)
        for value, expected_value in zip(actual, expected, strict=True):
            _assert_nested_equal(value, expected_value)
    else:
        assert actual == expected


def test_shared_training_state_snapshots_restore_repeatedly_with_optional_cpu_storage() -> None:
    for state_device in (None, "cpu"):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)

        def update() -> None:
            optimizer.zero_grad(set_to_none=True)
            model(torch.ones((1, 2))).sum().backward()
            optimizer.step()

        update()
        model_state, optimizer_state = _common.capture_training_state(
            model, optimizer, state_device=state_device
        )
        expected_model_state = copy.deepcopy(model_state)
        expected_optimizer_state = copy.deepcopy(optimizer_state)
        assert model_state._metadata == model.state_dict()._metadata
        assert model_state["weight"].data_ptr() != model.weight.data_ptr()
        assert model_state["weight"].device.type == (state_device or model.weight.device.type)

        for copy_model_state in (True, False):
            update()
            _common.restore_training_state(
                model,
                optimizer,
                model_state,
                optimizer_state,
                copy_model_state=copy_model_state,
            )
            _assert_nested_equal(model.state_dict(), expected_model_state)
            _assert_nested_equal(optimizer.state_dict(), expected_optimizer_state)
            _assert_nested_equal(model_state, expected_model_state)
            _assert_nested_equal(optimizer_state, expected_optimizer_state)


@pytest.mark.parametrize(
    ("family", "implementation"),
    (
        ("mace", "native"),
        ("mace", "upstream"),
        ("sevennet", "native"),
        ("sevennet", "upstream"),
        ("aimnet2", "native"),
        ("aimnet2", "upstream"),
    ),
)
def test_capacity_training_resets_preserve_populated_pristine_snapshots(
    family: str,
    implementation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)

    def update() -> None:
        optimizer.zero_grad(set_to_none=True)
        model(torch.ones((1, 2))).sum().backward()
        optimizer.step()

    update()
    model_state, optimizer_state = _common.capture_training_state(model, optimizer)
    expected_model_state = copy.deepcopy(model_state)
    expected_optimizer_state = copy.deepcopy(optimizer_state)
    assert optimizer_state["state"]

    copy_model_options: list[bool] = []
    loaded_model_states: list[dict[str, Any]] = []
    if family == "mace":
        session = object.__new__(_mace.MaceSession)
        session.seed_request = {"implementation": implementation}
        session.model = model
        session.optimizer = optimizer
        session.model_state = model_state
        session.optimizer_state = optimizer_state
        original_restore = _mace.restore_training_state

        def record_restore(*args: Any, **kwargs: Any) -> None:
            copy_model_options.append(kwargs["copy_model_state"])
            original_restore(*args, **kwargs)

        monkeypatch.setattr(_mace, "restore_training_state", record_restore)
        restore = session._restore
    elif family == "sevennet":
        session = object.__new__(_sevennet._SevenNetSession)
        session.seed_request = {"implementation": implementation}
        session.model = model
        session.optimizer = optimizer
        session.pristine_model_state = model_state
        session.pristine_optimizer_state = optimizer_state
        original_restore = _sevennet.restore_training_state

        def record_restore(*args: Any, **kwargs: Any) -> None:
            copy_model_options.append(kwargs["copy_model_state"])
            original_restore(*args, **kwargs)

        monkeypatch.setattr(_sevennet, "restore_training_state", record_restore)
        restore = session._restore
    else:
        session = object.__new__(_aimnet2._AIMNet2Session)
        session.seed_request = {"implementation": implementation}
        session.model = model
        session.optimizer = optimizer
        session.model_state = model_state
        session.optimizer_state = optimizer_state
        original_load = model.load_state_dict

        def record_load(state_dict: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            loaded_model_states.append(state_dict)
            return original_load(state_dict, *args, **kwargs)

        model.load_state_dict = record_load

        def restore() -> None:
            session._restore_pristine("training")

    for _ in range(2):
        update()
        _assert_nested_equal(model_state, expected_model_state)
        _assert_nested_equal(optimizer_state, expected_optimizer_state)

        restore()

        _assert_nested_equal(model.state_dict(), expected_model_state)
        _assert_nested_equal(optimizer.state_dict(), expected_optimizer_state)
        _assert_nested_equal(model_state, expected_model_state)
        _assert_nested_equal(optimizer_state, expected_optimizer_state)

    if family in {"mace", "sevennet"}:
        assert copy_model_options == [implementation != "native"] * 2
    elif implementation == "native":
        assert loaded_model_states == [model_state, model_state]
    else:
        assert all(state is not model_state for state in loaded_model_states)
        for state in loaded_model_states:
            _assert_nested_equal(state, expected_model_state)
