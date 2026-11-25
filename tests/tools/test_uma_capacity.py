# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catalog, request, and adapter contracts for the UMA capacity route."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from nvalchemi_models.potentials import PotentialRequest
from tools import _checkpoints
from tools._checkpoints import CheckpointSpec, ResolvedCheckpoint, load_manifest
from tools.capacity import _child, _uma, run
from tools.capacity._workloads import alpha_quartz_neighbor_graph

_MODEL = "uma-s-1p2p1-omat"
_MODEL_M = "uma-m-1p1-omat"


def _uma_spec() -> CheckpointSpec:
    return next(spec for spec in load_manifest() if spec.model == _MODEL)


def _uma_m_spec() -> CheckpointSpec:
    return next(spec for spec in load_manifest() if spec.model == _MODEL_M)


def _point(
    *, implementation: str = "native", mode: str = "EFS", model: str = _MODEL
) -> dict[str, Any]:
    timing = run.Timing(warmups=0, samples=1, min_elapsed_ms=0.0)
    representation = "merged" if model == _MODEL_M else "unmerged"
    return run.BenchmarkRequest(
        model,
        "uma",
        f"/cache/{model}.safetensors"
        if implementation == "native"
        else f"/cache/{_uma_m_spec().source_filename if model == _MODEL_M else _uma_spec().source_filename}",
        "omat",
        "cuda:0",
        timing,
        run.execution_for("uma", implementation, mode),
        charge=0,
        spin_multiplicity=1,
        unpaired_spin=0,
        representation=representation,
    ).point(576)


def test_cataloged_uma_source_is_trusted_local_only(tmp_path: Path) -> None:
    spec = _uma_spec()
    assert (spec.family, spec.conversion, spec.task) == ("uma", "uma", "omat")
    assert spec.source_url is None
    assert spec.source_filename == "uma-s-1p2p1.pt"
    assert spec.source_sha256 == "b2673b85037b075674c25f55c34ffe1ff1e15db924be977b10a184765df0d5ce"

    manifest = json.loads(_checkpoints.DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    original = manifest["models"][0]["source"]["url"]
    manifest["models"][0]["source"]["url"] = None
    bad_non_uma = tmp_path / "invalid-non-uma-url.json"
    bad_non_uma.write_text(json.dumps(manifest), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="URL"):
            load_manifest(bad_non_uma)
    finally:
        bad_non_uma.unlink()

    manifest = json.loads(_checkpoints.DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    uma_entry = next(item for item in manifest["models"] if item["model"] == _MODEL)
    uma_entry["source"]["url"] = "https://example.invalid/uma.pt"
    bad_uma = tmp_path / "invalid-uma-url.json"
    bad_uma.write_text(json.dumps(manifest), encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="local-only"):
            load_manifest(bad_uma)
    finally:
        bad_uma.unlink()

    assert original


def test_cataloged_uma_m_source_uses_local_merged_route() -> None:
    spec = _uma_m_spec()

    assert (spec.family, spec.conversion, spec.task) == ("uma", "uma", "omat")
    assert spec.model == _MODEL_M
    assert spec.source_url is None
    assert spec.source_filename == "uma-m-1p1.pt"
    assert spec.source_sha256 == "c30034edbf2e127f703f814cacb632661767da99b3e71c5b2ee5290510a52d68"
    assert run._model_modes(spec) == ("EFS",)
    assert run._uma_representation(spec) == "merged"


def test_local_only_cache_rejects_missing_and_corrupt_sources_without_fetching(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"trusted UMA source fixture"
    spec = CheckpointSpec(
        model=_MODEL,
        family="uma",
        task="omat",
        source_url=None,
        source_sha256=hashlib.sha256(payload).hexdigest(),
        source_filename="uma-s-1p2p1.pt",
        conversion="uma",
    )

    def reject_network(*_args: object, **_kwargs: object) -> None:
        pytest.fail("local-only UMA attempted a network fetch")

    monkeypatch.setattr(_checkpoints, "urlopen", reject_network)
    with pytest.raises(FileNotFoundError, match="uma-s-1p2p1.pt"):
        _checkpoints.download_verified(spec, tmp_path)
    assert not (tmp_path / spec.source_filename).exists()

    cached = tmp_path / spec.source_filename
    cached.write_bytes(b"different source")
    with pytest.raises(ValueError, match="checksum"):
        _checkpoints.download_verified(spec, tmp_path)
    assert cached.read_bytes() == b"different source"

    cached.write_bytes(payload)
    assert _checkpoints.download_verified(spec, tmp_path) == cached


def test_manifest_conversion_uses_shared_driver_and_reports_transaction_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tools.conversion import recipes
    from tools.converter import _driver

    calls: list[tuple[Path, Path, object, Path, dict[str, object], bool]] = []
    source = tmp_path / "source.pt"
    cache = tmp_path / "cache"
    output = cache / f"{_MODEL}.safetensors"
    python = tmp_path / "python"
    python.touch()
    recipe = object()

    def convert(
        source_path: Path,
        output_path: Path,
        *,
        recipe: object,
        upstream_python: Path,
        options: dict[str, object],
        reconvert: bool,
    ) -> SimpleNamespace:
        calls.append((source_path, output_path, recipe, upstream_python, options, reconvert))
        return SimpleNamespace(path=output_path, cache_status="rebuilt")

    monkeypatch.setattr(_checkpoints, "download_verified", lambda _spec, _cache: source)
    monkeypatch.setattr(recipes, "get_recipe", lambda family: recipe if family == "uma" else None)
    monkeypatch.setattr(_driver, "_convert_checkpoint_with_status", convert)

    resolved = _checkpoints.ensure_artifacts(
        _uma_spec(), cache_dir=cache, upstream_python=python, force=True
    )

    assert calls == [(source, output, recipe, python, {"task": "omat"}, True)]
    assert resolved.native == output
    assert resolved.native_cache_status == "rebuilt"


def test_capacity_execution_and_serialized_request_fix_uma_contract() -> None:
    assert run.execution_for("uma", "upstream", "EFS") == run.Execution(
        "upstream", "EFS", "eager", "upstream"
    )
    assert run.execution_for("uma", "upstream", "training") == run.Execution(
        "upstream", "training", "eager", "upstream"
    )
    assert run.execution_for("uma", "native", "EFS") == run.Execution(
        "native", "EFS", "compiled", "nvalchemi_models"
    )
    assert run.execution_for("uma", "native", "training") == run.Execution(
        "native", "training", "compiled", "nvalchemi_models"
    )
    point = _point()
    assert (point["task"], point["charge"], point["unpaired_spin"]) == ("omat", 0, 0)
    assert point["spin_multiplicity"] == 1
    assert point["representation"] == "unmerged"

    non_uma = run.BenchmarkRequest(
        "mace-mpa-0",
        "mace",
        "/cache/mace.safetensors",
        None,
        "cuda:0",
        run.Timing(0, 1, 0.0),
        run.execution_for("mace", "native", "EFS"),
    ).point(576)
    assert non_uma["charge"] is None and non_uma["spin_multiplicity"] is None
    assert "representation" not in non_uma and "unpaired_spin" not in non_uma


def test_uma_m_request_and_unavailable_rows_exclude_training() -> None:
    spec = _uma_m_spec()
    point = _point(model=_MODEL_M)

    assert point["representation"] == "merged"
    _uma._validate(point)
    rows = run._unavailable_rows(spec, (576, 1125), "missing source", "cuda:0")
    assert {row["mode"] for row in rows} == {"EFS"}
    assert {row["implementation"] for row in rows} == {"native"}
    assert all(row["provenance"]["representation"] == "merged" for row in rows)

    with pytest.raises(ValueError, match="EFS inference only"):
        _uma._validate(_point(model=_MODEL_M, mode="training"))
    with pytest.raises(ValueError, match="merged representation"):
        _uma._validate({**point, "representation": "unmerged"})
    with pytest.raises(ValueError, match="does not support training"):
        run._unavailable_rows(spec, (576,), "missing source", "cuda:0", mode="training")


def test_isolated_capacity_child_preserves_uma_conditioning_and_dispatch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    closed: list[bool] = []

    class Session:
        def run_point(
            self, request: dict[str, Any], validation: dict[str, Any] | None
        ) -> dict[str, Any]:
            seen.append((request, validation))
            return {"status": "PASS"}

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(_uma, "open_session", lambda seed: Session())
    point = _point()
    payload = json.dumps({"requests": [point], "expected": None, "tolerances": None})

    assert _child.child_main(payload) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == [{"status": "PASS"}]
    assert seen[0][0] == point
    assert seen[0][1] == {"kind": "reference"}
    assert closed == [True]


def test_uma_provenance_reports_representation_and_conditioning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "source.pt"
    native = tmp_path / "native.safetensors"
    source.write_bytes(b"source")
    native.write_bytes(b"native")
    resolved = ResolvedCheckpoint(_uma_spec(), source, native)
    monkeypatch.setattr(run, "_git_provenance", lambda: {"git_commit": "test", "git_dirty": False})

    provenance = run._provenance(resolved, native_checkpoint_status="reused")

    assert provenance["source_url"] is None
    assert provenance["source_sha256"] == _uma_spec().source_sha256
    assert provenance["native_sha256"] == hashlib.sha256(b"native").hexdigest()
    assert provenance["representation"] == "unmerged"
    assert provenance["conditioning"] == {
        "task": "omat",
        "charge": 0,
        "unpaired_spin": 0,
        "spin_multiplicity": 1,
    }


def test_uma_m_provenance_reports_merged_representation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "source.pt"
    native = tmp_path / "native.safetensors"
    source.write_bytes(b"source")
    native.write_bytes(b"native")
    resolved = ResolvedCheckpoint(_uma_m_spec(), source, native)
    monkeypatch.setattr(run, "_git_provenance", lambda: {"git_commit": "test", "git_dirty": False})

    provenance = run._provenance(resolved, native_checkpoint_status="reused")

    assert provenance["representation"] == "merged"
    assert provenance["conditioning"] == {
        "task": "omat",
        "charge": 0,
        "unpaired_spin": 0,
        "spin_multiplicity": 1,
    }


def test_e2e_refuses_cataloged_uma_before_conversion(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import tools.e2e as e2e

    monkeypatch.setattr(e2e, "load_manifest", lambda: (_uma_spec(),))
    monkeypatch.setattr(
        e2e, "ensure_artifacts", lambda **_kwargs: pytest.fail("E2E attempted conversion")
    )

    assert e2e.main(["--models", _MODEL]) == 2
    assert "tools.qualify_uma" in capsys.readouterr().err


def test_adapter_rejects_incompatible_task_conditioning_or_representation() -> None:
    valid = _point()
    _uma._validate(valid)
    for key, value, message in (
        ("task", "oc20", "OMAT"),
        ("charge", 1, "neutral singlet"),
        ("spin_multiplicity", 2, "multiplicity one"),
        ("unpaired_spin", 1, "neutral singlet"),
        ("representation", "merged", "unmerged"),
    ):
        invalid = {**valid, key: value}
        with pytest.raises(ValueError, match=message):
            _uma._validate(invalid)


@pytest.mark.parametrize("mode", ("EFS", "training"))
def test_native_uma_adapter_uses_compiled_public_runner(mode: str) -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))
            self.backbone = torch.nn.Module()
            self.backbone.dataset_embedding = torch.nn.Embedding(1, 1)
            self.predictor_call: tuple[Any, PotentialRequest, bool] | None = None

        def make_predictor(
            self,
            batch: Any,
            request: PotentialRequest,
            *,
            compile_derivatives: bool,
        ) -> object:
            self.predictor_call = (batch, request, compile_derivatives)
            return object()

        def make_training_runner(self, batch: Any, request: PotentialRequest) -> object:
            self.training_call = (batch, request)
            return object()

    model = Model()
    session = object.__new__(_uma._UMASession)
    session.implementation = "native"
    session.mode = mode
    session.representation = "unmerged"
    session.model = model
    session._dataset_embedding_trainable = False
    session._native_trainability_mask = {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    }
    sentinel = {"input": object()}

    session._prepare_execution(sentinel)

    expected = PotentialRequest(("energy", "forces", "stress"))
    if mode == "training":
        assert model.training_call == (sentinel, expected)
        assert session.training_predictor is not None
    else:
        assert model.predictor_call == (sentinel, expected, True)
        assert session.predictor is not None


def test_native_uma_m_adapter_uses_public_merged_model_and_compiled_predictor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nvalchemi_models.models.uma import UMAConfig, UMAModel

    config = UMAConfig(
        element_table_size=20,
        sphere_channels=4,
        hidden_channels=3,
        num_interactions=1,
        num_experts=2,
        lmax=2,
        mmax=2,
        num_radial_basis=4,
        radial_mlp_hidden_channels=(5,),
        task_names=("omat",),
        conditioning_slots=("omat",),
        public_to_conditioning=(0,),
        readout_slots=("omat",),
        public_to_readout=(0,),
        system_energy_offset=(0.0,),
        self_atomic_energies=(tuple(float(index) for index in range(20)),),
        charge_min=-2,
        charge_max=2,
        charge_index_offset=2,
        spin_multiplicity_min=0,
        spin_multiplicity_max=2,
    )
    source = UMAModel(config, device="cpu")
    monkeypatch.setattr(
        UMAModel,
        "from_checkpoint",
        classmethod(lambda _cls, _path, *, device: source),
    )
    predictor_calls: list[tuple[Any, PotentialRequest, bool]] = []

    def make_predictor(
        model: UMAModel,
        batch: Any,
        request: PotentialRequest,
        *,
        compile_derivatives: bool,
    ) -> object:
        assert model.representation == "merged"
        predictor_calls.append((batch, request, compile_derivatives))
        return object()

    monkeypatch.setattr(UMAModel, "make_predictor", make_predictor)
    session = object.__new__(_uma._UMASession)
    session.seed_request = {"checkpoint_path": "fixture.safetensors"}
    session.device = torch.device("cpu")
    session.implementation = "native"
    session.mode = "EFS"
    session.representation = "merged"
    session._load_native()
    seed_batch = {
        "atomic_numbers": torch.tensor((14, 8, 8), dtype=torch.int32),
    }

    session._prepare_execution(seed_batch)

    assert session.model.representation == "merged"
    assert session.model.merge_conditioning.atomic_numbers == (8, 14)
    assert session.model.merge_conditioning.counts == (2, 1)
    assert session.model.merge_conditioning.charge == 0
    assert session.model.merge_conditioning.spin_multiplicity == 1
    assert predictor_calls == [
        (seed_batch, _uma.predictor_request("EFS"), True),
    ]
    assert session._representation_proof == {"active_representation": "merged"}


def test_upstream_uma_m_seeds_fairchem_merge_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class MoleHead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.merged_on_dataset: str | None = None

    class SourceModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = SimpleNamespace(cutoff=5.0, _merged_composition=None)
            self.mole_head = MoleHead()
            self.tasks = {}

    source_model = SourceModel()
    settings_seen: list[Any] = []
    batch_devices: list[str] = []

    class InferenceSettings:
        def __init__(self, **values: Any) -> None:
            self.__dict__.update(values)

    class Unit:
        def __init__(self, settings: InferenceSettings) -> None:
            self.inference_settings = settings
            self.model = SimpleNamespace(module=source_model)
            self.assert_on_nans = True

        def predict(self, batch: Any, *, undo_element_references: bool) -> dict[str, torch.Tensor]:
            assert undo_element_references
            batch_devices.append(batch.pos.device.type)
            assert self.inference_settings.merge_mole
            source_model.backbone._merged_composition = (8, 14)
            source_model.mole_head.merged_on_dataset = "omat"
            return {
                "energy": torch.ones(1),
                "forces": torch.ones((1, 3)),
                "stress": torch.ones((1, 3, 3)),
            }

    def load_predict_unit(
        _checkpoint: str,
        *,
        inference_settings: InferenceSettings,
        overrides: dict[str, Any],
        device: str,
        seed: int,
    ) -> Unit:
        settings_seen.append(inference_settings)
        assert overrides == {"fixture": True}
        assert (device, seed) == ("cuda", 41)
        return Unit(inference_settings)

    mlip_unit = ModuleType("fairchem.core.units.mlip_unit")
    mlip_unit.InferenceSettings = InferenceSettings
    mlip_unit.load_predict_unit = load_predict_unit
    atomic_data = ModuleType("fairchem.core.datasets.atomic_data")
    atomic_data.AtomicData = lambda **fields: SimpleNamespace(**fields)
    for name in (
        "fairchem",
        "fairchem.core",
        "fairchem.core.units",
        "fairchem.core.datasets",
    ):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "fairchem.core.units.mlip_unit", mlip_unit)
    monkeypatch.setitem(sys.modules, "fairchem.core.datasets.atomic_data", atomic_data)
    monkeypatch.setattr(
        _uma, "source_predictor_configuration", lambda _path: ({"fixture": True}, False, None)
    )
    monkeypatch.setattr(_uma, "_source_tasks", lambda _tasks, _dataset: object())
    monkeypatch.setattr(_uma, "_select_source_outputs", lambda outputs, _tasks: outputs)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _device: None)
    monkeypatch.setattr(
        _uma,
        "alpha_quartz_neighbor_graph",
        lambda _atoms, _cutoff, *, device, dtype: SimpleNamespace(
            geometry=SimpleNamespace(
                atomic_numbers=torch.tensor((14, 8, 8), dtype=torch.int64, device=device),
                positions=torch.zeros((3, 3), dtype=dtype, device=device),
                cell=torch.eye(3, dtype=dtype, device=device).unsqueeze(0),
            ),
            edge_index=torch.tensor(((0,), (1,)), dtype=torch.int64, device=device),
            lattice_shifts=torch.zeros((1, 3), dtype=torch.int64, device=device),
        ),
    )
    checkpoint = tmp_path / "uma-m-1p1.pt"
    checkpoint.touch()
    point = {
        **_point(implementation="upstream", model=_MODEL_M),
        "checkpoint_path": str(checkpoint),
    }

    session = _uma.open_session(point)

    assert settings_seen[0].merge_mole is True
    assert batch_devices == ["cpu"]
    assert session.model is session.unit.model
    assert session._representation_proof == {
        "active_representation": "merged",
        "merge_enabled": "true",
    }
    session.close()


def test_native_adapter_checkpoint_loading_preserves_fp64_calibration(tmp_path: Path) -> None:
    from nvalchemi_models.models.uma import UMAConfig, UMAModel

    config = UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=3,
        num_interactions=1,
        num_experts=2,
        lmax=2,
        mmax=2,
        num_radial_basis=4,
        radial_mlp_hidden_channels=(5,),
        task_names=("omat",),
        conditioning_slots=("omat",),
        public_to_conditioning=(0,),
        readout_slots=("omat",),
        public_to_readout=(0,),
        system_energy_offset=(1.25,),
        self_atomic_energies=(tuple(float(index) for index in range(10)),),
        charge_min=-2,
        charge_max=2,
        charge_index_offset=2,
        spin_multiplicity_min=0,
        spin_multiplicity_max=2,
    )
    path = tmp_path / "tiny-uma.safetensors"
    source = UMAModel(config, device="cpu")
    source.save_checkpoint(path)
    expected = {
        name: value.clone()
        for name, value in source.named_buffers()
        if name
        in {
            "energy_head.reference",
            "energy_head.graph_offset",
            "backbone.wigner_rotation._rank2_basis",
        }
    }
    assert set(expected) == {
        "energy_head.reference",
        "energy_head.graph_offset",
        "backbone.wigner_rotation._rank2_basis",
    }

    session = object.__new__(_uma._UMASession)
    session.seed_request = {"checkpoint_path": str(path)}
    session.device = torch.device("cpu")
    session.mode = "EFS"
    session.representation = "unmerged"
    session._load_native()
    assert session._task_index == session.model.config.task_index("omat")

    loaded = dict(session.model.named_buffers())
    for name, value in expected.items():
        assert loaded[name].dtype == torch.float64
        torch.testing.assert_close(loaded[name], value, rtol=0.0, atol=0.0)


def test_native_and_source_batches_encode_zero_spin_and_multiplicity_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = alpha_quartz_neighbor_graph(576, 5.0, device=torch.device("cpu"), dtype=torch.float32)
    native = object.__new__(_uma._UMASession)
    native.implementation = "native"
    native.device = torch.device("cpu")
    native.cutoff = 5.0
    native.mode = "EFS"
    native._task_index = 2
    monkeypatch.setattr(
        _uma,
        "alpha_quartz_neighbor_graph",
        lambda *_args, **_kwargs: graph,
    )
    native_batch = native._build_batch({"atom_count": 576})
    assert native_batch["charge"].tolist() == [0]
    assert native_batch["spin"].tolist() == [0]
    assert native_batch["task_index"].item() == 2
    assert native_batch["edge_index"].shape == (2, graph.edge_index.shape[1])

    fake_data = ModuleType("fairchem.core.datasets.atomic_data")
    fake_data.AtomicData = lambda **fields: fields
    for name in (
        "fairchem",
        "fairchem.core",
        "fairchem.core.datasets",
    ):
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "fairchem.core.datasets.atomic_data", fake_data)
    upstream = object.__new__(_uma._UMASession)
    upstream.implementation = "upstream"
    upstream.device = torch.device("cpu")
    upstream.cutoff = 5.0
    upstream.mode = "training"
    source_batch = upstream._build_batch({"atom_count": 576})
    assert source_batch["charge"].tolist() == [0]
    assert source_batch["spin"].tolist() == [1]
    assert source_batch["dataset"] == "omat"
    assert source_batch["pos"].requires_grad
    assert source_batch["cell"].requires_grad
    assert torch.equal(source_batch["edge_index"], graph.edge_index.flip(0).to(torch.long))

    native_edges = native_batch["edge_index"].to(torch.long)
    native_shifts = graph.lattice_shifts.to(torch.float32) @ native_batch["cell"][0]
    native_vectors = (
        native_batch["positions"][native_edges[1]]
        - native_batch["positions"][native_edges[0]]
        + native_shifts
    )
    source_shifts = source_batch["cell_offsets"] @ source_batch["cell"][0]
    source_vectors = (
        source_batch["pos"][source_batch["edge_index"][0]]
        - source_batch["pos"][source_batch["edge_index"][1]]
        + source_shifts
    )
    periodic_edges = torch.any(graph.lattice_shifts != 0, dim=1)
    assert torch.any(periodic_edges)
    torch.testing.assert_close(
        source_vectors[periodic_edges], native_vectors[periodic_edges], rtol=0.0, atol=2.0e-6
    )


def test_source_physical_postprocessing_keeps_training_gradients() -> None:
    class Normalizer:
        @staticmethod
        def denorm(value: torch.Tensor) -> torch.Tensor:
            return 2.0 * value + 0.5

    class ElementReferences:
        @staticmethod
        def undo_refs(data: dict[str, torch.Tensor], value: torch.Tensor) -> torch.Tensor:
            return value + data["reference"]

    parameter = torch.nn.Parameter(torch.tensor(2.0))
    task = SimpleNamespace(
        name="omat_energy",
        property="energy",
        normalizer=Normalizer(),
        element_references=ElementReferences(),
    )
    physical = _uma._physical_source_outputs(
        {"omat_energy": {"energy": parameter.square()}},
        {"reference": torch.tensor([1.25])},
        {"energy": task},
    )
    gradient = torch.autograd.grad(physical["energy"].sum(), parameter)[0]
    assert gradient.item() == pytest.approx(8.0)
    assert physical["energy"].item() == pytest.approx(9.75)


@pytest.mark.parametrize("embedding_trainable", (False, True))
def test_source_capacity_training_mode_applies_dataset_embedding_setting(
    embedding_trainable: bool,
) -> None:
    from nvalchemi_models.models.uma import UMAConfig, UMAModel

    model = UMAModel(
        UMAConfig(
            element_table_size=10,
            sphere_channels=4,
            hidden_channels=4,
            num_interactions=1,
            num_experts=2,
            lmax=0,
            mmax=0,
            num_radial_basis=2,
            radial_mlp_hidden_channels=(4,),
        ),
        device="cpu",
    )
    embedding = model.backbone.dataset_embedding.weight
    model.requires_grad_(False)

    _uma._set_training_mode(model, training=True, dataset_embedding_trainable=embedding_trainable)

    assert embedding.requires_grad is embedding_trainable
    assert all(
        parameter.requires_grad for parameter in model.parameters() if parameter is not embedding
    )


def test_native_capacity_restores_checkpoint_trainability_and_optimizer_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nvalchemi_models.models.uma import UMAConfig, UMAModel

    config = UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=3,
        num_interactions=1,
        num_experts=2,
        lmax=0,
        mmax=0,
        num_radial_basis=2,
        radial_mlp_hidden_channels=(4,),
        task_names=("omat",),
        conditioning_slots=("omat",),
        public_to_conditioning=(0,),
        readout_slots=("omat",),
        public_to_readout=(0,),
    )
    model = UMAModel(config, device="cpu")
    model.backbone.dataset_embedding.weight.requires_grad_(True)
    additionally_frozen = model.backbone.sphere_embedding.weight
    additionally_frozen.requires_grad_(False)
    expected_mask = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    expected_values = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    observed_masks: list[dict[str, bool]] = []

    monkeypatch.setattr(
        UMAModel,
        "from_checkpoint",
        classmethod(lambda _cls, _path, *, device: model),
    )
    monkeypatch.setattr(
        _uma._UMASession,
        "_build_batch",
        lambda _self, _request, *, device=None: observed_masks.append(
            {name: parameter.requires_grad for name, parameter in model.named_parameters()}
        )
        or object(),
    )

    def make_training_runner(self, _batch: object, _request: PotentialRequest) -> object:
        observed_masks.append(
            {name: parameter.requires_grad for name, parameter in model.named_parameters()}
        )
        return object()

    monkeypatch.setattr(UMAModel, "make_training_runner", make_training_runner)
    session = _uma._UMASession(
        {
            "checkpoint_path": "fixture.safetensors",
            "device": "cpu",
            "implementation": "native",
            "mode": "training",
            "representation": "unmerged",
        }
    )

    assert observed_masks == [expected_mask, expected_mask]
    assert session._native_trainability_mask == expected_mask
    assert session.optimizer is not None
    optimizer_parameters = {
        parameter for group in session.optimizer.param_groups for parameter in group["params"]
    }
    trainable_parameters = {
        parameter for name, parameter in model.named_parameters() if expected_mask[name]
    }
    assert optimizer_parameters == trainable_parameters
    assert model.energy_head.scale not in optimizer_parameters
    assert additionally_frozen not in optimizer_parameters

    for parameter in optimizer_parameters:
        parameter.grad = torch.ones_like(parameter)
    session.optimizer.step()
    assert any(
        not torch.equal(expected_values[name], parameter.detach())
        for name, parameter in model.named_parameters()
        if expected_mask[name]
    )
    assert not torch.equal(
        expected_values["backbone.dataset_embedding.weight"],
        model.backbone.dataset_embedding.weight.detach(),
    )
    assert torch.equal(expected_values["energy_head.scale"], model.energy_head.scale.detach())
    assert torch.equal(expected_values["backbone.sphere_embedding.weight"], additionally_frozen)
    assert session.optimizer.state

    session._restore_training()

    assert not session.optimizer.state
    assert all(
        torch.equal(expected_values[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )
    assert {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    } == expected_mask


def test_native_capacity_training_rejects_checkpoint_with_no_trainable_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nvalchemi_models.models.uma import UMAConfig, UMAModel

    model = UMAModel(
        UMAConfig(
            element_table_size=10,
            sphere_channels=4,
            hidden_channels=3,
            num_interactions=1,
            num_experts=2,
            lmax=0,
            mmax=0,
            num_radial_basis=2,
            radial_mlp_hidden_channels=(4,),
            task_names=("omat",),
            conditioning_slots=("omat",),
            public_to_conditioning=(0,),
            readout_slots=("omat",),
            public_to_readout=(0,),
        ),
        device="cpu",
    )
    model.requires_grad_(False)
    monkeypatch.setattr(
        UMAModel,
        "from_checkpoint",
        classmethod(lambda _cls, _path, *, device: model),
    )
    monkeypatch.setattr(_uma._UMASession, "_build_batch", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(UMAModel, "make_training_runner", lambda *_args, **_kwargs: object())

    with pytest.raises(ValueError, match="at least one trainable parameter"):
        _uma._UMASession(
            {
                "checkpoint_path": "fixture.safetensors",
                "device": "cpu",
                "implementation": "native",
                "mode": "training",
                "representation": "unmerged",
            }
        )


def test_native_training_admission_checks_loss_gradients_and_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    class SingleBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
            ctx.backward_called = False
            return value.clone()

        @staticmethod
        def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
            assert not ctx.backward_called
            ctx.backward_called = True
            return (gradient,)

    model = Model()
    session = object.__new__(_uma._UMASession)
    session.implementation = "native"
    session.mode = "training"
    session.model = model
    raw_energy: torch.Tensor | None = None
    predictor_calls = 0

    def predict(_batch: object) -> dict[str, torch.Tensor]:
        nonlocal raw_energy, predictor_calls
        predictor_calls += 1
        raw_energy = SingleBackward.apply(model.weight).to(dtype=torch.float64).reshape(1)
        return {
            "energy": raw_energy,
            "forces": SingleBackward.apply(model.weight) * torch.tensor([[1.0, 2.0, 3.0]]),
            "stress": SingleBackward.apply(model.weight) * torch.eye(3).reshape(1, 3, 3),
        }

    session.training_predictor = predict
    loss_dtypes: list[tuple[tuple[torch.dtype, ...], torch.dtype]] = []
    original_training_loss = _uma.training_loss

    def record_training_loss(
        energy: torch.Tensor,
        forces: torch.Tensor | None,
        stress: torch.Tensor | None,
        **kwargs: Any,
    ) -> torch.Tensor:
        loss = original_training_loss(energy, forces, stress, **kwargs)
        loss_dtypes.append(
            (
                tuple(tensor.dtype for tensor in (energy, forces, stress) if tensor is not None),
                loss.dtype,
            )
        )
        return loss

    monkeypatch.setattr(_uma, "training_loss", record_training_loss)
    session.optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.0)
    before = model.weight.detach().clone()

    outputs = session._training_validation({}, atom_count=1)

    assert set(outputs) == {"energy", "forces", "stress", "training_loss"}
    assert outputs["training_loss"] > 0.0
    assert predictor_calls == 3
    assert raw_energy is not None and raw_energy.dtype == torch.float64 and raw_energy.requires_grad
    assert outputs["energy"] == pytest.approx(raw_energy.detach().tolist())
    assert loss_dtypes == [((torch.float32, torch.float32, torch.float32), torch.float32)]
    assert model.weight.grad is not None and torch.isfinite(model.weight.grad)
    assert not torch.equal(before, model.weight.detach())


def test_training_admission_rejects_missing_stress_parameter_gradient() -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    model = Model()
    session = object.__new__(_uma._UMASession)
    session.implementation = "native"
    session.mode = "training"
    session.model = model
    session.training_predictor = lambda _batch: {
        "energy": model.weight.reshape(1),
        "forces": model.weight * torch.tensor([[1.0, 2.0, 3.0]]),
        "stress": model.weight * 0.0 * torch.eye(3).reshape(1, 3, 3),
    }
    session.optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.0)

    with pytest.raises(ValueError, match="stress validation has no nonzero parameter gradient"):
        session._training_validation({}, atom_count=1)


def test_training_admission_checks_later_component_gradients_for_non_finite_values() -> None:
    class LaterNaNGradient(torch.autograd.Function):
        @staticmethod
        def forward(_ctx: Any, value: torch.Tensor) -> torch.Tensor:
            return torch.zeros_like(value)

        @staticmethod
        def backward(_ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
            return (torch.full_like(gradient, float("nan")),)

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first = torch.nn.Parameter(torch.tensor(1.0))
            self.later = torch.nn.Parameter(torch.tensor(2.0))

    model = Model()
    session = object.__new__(_uma._UMASession)
    session.implementation = "native"
    session.mode = "training"
    session.model = model
    session.training_predictor = lambda _batch: {
        "energy": model.first.reshape(1),
        "forces": model.first * torch.ones((1, 3)) + LaterNaNGradient.apply(model.later),
        "stress": model.first * torch.eye(3).reshape(1, 3, 3),
    }
    session.optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.0)

    with pytest.raises(ValueError, match="force validation parameter gradient is non-finite"):
        session._training_validation({}, atom_count=1)


def test_training_admission_rejects_non_finite_later_parameter_after_update() -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first = torch.nn.Parameter(torch.tensor(1.0))
            self.later = torch.nn.Parameter(torch.tensor(2.0))

    class PoisonLaterParameter:
        def zero_grad(self, *, set_to_none: bool) -> None:
            assert set_to_none
            model.first.grad = None
            model.later.grad = None

        def step(self) -> None:
            with torch.no_grad():
                model.first.add_(0.01)
                model.later.fill_(float("nan"))

    model = Model()
    session = object.__new__(_uma._UMASession)
    session.implementation = "native"
    session.mode = "training"
    session.model = model
    session.training_predictor = lambda _batch: {
        "energy": model.first.reshape(1),
        "forces": model.first * torch.ones((1, 3)),
        "stress": model.first * torch.eye(3).reshape(1, 3, 3),
    }
    session.optimizer = PoisonLaterParameter()

    with pytest.raises(ValueError, match="parameter became non-finite"):
        session._training_validation({}, atom_count=1)


@pytest.mark.parametrize(
    ("chain", "expected_status", "expected_reason"),
    [
        ("cause", "OOM", "CUDA out of memory from cause"),
        ("context", "OOM", "CUDA out of memory from context"),
        ("independent", "COMPILE_FAILED", "Attempt to trace generator"),
        ("cycle", "COMPILE_FAILED", "Attempt to trace generator"),
    ],
)
def test_uma_point_reports_nested_cuda_oom_without_masking_independent_compile_errors(
    chain: str,
    expected_status: str,
    expected_reason: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = {
        "family": "uma",
        "model": "uma-s-1p2p1-omat",
        "checkpoint_path": "unused.safetensors",
        "task": "omat",
        "device": "cuda:0",
        "atom_count": 576,
        "implementation": "native",
        "mode": "EFS",
        "execution": "compiled",
        "variant": "nvalchemi_models",
        "precision": "float32",
        "workload_definition": {"kind": "alpha_quartz"},
        "charge": 0,
        "spin_multiplicity": 1,
        "unpaired_spin": 0,
        "representation": "unmerged",
        "timing": {"warmups": 0, "samples": 1, "min_elapsed_ms": 0.0},
    }
    generator_error = RuntimeError("Attempt to trace generator")
    if chain == "cause":
        generator_error.__cause__ = torch.OutOfMemoryError("CUDA out of memory from cause")
    elif chain == "context":
        generator_error.__context__ = torch.OutOfMemoryError("CUDA out of memory from context")
    elif chain == "cycle":
        nested = RuntimeError("nested compiler error")
        generator_error.__cause__ = nested
        nested.__context__ = generator_error

    session = object.__new__(_uma._UMASession)
    session.seed_request = request
    session.device = torch.device("cuda:0")
    session.implementation = "native"
    session.mode = "EFS"
    session.representation = "unmerged"
    session.closed = False
    session._build_batch = lambda _request: object()
    session._restore_training = lambda: None

    def fail(_batch: object) -> None:
        raise generator_error

    session._call = fail
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        _uma,
        "_versions",
        lambda _implementation, device, _representation: {"device": str(device)},
    )

    outcome = session.run_point(request, {"kind": "accepted"})

    assert outcome["status"] == expected_status
    assert outcome["reason"] == expected_reason


def test_upstream_training_calls_preserve_physical_output_gradients() -> None:
    class Normalizer:
        @staticmethod
        def denorm(value: torch.Tensor) -> torch.Tensor:
            return 2.0 * value + 0.5

    class SourceModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, _batch: object) -> dict[str, dict[str, torch.Tensor]]:
            return {
                "omat_energy": {"energy": self.weight.square().reshape(1)},
                "omat_forces": {"forces": self.weight * torch.tensor([[1.0, 2.0, 3.0]])},
                "omat_stress": {"stress": self.weight * torch.eye(3).reshape(1, 3, 3)},
            }

    def task(name: str, property_name: str) -> SimpleNamespace:
        return SimpleNamespace(
            name=name,
            property=property_name,
            datasets=("omat",),
            normalizer=Normalizer(),
            element_references=None,
        )

    model = SourceModel().train()
    tasks = {
        "energy": task("omat_energy", "energy"),
        "forces": task("omat_forces", "forces"),
        "stress": task("omat_stress", "stress"),
    }
    session = object.__new__(_uma._UMASession)
    session.implementation = "upstream"
    session.mode = "training"
    session.model = model
    session.unit = SimpleNamespace(
        predict=lambda *_args, **_kwargs: pytest.fail("training used detached unit.predict")
    )
    session._source_tasks = tasks

    result = session._call(object())

    force_gradient = torch.autograd.grad(
        result.forces.square().mean(), model.weight, retain_graph=True
    )[0]
    stress_gradient = torch.autograd.grad(result.stress.square().mean(), model.weight)[0]
    assert torch.isfinite(force_gradient) and torch.count_nonzero(force_gradient)
    assert torch.isfinite(stress_gradient) and torch.count_nonzero(stress_gradient)


def test_training_state_can_be_snapshotted_on_cpu_and_restored() -> None:
    class VersionedLinear(torch.nn.Linear):
        _version = 13

        def __init__(self) -> None:
            super().__init__(2, 1)
            self.loaded_versions: list[int | None] = []

        def _load_from_state_dict(
            self,
            state_dict: dict[str, Any],
            prefix: str,
            local_metadata: dict[str, Any],
            strict: bool,
            missing_keys: list[str],
            unexpected_keys: list[str],
            error_msgs: list[str],
        ) -> None:
            self.loaded_versions.append(local_metadata.get("version"))
            super()._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )

    model = VersionedLinear()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    batch = torch.ones((1, 2))
    optimizer.zero_grad(set_to_none=True)
    model(batch).sum().backward()
    optimizer.step()
    model_state, optimizer_state = _uma.capture_training_state(model, optimizer, state_device="cpu")
    assert model_state._metadata[""]["version"] == 13
    before = {name: value.clone() for name, value in model_state.items()}
    expected_optimizer_state = deepcopy(optimizer_state)

    def assert_state_equal(actual: Any, expected: Any) -> None:
        if isinstance(actual, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        elif isinstance(actual, dict):
            assert actual.keys() == expected.keys()
            for key in actual:
                assert_state_equal(actual[key], expected[key])
        elif isinstance(actual, list | tuple):
            assert len(actual) == len(expected)
            for actual_item, expected_item in zip(actual, expected, strict=True):
                assert_state_equal(actual_item, expected_item)
        else:
            assert actual == expected

    assert all(value.device.type == "cpu" for value in model_state.values())
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        model(batch).square().sum().backward()
        optimizer.step()
        assert_state_equal(optimizer_state, expected_optimizer_state)
        _uma.restore_training_state(
            model, optimizer, model_state, optimizer_state, copy_model_state=False
        )
        assert model.loaded_versions[-1] == 13
        assert_state_equal(model.state_dict(), before)
        assert_state_equal(optimizer.state_dict(), expected_optimizer_state)
        assert_state_equal(optimizer_state, expected_optimizer_state)
    assert model.loaded_versions == [13, 13]


def test_training_gradient_clear_occurs_inside_timing_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
    model_state, optimizer_state = _uma.capture_training_state(model, optimizer, state_device="cpu")
    model.weight.grad = torch.tensor(9.0)
    in_event = False
    zero_grad_calls: list[tuple[bool, bool]] = []
    timed_stages: list[tuple[str, bool]] = []
    restore_intervals: list[bool] = []
    event_count = 0

    class Event:
        def __init__(self, *, starts: bool) -> None:
            self.starts = starts

        def record(self, _stream: object) -> None:
            nonlocal in_event
            in_event = self.starts

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, _end: object) -> float:
            return 1.0

    def make_event(*, enable_timing: bool) -> Event:
        nonlocal event_count
        assert enable_timing
        starts = event_count % 2 == 0
        event_count += 1
        return Event(starts=starts)

    original_zero_grad = optimizer.zero_grad
    original_step = optimizer.step

    def record_zero_grad(*, set_to_none: bool) -> None:
        zero_grad_calls.append((in_event, model.weight.grad is not None))
        original_zero_grad(set_to_none=set_to_none)

    def record_step(*args: Any, **kwargs: Any) -> Any:
        timed_stages.append(("optimizer", in_event))
        return original_step(*args, **kwargs)

    monkeypatch.setattr(optimizer, "zero_grad", record_zero_grad)
    monkeypatch.setattr(optimizer, "step", record_step)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", make_event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 16)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: 32)

    session = object.__new__(_uma._UMASession)
    session.closed = False
    session.device = torch.device("cpu")
    session.mode = "training"
    session.model = model
    session.optimizer = optimizer
    session.model_state = model_state
    session.optimizer_state = optimizer_state
    raw_energies: list[torch.Tensor] = []

    def call(_batch: object) -> _uma.EFSResult:
        timed_stages.append(("forward", in_event))
        energy = model.weight.to(dtype=torch.float64).reshape(1)
        raw_energies.append(energy)
        return _uma.EFSResult(
            energy,
            model.weight * torch.ones((1, 3)),
            model.weight * torch.eye(3).reshape(1, 3, 3),
        )

    session._call = call
    model.weight.register_hook(
        lambda gradient: timed_stages.append(("backward", in_event)) or gradient
    )
    loss_dtypes: list[tuple[tuple[torch.dtype, ...], torch.dtype]] = []
    original_training_loss = _uma.training_loss

    def record_training_loss(
        energy: torch.Tensor,
        forces: torch.Tensor | None,
        stress: torch.Tensor | None,
        **kwargs: Any,
    ) -> torch.Tensor:
        timed_stages.append(("loss", in_event))
        loss = original_training_loss(energy, forces, stress, **kwargs)
        loss_dtypes.append(
            (
                tuple(tensor.dtype for tensor in (energy, forces, stress) if tensor is not None),
                loss.dtype,
            )
        )
        return loss

    monkeypatch.setattr(_uma, "training_loss", record_training_loss)

    session._restore_training()
    assert model.weight.grad is not None
    original_restore = session._restore_training

    def record_restore() -> None:
        restore_intervals.append(in_event)
        original_restore()

    monkeypatch.setattr(session, "_restore_training", record_restore)
    session._session_timing(
        {"timing": {"warmups": 0, "samples": 1, "min_elapsed_ms": 0.0}, "atom_count": 1},
        {},
    )

    assert zero_grad_calls == [(True, True)]
    assert restore_intervals == [False]
    assert timed_stages == [
        ("forward", True),
        ("loss", True),
        ("backward", True),
        ("optimizer", True),
    ]
    assert len(raw_energies) == 1
    assert raw_energies[0].dtype == torch.float64 and raw_energies[0].requires_grad
    assert loss_dtypes == [((torch.float32, torch.float32, torch.float32), torch.float32)]
    assert model.weight.grad is not None and torch.isfinite(model.weight.grad)


@pytest.mark.parametrize(
    "timing",
    (
        {"warmups": 2, "samples": 3, "min_elapsed_ms": 0.0},
        {"warmups": 2, "samples": 2, "min_elapsed_ms": 10.0},
    ),
    ids=("minimum-samples", "minimum-elapsed-time"),
)
def test_shared_cuda_timer_uses_requested_stream_and_both_sampling_minima(
    monkeypatch: pytest.MonkeyPatch,
    timing: dict[str, float | int],
) -> None:
    device = torch.device("cuda:1")
    stream = object()
    device_contexts: list[torch.device] = []
    callbacks: list[tuple[str, bool]] = []
    in_interval = False
    event_count = 0
    sync_count = 0

    class Event:
        def __init__(self, *, enable_timing: bool) -> None:
            nonlocal event_count
            assert enable_timing
            self.starts = event_count % 2 == 0
            event_count += 1

        def record(self, selected_stream: object) -> None:
            nonlocal in_interval
            assert selected_stream is stream
            in_interval = self.starts

        def elapsed_time(self, _end: object) -> float:
            assert not in_interval
            return 4.0

    def sync(selected_device: torch.device) -> None:
        nonlocal sync_count
        assert selected_device == device
        sync_count += 1

    def current_stream(selected_device: torch.device) -> object:
        assert selected_device == device
        return stream

    monkeypatch.setattr(
        torch.cuda,
        "device",
        lambda selected: device_contexts.append(selected) or nullcontext(),
    )
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _device: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 16)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _device: 32)
    monkeypatch.setattr(torch.cuda, "Event", Event)

    result = _uma._time_cuda(
        device,
        lambda: callbacks.append(("run", in_interval)),
        lambda: callbacks.append(("reset", in_interval)),
        5,
        timing,
    )

    assert device_contexts == [device]
    sample_count = 3
    expected_callbacks = [(callback, False) for _ in range(2) for callback in ("reset", "run")]
    expected_callbacks.extend(
        pair for _ in range(sample_count) for pair in (("reset", False), ("run", True))
    )
    assert callbacks == expected_callbacks
    assert sync_count == 1 + sample_count
    assert result == {
        "samples_ms": [4.0, 4.0, 4.0],
        "median_ms": 4.0,
        "throughput_atoms_per_s": 1250.0,
        "baseline_allocated_bytes": 16,
        "peak_allocated_bytes": 32,
        "incremental_allocated_bytes": 16,
    }


@pytest.mark.cuda
def test_capacity_cli_qualifies_uma_efs_and_training_at_576(tmp_path: Path) -> None:
    cache_dir = os.environ.get("NVALCHEMI_UMA_CAPACITY_CACHE")
    upstream_python = os.environ.get("NVALCHEMI_UMA_CAPACITY_UPSTREAM_PYTHON")
    if not cache_dir or not upstream_python:
        pytest.skip("set UMA capacity cache and isolated FairChem interpreter for CUDA admission")
    cache = Path(cache_dir)
    if not (cache / "uma-s-1p2p1.pt").is_file() or not (cache / f"{_MODEL}.safetensors").is_file():
        pytest.skip("preconverted UMA source/native checkpoints are required")
    repo = Path(__file__).resolve().parents[2]
    output = tmp_path / "uma-capacity.jsonl"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repo)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(  # noqa: S603 - launches the test-selected Python interpreter without a shell
        [
            sys.executable,
            "-m",
            "tools.capacity.run",
            "--models",
            _MODEL,
            "--atoms",
            "576",
            "--cache-dir",
            str(cache),
            "--upstream-python",
            f"uma={upstream_python}",
            "--device",
            "cuda:0",
            "--warmups",
            "0",
            "--samples",
            "1",
            "--min-elapsed-ms",
            "0",
            "--output",
            str(output),
        ],
        cwd=repo,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode in {0, 1}, completed.stderr
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert {(row["implementation"], row["mode"]) for row in rows} == {
        ("upstream", "EFS"),
        ("native", "EFS"),
        ("upstream", "training"),
        ("native", "training"),
    }
    assert all(row["status"] == "PASS" for row in rows), completed.stderr
    native_efs = next(
        row for row in rows if row["implementation"] == "native" and row["mode"] == "EFS"
    )
    assert native_efs["validation"]["status"] == "PASS"
    assert set(native_efs["validation"]["metrics"]) == {"energy", "forces", "stress"}
