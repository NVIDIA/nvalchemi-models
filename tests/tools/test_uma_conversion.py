# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic task and slot mapping for the UMA source converter."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

import tools.qualify_uma as uma_qualifier
from nvalchemi_models.models.uma import UMAConfig, UMAModel
from tools.conversion import _uma_upstream_worker
from tools.conversion._uma_source import (
    SUPPORTED_HEAD,
    SUPPORTED_MOE_HEAD_WRAPPER,
    SUPPORTED_SINGLE_HEAD_WRAPPER,
    source_conditioning_defaults,
    source_tasks_for_dataset,
    validate_source_architecture,
)
from tools.conversion._uma_source_metadata import (
    qualification_source_provenance,
    stress_supervised_tasks,
)
from tools.conversion.uma import (
    _derive_config,
    _energy_tasks,
    _source_name_to_native,
    _unused_readout_slots,
    map_source_state,
)


@pytest.mark.parametrize(
    ("degree", "shape", "dtype", "error"),
    [(degree, (2 * degree + 1,) * 2, torch.float64, None) for degree in range(5)]
    + [
        (3, (7, 7), torch.float32, "unexpected dtype"),
        (4, (7, 7), torch.float64, "unsupported source Wigner"),
        (5, (11, 11), torch.float64, "unsupported source Wigner"),
    ],
)
def test_degree_four_conversion_validates_source_wigner_auxiliaries(
    degree, shape, dtype, error
) -> None:
    config = UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=4,
        num_interactions=1,
        num_experts=2,
        lmax=4,
        mmax=2,
        num_radial_basis=2,
        radial_mlp_hidden_channels=(4,),
        self_atomic_energies=((0.0,) * 10,),
    )
    model = UMAModel(config, device="cpu")
    source = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if not name.startswith("energy_head.") and name != "backbone.dataset_embedding.weight"
    }
    source["backbone.dataset_embedding.dataset_emb_dict.default.weight"] = (
        model.backbone.dataset_embedding.weight.detach()
    )
    auxiliary = f"backbone.Jd_{degree}"
    source[auxiliary] = torch.eye(*shape, dtype=dtype)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            map_source_state(source, model, conditioning_slots=("default",), lmax=4)
    else:
        mapped = map_source_state(source, model, conditioning_slots=("default",), lmax=4)
        assert mapped.discarded_auxiliary == {auxiliary}
        assert mapped.consumed_source == source.keys()
        assert mapped.state.keys() == model.state_dict().keys()


def _task(name: str, *, mean: float, rmsd: float) -> dict[str, object]:
    return {
        "name": f"{name}_energy",
        "property": "energy",
        "level": "system",
        "datasets": [name],
        "normalizer": {"mean": mean, "rmsd": rmsd},
    }


def test_converter_and_reference_select_system_energy_among_task_levels() -> None:
    atom_energy = {
        "name": "osc_atom_energy",
        "property": "energy",
        "level": "atom",
        "datasets": ["osc"],
    }
    system_energy = {
        "name": "osc_system_energy",
        "property": "energy",
        "level": "system",
        "datasets": ["osc"],
    }
    tasks = [atom_energy, system_energy]
    mappings = {"osc": "osc"}

    public_tasks, converter_tasks = _energy_tasks(
        tasks,
        config={},
        backbone_mapping=mappings,
        head_mapping=mappings,
    )
    reference_tasks = source_tasks_for_dataset(tasks, "osc", properties=("energy",))

    assert public_tasks == ("osc",)
    assert converter_tasks["osc"] is system_energy
    assert reference_tasks["energy"] is system_energy


def test_shared_conversion_provenance_recovers_driver_identity_and_source_stress_tasks() -> None:
    source_sha256 = "a" * 64
    source_metadata = {
        "schema_version": 1,
        "source_model_class": "FixtureCheckpoint",
        "config": {"public_tasks": ["omol", "omat"]},
        "tasks": [
            _task("omol", mean=0.0, rmsd=1.0),
            _task("omat", mean=0.0, rmsd=1.0),
            {
                "name": "omat_stress",
                "property": "stress",
                "level": "system",
                "datasets": ["omat"],
            },
            {
                "name": "omol_atomic_stress",
                "property": "stress",
                "level": "atom",
                "datasets": ["omol"],
            },
        ],
    }
    provenance = {
        "conversion": {
            "source": {"path": "/verified/source.pt", "sha256": source_sha256},
            "export": {
                "schema_version": 1,
                "source_model_class": "FixtureCheckpoint",
                "metadata": source_metadata,
            },
        }
    }

    identity = qualification_source_provenance(provenance)
    stress_tasks = stress_supervised_tasks(provenance, public_tasks=("omol", "omat"))

    assert identity == {
        "source_sha256": source_sha256,
        "source_model_class": "FixtureCheckpoint",
        "export_schema_version": 1,
    }
    assert stress_tasks == ("omat",)


def test_uma_identity_requires_current_conversion_record_and_ignores_top_level_tasks() -> None:
    assert (
        qualification_source_provenance(
            {"source_sha256": "a" * 64, "source_model_class": "FixtureWithoutConversionRecord"}
        )
        == {}
    )

    provenance = {
        "stress_supervised_tasks": ["omat"],
        "conversion": {"export": {"metadata": {"tasks": []}}},
    }
    assert stress_supervised_tasks(provenance, public_tasks=("omol", "omat")) == ()


def test_uma_reference_fixture_keeps_edge_indices_in_two_by_edges_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    edge_index = torch.tensor(((0, 1), (1, 0)), dtype=torch.int32)
    shifts = torch.tensor(((1, 0, 0), (-1, 0, 0)), dtype=torch.int32)
    monkeypatch.setattr(
        uma_qualifier,
        "_build_fixed_graph",
        lambda _system, _cutoff: {"edge_index": edge_index, "shifts": shifts},
    )
    system = {
        "atomic_numbers": torch.tensor((1, 1), dtype=torch.int32),
        "positions": torch.zeros((2, 3), dtype=torch.float32),
        "cell": torch.eye(3, dtype=torch.float32),
        "pbc": torch.ones(3, dtype=torch.bool),
    }

    fixture, native = uma_qualifier._to_fixture_json(
        {"h2o": system, "alpha_quartz_9": system},
        5.0,
        SimpleNamespace(task_names=("omol", "omat"), cutoff=5.0),
        ("omat",),
    )

    assert fixture["task_names"] == ["omol", "omat"]
    assert "public_tasks" not in fixture
    assert fixture["graphs"]["alpha_quartz_9"]["native_edge_index"] == edge_index.tolist()
    assert fixture["graphs"]["alpha_quartz_9"]["source_edge_index"] == edge_index.flip(0).tolist()
    assert (
        fixture["finite_difference_graphs"]["alpha_quartz_9"]["xx_plus"]["source_edge_index"]
        == edge_index.flip(0).tolist()
    )
    assert native["alpha_quartz_9"]["edge_index"].shape == (2, 2)


def test_converter_uses_dynamic_public_tasks_and_separate_alias_maps() -> None:
    backbone_mapping = {
        "alpha": "alpha",
        "alpha_subset": "alpha",
        "beta": "beta",
    }
    head_mapping = {
        "alpha": "alpha",
        "alpha_subset": "alpha",
        "beta": "beta",
    }
    exported = {
        "schema_version": 1,
        "family": "uma",
        "source_model_class": "MLIPInferenceCheckpoint",
        "source_sha256": "test-fixture-sha256",
        "dataset_mapping": backbone_mapping,
        "head_dataset_mapping": head_mapping,
        "config": {
            "backbone": {
                "model": _uma_upstream_worker._SUPPORTED_BACKBONE,
                "max_num_elements": 10,
                "sphere_channels": 4,
                "hidden_channels": 4,
                "num_layers": 1,
                "num_experts": 2,
                "lmax": 0,
                "mmax": 0,
                "num_distance_basis": 2,
                "cutoff": 6.0,
                "edge_channels": 4,
                "dataset_mapping": backbone_mapping,
                "moe_dropout": 0.05,
                "composition_dropout": 0.1,
            },
            "heads": {
                "energyandforcehead": {
                    "module": SUPPORTED_MOE_HEAD_WRAPPER,
                    "head_cls": SUPPORTED_HEAD,
                    "dataset_mapping": head_mapping,
                },
            },
        },
        "tasks": [
            _task("alpha", mean=0.25, rmsd=1.5),
            _task("alpha_subset", mean=-0.5, rmsd=2.0),
            _task("beta", mean=1.0, rmsd=0.75),
        ],
    }
    tensors = {
        "backbone.sphere_embedding.weight": torch.empty((10, 4), dtype=torch.float32),
        "backbone.charge_embedding.rand_emb.weight": torch.empty((201, 4)),
        "backbone.spin_embedding.rand_emb.weight": torch.empty((101, 4)),
        "output_heads.energyandforcehead.head.energy_block.0.weights": torch.empty((3, 4, 4)),
    }

    config, provenance = _derive_config(exported, tensors)

    assert config.task_names == ("alpha", "alpha_subset", "beta")
    assert config.conditioning_slots == ("alpha", "alpha_subset", "beta")
    assert config.public_to_conditioning == (0, 0, 2)
    assert config.readout_slots == ("alpha", "beta", "__unused_readout_row_2__")
    assert config.public_to_readout == (0, 0, 1)
    assert config.system_energy_offset == (0.25, -0.5, 1.0)
    assert config.energy_scale == (1.5, 2.0, 0.75)
    assert config.self_atomic_energies == ((0.0,) * 10,) * 3
    assert provenance["source_sha256"] == "test-fixture-sha256"

    tensors["backbone.sphere_embedding.weight"] = torch.empty((10, 4), dtype=torch.float64)
    with pytest.raises(ValueError, match="source weight .* must use float32"):
        _derive_config(exported, tensors)


def test_converter_discovers_osc_and_checkpoint_stress_tasks() -> None:
    exported = {
        "schema_version": 1,
        "family": "uma",
        "source_sha256": "synthetic-osc",
        "dataset_mapping": {"osc": "osc"},
        "head_dataset_mapping": {"osc": "osc"},
        "config": {
            "backbone": {
                "model": _uma_upstream_worker._SUPPORTED_BACKBONE,
                "max_num_elements": 10,
                "sphere_channels": 4,
                "hidden_channels": 4,
                "num_layers": 1,
                "num_experts": 2,
                "lmax": 0,
                "mmax": 0,
                "num_distance_basis": 2,
                "cutoff": 6.0,
                "edge_channels": 4,
                "dataset_mapping": {"osc": "osc"},
            },
            "heads": {
                "energyandforcehead": {
                    "module": SUPPORTED_MOE_HEAD_WRAPPER,
                    "head_cls": SUPPORTED_HEAD,
                    "dataset_mapping": {"osc": "osc"},
                },
            },
        },
        "tasks": [
            _task("osc", mean=0.0, rmsd=1.0),
            {
                "name": "osc_stress",
                "property": "stress",
                "level": "system",
                "datasets": ["osc"],
            },
        ],
    }
    tensors = {
        "backbone.sphere_embedding.weight": torch.empty((10, 4)),
        "backbone.charge_embedding.rand_emb.weight": torch.empty((201, 4)),
        "backbone.spin_embedding.rand_emb.weight": torch.empty((101, 4)),
        "output_heads.energyandforcehead.head.energy_block.0.weights": torch.empty((1, 4, 4)),
    }

    config, provenance = _derive_config(exported, tensors)

    assert config.task_names == ("osc",)
    assert provenance["stress_supervised_tasks"] == ["osc"]


def test_source_class_paths_validate_before_exact_in_memory_translation() -> None:
    config = {
        "backbone": {"model": _uma_upstream_worker._SUPPORTED_BACKBONE},
        "heads": {
            "energyandforcehead": {
                "module": "fairchem.core.models.puma.escn_moe.DatasetSpecificSingleHeadWrapper",
                "head_cls": "fairchem.core.models.puma.escn_md.MLP_EFS_Head",
            }
        },
    }

    assert validate_source_architecture(config) == {
        "heads": {
            "energyandforcehead": {
                "module": SUPPORTED_SINGLE_HEAD_WRAPPER,
                "head_cls": SUPPORTED_HEAD,
            }
        }
    }
    config["heads"]["energyandforcehead"]["module"] = SUPPORTED_SINGLE_HEAD_WRAPPER
    config["heads"]["energyandforcehead"]["head_cls"] = SUPPORTED_HEAD
    assert validate_source_architecture(config) == {}

    for field, path in (
        ("module", "fairchem.core.models.puma.escn_moe.UnknownWrapper"),
        ("head_cls", "fairchem.core.models.puma.escn_md.UnknownHead"),
    ):
        rejected = json.loads(json.dumps(config))
        rejected["heads"]["energyandforcehead"][field] = path
        with pytest.raises(ValueError, match="unsupported UMA energy-head"):
            validate_source_architecture(rejected)


@pytest.mark.parametrize(
    ("wrapper", "source_weight_name", "source_weight_shape"),
    (
        (
            SUPPORTED_MOE_HEAD_WRAPPER,
            "output_heads.energyandforcehead.head.energy_block.0.weight",
            (4, 4),
        ),
        (
            SUPPORTED_SINGLE_HEAD_WRAPPER,
            "output_heads.energyandforcehead.head.energy_block.0.weights",
            (3, 4, 4),
        ),
    ),
)
def test_converter_rejects_energy_head_layout_mismatched_with_wrapper(
    wrapper: str, source_weight_name: str, source_weight_shape: tuple[int, ...]
) -> None:
    mapping = {"alpha": "alpha", "beta": "beta", "gamma": "gamma"}
    exported = {
        "schema_version": 1,
        "family": "uma",
        "source_sha256": "synthetic-layout-mismatch",
        "dataset_mapping": mapping,
        "head_dataset_mapping": mapping,
        "config": {
            "backbone": {
                "model": _uma_upstream_worker._SUPPORTED_BACKBONE,
                "max_num_elements": 10,
                "sphere_channels": 4,
                "hidden_channels": 4,
                "num_layers": 1,
                "num_experts": 2,
                "lmax": 0,
                "mmax": 0,
                "num_distance_basis": 2,
                "cutoff": 6.0,
                "edge_channels": 4,
                "dataset_mapping": mapping,
            },
            "heads": {
                "energyandforcehead": {
                    "module": wrapper,
                    "head_cls": SUPPORTED_HEAD,
                    "dataset_mapping": mapping,
                },
            },
        },
        "tasks": [_task(name, mean=0.0, rmsd=1.0) for name in mapping],
    }
    tensors = {
        "backbone.sphere_embedding.weight": torch.empty((10, 4)),
        "backbone.charge_embedding.rand_emb.weight": torch.empty((201, 4)),
        "backbone.spin_embedding.rand_emb.weight": torch.empty((101, 4)),
        source_weight_name: torch.empty(source_weight_shape),
    }

    with pytest.raises(ValueError, match="wrapper requires|wrapper and tensor layout"):
        _derive_config(exported, tensors)


@pytest.mark.parametrize(
    ("source_channels", "native_channels"),
    ((None, ()), ([], ()), ([0, 1, 2], (0, 1, 2))),
)
def test_source_charge_configuration_defaults_and_supported_modes(
    source_channels: list[int] | None, native_channels: tuple[int, ...]
) -> None:
    backbone = {} if source_channels is None else {"charge_balanced_channels": source_channels}
    assert source_conditioning_defaults(backbone) == (False, native_channels)


def test_shared_single_head_config_uses_one_readout_slot_for_all_tasks() -> None:
    mapping = {"alpha": "alpha", "beta": "beta"}
    exported = {
        "schema_version": 1,
        "family": "uma",
        "source_sha256": "synthetic-shared-head",
        "dataset_mapping": mapping,
        "head_dataset_mapping": mapping,
        "config": {
            "backbone": {
                "model": _uma_upstream_worker._SUPPORTED_BACKBONE,
                "max_num_elements": 10,
                "sphere_channels": 4,
                "hidden_channels": 4,
                "num_layers": 1,
                "num_experts": 2,
                "lmax": 0,
                "mmax": 0,
                "num_distance_basis": 2,
                "cutoff": 6.0,
                "edge_channels": 4,
                "dataset_mapping": mapping,
            },
            "heads": {
                "energyandforcehead": {
                    "module": SUPPORTED_SINGLE_HEAD_WRAPPER,
                    "head_cls": SUPPORTED_HEAD,
                    "dataset_mapping": mapping,
                },
            },
        },
        "tasks": [_task(name, mean=0.0, rmsd=1.0) for name in mapping],
    }
    tensors = {
        "backbone.sphere_embedding.weight": torch.empty((10, 4)),
        "backbone.charge_embedding.rand_emb.weight": torch.empty((201, 4)),
        "backbone.spin_embedding.rand_emb.weight": torch.empty((101, 4)),
        "output_heads.energyandforcehead.head.energy_block.0.weight": torch.empty((4, 4)),
    }

    config, provenance = _derive_config(exported, tensors)

    assert config.readout_slots == ("__shared_readout__",)
    assert config.public_to_readout == (0, 0)
    assert provenance["shared_energy_head"] is True


def test_shared_single_head_preserves_parameter_tying_and_freezes_default_embedding() -> None:
    config = UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=4,
        num_interactions=1,
        num_experts=2,
        lmax=0,
        mmax=0,
        num_radial_basis=2,
        radial_mlp_hidden_channels=(4,),
        task_names=("alpha", "beta"),
        conditioning_slots=("alpha", "beta"),
        public_to_conditioning=(0, 1),
        readout_slots=("__shared_readout__",),
        public_to_readout=(0, 0),
        self_atomic_energies=((0.0,) * 10, (0.0,) * 10),
    )
    model = UMAModel(config, device="cpu")
    source: dict[str, torch.Tensor] = {}
    expected_shared: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("energy_head."):
            continue
        if name == "backbone.dataset_embedding.weight":
            for index, slot in enumerate(config.conditioning_slots):
                source[f"backbone.dataset_embedding.dataset_emb_dict.{slot}.weight"] = tensor[
                    index : index + 1
                ]
            continue
        if name.startswith("energy_readout."):
            source_name = f"output_heads.energyandforcehead.head.{name[len('energy_readout.') :]}"
            if tensor.ndim == 3:
                expected_shared[source_name] = tensor[0].clone()
                source[source_name] = tensor[0].clone()
            elif tensor.ndim == 2:
                expected_shared[source_name] = tensor[0].clone()
                source[source_name] = tensor[0].clone()
            else:
                source[source_name] = tensor
            continue
        source[name] = tensor

    mapped = map_source_state(
        source,
        model,
        conditioning_slots=config.conditioning_slots,
        lmax=config.lmax,
        dataset_emb_grad=False,
    )

    assert model.backbone.dataset_embedding.weight.requires_grad is False
    for source_name, source_value in expected_shared.items():
        native_name = _source_name_to_native(source_name)
        actual = mapped.state[native_name]
        assert actual.shape[0] == 1
        assert torch.equal(actual[0], source_value)
        assert (
            actual.untyped_storage().data_ptr() == source[source_name].untyped_storage().data_ptr()
        )

    model.load_state_dict(mapped.state)
    for source_name in expected_shared:
        native_name = _source_name_to_native(source_name)
        assert (
            model.state_dict()[native_name].untyped_storage().data_ptr()
            != source[source_name].untyped_storage().data_ptr()
        )


def test_expanded_readout_rows_are_independent_after_checkpoint_roundtrip(
    tmp_path,
) -> None:
    config = UMAConfig(
        element_table_size=10,
        sphere_channels=4,
        hidden_channels=4,
        num_interactions=1,
        num_experts=2,
        lmax=0,
        mmax=0,
        num_radial_basis=2,
        radial_mlp_hidden_channels=(4,),
        task_names=("alpha", "beta"),
        conditioning_slots=("alpha", "beta"),
        public_to_conditioning=(0, 1),
        readout_slots=("alpha", "beta"),
        public_to_readout=(0, 1),
        self_atomic_energies=((0.0,) * 10, (0.0,) * 10),
    )
    model = UMAModel(config, device="cpu")
    source: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("energy_head."):
            continue
        if name == "backbone.dataset_embedding.weight":
            for index, slot in enumerate(config.conditioning_slots):
                source[f"backbone.dataset_embedding.dataset_emb_dict.{slot}.weight"] = tensor[
                    index : index + 1
                ].clone()
            continue
        if name.startswith("energy_readout."):
            source_name = f"output_heads.energyandforcehead.head.{name[len('energy_readout.') :]}"
            if tensor.ndim in (2, 3):
                source_name = f"{source_name[: -len('.weight')]}.weights"
                source[source_name] = tensor[0].clone()
            else:
                source[source_name] = tensor.clone()
            continue
        source[name] = tensor.clone()

    native_name = "energy_readout.energy_block.0.weight"
    source_name = "output_heads.energyandforcehead.head.energy_block.0.weights"
    source_before = source[source_name].clone()
    mapped = map_source_state(
        source,
        model,
        conditioning_slots=config.conditioning_slots,
        lmax=config.lmax,
    )
    expanded = mapped.state[native_name]
    assert expanded.shape[0] == 2
    assert expanded.stride(0) == 0
    assert expanded.untyped_storage().data_ptr() == source[source_name].untyped_storage().data_ptr()

    model.load_state_dict(mapped.state)
    loaded_rows = model.state_dict()[native_name].clone()
    assert (
        model.state_dict()[native_name].untyped_storage().data_ptr()
        != expanded.untyped_storage().data_ptr()
    )
    checkpoint = tmp_path / "expanded-readout.safetensors"
    model.save_checkpoint(checkpoint)
    saved_payload = checkpoint.read_bytes()
    restored = UMAModel.from_checkpoint(checkpoint, device="cpu")
    restored_rows = restored.state_dict()[native_name].clone()
    assert restored_rows.shape[0] == 2

    with torch.no_grad():
        dict(restored.named_parameters())[native_name][0].add_(1.0)

    after_mutation = restored.state_dict()[native_name]
    torch.testing.assert_close(after_mutation[1], restored_rows[1])
    torch.testing.assert_close(model.state_dict()[native_name], loaded_rows)
    torch.testing.assert_close(source[source_name], source_before)
    assert checkpoint.read_bytes() == saved_payload


def test_unused_readout_slot_labels_avoid_source_name_collisions() -> None:
    assert _unused_readout_slots(("alpha", "__unused_readout_row_2__"), 3) == (
        "alpha",
        "__unused_readout_row_2__",
        "__unused_readout_row_2___",
    )


def test_converter_maps_source_output_head_to_native_energy_readout() -> None:
    assert (
        _source_name_to_native("output_heads.energyandforcehead.head.energy_block.0.weights")
        == "energy_readout.energy_block.0.weight"
    )
    assert (
        _source_name_to_native("output_heads.energyandforcehead.head.energy_block.4.bias")
        == "energy_readout.energy_block.4.bias"
    )


def test_export_accepts_explicit_supported_charge_channels(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"trusted fixture checkpoint")
    state_output = tmp_path / "export" / "state.safetensors"
    metadata_output = tmp_path / "export" / "metadata.json"
    config = {
        "backbone": {
            "model": _uma_upstream_worker._SUPPORTED_BACKBONE,
            "ff_type": "spectral",
            "act_type": "gate",
            "chg_spin_emb_type": "rand_emb",
            "cs_emb_grad": True,
            "dataset_emb_grad": True,
            "use_dataset_embedding": True,
            "use_composition_embedding": True,
            "use_quaternion_wigner": True,
            "charge_balanced_channels": [0, 1, 2],
            "dataset_mapping": {"omol": "omol"},
        },
        "heads": {
            "energyandforcehead": {
                "module": _uma_upstream_worker._SUPPORTED_HEAD_WRAPPER,
                "head_cls": _uma_upstream_worker._SUPPORTED_HEAD,
                "dataset_mapping": {"omol": "omol"},
            }
        },
    }
    checkpoint = SimpleNamespace(
        model_config=config,
        ema_state_dict={"module.weight": torch.ones(1)},
        tasks_config=[_task("omol", mean=0.0, rmsd=1.0)],
    )
    monkeypatch.setattr(_uma_upstream_worker.torch, "load", lambda *args, **kwargs: checkpoint)

    _uma_upstream_worker.export(source, state_output, metadata_output, schema_version=1)

    metadata = json.loads(metadata_output.read_text(encoding="utf-8"))
    assert state_output.is_file()
    assert metadata["source_sha256"] == _uma_upstream_worker._sha256(source)
    assert metadata["config"]["backbone"]["charge_balanced_channels"] == [0, 1, 2]
    assert metadata["dataset_mapping"] == {"omol": "omol"}


@pytest.mark.parametrize(
    ("model_id", "checkpoint_model_id", "charge_balanced_channels", "message"),
    (
        (
            None,
            None,
            [0, 1, 2, 3],
            "charge_balanced_channels",
        ),
        ("UMA-S-1.2", None, [0, 1, 2], "composition routing must normalize by the number of atoms"),
        (None, "UMA-S-1.2", [0, 1, 2], "composition routing must normalize by the number of atoms"),
    ),
)
def test_export_rejects_unsupported_channels_and_model_id_before_writing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    model_id: str | None,
    checkpoint_model_id: str | None,
    charge_balanced_channels: list[int] | None,
    message: str,
) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"trusted fixture checkpoint")
    state_output = tmp_path / "export" / "state.safetensors"
    metadata_output = tmp_path / "export" / "metadata.json"
    backbone = {
        "model": _uma_upstream_worker._SUPPORTED_BACKBONE,
        "ff_type": "spectral",
        "act_type": "gate",
        "chg_spin_emb_type": "rand_emb",
        "cs_emb_grad": True,
        "dataset_emb_grad": True,
        "use_dataset_embedding": True,
        "use_composition_embedding": True,
        "use_quaternion_wigner": True,
        "dataset_mapping": {"omol": "omol"},
    }
    if charge_balanced_channels is not None:
        backbone["charge_balanced_channels"] = charge_balanced_channels
    config = {
        "backbone": backbone,
        "heads": {
            "energyandforcehead": {
                "module": _uma_upstream_worker._SUPPORTED_HEAD_WRAPPER,
                "head_cls": _uma_upstream_worker._SUPPORTED_HEAD,
                "dataset_mapping": {"omol": "omol"},
            }
        },
    }
    if model_id is not None:
        config["model_id"] = model_id
    checkpoint_values = {
        "model_config": config,
        "ema_state_dict": {"unused": torch.ones(1)},
        "tasks_config": [],
    }
    if checkpoint_model_id is not None:
        checkpoint_values["model_id"] = checkpoint_model_id
    checkpoint = SimpleNamespace(**checkpoint_values)
    monkeypatch.setattr(_uma_upstream_worker.torch, "load", lambda *args, **kwargs: checkpoint)
    monkeypatch.setattr(
        _uma_upstream_worker,
        "save_file",
        lambda *args, **kwargs: pytest.fail("unsupported source reached tensor export"),
    )

    with pytest.raises(ValueError, match=message):
        _uma_upstream_worker.export(source, state_output, metadata_output, schema_version=1)

    assert not state_output.exists()
    assert not metadata_output.exists()


@pytest.mark.parametrize("channels", ("omitted", None, [], [0, 1, 2]))
def test_export_resolves_dataset_list_defaults_and_charge_modes(channels: object) -> None:
    backbone = {
        "model": _uma_upstream_worker._SUPPORTED_BACKBONE,
        "ff_type": "spectral",
        "act_type": "gate",
        "chg_spin_emb_type": "rand_emb",
        "cs_emb_grad": True,
        "use_dataset_embedding": True,
        "use_composition_embedding": True,
        "dataset_list": ["omol", "osc"],
    }
    if channels != "omitted":
        backbone["charge_balanced_channels"] = channels
    config = {
        "backbone": backbone,
        "heads": {
            "energyandforcehead": {
                "module": _uma_upstream_worker._SUPPORTED_SINGLE_HEAD_WRAPPER,
                "head_cls": _uma_upstream_worker._SUPPORTED_HEAD,
                "dataset_names": ["omol", "osc"],
            }
        },
    }

    backbone_mapping, head_mapping = _uma_upstream_worker._validate_supported_architecture(config)

    assert backbone_mapping == {"omol": "omol", "osc": "osc"}
    assert head_mapping == backbone_mapping
    assert source_conditioning_defaults(backbone) == (
        False,
        () if channels in ("omitted", None, []) else (0, 1, 2),
    )
