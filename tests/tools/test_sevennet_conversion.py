# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused SevenNet converter mapping behavior."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cuequivariance as cue
import cuequivariance_torch as cuet
import pytest
import torch

from nvalchemi_models.models.sevennet import SevenNetModel
from nvalchemi_models.models.sevennet._cueq import SevenNetO3
from tools.conversion.sevennet import (
    _copy,
    _expand_atomic_calibration,
    _source_target,
    map_canonical_state,
    map_export,
    normalize_config,
)
from tools.converter import ExportBundle


class _LinearWeightModel(torch.nn.Module):
    """Provide one observable SevenNet self-interaction target weight."""

    def __init__(self) -> None:
        super().__init__()
        linear = torch.nn.Module()
        linear.register_parameter("weight", torch.nn.Parameter(torch.empty(3)))
        interaction = torch.nn.Module()
        interaction.add_module("self_interaction_2", linear)
        self.interactions = torch.nn.ModuleList([interaction])


_LINEAR_WEIGHT_NAME = "0_self_interaction_2.linear.weight"
_LINEAR_WEIGHT_PERMUTATION_NAME = "__nvalchemi_export__.linear_weight_permutation.0"


class _CalibrationOnlyModel(torch.nn.Module):
    """Provide one observable SevenNet energy calibration target."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(atomic_numbers=(1, 5))
        self.energy_head = torch.nn.Module()
        self.energy_head.scale = torch.nn.Parameter(torch.zeros(6))


_CALIBRATION_CONFIG = {
    "interaction_type": "nequip",
    "chemical_species": [1, 5],
    "radial_basis": {"bessel_basis_num": 8},
    "cutoff_function": {"cutoff_function_name": "poly_cut"},
    "num_convolution_layer": 1,
    "cutoff": 5.0,
    "channel": 4,
    "lmax": 1,
    "self_connection_type": "nequip",
}


def test_source_calibration_fields_build_the_native_configuration_vocabulary() -> None:
    config = normalize_config(
        {
            **_CALIBRATION_CONFIG,
            "scale": [1.5, 2.0],
            "shift": [0.25, -0.5],
            "train_scale": True,
            "train_shift": False,
        }
    )
    serialized = config.model_dump(mode="json")

    assert config.num_interactions == 1
    assert config.num_radial_basis == 8
    assert config.energy_scale == (1.5, 2.0)
    assert config.energy_scale_layout == "atomic_number"
    assert config.atomic_energy_bias == (0.25, -0.5)
    assert config.atomic_energy_bias_layout == "atomic_number"
    assert config.train_energy_scale is True
    assert config.train_atomic_energy_bias is False
    assert {
        "num_interactions",
        "num_radial_basis",
        "energy_scale",
        "energy_scale_layout",
        "atomic_energy_bias",
        "atomic_energy_bias_layout",
        "train_energy_scale",
        "train_atomic_energy_bias",
    } <= serialized.keys()
    assert (
        not {
            "num_convolution_layer",
            "num_bessel",
            "scale",
            "scale_layout",
            "shift",
            "shift_layout",
            "train_scale",
            "train_shift",
        }
        & serialized.keys()
    )


def test_converter_reshapes_flat_source_node_embedding_weight() -> None:
    source = torch.arange(12, dtype=torch.float32)
    destination = torch.empty((3, 4), dtype=torch.float32)

    converted = _copy(
        source,
        destination,
        name="node_embedding.weight",
        source_name="onehot_to_feature_x.linear.weight",
        source_state={},
    )

    assert _source_target("onehot_to_feature_x.linear.weight") == "node_embedding.weight"
    torch.testing.assert_close(converted, source.reshape(3, 4))


def test_converter_rejects_double_neural_weight_before_native_copy() -> None:
    source = torch.arange(12, dtype=torch.float64)
    destination = torch.empty((3, 4), dtype=torch.float32)

    with pytest.raises(ValueError, match="unsupported SevenNet source tensor.*float64"):
        _copy(
            source,
            destination,
            name="node_embedding.weight",
            source_name="onehot_to_feature_x.linear.weight",
            source_state={},
        )


@pytest.mark.parametrize(
    ("permutation", "expected"),
    [
        (torch.tensor([0, 1, 2]), torch.tensor([10.0, 20.0, 30.0])),
        (torch.tensor([2, 0, 1]), torch.tensor([20.0, 30.0, 10.0])),
    ],
    ids=("identity", "source-to-target-three-cycle"),
)
def test_converter_applies_exported_linear_weight_permutation(
    permutation: torch.Tensor, expected: torch.Tensor
) -> None:
    source = {
        _LINEAR_WEIGHT_NAME: torch.tensor([10.0, 20.0, 30.0]),
        _LINEAR_WEIGHT_PERMUTATION_NAME: permutation,
    }

    converted = map_canonical_state(source, _LinearWeightModel())

    torch.testing.assert_close(converted["interactions.0.self_interaction_2.weight"], expected)


@pytest.mark.parametrize(
    ("permutation", "message"),
    [
        (torch.tensor([0.0, 1.0, 2.0]), "integer dtype"),
        (torch.tensor([[0, 1, 2]]), "one-dimensional"),
        (torch.tensor([0, 1]), "length 2, expected 3"),
        (torch.tensor([0, 1, 3]), "outside its source weight"),
        (torch.tensor([0, 1, 1]), "not a bijection"),
    ],
    ids=("floating-point", "two-dimensional", "wrong-length", "out-of-range", "duplicate"),
)
def test_converter_rejects_malformed_linear_weight_permutation(
    permutation: torch.Tensor, message: str
) -> None:
    source = {
        _LINEAR_WEIGHT_NAME: torch.tensor([10.0, 20.0, 30.0]),
        _LINEAR_WEIGHT_PERMUTATION_NAME: permutation,
    }

    with pytest.raises(ValueError, match=message):
        map_canonical_state(source, _LinearWeightModel())


def test_converter_requires_linear_weight_permutation_correspondence() -> None:
    with pytest.raises(ValueError, match="missing required.*linear weight permutation"):
        map_canonical_state(
            {_LINEAR_WEIGHT_NAME: torch.tensor([10.0, 20.0, 30.0])},
            _LinearWeightModel(),
        )

    with pytest.raises(ValueError, match="has no corresponding source weight"):
        map_canonical_state(
            {_LINEAR_WEIGHT_PERMUTATION_NAME: torch.tensor([0, 1, 2])},
            _LinearWeightModel(),
        )


def test_converter_rejects_double_self_interaction_weight_with_permutation() -> None:
    source = {
        _LINEAR_WEIGHT_NAME: torch.tensor([10.0, 20.0, 30.0], dtype=torch.float64),
        _LINEAR_WEIGHT_PERMUTATION_NAME: torch.tensor([2, 0, 1]),
    }

    with pytest.raises(ValueError, match="unsupported SevenNet source tensor.*float64"):
        map_canonical_state(source, _LinearWeightModel())


def test_converter_accepts_lossless_float64_calibration_from_upstream_runtime() -> None:
    source = torch.tensor([1.73, -5.0627685], dtype=torch.float32).to(torch.float64)
    destination = torch.zeros(6, dtype=torch.float32)

    converted = _expand_atomic_calibration(
        source,
        destination,
        atomic_numbers=(1, 5),
    )

    assert converted.dtype == torch.float32
    torch.testing.assert_close(
        converted,
        torch.tensor([0.0, 1.73, 0.0, 0.0, 0.0, -5.0627685]),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "value",
    [1.0000000000000002, float("inf"), float("nan")],
    ids=("lossy", "infinite", "nan"),
)
def test_converter_rejects_nonrepresentable_or_nonfinite_float64_calibration(
    value: float,
) -> None:
    source = torch.tensor([value], dtype=torch.float64)
    destination = torch.zeros(1, dtype=torch.float32)

    with pytest.raises(ValueError, match="unsupported SevenNet calibration tensor.*float64"):
        _expand_atomic_calibration(source, destination, atomic_numbers=(1,))


def test_map_export_preserves_exactly_representable_upstream_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        SevenNetModel,
        "from_construction",
        classmethod(lambda cls, construction, **kwargs: _CalibrationOnlyModel()),
    )
    source_name = "rescale_atomic_energy.scale"
    source = torch.tensor([1.73, -5.0627685], dtype=torch.float32).to(torch.float64)
    result = map_export(
        ExportBundle(
            tensors={source_name: source},
            metadata={"family": "sevennet", "config": _CALIBRATION_CONFIG},
        ),
        {},
    )

    assert result.coverage.consumed_source == frozenset({source_name})
    assert result.coverage.mapped_target == frozenset({"energy_head.scale"})
    torch.testing.assert_close(
        result.state_dict["energy_head.scale"],
        torch.tensor([0.0, 1.73, 0.0, 0.0, 0.0, -5.0627685]),
        rtol=0,
        atol=0,
    )


def test_map_export_rejects_lossy_upstream_calibration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        SevenNetModel,
        "from_construction",
        classmethod(lambda cls, construction, **kwargs: _CalibrationOnlyModel()),
    )

    with pytest.raises(ValueError, match="unsupported SevenNet calibration tensor.*float64"):
        map_export(
            ExportBundle(
                tensors={
                    "rescale_atomic_energy.scale": torch.tensor(
                        [1.0000000000000002, 1.0], dtype=torch.float64
                    )
                },
                metadata={"family": "sevennet", "config": _CALIBRATION_CONFIG},
            ),
            {},
        )


def test_sevennet_worker_rejects_double_raw_state_before_official_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    e3nn = ModuleType("e3nn")
    e3nn.o3 = None
    monkeypatch.setitem(sys.modules, "e3nn", e3nn)
    worker_path = (
        Path(__file__).resolve().parents[2] / "tools/conversion/_sevennet_upstream_worker.py"
    )
    spec = importlib.util.spec_from_file_location("sevennet_upstream_worker_test", worker_path)
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    checkpoint = {
        "config": {},
        "model_state_dict": {
            "onehot_to_feature_x.linear.weight": torch.ones(2, dtype=torch.float64)
        },
    }
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: checkpoint)

    def unexpected_import(name: str) -> None:
        pytest.fail(f"unsupported dtype reached official SevenNet build: {name}")

    monkeypatch.setattr(worker, "importlib", SimpleNamespace(import_module=unexpected_import))
    with pytest.raises(
        ValueError, match="unsupported SevenNet floating-point source tensor.*float64"
    ):
        worker.export_source(
            tmp_path / "source.pt",
            tmp_path / "state",
            tmp_path / "metadata",
            schema_version=1,
        )


@pytest.mark.parametrize("num_modalities", [0, 2])
def test_exported_linear_weights_preserve_opposite_parity_feature_response(
    monkeypatch: pytest.MonkeyPatch, num_modalities: int
) -> None:
    # Supply the e3nn representation interface without adding an upstream
    # dependency to the native test environment.
    def source_irreps(value):
        return cue.Irreps(SevenNetO3, value)

    e3nn = ModuleType("e3nn")
    e3nn.o3 = SimpleNamespace(Irreps=source_irreps, Irrep=SevenNetO3)
    monkeypatch.setitem(sys.modules, "e3nn", e3nn)
    worker_path = (
        Path(__file__).resolve().parents[2] / "tools/conversion/_sevennet_upstream_worker.py"
    )
    spec = importlib.util.spec_from_file_location("sevennet_linear_export_test", worker_path)
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    features = source_irreps("2x0e+1x1o+1x1e")
    output_irreps = source_irreps("2x0o+2x0e+1x1o+1x1e")
    # These are the independently specified convolution channels in SevenNet
    # order. The opposite-parity scalar blocks discriminate raw CUE ordering.
    input_irreps = source_irreps("1x0o+3x0e+4x1o+2x1e")
    if num_modalities:
        input_irreps += source_irreps(f"{num_modalities}x0e")
    instructions = [
        SimpleNamespace(i_in=i, i_out=j, path_shape=(mul_in, mul_out))
        for i, (mul_in, irrep_in) in enumerate(input_irreps)
        for j, (mul_out, irrep_out) in enumerate(output_irreps)
        if irrep_in == irrep_out
    ]
    weight_numel = sum(math.prod(item.path_shape) for item in instructions)
    source_linear = SimpleNamespace(
        irreps_out=output_irreps,
        num_modalities=num_modalities,
        linear=SimpleNamespace(
            irreps_in=input_irreps,
            irreps_out=output_irreps,
            instructions=instructions,
            weight_numel=weight_numel,
        ),
    )
    permutation = worker._linear_weight_permutation(
        SimpleNamespace(get_submodule=lambda name: SimpleNamespace(irreps_out=features)),
        layer_index=1,
        source_linear=source_linear,
        config={"lmax": 1, "is_parity": True},
    )
    source_weight = torch.linspace(-1.0, 1.0, weight_numel)
    converted_weight = torch.empty_like(source_weight)
    converted_weight[permutation] = source_weight
    x = torch.linspace(-0.7, 1.2, 2 * input_irreps.dim).reshape(2, -1)
    expected = torch.zeros((2, output_irreps.dim))
    offset = 0
    for instruction in instructions:
        mul_in, irrep = input_irreps[instruction.i_in]
        mul_out, _ = output_irreps[instruction.i_out]
        count = mul_in * mul_out
        matrix = source_weight[offset : offset + count].reshape(mul_in, mul_out)
        block = x[:, input_irreps.slices()[instruction.i_in]].reshape(2, mul_in, irrep.dim)
        normalization = math.sqrt(sum(mul for mul, other in input_irreps if other == irrep))
        expected[:, output_irreps.slices()[instruction.i_out]] += (
            torch.einsum("nui,uv->nvi", block, matrix).reshape(2, -1) / normalization
        )
        offset += count
    linear = cuet.Linear(
        input_irreps,
        output_irreps,
        layout=cue.mul_ir,
        internal_weights=False,
        method="naive",
        use_fallback=True,
    )
    torch.testing.assert_close(linear(x, converted_weight.unsqueeze(0)), expected)
