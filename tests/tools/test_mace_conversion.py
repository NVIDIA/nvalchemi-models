# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Public MACE export mapping coverage for equivariant basis metadata."""

from __future__ import annotations

import importlib.util
import json
import sys
import textwrap
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from nvalchemi_models.models.mace import MACEConfig, MACEModel
from tools.conversion import get_recipe
from tools.conversion import mace as conversion
from tools.conversion.recipes import _identity
from tools.converter import ExportBundle
from tools.converter._process import run_upstream


class _Contraction(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros((1, 4, 1)))


class _Product(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.symmetric_contractions = _Contraction()


class _NativeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.products = nn.ModuleList([_Product()])


class _NativeRadialModel(_NativeModel):
    def __init__(self) -> None:
        super().__init__()
        self.radial_embedding = nn.Module()
        self.radial_embedding.basis = nn.Module()
        self.radial_embedding.basis.register_buffer("cutoff", torch.tensor(6.0))
        self.radial_embedding.basis.register_buffer("frequencies", torch.tensor([0.1, 0.2]))
        self.radial_embedding.basis.register_buffer("prefactor", torch.tensor(1.0))
        self.radial_embedding.cutoff = nn.Module()
        self.radial_embedding.cutoff.register_buffer("cutoff", torch.tensor(6.0))
        self.radial_embedding.cutoff.register_buffer("order", torch.tensor(5, dtype=torch.int32))
        self.radial_embedding.transform = nn.Module()
        self.radial_embedding.transform.register_buffer("a", torch.tensor(1.0))
        self.radial_embedding.transform.register_buffer("p", torch.tensor(4.0))
        self.radial_embedding.transform.register_buffer("q", torch.tensor(0.8))
        self.radial_embedding.transform.register_buffer(
            "covalent_radii", torch.tensor([0.0, 0.0, 0.0])
        )

        self.pair_repulsion_fn = nn.Module()
        self.pair_repulsion_fn.register_buffer("c", torch.tensor([0.2, 0.5, 0.3, 0.03]))
        self.pair_repulsion_fn.register_buffer("a_exp", torch.tensor(0.3))
        self.pair_repulsion_fn.register_buffer("a_prefactor", torch.tensor(0.4543))
        self.pair_repulsion_fn.envelope = nn.Module()
        self.pair_repulsion_fn.envelope.register_buffer("p", torch.tensor(5, dtype=torch.int32))
        self.pair_repulsion_fn.envelope.register_buffer(
            "covalent_radii", torch.tensor([0.0, 0.0, 0.0])
        )


class _NativeBoundaryModel(_NativeModel):
    def __init__(self) -> None:
        super().__init__()
        self.products[0].symmetric_contractions.weight = nn.Parameter(torch.zeros((1, 2, 1)))
        self.pair_repulsion_fn = nn.Module()
        self.pair_repulsion_fn.envelope = nn.Module()
        self.pair_repulsion_fn.envelope.register_buffer("p", torch.tensor(5, dtype=torch.int32))


class _UpstreamMaceModel(nn.Module):
    __module__ = "mace.fake"

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.register_buffer("r_max", torch.tensor(6.0, dtype=weight.dtype))
        self.register_buffer("atomic_numbers", torch.tensor([1, 8], dtype=torch.int64))
        self.atomic_energies_fn = nn.Module()
        self.atomic_energies_fn.register_buffer(
            "atomic_energies", torch.tensor([1.00000007, -2.00000007], dtype=weight.dtype)
        )


class _UpstreamBoundaryMaceModel(nn.Module):
    __module__ = "mace.fake"

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("r_max", torch.tensor(6.0, dtype=torch.float64))
        self.pair_repulsion_fn = nn.Module()
        self.pair_repulsion_fn.register_buffer("p", torch.tensor(5, dtype=torch.int64))
        product = nn.Module()
        product.symmetric_contractions = nn.Module()
        contraction = nn.Module()
        contraction.register_buffer("weights_max", torch.zeros((1, 2, 1), dtype=torch.float64))
        contraction.register_buffer("weights_max_zeroed", torch.tensor(True, dtype=torch.bool))
        contraction.weights = nn.ParameterList(
            [nn.Parameter(torch.tensor([[[3.0], [4.0]]], dtype=torch.float64))]
        )
        product.symmetric_contractions.contractions = nn.ModuleList([contraction])
        self.products = nn.ModuleList([product])


@pytest.fixture
def mace_worker(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the isolated worker with upstream-only imports stubbed for CPU tests."""
    e3nn = ModuleType("e3nn")
    e3nn.__path__ = []
    e3nn.o3 = ModuleType("e3nn.o3")
    monkeypatch.setitem(sys.modules, "e3nn", e3nn)

    modules: dict[str, ModuleType] = {}
    for name in (
        "mace",
        "mace.cli",
        "mace.cli.convert_e3nn_cueq",
        "mace.tools",
        "mace.tools.cg",
        "mace.tools.scripts_utils",
    ):
        module = ModuleType(name)
        if name in {"mace", "mace.cli", "mace.tools"}:
            module.__path__ = []
        modules[name] = module
        monkeypatch.setitem(sys.modules, name, module)
    modules["mace.cli.convert_e3nn_cueq"].get_kmax_pairs = lambda *args, **kwargs: ()
    modules["mace.tools.cg"].O3_e3nn = object()
    modules["mace.tools.scripts_utils"].extract_config_mace_model = lambda model: {}

    worker_path = Path(__file__).resolve().parents[2] / "tools/conversion/_mace_upstream_worker.py"
    monkeypatch.syspath_prepend(str(worker_path.parent))
    spec = importlib.util.spec_from_file_location("mace_upstream_worker_test", worker_path)
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, worker)
    spec.loader.exec_module(worker)
    return worker


def test_e2e_worker_loads_upstream_mace_without_exposing_maintained_directory(
    tmp_path: Path,
) -> None:
    upstream_site = tmp_path / "upstream"
    mace_package = upstream_site / "mace"
    mace_package.mkdir(parents=True)
    (mace_package / "__init__.py").write_text("", encoding="utf-8")
    (mace_package / "calculators.py").write_text(
        textwrap.dedent(
            """
            import importlib.util

            if importlib.util.find_spec("nvalchemi_models") is not None:
                raise RuntimeError("Models leaked into the isolated upstream worker")

            def mace_mp(*, model, device, default_dtype):
                return {"model": model, "device": device, "default_dtype": default_dtype}
            """
        ).lstrip(),
        encoding="utf-8",
    )
    ase_package = upstream_site / "ase"
    ase_package.mkdir()
    (ase_package / "__init__.py").write_text(
        textwrap.dedent(
            """
            class Atoms:
                def __init__(self, *, numbers, positions, cell, pbc):
                    self.numbers = numbers
                    self.calc = None

                def get_potential_energy(self):
                    assert self.calc is not None
                    return float(len(self.numbers))

                def get_forces(self):
                    return [[0.0, 0.0, 0.0] for _ in self.numbers]

                def get_stress(self, *, voigt):
                    return [[0.0, 0.0, 0.0] for _ in range(3)]
            """
        ).lstrip(),
        encoding="utf-8",
    )
    distribution = upstream_site / "mace_torch-0.1.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: mace-torch\nVersion: 0.1.0\n", encoding="utf-8"
    )

    worker_path = Path(__file__).resolve().parents[2] / "tools/_e2e_upstream_worker.py"
    launcher = tmp_path / "isolated-python"
    launcher.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import importlib.util
            from pathlib import Path
            import runpy
            import sys

            model_spec = importlib.util.find_spec("nvalchemi_models")
            model_roots = []
            if model_spec is not None and model_spec.origin not in (None, "built-in", "frozen"):
                model_roots.append(Path(model_spec.origin).resolve().parent.parent)
            if model_spec is not None and model_spec.submodule_search_locations is not None:
                model_roots.extend(Path(path).resolve().parent for path in model_spec.submodule_search_locations)
            sys.path[:] = [
                path for path in sys.path
                if Path(path or ".").resolve() not in model_roots
            ]
            if importlib.util.find_spec("nvalchemi_models") is not None:
                raise RuntimeError("could not isolate the upstream environment from Models")
            sys.path.insert(0, {str(upstream_site)!r})
            bootstrap, *arguments = sys.argv[1:]
            sys.argv[:] = [bootstrap, *arguments]
            runpy.run_path(bootstrap, run_name="__main__")
            """
        ),
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    checkpoint = tmp_path / "checkpoint.model"
    checkpoint.write_bytes(b"fake upstream checkpoint")
    output_dir = tmp_path / "output"

    run_upstream(
        launcher,
        entry=f"{worker_path}:extract",
        job={
            "source": str(checkpoint),
            "output_dir": str(output_dir),
            "options": {
                "family": "mace",
                "device": "cpu",
                "task": None,
                "output_name": "result.json",
            },
        },
        work_dir=tmp_path / "work",
    )

    result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    assert result["outputs"]["energy"] == [9.0, 6.0]
    assert len(result["outputs"]["forces"]) == 15
    assert len(result["outputs"]["stress"]) == 2
    assert result["versions"]["mace-torch"] == "0.1.0"


def _export_tensors() -> dict[str, torch.Tensor]:
    tensors = {
        "products.0.symmetric_contractions.contractions.0.weights_max": torch.tensor(
            [[[10.0], [20.0]]]
        ),
        "products.0.symmetric_contractions.contractions.0.weights.0": torch.tensor(
            [[[30.0], [40.0]]]
        ),
    }
    for suffix, permutation, signs in (
        ("_max", (1, 0), (-1.0, 1.0)),
        (".0", (0, 1), (-1.0, 1.0)),
    ):
        prefix = f"__nvalchemi_export__.symmetric_contraction.0.0.weights{suffix}"
        tensors[f"{prefix}.permutation"] = torch.tensor(permutation, dtype=torch.int64)
        tensors[f"{prefix}.sign"] = torch.tensor(signs)
    return tensors


def test_mace_map_export_consumes_and_applies_signed_contraction_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_model = _NativeModel()
    monkeypatch.setattr(
        MACEModel,
        "from_construction",
        classmethod(lambda cls, construction, *, device, validate_inputs: target_model),
    )
    config = MACEConfig(
        atomic_numbers=(1,),
        hidden_irreps="4x0e + 4x1o",
        num_interactions=1,
        correlation=2,
        radial_mlp_hidden_channels=(8,),
    )
    metadata = {
        "family": "mace",
        "config": config.model_dump(mode="json"),
        "symmetric_contractions": [{"layer_index": 0, "kmax": 0}],
    }
    tensors = _export_tensors()

    result = conversion.map_export(ExportBundle(tensors=tensors, metadata=metadata), options={})

    target_name = "products.0.symmetric_contractions.weight"
    torch.testing.assert_close(
        result.state_dict[target_name],
        torch.tensor([[[20.0], [-10.0], [-30.0], [40.0]]]),
    )
    assert result.coverage.consumed_source == frozenset(tensors)
    assert result.coverage.dropped_source == {}
    assert result.coverage.mapped_target == frozenset({target_name})
    assert result.coverage.reconstructed_target == {}
    assert result.parameter_trainability == {target_name: True}

    unused_transform = {
        "__nvalchemi_export__.symmetric_contraction.0.9.weights_max.permutation": torch.tensor(
            (0, 1)
        )
    }
    with pytest.raises(ValueError, match="unaccounted MACE source tensors"):
        conversion.map_export(
            ExportBundle(
                tensors={**tensors, **unused_transform},
                metadata=metadata,
            ),
            options={},
        )

    unexpected_raw_contraction = {
        "products.0.symmetric_contractions.contractions.unexpected": torch.tensor([123.0])
    }
    with pytest.raises(ValueError, match="unaccounted MACE source tensors"):
        conversion.map_export(
            ExportBundle(
                tensors={**tensors, **unexpected_raw_contraction},
                metadata=metadata,
            ),
            options={},
        )


def test_mace_map_export_checks_zero_markers_and_accounts_exact_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_model = _NativeModel()
    target_model.products[0].symmetric_contractions.weight = nn.Parameter(torch.zeros((1, 2, 1)))
    monkeypatch.setattr(
        MACEModel,
        "from_construction",
        classmethod(lambda cls, construction, *, device, validate_inputs: target_model),
    )
    config = MACEConfig(
        atomic_numbers=(1,),
        hidden_irreps="4x0e + 4x1o",
        num_interactions=1,
        correlation=2,
        radial_mlp_hidden_channels=(8,),
    )
    metadata = {
        "family": "mace",
        "config": config.model_dump(mode="json"),
        "symmetric_contractions": [{"layer_index": 0, "kmax": 0}],
    }
    tensors = _export_tensors()
    max_chunk = "products.0.symmetric_contractions.contractions.0.weights_max"
    max_prefix = "__nvalchemi_export__.symmetric_contraction.0.0.weights_max"
    tensors[max_chunk] = torch.zeros_like(tensors[max_chunk])
    tensors[f"{max_chunk.removesuffix('weights_max')}weights_max_zeroed"] = torch.tensor(True)
    tensors.pop(f"{max_prefix}.permutation")
    tensors.pop(f"{max_prefix}.sign")
    regular_marker = "products.0.symmetric_contractions.contractions.0.weights_0_zeroed"
    tensors[regular_marker] = torch.tensor(False)

    result = conversion.map_export(ExportBundle(tensors=tensors, metadata=metadata), options={})

    assert result.coverage.consumed_source >= frozenset(
        {
            "products.0.symmetric_contractions.contractions.0.weights_max_zeroed",
            regular_marker,
        }
    )
    assert result.coverage.dropped_source[max_chunk].startswith("weight is marked zeroed")
    assert result.coverage.consumed_source | result.coverage.dropped_source.keys() == set(tensors)

    inconsistent = _export_tensors()
    inconsistent[f"{max_chunk.removesuffix('weights_max')}weights_max_zeroed"] = torch.tensor(True)
    inconsistent.pop(f"{max_prefix}.permutation")
    inconsistent.pop(f"{max_prefix}.sign")
    with pytest.raises(ValueError, match="zero marker disagrees with weight"):
        conversion.map_export(ExportBundle(tensors=inconsistent, metadata=metadata), options={})


def test_mace_map_export_preserves_radial_state_and_accounts_source_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_model = _NativeRadialModel()
    monkeypatch.setattr(
        MACEModel,
        "from_construction",
        classmethod(lambda cls, construction, *, device, validate_inputs: target_model),
    )
    config = MACEConfig(
        atomic_numbers=(1,),
        hidden_irreps="4x0e + 4x1o",
        num_interactions=1,
        correlation=2,
        radial_mlp_hidden_channels=(8,),
        num_radial_basis=2,
        cutoff=6.0,
        distance_transform="Agnesi",
        pair_repulsion=True,
    )
    metadata = {
        "family": "mace",
        "config": config.model_dump(mode="json"),
        "symmetric_contractions": [{"layer_index": 0, "kmax": 0}],
    }
    tensors = _export_tensors()
    tensors.update(
        {
            "products.0.symmetric_contractions.contractions.0.U_matrix_1": torch.ones((16, 1)),
            "radial_embedding.bessel_fn.r_max": torch.tensor(6.0),
            "radial_embedding.bessel_fn.bessel_weights": torch.tensor([0.5, 1.0]),
            "radial_embedding.bessel_fn.prefactor": torch.tensor(0.57735026),
            "radial_embedding.cutoff_fn.r_max": torch.tensor(6.0),
            "radial_embedding.cutoff_fn.p": torch.tensor(5.0),
            "radial_embedding.distance_transform.a": torch.tensor(1.0805),
            "radial_embedding.distance_transform.p": torch.tensor(4.5791),
            "radial_embedding.distance_transform.q": torch.tensor(0.9183),
            "radial_embedding.distance_transform.covalent_radii": torch.tensor([0.2, 0.31, 1.28]),
            "pair_repulsion_fn.c": torch.tensor([0.2, 0.5, 0.3, 0.03]),
            "pair_repulsion_fn.p": torch.tensor(5.0),
            "pair_repulsion_fn.covalent_radii": torch.tensor([0.2, 0.31, 1.28]),
            "pair_repulsion_fn.a_exp": torch.tensor(0.3),
            "pair_repulsion_fn.a_prefactor": torch.tensor(0.4543),
            "num_interactions": torch.tensor(1.0),
            "r_max": torch.tensor(6.0),
            "scale_shift.scale": torch.tensor(1.0),
            "scale_shift.shift": torch.tensor(0.0),
            "pair_repulsion_fn.r_max": torch.tensor(6.0),
            "pair_repulsion_fn.cutoff.p": torch.tensor(5.0),
            "pair_repulsion_fn.cutoff.r_max": torch.tensor(6.0),
            "interactions.0.conv_tp.weight": torch.empty(0),
            "interactions.0.linear.bias": torch.empty(0),
            "interactions.0.conv_tp.output_mask": torch.ones(3),
            "interactions.0.conv_tp._compiled_main_left_right._w3j_1_1_2": torch.ones((3, 3, 5)),
        }
    )

    result = conversion.map_export(ExportBundle(tensors=tensors, metadata=metadata), options={})

    assert result.state_dict["radial_embedding.basis.frequencies"].tolist() == [0.5, 1.0]
    torch.testing.assert_close(
        result.state_dict["radial_embedding.transform.covalent_radii"],
        torch.tensor([0.2, 0.31, 1.28]),
    )
    assert result.state_dict["radial_embedding.cutoff.order"].dtype == torch.int32
    assert result.state_dict["pair_repulsion_fn.envelope.p"].dtype == torch.int32
    assert result.coverage.consumed_source | result.coverage.dropped_source.keys() == set(tensors)
    assert not result.coverage.consumed_source.intersection(result.coverage.dropped_source)
    assert result.coverage.mapped_target == frozenset(result.state_dict)
    assert result.coverage.reconstructed_target == {}
    assert result.coverage.dropped_source["interactions.0.conv_tp.weight"]
    assert result.coverage.dropped_source["interactions.0.conv_tp.output_mask"]
    assert result.coverage.dropped_source[
        "interactions.0.conv_tp._compiled_main_left_right._w3j_1_1_2"
    ]
    assert result.coverage.dropped_source["pair_repulsion_fn.cutoff.p"]
    assert result.coverage.dropped_source[
        "products.0.symmetric_contractions.contractions.0.U_matrix_1"
    ]

    altered = dict(tensors)
    altered["radial_embedding.distance_transform.covalent_radii"] = torch.tensor([0.7, 0.31, 1.28])
    changed = conversion.map_export(ExportBundle(tensors=altered, metadata=metadata), options={})
    torch.testing.assert_close(
        changed.state_dict["radial_embedding.transform.covalent_radii"][0],
        torch.tensor(0.7),
    )

    for source_key in (
        "radial_embedding.bessel_fn.r_max",
        "radial_embedding.cutoff_fn.r_max",
    ):
        altered_cutoff = dict(tensors)
        altered_cutoff[source_key] = torch.tensor(7.0)
        with pytest.raises(ValueError, match="does not match construction field 'cutoff'"):
            conversion.map_export(
                ExportBundle(tensors=altered_cutoff, metadata=metadata), options={}
            )

    altered_mask = dict(tensors)
    altered_mask["interactions.0.conv_tp.output_mask"] = torch.tensor([1.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="non-unit source channel mask"):
        conversion.map_export(ExportBundle(tensors=altered_mask, metadata=metadata), options={})

    altered_bias = dict(tensors)
    altered_bias["interactions.0.linear.bias"] = torch.tensor([0.25])
    with pytest.raises(ValueError, match="non-empty source bias tensor"):
        conversion.map_export(ExportBundle(tensors=altered_bias, metadata=metadata), options={})

    altered_config = dict(tensors)
    altered_config["num_interactions"] = torch.tensor(2.0)
    with pytest.raises(ValueError, match="does not match construction field"):
        conversion.map_export(ExportBundle(tensors=altered_config, metadata=metadata), options={})

    altered_unused_cutoff = dict(tensors)
    altered_unused_cutoff["pair_repulsion_fn.cutoff.p"] = torch.tensor(4.0)
    with pytest.raises(ValueError, match="does not match construction field"):
        conversion.map_export(
            ExportBundle(tensors=altered_unused_cutoff, metadata=metadata), options={}
        )


@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda, id="cuda")))
def test_covalent_radii_prefix_copy_preserves_suffix_and_source(device: str) -> None:
    source = torch.tensor([0.2, 0.31], device=device)
    target = torch.tensor([0.0, 0.0, 1.28, 1.42], device=device)

    adapted = conversion.adapt_covalent_radii(source, target)

    torch.testing.assert_close(adapted, torch.tensor([0.2, 0.31, 1.28, 1.42]))
    torch.testing.assert_close(source, torch.tensor([0.2, 0.31], device=device))
    torch.testing.assert_close(target, torch.tensor([0.0, 0.0, 1.28, 1.42], device=device))
    assert adapted.device.type == "cpu"
    assert adapted.untyped_storage().data_ptr() != target.untyped_storage().data_ptr()


def test_mace_worker_normalizes_source_in_memory_and_records_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mace_worker: ModuleType,
) -> None:
    source = tmp_path / "source.model"
    source.write_bytes(b"source checkpoint bytes remain unchanged")
    original_bytes = source.read_bytes()
    source_weight = torch.tensor([1.00000007], dtype=torch.float64)
    model = _UpstreamMaceModel(source_weight)
    exported: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(mace_worker.torch, "load", lambda *args, **kwargs: model)

    def configuration(value: nn.Module) -> dict[str, object]:
        elements, atomic_energies = mace_worker._atomic_energies(value)
        return {
            "cutoff": float(value.r_max),
            "atomic_numbers": elements,
            "self_atomic_energies": atomic_energies,
        }

    monkeypatch.setattr(mace_worker, "_config", configuration)

    def check_normalized_model(value: nn.Module, config: object, tensors: object) -> list[object]:
        assert value.weight.dtype == torch.float32
        torch.testing.assert_close(
            value.weight.detach(), source_weight.to(torch.float32), rtol=0, atol=0
        )
        assert value.r_max.dtype == torch.float32
        assert value.atomic_numbers.dtype == torch.int64
        assert value.atomic_energies_fn.atomic_energies.dtype == torch.float32
        return []

    monkeypatch.setattr(mace_worker, "_projections", check_normalized_model)
    monkeypatch.setattr(mace_worker, "_tensor_product_weight_signs", lambda *args: None)
    monkeypatch.setattr(mace_worker, "_symmetric_contraction_weight_transforms", lambda *args: None)
    monkeypatch.setattr(mace_worker, "save_file", lambda tensors, path: exported.update(tensors))
    state_output = tmp_path / "export" / "state.safetensors"
    metadata_output = tmp_path / "export" / "metadata.json"

    mace_worker.export(source, state_output, metadata_output, schema_version=1)

    metadata = json.loads(metadata_output.read_text(encoding="utf-8"))
    assert metadata["source_precision"] == ["float64"]
    assert metadata["normalization_policy"] == "mace-upstream-fp32-v1"
    assert metadata["config"]["self_atomic_energies"] == [
        float(torch.tensor(1.00000007, dtype=torch.float32)),
        float(torch.tensor(-2.00000007, dtype=torch.float32)),
    ]
    assert exported["weight"].dtype == torch.float32
    torch.testing.assert_close(exported["weight"], source_weight.to(torch.float32), rtol=0, atol=0)
    assert source.read_bytes() == original_bytes


def test_mace_worker_emits_native_configuration_vocabulary(
    mace_worker: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _UpstreamMaceModel(torch.tensor([0.5], dtype=torch.float32))
    monkeypatch_config = {
        "hidden_irreps": "4x0e + 4x1o",
        "num_bessel": 3,
        "num_polynomial_cutoff": 5,
        "r_max": 6.0,
        "num_interactions": 2,
        "correlation": 3,
        "radial_MLP": (16, 8),
        "avg_num_neighbors": 4.0,
        "atomic_inter_scale": 1.25,
        "atomic_inter_shift": -0.5,
    }
    monkeypatch.setattr(mace_worker, "extract_config_mace_model", lambda _model: monkeypatch_config)

    config = mace_worker._config(model)

    assert config["self_atomic_energies"] == [
        float(torch.tensor(1.00000007, dtype=torch.float32)),
        float(torch.tensor(-2.00000007, dtype=torch.float32)),
    ]
    assert config["num_radial_basis"] == 3
    assert config["radial_mlp_hidden_channels"] == [16, 8]
    assert config["energy_scale"] == 1.25
    assert config["atomic_energy_bias"] == -0.5
    assert not {"atomic_energies", "num_bessel", "radial_mlp", "energy_shift"} & config.keys()


def test_mace_worker_preserves_boolean_and_integer_mapper_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mace_worker: ModuleType,
) -> None:
    source = tmp_path / "source.model"
    source.write_bytes(b"fixture")
    model = _UpstreamBoundaryMaceModel()
    target_model = _NativeBoundaryModel()
    config = MACEConfig(
        atomic_numbers=(1,),
        hidden_irreps="4x0e + 4x1o",
        num_interactions=1,
        correlation=2,
        radial_mlp_hidden_channels=(8,),
        cutoff=6.0,
        pair_repulsion=True,
    )
    monkeypatch.setattr(mace_worker.torch, "load", lambda *args, **kwargs: model)
    monkeypatch.setattr(mace_worker, "_config", lambda value: config.model_dump(mode="json"))
    monkeypatch.setattr(
        mace_worker,
        "_projections",
        lambda *args: [{"layer_index": 0, "kmax": 0}],
    )
    monkeypatch.setattr(mace_worker, "_tensor_product_weight_signs", lambda *args: None)

    def add_signed_basis(
        _model: nn.Module, _config: object, tensors: dict[str, torch.Tensor]
    ) -> None:
        prefix = "__nvalchemi_export__.symmetric_contraction.0.0.weights.0"
        tensors[f"{prefix}.permutation"] = torch.tensor([0, 1], dtype=torch.int64)
        tensors[f"{prefix}.sign"] = torch.ones(2, dtype=torch.float32)

    monkeypatch.setattr(mace_worker, "_symmetric_contraction_weight_transforms", add_signed_basis)
    monkeypatch.setattr(
        MACEModel,
        "from_construction",
        classmethod(lambda cls, construction, *, device, validate_inputs: target_model),
    )
    state_output = tmp_path / "export" / "state.safetensors"
    metadata_output = tmp_path / "export" / "metadata.json"

    mace_worker.export(source, state_output, metadata_output, schema_version=1)

    exported = load_file(str(state_output), device="cpu")
    marker = "products.0.symmetric_contractions.contractions.0.weights_max_zeroed"
    source_order = "pair_repulsion_fn.p"
    assert exported[marker].dtype == torch.bool
    assert exported[source_order].dtype == torch.int64
    assert exported["products.0.symmetric_contractions.contractions.0.weights.0"].dtype == (
        torch.float32
    )
    metadata = json.loads(metadata_output.read_text(encoding="utf-8"))
    result = conversion.map_export(ExportBundle(tensors=exported, metadata=metadata), options={})

    assert marker in result.coverage.consumed_source
    assert source_order in result.coverage.consumed_source
    assert result.coverage.dropped_source[
        "products.0.symmetric_contractions.contractions.0.weights_max"
    ].startswith("weight is marked zeroed")
    assert result.state_dict["pair_repulsion_fn.envelope.p"].dtype == torch.int32
    torch.testing.assert_close(
        result.state_dict["products.0.symmetric_contractions.weight"],
        torch.tensor([[[3.0], [4.0]]]),
    )


@pytest.mark.parametrize(
    ("weight", "message"),
    [
        (torch.tensor([1.0], dtype=torch.float16), "unsupported upstream floating-point tensor"),
        (torch.tensor([float("nan")], dtype=torch.float64), "non-finite upstream floating-point"),
        (
            torch.tensor([torch.finfo(torch.float64).max], dtype=torch.float64),
            "MACE FP32 normalization produced non-finite tensor",
        ),
    ],
    ids=("unsupported-half", "non-finite-source", "fp32-overflow"),
)
def test_mace_worker_rejects_unsupported_or_nonfinite_source_precision(
    weight: torch.Tensor,
    message: str,
    mace_worker: ModuleType,
) -> None:
    with pytest.raises(ValueError, match=message):
        mace_worker._normalize_source_model(_UpstreamMaceModel(weight))


def test_mace_worker_emits_exact_tensor_product_signs_as_float32(
    monkeypatch: pytest.MonkeyPatch,
    mace_worker: ModuleType,
) -> None:
    class Descriptor:
        def __init__(self, paths: list[SimpleNamespace]) -> None:
            self.inputs = [SimpleNamespace(dim=2)]
            self.polynomial = SimpleNamespace(operations=[(None, SimpleNamespace(paths=paths))])

        def flatten_coefficient_modes(self) -> Descriptor:
            return self

        def squeeze_modes(self) -> Descriptor:
            return self

    old_paths = [
        SimpleNamespace(indices=(0,), coefficients=[1.0]),
        SimpleNamespace(indices=(1,), coefficients=[1.0]),
    ]
    current_paths = [
        SimpleNamespace(indices=(0,), coefficients=[1.0]),
        SimpleNamespace(indices=(1,), coefficients=[-1.0]),
    ]
    descriptors = iter((Descriptor(old_paths), Descriptor(current_paths)))
    fake_cue = SimpleNamespace(
        O3=object(),
        Irreps=lambda *args: args,
        descriptors=SimpleNamespace(channelwise_tensor_product=lambda *args: next(descriptors)),
    )
    monkeypatch.setattr(mace_worker, "cue", fake_cue)
    interaction = SimpleNamespace(
        conv_tp=SimpleNamespace(
            irreps_in1="0e",
            irreps_in2="0e",
            irreps_out="0e",
            weight_numel=2,
        )
    )
    tensors: dict[str, torch.Tensor] = {}

    mace_worker._tensor_product_weight_signs(SimpleNamespace(interactions=(interaction,)), tensors)

    signs = tensors["__nvalchemi_export__.conv_tp_sign.0"]
    assert signs.dtype == torch.float32
    torch.testing.assert_close(signs, torch.tensor([1.0, -1.0]), rtol=0, atol=0)


def test_mace_fp32_policy_invalidates_maintained_recipe_identity() -> None:
    recipe = get_recipe("mace")
    identity = _identity("mace")

    assert recipe.revision == "2"
    assert identity.revision == "2"
    assert recipe.qualification.comparator_revision == (
        "tools.e2e.fixed-systems-v1+mace-upstream-fp32-v1"
    )
    assert "tools/conversion/_mace_upstream_worker.py" in identity.files
