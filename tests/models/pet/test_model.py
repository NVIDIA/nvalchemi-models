# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
import itertools
import math
import pickle
import re

import pytest
import torch

from nvalchemi_models.models.pet import PETConfig, PETModel, make_spec
from nvalchemi_models.models.pet.checkpoint import PETConstruction
from nvalchemi_models.models.pet.model import (
    _OverflowCheckedRunner,
    default_adaptive_edge_budget,
    default_max_adaptive_neighbors,
)
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_training_runner
from nvalchemi_models.specs import DirectOutput, ForcesFromEnergy, StressFromEnergy

ATOMIC_NUMBERS = (1, 6, 8)


@pytest.fixture
def model() -> PETModel:
    return PETModel(PETConfig(atomic_numbers=ATOMIC_NUMBERS), device="cpu")


def _water_inputs() -> dict[str, torch.Tensor]:
    """Return a prepared matrix mapping for one water molecule with one padded slot."""
    positions = torch.tensor([[0.0, 0.0, 0.119], [0.0, 0.757, -0.477], [0.0, -0.757, -0.477]])
    neighbor_matrix = torch.tensor([[1, 2, 3], [0, 2, 3], [0, 1, 3]], dtype=torch.int32)
    num_neighbors = torch.tensor([2, 2, 2], dtype=torch.int32)
    valid = torch.arange(3)[None, :] < num_neighbors[:, None]
    safe = torch.where(valid, neighbor_matrix, 0).long()
    vectors = torch.where(valid[..., None], positions[safe] - positions[:, None], 0.0)
    return {
        "atomic_numbers": torch.tensor([8, 1, 1], dtype=torch.int32),
        "batch_idx": torch.zeros(3, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, 3], dtype=torch.int32),
        "neighbor_matrix": neighbor_matrix,
        "num_neighbors": num_neighbors,
        "matrix_vectors": vectors,
    }


def _periodic_inputs(
    positions: torch.Tensor, cell: torch.Tensor, atomic_numbers: torch.Tensor, *, cutoff: float
) -> dict[str, torch.Tensor]:
    """Build a full, padded neighbor matrix by brute force over nearby images.

    ``matrix_vectors`` are built from ``positions``, so gradients reach them.
    """
    num_atoms = positions.shape[0]
    images = torch.tensor(list(itertools.product(range(-2, 3), repeat=3)), dtype=cell.dtype)
    shifts = images @ cell
    rows = []
    with torch.no_grad():
        for i in range(num_atoms):
            row = []
            for j in range(num_atoms):
                distances = (positions[j] + shifts - positions[i]).norm(dim=-1)
                row.extend((j, shift) for shift, d in zip(shifts, distances) if 0 < d < cutoff)
            rows.append(row)
    max_neighbors = max(len(row) for row in rows) + 2
    neighbor_matrix = torch.full((num_atoms, max_neighbors), num_atoms, dtype=torch.int32)
    vectors = []
    for i, row in enumerate(rows):
        for k, (j, _) in enumerate(row):
            neighbor_matrix[i, k] = j
        padding = [torch.zeros(3)] * (max_neighbors - len(row))
        vectors.append(torch.stack([positions[j] + s - positions[i] for j, s in row] + padding))
    return {
        "atomic_numbers": atomic_numbers,
        "batch_idx": torch.zeros(num_atoms, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, num_atoms], dtype=torch.int32),
        "neighbor_matrix": neighbor_matrix,
        "num_neighbors": torch.tensor([len(row) for row in rows], dtype=torch.int32),
        "matrix_vectors": torch.stack(vectors),
    }


def _reference_to_native_key(key: str) -> str | None:
    """Map a v16 checkpoint key to its local name, or return None if it is unused."""
    if not key.startswith("backend."):
        return None  # additive_models.*, scaler.*, finetune_config: decoded separately
    key = key.removeprefix("backend.")
    if key == "species_to_species_index":
        return None  # replaced by the non-persistent SpeciesLookup table
    key = key.replace("node_embedders.0.", "node_embedder.")
    key = re.sub(r"^(node|edge)_heads\.energy\.0\.", r"\1_head.", key)
    key = re.sub(r"^(node|edge)_last_layers\.energy\.0\.energy___0\.", r"\1_last_layer.", key)
    return key


class TestSpec:
    def test_declares_matrix_inputs(self):
        spec = make_spec(PETConfig(atomic_numbers=ATOMIC_NUMBERS))
        assert spec.required_inputs == {
            "atomic_numbers",
            "batch_idx",
            "batch_ptr",
            "neighbor_matrix",
            "num_neighbors",
            "matrix_vectors",
        }
        assert spec.optional_inputs == {"matrix_distances"}
        (neighbors,) = spec.neighbors
        assert neighbors.layout == "matrix"
        assert neighbors.padding == "valid_prefix"
        assert neighbors.cutoff == 4.5

    def test_declares_direct_and_derived_outputs(self):
        outputs = make_spec(PETConfig(atomic_numbers=ATOMIC_NUMBERS)).outputs
        assert isinstance(outputs["energy"], DirectOutput)
        assert outputs["energy"].tensor.native_dtype == torch.float64
        assert isinstance(outputs["atomic_energies"], DirectOutput)
        assert isinstance(outputs["forces"], ForcesFromEnergy)
        assert isinstance(outputs["stress"], StressFromEnergy)
        assert "neighbor_overflow" not in outputs

    def test_adaptive_cutoffs_declare_overflow_output(self):
        outputs = make_spec(_adaptive_config()).outputs
        assert outputs["neighbor_overflow"].tensor.shape == "[B]"
        assert outputs["neighbor_overflow"].tensor.native_dtype == torch.bool


class TestPETModel:
    def test_construction_round_trip(self, model):
        construction = model.export_construction()
        assert isinstance(construction, PETConstruction)
        rebuilt = PETModel.from_construction(construction, device="cpu")
        assert rebuilt.config == model.config
        assert rebuilt.state_dict().keys() == model.state_dict().keys()

    def test_rotational_average_is_off_by_default(self, model):
        assert model.rotational_average_order is None
        assert model.rotations is None and model.rotation_weights is None
        assert model.export_construction().rotational_average_order is None

    def test_rotational_average_round_trips_without_changing_state_keys(self, model):
        averaged = PETModel(model.config, rotational_average_order=2, device="cpu")
        assert averaged.rotations.dtype == torch.float32
        assert averaged.state_dict().keys() == model.state_dict().keys()
        rebuilt = PETModel.from_construction(averaged.export_construction(), device="cpu")
        assert rebuilt.rotational_average_order == 2
        torch.testing.assert_close(rebuilt.rotations, averaged.rotations)

    def test_max_adaptive_neighbors_round_trips(self):
        adaptive = PETModel(_adaptive_config(), max_adaptive_neighbors=40, device="cpu")
        rebuilt = PETModel.from_construction(adaptive.export_construction(), device="cpu")
        assert rebuilt.max_adaptive_neighbors == 40
        assert PETModel(_adaptive_config(), device="cpu").max_adaptive_neighbors is None
        # The largest kept count seen for a target of 24 is 42 (dense crystals).
        assert default_max_adaptive_neighbors(24) == 45
        assert default_max_adaptive_neighbors(16) == 30

    def test_max_adaptive_neighbors_requires_adaptive_cutoffs(self, model):
        with pytest.raises(ValueError, match="adaptive"):
            PETModel(model.config, max_adaptive_neighbors=40, device="cpu")

    def test_from_construction_rejects_other_records(self):
        with pytest.raises(TypeError):
            PETModel.from_construction(PETConfig(atomic_numbers=ATOMIC_NUMBERS), device="cpu")

    def test_meta_checkpoint_load_materializes_nonpersistent_buffers(self, model, tmp_path):
        averaged = PETModel(model.config, rotational_average_order=0, device="cpu").eval()
        path = tmp_path / "pet.safetensors"
        averaged.save_checkpoint(path)
        restored = PETModel.from_checkpoint(path, device="meta")
        inputs = _water_inputs()
        torch.testing.assert_close(restored(inputs), averaged(inputs))

    @pytest.mark.parametrize("adaptive", [False, True])
    def test_isolated_atom_with_zero_width_neighbor_list(self, model, adaptive):
        if adaptive:
            model = PETModel(_adaptive_config(), device="cpu")
        model.eval()
        inputs = {
            "atomic_numbers": torch.tensor([8], dtype=torch.int32),
            "batch_idx": torch.tensor([0], dtype=torch.int32),
            "batch_ptr": torch.tensor([0, 1], dtype=torch.int32),
            "num_neighbors": torch.tensor([0], dtype=torch.int32),
        }

        def evaluate(width):
            vectors = torch.zeros(1, width, 3, requires_grad=True)
            result = model(
                {
                    **inputs,
                    "neighbor_matrix": torch.ones(1, width, dtype=torch.int32),
                    "matrix_vectors": vectors,
                }
            )
            (gradient,) = torch.autograd.grad(result["energy"].sum(), vectors)
            torch.testing.assert_close(gradient, torch.zeros_like(vectors))
            return result

        # FP32 rounding: the extra slot is a masked attention key that still
        # changes the reduction order (outputs are float64).
        torch.testing.assert_close(evaluate(0), evaluate(1), rtol=1e-5, atol=1e-6)

    def test_neural_state_is_float32(self, model):
        assert all(p.dtype == torch.float32 for p in model.parameters())

    def test_rejects_halo(self, model):
        with pytest.raises(ValueError, match="halo"):
            model(_water_inputs(), halo=object())

    def test_rejects_missing_inputs(self, model):
        inputs = _water_inputs()
        del inputs["num_neighbors"]
        with pytest.raises(ValueError, match="missing"):
            model(inputs)

    def test_value_checks_reject_half_neighbor_list(self):
        model = PETModel(_adaptive_config(), device="cpu", validate_inputs=True)
        inputs = _water_inputs()
        inputs["num_neighbors"] = torch.tensor([2, 1, 0], dtype=torch.int32)
        inputs["neighbor_matrix"][1, 0] = inputs["neighbor_matrix"][1, 1]
        inputs["matrix_vectors"][1, 0] = inputs["matrix_vectors"][1, 1]
        model.validate_prepared_inputs(inputs)
        with pytest.raises(ValueError, match="atom 0, slot 0.*reciprocal"):
            model(inputs)

    def test_value_checks_reject_duplicate_neighbor_slot(self, model):
        inputs = _water_inputs()
        inputs["neighbor_matrix"][0, 2] = inputs["neighbor_matrix"][0, 0]
        inputs["matrix_vectors"][0, 2] = inputs["matrix_vectors"][0, 0]
        inputs["num_neighbors"][0] = 3
        with pytest.raises(ValueError, match="atom 0, slot 2.*reciprocal"):
            model.validate_prepared_inputs(inputs, check_values=True)

    def test_value_checks_accept_opposite_periodic_images(self, model):
        inputs = _periodic_inputs(
            torch.zeros(1, 3), torch.eye(3), torch.tensor([8], dtype=torch.int32), cutoff=1.1
        )
        model.validate_prepared_inputs(inputs, check_values=True)

    def test_state_dict_matches_v16_reference(self, model):
        metatrain_pet = pytest.importorskip("metatrain.pet")
        from metatrain.utils.architectures import get_default_hypers
        from metatrain.utils.data import DatasetInfo
        from metatrain.utils.data.target_info import get_energy_target_info

        dataset_info = DatasetInfo(
            length_unit="Angstrom",
            atomic_types=list(ATOMIC_NUMBERS),
            targets={
                "energy": get_energy_target_info("energy", {"quantity": "energy", "unit": "eV"})
            },
        )
        reference = metatrain_pet.PET(get_default_hypers("pet")["model"], dataset_info)
        expected = {}
        for key, value in reference.state_dict().items():
            native_key = _reference_to_native_key(key)
            if native_key is not None:
                expected[native_key] = tuple(value.shape)
        native = {
            key: tuple(value.shape)
            for key, value in model.state_dict().items()
            if not key.startswith("energy_head.")
        }
        assert native == expected

    def test_forward_returns_energy_outputs(self, model):
        outputs = model(_water_inputs())
        assert outputs["energy"].shape == (1, 1)
        assert outputs["energy"].dtype == torch.float64
        assert outputs["atomic_energies"].shape == (3,)
        torch.testing.assert_close(outputs["atomic_energies"].sum(), outputs["energy"][0, 0])

    def test_forward_with_operations_applies_replacements(self, model):
        # Shared prepared execution calls _forward_with_operations by name.
        inputs = _water_inputs()
        canonical = model(inputs)
        same = model._forward_with_operations(inputs, operation_table=None, halo=None)
        torch.testing.assert_close(same["energy"], canonical["energy"])

        def readout(node, messages, cutoff_factors, edge_rows):
            return 2.0 * model._readout(node, messages, cutoff_factors, edge_rows)

        doubled = model._forward_with_operations(
            inputs, operation_table={"readout": readout}, halo=None
        )
        torch.testing.assert_close(doubled["atomic_energies"], 2.0 * canonical["atomic_energies"])

    def test_rotational_average_equals_weighted_rotated_evaluations(self, model):
        averaged = PETModel(model.config, rotational_average_order=1, device="cpu")
        averaged.load_state_dict(model.state_dict())
        inputs = _water_inputs()
        vectors = inputs["matrix_vectors"].clone().requires_grad_(True)
        energy = averaged({**inputs, "matrix_vectors": vectors})["energy"].sum()
        (gradient,) = torch.autograd.grad(energy, vectors)

        expected_energy = torch.zeros((), dtype=torch.float64)
        expected_gradient = torch.zeros_like(vectors)
        for rotation, weight in zip(averaged.rotations, averaged.rotation_weights):
            single = vectors.detach().clone().requires_grad_(True)
            rotated = single @ rotation.T
            single_energy = model({**inputs, "matrix_vectors": rotated})["energy"].sum()
            (single_gradient,) = torch.autograd.grad(single_energy, single)
            expected_energy += weight.double() * single_energy
            expected_gradient += weight * single_gradient

        torch.testing.assert_close(energy, expected_energy, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-4, atol=1e-6)

    def test_matches_reference_pet(self):
        native_energy, reference_energy, native_forces, reference_forces = _compare_to_reference()
        scale = reference_forces.abs().max()
        torch.testing.assert_close(
            native_energy.float(), reference_energy, rtol=1e-6, atol=1e-6 * scale
        )
        torch.testing.assert_close(native_forces, reference_forces, rtol=1e-5, atol=1e-5 * scale)

    @pytest.mark.parametrize("method", ["solver", "grid"])
    @pytest.mark.parametrize(
        ("max_adaptive_neighbors", "adaptive_sizing"),
        [(None, "capped"), (1000, "capped"), (2, "exact")],
    )
    def test_matches_reference_pet_with_adaptive_cutoffs(
        self, method, max_adaptive_neighbors, adaptive_sizing
    ):
        # The default keeps only the edges inside the adaptive cutoffs; 1000
        # keeps every slot of the full neighbor list. Exact sizing ignores its
        # K' of 2, which would overflow when capped.
        native_energy, reference_energy, native_forces, reference_forces = _compare_to_reference(
            adaptive=method,
            max_adaptive_neighbors=max_adaptive_neighbors,
            adaptive_sizing=adaptive_sizing,
        )
        scale = reference_forces.abs().max()
        torch.testing.assert_close(
            native_energy.float(), reference_energy, rtol=1e-6, atol=1e-6 * scale
        )
        torch.testing.assert_close(native_forces, reference_forces, rtol=1e-5, atol=1e-5 * scale)

    def test_adaptive_overflow_is_flagged_per_system(self):
        torch.manual_seed(0)
        small = PETModel(
            _adaptive_config(), max_adaptive_neighbors=4, adaptive_sizing="capped", device="cpu"
        ).eval()
        ample = PETModel(_adaptive_config(), adaptive_sizing="capped", device="cpu").eval()
        ample.load_state_dict(small.state_dict())
        positions, cell, atomic_numbers = _adaptive_structure()
        inputs = _periodic_inputs(positions, cell, atomic_numbers, cutoff=4.5)

        outputs = ample(inputs)
        assert outputs["neighbor_overflow"].tolist() == [False]
        truncated = small(inputs)
        assert truncated["neighbor_overflow"].tolist() == [True]
        assert bool(torch.isfinite(truncated["energy"]).all())

    def test_adaptive_neighbor_counts_size_out_overflow(self):
        torch.manual_seed(0)
        config = _adaptive_config()
        positions, cell, atomic_numbers = _adaptive_structure()
        inputs = _periodic_inputs(positions, cell, atomic_numbers, cutoff=4.5)
        counts = PETModel(
            config, max_adaptive_neighbors=4, adaptive_sizing="capped", device="cpu"
        ).adaptive_neighbor_counts(inputs)
        assert counts.shape == atomic_numbers.shape
        most, total = int(counts.max()), int(counts.sum())
        assert most > 4

        def overflows(**limits):
            sized = PETModel(config, adaptive_sizing="capped", device="cpu", **limits).eval()
            return sized(inputs)["neighbor_overflow"].tolist() == [True]

        assert not overflows(max_adaptive_neighbors=most)
        assert overflows(max_adaptive_neighbors=most - 1)
        # The edge budget is shared, so the mean count is what has to fit.
        assert not overflows(adaptive_edge_budget=math.ceil(total / counts.numel()))
        assert overflows(adaptive_edge_budget=total // counts.numel() - 1)

    def test_empty_batch_has_zero_energy(self):
        config = _adaptive_config()
        empty = {
            "atomic_numbers": torch.zeros(0, dtype=torch.int32),
            "batch_idx": torch.zeros(0, dtype=torch.int32),
            "batch_ptr": torch.zeros(2, dtype=torch.int32),
            "neighbor_matrix": torch.zeros(0, 4, dtype=torch.int32),
            "num_neighbors": torch.zeros(0, dtype=torch.int32),
            "matrix_vectors": torch.zeros(0, 4, 3),
        }
        plain = PETConfig(atomic_numbers=ATOMIC_NUMBERS)
        for model in (PETModel(plain, device="cpu"), PETModel(config, device="cpu")):
            assert model.eval()(empty)["energy"].tolist() == [[0.0]]

    def test_budget_truncation_flags_only_the_systems_it_reaches(self):
        torch.manual_seed(0)
        config = _adaptive_config()
        # A sparse system with an isolated atom between a bonded pair, then a
        # dense one. Rows run out inside the dense system.
        sparse = _periodic_inputs(
            torch.tensor([[0.0, 0.0, 0.0], [6.0, 6.0, 6.0], [1.0, 0.0, 0.0]]),
            torch.eye(3) * 12.0,
            torch.tensor([1, 8, 1], dtype=torch.int32),
            cutoff=4.5,
        )
        dense = _periodic_inputs(*_adaptive_structure(), cutoff=4.5)
        batch = _concatenate_systems(sparse, dense)
        ample = PETModel(
            config, adaptive_edge_budget=1000, adaptive_sizing="capped", device="cpu"
        ).eval()
        counts = ample.adaptive_neighbor_counts(batch)
        assert counts[:3].tolist() == [1, 0, 1]
        num_atoms, total = counts.numel(), int(counts.sum())
        tight = PETModel(
            config,
            adaptive_edge_budget=(total - 1) // num_atoms,
            adaptive_sizing="capped",
            device="cpu",
        )
        tight.load_state_dict(ample.state_dict())

        expected, truncated = ample(batch), tight.eval()(batch)
        assert expected["neighbor_overflow"].tolist() == [False, False]
        assert truncated["neighbor_overflow"].tolist() == [False, True]
        torch.testing.assert_close(truncated["energy"][0], expected["energy"][0])
        assert bool(torch.isfinite(truncated["energy"]).all())

    def test_overflow_checked_runner_forwards_and_copies(self):
        checked = _OverflowCheckedRunner(_EchoRunner(), keep_flag=False)
        checked.adaptive_limits = (3, 2)
        assert checked.mode == "inner"
        for duplicate in (copy.copy(checked), pickle.loads(pickle.dumps(checked))):  # noqa: S301
            assert duplicate.adaptive_limits == (3, 2)
            assert set(duplicate(torch.tensor([0]))) == {"energy"}
        with pytest.raises(RuntimeError, match=r"max_adaptive_neighbors=3 .* systems \[0\]"):
            checked.run(torch.tensor([1]))

    def test_adaptive_neighbor_counts_requires_adaptive_cutoffs(self, model):
        with pytest.raises(ValueError, match="adaptive"):
            model.adaptive_neighbor_counts({})

    def test_tight_edge_budget_matches_ample_one(self):
        torch.manual_seed(0)
        config = _adaptive_config()
        positions, cell, atomic_numbers = _adaptive_structure()
        inputs = _periodic_inputs(positions, cell, atomic_numbers, cutoff=4.5)
        ample = PETModel(config, adaptive_edge_budget=1000, device="cpu").eval()
        counts = ample.adaptive_neighbor_counts(inputs)
        tight = PETModel(
            config, adaptive_edge_budget=math.ceil(counts.float().mean()), device="cpu"
        ).eval()
        tight.load_state_dict(ample.state_dict())
        vectors = inputs["matrix_vectors"].clone().requires_grad_(True)
        results = []
        for sized in (ample, tight):
            energy = sized({**inputs, "matrix_vectors": vectors})["energy"].sum()
            results.append((energy, *torch.autograd.grad(energy, vectors)))
        torch.testing.assert_close(results[0][0], results[1][0])
        torch.testing.assert_close(results[0][1], results[1][1])

    def test_adaptive_limits_round_trip(self):
        adaptive = PETModel(_adaptive_config(), adaptive_edge_budget=30, device="cpu")
        rebuilt = PETModel.from_construction(adaptive.export_construction(), device="cpu")
        assert rebuilt.adaptive_edge_budget == 30
        assert default_adaptive_edge_budget(24) == 42
        with pytest.raises(ValueError, match="adaptive"):
            PETModel(PETConfig(atomic_numbers=ATOMIC_NUMBERS), adaptive_edge_budget=30)

    @pytest.mark.cuda
    @pytest.mark.slow
    def test_predictor_sizes_adaptive_limits_from_example(self):
        torch.manual_seed(0)
        model = PETModel(_adaptive_config(), adaptive_sizing="capped", device="cuda").eval()
        positions, cell, atomic_numbers = _adaptive_structure()
        raw = {
            key: value.cuda()
            for key, value in _raw_periodic_batch(
                positions, cell, atomic_numbers, cutoff=4.5
            ).items()
        }
        request = PotentialRequest(("energy", "forces"))
        reference = model.make_predictor(raw, request, size_adaptive_limits=False)(raw)
        predictor = model.make_predictor(raw, request)
        outputs = predictor(raw)

        prepared = _periodic_inputs(positions, cell, atomic_numbers, cutoff=4.5)
        counts = model.adaptive_neighbor_counts({k: v.cuda() for k, v in prepared.items()})
        assert predictor.adaptive_limits == (
            math.ceil(1.2 * int(counts.max())),
            math.ceil(1.1 * float(counts.float().mean())) + 1,
        )
        assert model.max_adaptive_neighbors is None and model.adaptive_edge_budget is None
        assert set(outputs) == {"energy", "forces"}
        # Batches that need auto_convert_inputs can be sized too.
        widened = {
            key: value.long() if key != "pbc" and not value.is_floating_point() else value
            for key, value in raw.items()
        }
        converting = model.make_predictor(widened, request, auto_convert_inputs=True)
        assert converting.adaptive_limits == predictor.adaptive_limits
        # Runners derive a missing batch_ptr, and so does sizing.
        pointerless = {key: value for key, value in raw.items() if key != "batch_ptr"}
        for batch in (pointerless, {**pointerless, "num_systems": 1}):
            assert model.make_predictor(batch, request).adaptive_limits == (
                predictor.adaptive_limits
            )
        torch.testing.assert_close(outputs["energy"], reference["energy"])
        torch.testing.assert_close(outputs["forces"], reference["forces"])

    @pytest.mark.cuda
    def test_predictor_overflow_is_flagged_and_raises_on_request(self):
        torch.manual_seed(0)
        model = PETModel(
            _adaptive_config(), max_adaptive_neighbors=2, adaptive_sizing="capped", device="cuda"
        ).eval()
        positions, cell, atomic_numbers = _adaptive_structure()
        raw = {
            key: value.cuda()
            for key, value in _raw_periodic_batch(
                positions, cell, atomic_numbers, cutoff=4.5
            ).items()
        }
        # By default nothing syncs: the flag is returned when requested.
        quiet = model.make_predictor(raw, PotentialRequest(("energy",)))
        assert quiet.adaptive_limits[0] == 2
        assert set(quiet(raw)) == {"energy"}
        flagged = model.make_predictor(raw, PotentialRequest(("energy", "neighbor_overflow")))
        assert flagged(raw)["neighbor_overflow"].tolist() == [True]

        ample = PETModel(_adaptive_config(), adaptive_sizing="capped", device="cuda").eval()
        for outputs in (("energy",), ("energy", "neighbor_overflow")):
            fine = ample.make_predictor(raw, PotentialRequest(outputs), raise_on_overflow=True)
            assert set(fine(raw)) == set(outputs)

        checked = model.make_predictor(raw, PotentialRequest(("energy",)), raise_on_overflow=True)
        assert checked.adaptive_limits[0] == 2
        with pytest.raises(RuntimeError, match=r"max_adaptive_neighbors=2 .* systems \[0\]"):
            checked(raw)
        with pytest.raises(RuntimeError, match="max_adaptive_neighbors=2"):
            checked.run(raw)

    @pytest.mark.parametrize("outputs", [("energy",), ("energy", "forces", "stress")])
    def test_training_runners_reject_capped_adaptive_sizing(self, outputs):
        positions, cell, atomic_numbers = _adaptive_structure()
        raw = _raw_periodic_batch(positions, cell, atomic_numbers, cutoff=4.5)
        request = PotentialRequest(outputs)
        model = PETModel(_adaptive_config(), adaptive_sizing="capped", device="cpu")
        with pytest.raises(ValueError, match="parameter gradients"):
            model.make_training_runner(raw, request)
        with pytest.raises(ValueError, match="parameter gradients"):
            make_training_runner(model, raw, request)

    @pytest.mark.compile
    def test_exact_adaptive_energy_training_backward(self):
        positions, cell, atomic_numbers = _adaptive_structure()
        raw = _raw_periodic_batch(positions, cell, atomic_numbers, cutoff=4.5)
        model = PETModel(_adaptive_config(), adaptive_sizing="exact", device="cpu")
        runner = make_training_runner(model, raw, PotentialRequest(("energy",)))

        runner(raw)["energy"].sum().backward()

        gradient = model.node_embedder.weight.grad
        assert gradient is not None
        assert bool(torch.isfinite(gradient).all())
        assert bool(gradient.ne(0).any())

    def test_adaptive_overflow_raises_with_eager_validation(self):
        torch.manual_seed(0)
        config = _adaptive_config()
        positions, cell, atomic_numbers = _adaptive_structure()
        inputs = _periodic_inputs(positions, cell, atomic_numbers, cutoff=4.5)
        validated = PETModel(
            config,
            max_adaptive_neighbors=4,
            adaptive_sizing="capped",
            device="cpu",
            validate_inputs=True,
        ).eval()
        with pytest.raises(
            ValueError,
            match=r"max_adaptive_neighbors=4 or adaptive_edge_budget=\d+ in systems \[0\]",
        ):
            validated(inputs)
        ample = PETModel(
            config, adaptive_sizing="capped", device="cpu", validate_inputs=True
        ).eval()
        assert ample(inputs)["neighbor_overflow"].tolist() == [False]

    @pytest.mark.cuda
    @pytest.mark.compile
    @pytest.mark.parametrize("method", ["solver", pytest.param("grid", marks=pytest.mark.slow)])
    def test_adaptive_cutoffs_compile_as_one_graph(self, method):
        torch.manual_seed(0)
        model = PETModel(_adaptive_config(method), device="cuda").eval()
        positions, cell, atomic_numbers = _adaptive_structure()
        inputs = {
            key: value.cuda()
            for key, value in _periodic_inputs(positions, cell, atomic_numbers, cutoff=4.5).items()
        }

        def energy_and_gradient(module):
            vectors = inputs["matrix_vectors"].clone().requires_grad_(True)
            outputs = module({**inputs, "matrix_vectors": vectors})
            (gradient,) = torch.autograd.grad(outputs["energy"].sum(), vectors)
            return outputs["energy"], gradient, outputs["neighbor_overflow"]

        energy, gradient, overflow = energy_and_gradient(model)
        compiled = torch.compile(model, fullgraph=True)
        compiled_energy, compiled_gradient, compiled_overflow = energy_and_gradient(compiled)
        torch.testing.assert_close(compiled_energy, energy, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(compiled_gradient, gradient, rtol=1e-4, atol=1e-5)
        assert torch.equal(compiled_overflow, overflow)


def _raw_periodic_batch(
    positions: torch.Tensor, cell: torch.Tensor, atomic_numbers: torch.Tensor, *, cutoff: float
) -> dict[str, torch.Tensor]:
    """Build raw predictor inputs: positions, cell and integer lattice shifts."""
    num_atoms = positions.shape[0]
    images = torch.tensor(list(itertools.product(range(-2, 3), repeat=3)))
    rows = []
    for i in range(num_atoms):
        row = []
        for j in range(num_atoms):
            distances = (positions[j] + images.float() @ cell - positions[i]).norm(dim=-1)
            row.extend((j, image) for image, d in zip(images, distances) if 0 < d < cutoff)
        rows.append(row)
    max_neighbors = max(len(row) for row in rows) + 2
    neighbor_matrix = torch.full((num_atoms, max_neighbors), num_atoms, dtype=torch.int32)
    shifts = torch.zeros(num_atoms, max_neighbors, 3, dtype=torch.int32)
    for i, row in enumerate(rows):
        for k, (j, image) in enumerate(row):
            neighbor_matrix[i, k] = j
            shifts[i, k] = image
    return {
        "atomic_numbers": atomic_numbers,
        "batch_idx": torch.zeros(num_atoms, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, num_atoms], dtype=torch.int32),
        "positions": positions,
        "cell": cell[None],
        "pbc": torch.ones(1, 3, dtype=torch.bool),
        "neighbor_matrix": neighbor_matrix,
        "num_neighbors": torch.tensor([len(row) for row in rows], dtype=torch.int32),
        "neighbor_matrix_shifts": shifts,
    }


class _EchoRunner:
    """Picklable stand-in runner that flags systems with positive input."""

    mode = "inner"

    def __call__(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"energy": batch, "neighbor_overflow": batch > 0}


def _concatenate_systems(*systems: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Join single-system prepared inputs into one batch."""
    width = max(system["neighbor_matrix"].shape[1] for system in systems)
    parts: dict[str, list[torch.Tensor]] = {key: [] for key in systems[0]}
    offset = 0
    for index, system in enumerate(systems):
        num_atoms, pad = (
            system["neighbor_matrix"].shape[0],
            width - system["neighbor_matrix"].shape[1],
        )
        parts["atomic_numbers"].append(system["atomic_numbers"])
        parts["batch_idx"].append(torch.full((num_atoms,), index, dtype=torch.int32))
        parts["neighbor_matrix"].append(
            torch.nn.functional.pad(system["neighbor_matrix"] + offset, (0, pad))
        )
        parts["num_neighbors"].append(system["num_neighbors"])
        parts["matrix_vectors"].append(
            torch.nn.functional.pad(system["matrix_vectors"], (0, 0, 0, pad))
        )
        offset += num_atoms
    sizes = torch.tensor([system["atomic_numbers"].shape[0] for system in systems])
    batch = {key: torch.cat(values) for key, values in parts.items() if key != "batch_ptr"}
    batch["batch_ptr"] = torch.cat((torch.zeros(1), sizes.cumsum(0))).to(torch.int32)
    return batch


def _adaptive_config(method: str = "solver") -> PETConfig:
    return PETConfig(
        atomic_numbers=ATOMIC_NUMBERS,
        num_neighbors_adaptive=6,
        adaptive_cutoff_method=method,
        adaptive_cutoff_width=1.0,
    )


def _adaptive_structure() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return positions, cell, and atomic numbers of a small dense skewed cell."""
    cell = torch.tensor([[3.1, 0.0, 0.0], [0.4, 3.3, 0.0], [0.2, 0.3, 3.6]])
    positions = torch.tensor([[0.1, 0.2, 0.3], [1.3, 1.1, 1.6], [2.2, 0.4, 2.9], [0.9, 2.5, 0.7]])
    atomic_numbers = torch.tensor([8, 1, 6, 1], dtype=torch.int32)
    return positions, cell, atomic_numbers


def _compare_to_reference(
    *,
    adaptive: str | None = None,
    max_adaptive_neighbors: int | None = None,
    adaptive_sizing: str = "capped",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the reference PET and the native model with the same weights.

    ``adaptive`` names the adaptive-cutoff method, or is ``None`` for a fixed
    cutoff.

    Returns the native and reference energies, then the native and reference
    forces, on a small skewed cell where the cutoff spans several images of
    every pair.
    """
    metatrain_pet = pytest.importorskip("metatrain.pet")
    from metatomic.torch import ModelOutput, System
    from metatrain.utils.architectures import get_default_hypers
    from metatrain.utils.data import DatasetInfo
    from metatrain.utils.data.target_info import get_energy_target_info
    from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists

    dataset_info = DatasetInfo(
        length_unit="Angstrom",
        atomic_types=list(ATOMIC_NUMBERS),
        targets={"energy": get_energy_target_info("energy", {"quantity": "energy", "unit": "eV"})},
    )
    hypers = get_default_hypers("pet")["model"]
    config = PETConfig(atomic_numbers=ATOMIC_NUMBERS)
    if adaptive:
        config = _adaptive_config(adaptive)
        hypers = {
            **hypers,
            "num_neighbors_adaptive": config.num_neighbors_adaptive,
            "adaptive_cutoff_method": config.adaptive_cutoff_method,
            "cutoff_width_adaptive": config.adaptive_cutoff_width,
        }
    torch.manual_seed(0)
    reference = metatrain_pet.PET(hypers, dataset_info).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.normal_(0.0, 0.1)  # avoid near-zero default outputs
    native = PETModel(
        config,
        max_adaptive_neighbors=max_adaptive_neighbors,
        adaptive_sizing=adaptive_sizing,
        device="cpu",
    ).eval()
    state = {}
    for key, value in reference.state_dict().items():
        native_key = _reference_to_native_key(key)
        if native_key is not None:
            state[native_key] = value
    result = native.load_state_dict(state, strict=False)
    assert not result.unexpected_keys
    assert all(key.startswith("energy_head.") for key in result.missing_keys)

    positions, cell, atomic_numbers = _adaptive_structure()
    reference_positions = positions.clone().requires_grad_(True)
    system = System(
        types=atomic_numbers,
        positions=reference_positions,
        cell=cell,
        pbc=torch.tensor([True, True, True]),
    )
    system = get_system_with_neighbor_lists(system, reference.requested_neighbor_lists())
    reference_energy = (
        reference([system], {"energy": ModelOutput(sample_kind="system")})["energy"]
        .block()
        .values.sum()
    )
    (reference_forces,) = torch.autograd.grad(-reference_energy, reference_positions)

    native_positions = positions.clone().requires_grad_(True)
    inputs = _periodic_inputs(native_positions, cell, atomic_numbers, cutoff=4.5)
    outputs = native(inputs)
    if adaptive:
        assert outputs["neighbor_overflow"].tolist() == [False]
        # Adaptive cutoffs must actually drop edges for the check to mean much.
        kept = native._prepare_neighbors(inputs, native.species_lookup(atomic_numbers))[0]
        assert int((kept.cutoff_factors > 0).sum()) < int(inputs["num_neighbors"].sum())
    native_energy = outputs["energy"].sum()
    (native_forces,) = torch.autograd.grad(-native_energy, native_positions)
    return native_energy, reference_energy, native_forces, reference_forces


def _energy_and_forces(model: PETModel, inputs: dict[str, torch.Tensor]):
    """Return per-system energies, the input-vector gradient, and the overflow flag."""
    vectors = inputs["matrix_vectors"].detach().clone().requires_grad_(True)
    outputs = model({**inputs, "matrix_vectors": vectors})
    (gradient,) = torch.autograd.grad(outputs["energy"].sum(), vectors)
    return outputs["energy"].detach(), gradient, outputs["neighbor_overflow"]


class TestExactAdaptiveSizing:
    @staticmethod
    def _models(**limits) -> tuple[PETModel, PETModel]:
        torch.manual_seed(0)
        config = _adaptive_config()
        ample = PETModel(
            config,
            max_adaptive_neighbors=1000,
            adaptive_edge_budget=1000,
            adaptive_sizing="capped",
            device="cpu",
        )
        exact = PETModel(
            config,
            adaptive_sizing="exact",
            device="cpu",
            **limits,
        )
        exact.load_state_dict(ample.state_dict())
        return ample.eval(), exact.eval()

    @pytest.mark.parametrize(
        "limits",
        [{}, {"max_adaptive_neighbors": 2}, {"adaptive_edge_budget": 1}],
        ids=["default", "per-atom-cap", "edge-budget"],
    )
    def test_matches_ample_capped_and_ignores_limits(self, limits):
        ample, exact = self._models(**limits)
        positions, cell, atomic_numbers = _adaptive_structure()
        inputs = _periodic_inputs(positions, cell, atomic_numbers, cutoff=4.5)
        if limits:
            # The same limits overflow with capped sizing.
            config = _adaptive_config()
            capped = PETModel(config, adaptive_sizing="capped", device="cpu", **limits).eval()
            assert capped(inputs)["neighbor_overflow"].tolist() == [True]
        expected = _energy_and_forces(ample, inputs)
        energy, gradient, overflow = _energy_and_forces(exact, inputs)
        torch.testing.assert_close(energy, expected[0])
        torch.testing.assert_close(gradient, expected[1], rtol=1e-5, atol=1e-6)
        assert overflow.tolist() == [False]

    def test_mixed_batch_matches_separate_systems(self):
        ample, exact = self._models()
        positions, cell, atomic_numbers = _adaptive_structure()
        dense = _periodic_inputs(positions, cell, atomic_numbers, cutoff=4.5)
        sparse = _periodic_inputs(positions, 1.4 * cell, atomic_numbers, cutoff=4.5)
        water = _water_inputs()
        batch = _concatenate_systems(dense, sparse, water)
        energy, gradient, overflow = _energy_and_forces(exact, batch)
        assert overflow.tolist() == [False, False, False]
        expected = _energy_and_forces(ample, batch)
        # FP32 rounding: padded attention slots change the reduction order.
        torch.testing.assert_close(energy, expected[0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gradient, expected[1], rtol=1e-5, atol=1e-6)
        offset = 0
        for system, system_energy in zip((dense, sparse, water), energy):
            alone, alone_gradient, _ = _energy_and_forces(exact, system)
            torch.testing.assert_close(system_energy, alone[0], rtol=1e-6, atol=1e-6)
            rows = slice(offset, offset + system["neighbor_matrix"].shape[0])
            width = system["neighbor_matrix"].shape[1]
            torch.testing.assert_close(gradient[rows, :width], alone_gradient, rtol=1e-5, atol=1e-6)
            offset += system["neighbor_matrix"].shape[0]

    def test_no_retained_edges(self):
        _, exact = self._models()
        inputs = _water_inputs()
        isolated = {**inputs, "num_neighbors": torch.zeros_like(inputs["num_neighbors"])}
        energy, gradient, overflow = _energy_and_forces(exact, isolated)
        assert bool(torch.isfinite(energy).all())
        assert bool((gradient == 0).all())
        assert overflow.tolist() == [False]
        prepared, num_neighbors, num_rows, _ = exact._prepare_neighbors(
            isolated, exact.species_lookup(isolated["atomic_numbers"])
        )
        # Two empty, masked slots remain (K' >= 2).
        assert num_rows == 0 and prepared.cutoff_factors.shape == (3, 2)

    def test_option_is_validated_and_serialized(self, tmp_path):
        config = _adaptive_config()
        assert PETModel(config, device="cpu").adaptive_sizing == "exact"  # the default
        # Without adaptive cutoffs there is nothing to size.
        plain = PETModel(PETConfig(atomic_numbers=ATOMIC_NUMBERS), device="cpu")
        assert plain.adaptive_sizing == "exact" and not plain._exact_sizing
        with pytest.raises(ValueError, match="rotational_average_order"):
            PETModel(config, rotational_average_order=0, device="cpu")
        PETModel(config, adaptive_sizing="capped", rotational_average_order=0, device="cpu")
        with pytest.raises(ValueError, match="'exact' or 'capped'"):
            PETModel(config, adaptive_sizing="tight", device="cpu")

        capped = PETModel(config, adaptive_edge_budget=30, adaptive_sizing="capped", device="cpu")
        assert capped.export_construction().adaptive_sizing == "capped"
        exact = PETModel.from_construction(
            capped.export_construction().model_copy(update={"adaptive_sizing": "exact"}),
            device="cpu",
        )
        exact.load_state_dict(capped.state_dict())
        assert exact.adaptive_sizing == "exact"
        rebuilt = PETModel.from_construction(exact.export_construction(), device="cpu")
        assert rebuilt.adaptive_sizing == "exact"

        path = tmp_path / "pet.safetensors"
        capped.save_checkpoint(path)
        assert PETModel.from_checkpoint(path, device="cpu").adaptive_sizing == "capped"
        exact.save_checkpoint(path)
        restored = PETModel.from_checkpoint(path, device="cpu")
        assert restored.adaptive_sizing == "exact"
        for key, value in capped.state_dict().items():
            assert torch.equal(restored.state_dict()[key], value)

    def test_runtime_specialization_keeps_sizing(self):
        # prepare_execution(..., mode="optimized") rebuilds the model from its
        # construction record with only device and validate_inputs.
        from nvalchemi_models.execution import _specialize_native_model

        config = _adaptive_config()
        for sizing in ("exact", "capped"):
            model = PETModel(config, adaptive_sizing=sizing, device="cpu")
            assert _specialize_native_model(model).adaptive_sizing == sizing

    def test_inference_folding_keeps_exact_sizing(self):
        from nvalchemi_models.models.pet._folding import apply_inference_folding

        _, exact = self._models(max_adaptive_neighbors=2)
        folded = apply_inference_folding(exact)
        assert folded.adaptive_sizing == "exact"
        positions, cell, atomic_numbers = _adaptive_structure()
        inputs = _periodic_inputs(positions, cell, atomic_numbers, cutoff=4.5)
        expected = _energy_and_forces(exact, inputs)
        energy, gradient, overflow = _energy_and_forces(folded, inputs)
        torch.testing.assert_close(energy, expected[0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gradient, expected[1], rtol=1e-4, atol=1e-5)
        assert overflow.tolist() == [False]

    @pytest.mark.compile
    @pytest.mark.slow
    @pytest.mark.parametrize("device", ("cpu", pytest.param("cuda", marks=pytest.mark.cuda)))
    def test_one_compiled_graph_for_changing_counts(self, device):
        ample, exact = self._models()
        ample, exact = ample.to(device), exact.to(device)
        positions, cell, atomic_numbers = _adaptive_structure()
        base = _periodic_inputs(positions, cell, atomic_numbers, cutoff=4.5)
        generator = torch.Generator().manual_seed(1)
        frames = [base]
        # Same [N, K]: rattled, compressed, and truncated candidate lists.
        for scale in (1.0, 0.85, 1.2):
            noise = 0.15 * torch.randn(base["matrix_vectors"].shape, generator=generator)
            valid = torch.arange(base["neighbor_matrix"].shape[1]) < base["num_neighbors"][:, None]
            vectors = torch.where(valid[..., None], scale * base["matrix_vectors"] + noise, 0.0)
            frames.append({**base, "matrix_vectors": vectors})
        frames.append({**base, "num_neighbors": base["num_neighbors"] // 3})
        frames.append({**base, "num_neighbors": torch.zeros_like(base["num_neighbors"])})
        frames = [{key: value.to(device) for key, value in frame.items()} for frame in frames]

        torch._dynamo.reset()
        compiled = torch.compile(exact, fullgraph=True)
        sizes = set()
        for index, frame in enumerate(frames):
            with torch._dynamo.config.patch(error_on_recompile=index > 0):
                energy, gradient, overflow = _energy_and_forces(compiled, frame)
            expected = _energy_and_forces(ample, frame)
            torch.testing.assert_close(energy, expected[0], rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(gradient, expected[1], rtol=1e-4, atol=1e-5)
            assert overflow.tolist() == [False]
            prepared, _, num_rows, _ = exact._prepare_neighbors(
                frame, exact.species_lookup(frame["atomic_numbers"])
            )
            sizes.add((prepared.cutoff_factors.shape[1], num_rows))
        assert len(sizes) >= 4
        assert (2, 0) in sizes

    @pytest.mark.cuda
    @pytest.mark.compile
    def test_predictor_skips_sizing_and_overflow_checks(self):
        torch.manual_seed(0)
        positions, cell, atomic_numbers = _adaptive_structure()
        raw = {
            key: value.cuda()
            for key, value in _raw_periodic_batch(
                positions, cell, atomic_numbers, cutoff=4.5
            ).items()
        }
        ample = PETModel(
            _adaptive_config(),
            max_adaptive_neighbors=1000,
            adaptive_sizing="capped",
            device="cuda",
        ).eval()
        # The exact default ignores the cap and compiles with data-dependent K' and E.
        exact = PETModel(_adaptive_config(), max_adaptive_neighbors=2, device="cuda").eval()
        exact.load_state_dict(ample.state_dict())
        request = PotentialRequest(("energy", "forces"))
        expected = ample.make_predictor(raw, request)(raw)
        for compile_derivatives in (False, True):
            predictor = exact.make_predictor(
                raw, request, compile_derivatives=compile_derivatives, raise_on_overflow=True
            )
            assert predictor.adaptive_limits is None
            assert not isinstance(predictor, _OverflowCheckedRunner)
            outputs = predictor(raw)
            assert set(outputs) == {"energy", "forces"}
            torch.testing.assert_close(outputs["energy"], expected["energy"])
            torch.testing.assert_close(outputs["forces"], expected["forces"], rtol=1e-4, atol=1e-5)
        flagged = exact.make_predictor(raw, PotentialRequest(("energy", "neighbor_overflow")))
        assert flagged(raw)["neighbor_overflow"].tolist() == [False]
        # Training traces the double backward through data-dependent K' and E
        # (on CUDA the fused RMSNorm's double backward needs concrete sizes).
        # make_predictor froze exact's parameters, so train a fresh copy.
        trainable = PETModel(_adaptive_config(), device="cuda").train()
        trainable.load_state_dict(ample.state_dict())
        runner = trainable.make_training_runner(raw, request)
        assert not isinstance(runner, _OverflowCheckedRunner)
        outputs = runner(raw)
        torch.testing.assert_close(outputs["energy"], expected["energy"])
        torch.testing.assert_close(outputs["forces"], expected["forces"], rtol=1e-4, atol=1e-5)
        outputs["forces"].square().sum().backward()
        gradients = [p.grad for p in trainable.parameters() if p.grad is not None]
        assert gradients and all(bool(torch.isfinite(g).all()) for g in gradients)
