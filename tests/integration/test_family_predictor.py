# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actual compiled public predictor lifecycles for native families."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.potentials import PotentialRequest
from tests._support.families import AIMNET2, MACE, SEVENNET, UMA
from tests._support.family_runtime import (
    assert_batch_unchanged,
    assert_extra_outputs,
    compare_outputs,
    snapshot_batch,
)
from tests._support.family_test_data import (
    family_lifecycle_batches,
    float32_geometry_batch,
    float64_geometry_batch,
    lifecycle_index_variants,
    mixed_geometry_batch,
)
from tests._support.scenarios import PERIODIC_THREE_SYSTEMS
from tests._support.seeded_lifecycle import (
    assert_lifecycle_reference,
    load_lifecycle_references,
    verify_lifecycle_model,
)
from tests._support.seeded_references import seeded_model


@pytest.mark.cuda
@pytest.mark.compile
def test_sevennet_default_predictor_preserves_supplied_distance_graph() -> None:
    device = torch.device("cuda")
    model = SEVENNET.make_model(device, validate_inputs=False).eval()
    batch = SEVENNET.encode(PERIODIC_THREE_SYSTEMS, device, "edge_vectors")
    edge_vectors = batch["edge_vectors"].detach().requires_grad_()
    batch["edge_vectors"] = edge_vectors
    batch["edge_distances"] = torch.linalg.vector_norm(edge_vectors, dim=-1) * 1.25
    request = PotentialRequest(("energy", "forces"))

    inputs, geometry = coo_geometry(batch, mode="independent_edges", forces=True)
    expected = resolve_outputs(
        model(inputs),
        geometry,
        request,
        spec=model.spec,
        create_graph=False,
        retain_graph=True,
    )
    predictor = model.make_predictor(batch, request)
    first = predictor(batch)
    second = predictor(batch)

    for actual in (first, second):
        for name in request.outputs:
            torch.testing.assert_close(actual[name], expected[name])
        assert all(not value.requires_grad and value.grad_fn is None for value in actual.values())
    assert edge_vectors.grad is None


@pytest.mark.cuda
def test_mace_default_predictor_uses_supplied_distances_and_preserves_their_graph() -> None:
    device = torch.device("cuda")
    model = MACE.make_model(device, validate_inputs=False).eval()
    batch = MACE.encode(PERIODIC_THREE_SYSTEMS, device, "edge_vectors")
    edge_vectors = batch["edge_vectors"].detach().requires_grad_()
    batch["edge_vectors"] = edge_vectors
    batch["edge_distances"] = torch.linalg.vector_norm(edge_vectors, dim=-1) * 1.25
    request = PotentialRequest(("energy", "forces"))

    inputs, geometry = coo_geometry(batch, mode="independent_edges", forces=True)
    expected = resolve_outputs(
        model(inputs),
        geometry,
        request,
        spec=model.spec,
        create_graph=False,
        retain_graph=True,
    )
    predictor = model.make_predictor(batch, request)
    first = predictor(batch)
    second = predictor(batch)
    omitted_distances = {name: value for name, value in batch.items() if name != "edge_distances"}
    omitted = predictor(omitted_distances)

    for actual in (first, second):
        for name in request.outputs:
            torch.testing.assert_close(actual[name], expected[name])
        assert all(not value.requires_grad and value.grad_fn is None for value in actual.values())
    assert not torch.allclose(first["energy"], omitted["energy"])
    assert not torch.allclose(first["forces"], omitted["forces"])
    assert edge_vectors.grad is None


_DYNAMIC_PREDICTOR_CASES = (
    pytest.param(
        AIMNET2,
        "lattice_shifts",
        False,
        None,
        None,
        id="aimnet2-lattice-shifts-derivatives-outside",
    ),
    pytest.param(
        AIMNET2,
        "lattice_shifts",
        True,
        None,
        None,
        id="aimnet2-lattice-shifts-derivatives-compiled",
    ),
    pytest.param(
        MACE, "lattice_shifts", False, 1e-5, 1.3e-6, id="mace-lattice-shifts-derivatives-outside"
    ),
    pytest.param(
        MACE, "lattice_shifts", True, 1e-5, 1.3e-6, id="mace-lattice-shifts-derivatives-compiled"
    ),
    pytest.param(
        SEVENNET,
        "lattice_shifts",
        False,
        None,
        None,
        id="sevennet-lattice-shifts-derivatives-outside",
    ),
    pytest.param(
        SEVENNET,
        "lattice_shifts",
        True,
        None,
        None,
        id="sevennet-lattice-shifts-derivatives-compiled",
    ),
    pytest.param(
        UMA, "lattice_shifts", False, None, None, id="uma-lattice-shifts-derivatives-outside"
    ),
    pytest.param(
        UMA, "lattice_shifts", True, None, None, id="uma-lattice-shifts-derivatives-compiled"
    ),
    pytest.param(
        MACE, "edge_vectors", False, 1e-5, 1.3e-6, id="mace-edge-vectors-derivatives-outside"
    ),
    pytest.param(
        MACE,
        "edge_vectors",
        True,
        1e-5,
        1.3e-6,
        id="mace-edge-vectors-derivatives-compiled",
        marks=pytest.mark.slow,
    ),
    pytest.param(
        SEVENNET, "edge_vectors", False, None, None, id="sevennet-edge-vectors-derivatives-outside"
    ),
    pytest.param(
        SEVENNET,
        "edge_vectors",
        True,
        None,
        None,
        id="sevennet-edge-vectors-derivatives-compiled",
        marks=pytest.mark.slow,
    ),
    pytest.param(UMA, "edge_vectors", False, None, None, id="uma-edge-vectors-derivatives-outside"),
    pytest.param(
        UMA,
        "edge_vectors",
        True,
        None,
        None,
        id="uma-edge-vectors-derivatives-compiled",
        marks=pytest.mark.slow,
    ),
)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize(
    ("case", "geometry_input_mode", "compile_derivatives", "energy_atol", "energy_rtol"),
    _DYNAMIC_PREDICTOR_CASES,
)
def test_compiled_predictor_reuses_one_runner_across_sizes_and_geometry(
    case,
    geometry_input_mode: str,
    compile_derivatives: bool,
    energy_atol: float | None,
    energy_rtol: float | None,
) -> None:
    device = torch.device("cuda")
    lattice_batches = family_lifecycle_batches(case, device, "lattice_shifts")
    input_batches = family_lifecycle_batches(case, device, geometry_input_mode)
    assert tuple(name for name, _ in lattice_batches) == tuple(name for name, _ in input_batches)

    representative_index = next(
        index
        for index, (name, _) in enumerate(input_batches)
        if name == "three_systems_off_axis_periodic"
    )
    input_representative = input_batches[representative_index][1]
    if geometry_input_mode == "lattice_shifts":
        factory_seed = float64_geometry_batch(
            lifecycle_index_variants(case, input_representative)[0][1]  # type: ignore[arg-type]
        )
    else:
        factory_seed = input_representative
    seed_snapshot = snapshot_batch(factory_seed)

    references = load_lifecycle_references()
    model = seeded_model(case, device, validate_inputs=True)
    verify_lifecycle_model(model, references, case, device)
    frozen = next(model.parameters())
    frozen.requires_grad_(False)
    request = PotentialRequest(("energy", "forces", "stress", *case.capabilities.extra_outputs))
    predictor = model.make_predictor(
        factory_seed,
        request,
        compile_derivatives=compile_derivatives,
        auto_convert_inputs=True,
    )

    distinct_energy: torch.Tensor | None = None
    for (name, _), (_, input_batch) in zip(lattice_batches, input_batches, strict=True):
        with torch.no_grad():
            actual = predictor(input_batch)
        assert_lifecycle_reference(
            actual,
            references,
            case,
            geometry_input_mode,
            name,
            input_batch,
        )
        assert all(not value.requires_grad and value.grad_fn is None for value in actual.values())
        assert_extra_outputs(actual, case, input_batch)
        if name == "three_systems_off_axis_periodic":
            assert actual["energy"].shape == (3, 1)
            assert not torch.allclose(actual["energy"][0], actual["energy"][1])
            assert not torch.allclose(actual["energy"][1], actual["energy"][2])
            distinct_energy = actual["energy"].detach().clone()

    assert distinct_energy is not None
    representative = input_representative
    if (
        geometry_input_mode == "edge_vectors"
        and not compile_derivatives
        and case is not SEVENNET
        and "edge_distances" in representative
    ):
        without_distances = dict(representative)
        without_distances.pop("edge_distances")
        with torch.no_grad():
            supplied_distances = predictor(representative)
            omitted_distances = predictor(without_distances)
        compare_outputs(
            omitted_distances,
            supplied_distances,
            energy_atol=energy_atol,
            energy_rtol=energy_rtol,
        )
        assert_lifecycle_reference(
            omitted_distances,
            references,
            case,
            geometry_input_mode,
            "three_systems_off_axis_periodic",
            without_distances,
            variant="without_edge_distances",
        )
    if geometry_input_mode == "lattice_shifts":
        mixed = mixed_geometry_batch(representative)
        mixed_reference = float32_geometry_batch(mixed)
        mixed_snapshot = snapshot_batch(mixed)
        with torch.no_grad():
            expected_mixed = predictor(mixed_reference)
            actual_mixed = predictor(mixed)
        compare_outputs(
            actual_mixed,
            expected_mixed,
            energy_atol=energy_atol,
            energy_rtol=energy_rtol,
        )
        assert_batch_unchanged(mixed, mixed_snapshot)
        assert actual_mixed["forces"].dtype is torch.float32
        if "stress" in actual_mixed:
            assert actual_mixed["stress"].dtype is torch.float32

        float64_batch = float64_geometry_batch(representative)
        float64_reference = float32_geometry_batch(float64_batch)
        float64_snapshot = snapshot_batch(float64_batch)
        with torch.no_grad():
            expected_float64 = predictor(float64_reference)
            actual_float64 = predictor(float64_batch)
        compare_outputs(
            actual_float64,
            expected_float64,
            energy_atol=energy_atol,
            energy_rtol=energy_rtol,
        )
        assert_batch_unchanged(float64_batch, float64_snapshot)
        assert actual_float64["forces"].dtype is torch.float32
        if "stress" in actual_float64:
            assert actual_float64["stress"].dtype is torch.float32

    if geometry_input_mode == "lattice_shifts":
        # The compile seed is float64; compare it only with its explicit float32
        # counterpart rather than applying the canonical golden to altered geometry.
        with torch.no_grad():
            seed_outputs = predictor(factory_seed)
            seed_fp32_outputs = predictor(float32_geometry_batch(factory_seed))
        compare_outputs(
            seed_outputs,
            seed_fp32_outputs,
            energy_atol=energy_atol,
            energy_rtol=energy_rtol,
        )
        index_variants = lifecycle_index_variants(case, representative)
        for variant_name, variant in index_variants:
            tensor_inputs = {
                name: value for name, value in variant.items() if isinstance(value, torch.Tensor)
            }
            variant_snapshot = snapshot_batch(tensor_inputs)
            with torch.no_grad():
                outputs = predictor(variant)
            assert_lifecycle_reference(
                outputs,
                references,
                case,
                "lattice_shifts",
                "three_systems_off_axis_periodic",
                variant,
                variant=variant_name,
            )
            tensor_inputs_after = {
                name: value for name, value in variant.items() if isinstance(value, torch.Tensor)
            }
            assert_batch_unchanged(tensor_inputs_after, variant_snapshot)
            if "num_systems" in variant:
                assert type(variant["num_systems"]) is int
                assert variant["num_systems"] == 3
    assert_batch_unchanged(factory_seed, seed_snapshot)

    original_batch = input_batches[0][1]
    with torch.no_grad():
        before_mutation = predictor(original_batch)["energy"]
        frozen.add_(0.125)
        after_mutation = predictor(original_batch)["energy"]
        frozen.sub_(0.125)
    assert not torch.allclose(before_mutation, after_mutation)

    with torch.inference_mode():
        with pytest.raises(RuntimeError):
            predictor(original_batch)

    model.train()
    with pytest.raises(RuntimeError, match="modes changed"):
        predictor(original_batch)
    model.eval()
