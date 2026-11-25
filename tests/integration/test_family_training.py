# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actual compiled public training lifecycles and parameter derivatives."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.potentials import PotentialRequest
from tests._support.families import AIMNET2, MACE, SEVENNET, UMA
from tests._support.family_runtime import (
    assert_batch_unchanged,
    assert_extra_outputs,
    compare_outputs,
    compare_parameter_gradients,
    raw_energy_efs,
    snapshot_batch,
)
from tests._support.family_test_data import (
    family_lifecycle_batches,
    float32_geometry_batch,
    float64_geometry_batch,
    lifecycle_index_variants,
    mixed_geometry_batch,
)
from tests._support.seeded_lifecycle import (
    assert_lifecycle_reference,
    load_lifecycle_references,
    verify_lifecycle_model,
)
from tests._support.seeded_references import seeded_model

_DYNAMIC_TRAINING_CASES = (
    # The retained tiny profile ends its energy MLP at ``energy.2``; this
    # scalar readout bias is geometry-independent, so force/stress gradients
    # may materialize as exact zero although the raw reference leaves it unused.
    pytest.param(
        AIMNET2,
        "lattice_shifts",
        None,
        None,
        frozenset({"energy.2.bias"}),
        id="aimnet2-lattice-shifts",
    ),
    pytest.param(
        MACE,
        "lattice_shifts",
        1e-5,
        1.3e-6,
        frozenset({"energy_head.bias"}),
        id="mace-lattice-shifts",
    ),
    pytest.param(SEVENNET, "lattice_shifts", None, None, frozenset(), id="sevennet-lattice-shifts"),
    pytest.param(
        UMA,
        "lattice_shifts",
        None,
        None,
        frozenset({"energy_readout.energy_block.4.bias"}),
        id="uma-lattice-shifts",
    ),
    pytest.param(
        MACE,
        "edge_vectors",
        1e-5,
        1.3e-6,
        frozenset({"energy_head.bias"}),
        id="mace-edge-vectors",
    ),
    pytest.param(SEVENNET, "edge_vectors", None, None, frozenset(), id="sevennet-edge-vectors"),
    pytest.param(
        UMA,
        "edge_vectors",
        None,
        None,
        frozenset({"energy_readout.energy_block.4.bias"}),
        id="uma-edge-vectors",
    ),
)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize(
    (
        "case",
        "geometry_input_mode",
        "energy_atol",
        "energy_rtol",
        "unused_derivative_parameters",
    ),
    _DYNAMIC_TRAINING_CASES,
)
def test_compiled_training_reuses_one_runner_across_sizes_and_losses(
    case,
    geometry_input_mode: str,
    energy_atol: float | None,
    energy_rtol: float | None,
    unused_derivative_parameters: frozenset[str],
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

    references = load_lifecycle_references()
    model = seeded_model(case, device, validate_inputs=True)
    verify_lifecycle_model(model, references, case, device)
    module_modes = tuple(module.training for module in model.modules())
    frozen = next(model.parameters())
    frozen.requires_grad_(False)
    gradient_flags = tuple(parameter.requires_grad for parameter in model.parameters())
    efs_outputs = ("energy", "forces", "stress")
    request = PotentialRequest((*efs_outputs, *case.capabilities.extra_outputs))
    factory_snapshot = snapshot_batch(factory_seed)
    with torch.no_grad():
        runner = model.make_training_runner(factory_seed, request, auto_convert_inputs=True)
        setup_outputs = runner(factory_seed)
    assert all(value.requires_grad for value in setup_outputs.values())
    assert_batch_unchanged(factory_seed, factory_snapshot)

    grown_inputs: dict[str, torch.Tensor] | None = None
    grown_lattice: dict[str, torch.Tensor] | None = None
    empty_inputs: dict[str, torch.Tensor] | None = None
    empty_lattice: dict[str, torch.Tensor] | None = None
    for (name, lattice_batch), (_, input_batch) in zip(lattice_batches, input_batches, strict=True):
        actual = runner(input_batch)
        assert_lifecycle_reference(
            actual,
            references,
            case,
            geometry_input_mode,
            name,
            input_batch,
        )
        assert all(value.requires_grad for value in actual.values())
        assert_extra_outputs(actual, case, input_batch)
        if name == "with_more_nodes":
            grown_inputs = input_batch
            grown_lattice = lattice_batch
        elif name == "zero_edges":
            empty_inputs = input_batch
            empty_lattice = lattice_batch

    assert grown_inputs is not None and grown_lattice is not None
    assert empty_inputs is not None and empty_lattice is not None

    model.zero_grad(set_to_none=True)
    runner(grown_inputs)["energy"].square().mean().backward()
    assert frozen.requires_grad is False and frozen.grad is None
    assert any(
        parameter.grad is not None and bool(torch.count_nonzero(parameter.grad))
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    model.zero_grad(set_to_none=True)

    for output_name in ("energy", "forces", "stress"):
        actual_outputs = runner(grown_inputs)
        expected_outputs = raw_energy_efs(case, model, grown_lattice, create_graph=True)
        loss_scale = expected_outputs[output_name].detach().square().mean().clamp_min(1e-20)
        mace_energy_gradient = case is MACE and output_name == "energy"
        # Keep the FP32 MACE runner/reference tolerance local to this loss check.
        try:
            compare_parameter_gradients(
                model,
                actual_outputs[output_name].square().mean() / loss_scale,
                expected_outputs[output_name].square().mean() / loss_scale,
                require_nonzero=True,
                minimum_nonzero_gradient=1e-4,
                rtol=(
                    1e-5
                    if mace_energy_gradient
                    else 1e-3
                    if output_name in ("forces", "stress")
                    else None
                ),
                atol=(
                    1e-5 if mace_energy_gradient or output_name in ("forces", "stress") else None
                ),
                allow_materialized_zero=(
                    unused_derivative_parameters
                    if output_name in ("forces", "stress")
                    else frozenset()
                ),
            )
        except AssertionError as exc:
            raise AssertionError(
                f"{case.name} {geometry_input_mode} grown scenario=with_more_nodes "
                f"output={output_name}: {exc}"
            ) from exc
        assert frozen.requires_grad is False and frozen.grad is None

    if case is UMA:
        # Check the joint E/F/S objective in addition to normalized per-output losses.
        combined_actual_outputs = runner(grown_inputs)
        combined_expected_outputs = raw_energy_efs(case, model, grown_lattice, create_graph=True)
        combined_actual = sum(
            combined_actual_outputs[name].square().mean() for name in ("energy", "forces", "stress")
        )
        combined_expected = sum(
            combined_expected_outputs[name].square().mean()
            for name in ("energy", "forces", "stress")
        )
        compare_parameter_gradients(
            model,
            combined_actual,
            combined_expected,
            rtol=1e-3,
            atol=1e-5,
            allow_materialized_zero=frozenset({"energy_readout.energy_block.4.bias"}),
        )

    for output_name, target in (("forces", 0.5), ("stress", -0.25)):
        actual_outputs = runner(empty_inputs)
        expected_outputs = raw_energy_efs(case, model, empty_lattice, create_graph=True)
        actual_value = actual_outputs[output_name]
        expected_value = expected_outputs[output_name]
        assert actual_value.requires_grad and actual_value.grad_fn is not None
        target_value = actual_value.new_full((), target)
        reference_target = expected_value.new_full((), target)
        try:
            compare_parameter_gradients(
                model,
                (actual_value - target_value).square().mean(),
                (expected_value - reference_target).square().mean(),
                require_zero=True,
            )
        except AssertionError as exc:
            raise AssertionError(
                f"{case.name} {geometry_input_mode} scenario=zero_edges output={output_name}: {exc}"
            ) from exc

    # Geometry and wide-index variants reuse the captured runner and compare
    # against explicit float32 and raw-energy references for the same scenario.
    geometry_variants = (
        (
            ("mixed", mixed_geometry_batch(input_representative)),
            ("float64", float64_geometry_batch(input_representative)),
        )
        if geometry_input_mode == "lattice_shifts"
        else ()
    )
    for geometry_name, mixed_input in geometry_variants:
        mixed_snapshot = snapshot_batch(mixed_input)
        mixed_reference = float32_geometry_batch(mixed_input)
        mixed_expected = runner(mixed_reference)
        mixed_actual = runner(mixed_input)
        try:
            compare_outputs(
                mixed_actual,
                mixed_expected,
                energy_atol=energy_atol,
                energy_rtol=energy_rtol,
            )
        except AssertionError as exc:
            raise AssertionError(
                f"{case.name} {geometry_input_mode} scenario=three_systems_off_axis_periodic "
                f"geometry={geometry_name} outputs=EFS: {exc}"
            ) from exc
        assert mixed_actual["forces"].dtype is torch.float32
        if "stress" in mixed_actual:
            assert mixed_actual["stress"].dtype is torch.float32
        assert_batch_unchanged(mixed_input, mixed_snapshot)
        try:
            compare_parameter_gradients(
                model,
                sum(mixed_actual[name].square().sum() for name in efs_outputs),
                sum(mixed_expected[name].square().sum() for name in efs_outputs),
                require_nonzero=True,
            )
        except AssertionError as exc:
            raise AssertionError(
                f"{case.name} {geometry_input_mode} scenario=three_systems_off_axis_periodic "
                f"geometry={geometry_name} parameter_loss=EFS: {exc}"
            ) from exc
    lattice_representative = lattice_batches[representative_index][1]
    if geometry_input_mode == "lattice_shifts":
        # The runner seed is float64; compare it with a live float32 counterpart
        # instead of reusing the canonical golden for altered geometry.
        setup_fp32_reference = runner(float32_geometry_batch(factory_seed))
        compare_outputs(
            setup_outputs,
            setup_fp32_reference,
            energy_atol=energy_atol,
            energy_rtol=energy_rtol,
        )
    else:
        assert_lifecycle_reference(
            setup_outputs,
            references,
            case,
            geometry_input_mode,
            "three_systems_off_axis_periodic",
            factory_seed,
        )
    index_variants = (
        lifecycle_index_variants(case, input_representative)
        if geometry_input_mode == "lattice_shifts"
        else ()
    )
    for variant_name, variant in index_variants:
        tensor_inputs = {
            name: value for name, value in variant.items() if isinstance(value, torch.Tensor)
        }
        variant_snapshot = snapshot_batch(tensor_inputs)
        actual = runner(variant)
        assert_lifecycle_reference(
            actual,
            references,
            case,
            "lattice_shifts",
            "three_systems_off_axis_periodic",
            variant,
            variant=variant_name,
        )
        raw_expected = raw_energy_efs(case, model, lattice_representative, create_graph=True)
        try:
            compare_parameter_gradients(
                model,
                actual["energy"].square().mean(),
                raw_expected["energy"].square().mean(),
                require_nonzero=True,
            )
        except AssertionError as exc:
            raise AssertionError(
                f"{case.name} {geometry_input_mode} index_variant={variant_name} loss=energy: {exc}"
            ) from exc
        tensor_inputs_after = {
            name: value for name, value in variant.items() if isinstance(value, torch.Tensor)
        }
        assert_batch_unchanged(tensor_inputs_after, variant_snapshot)
        if "num_systems" in variant:
            assert type(variant["num_systems"]) is int
            assert variant["num_systems"] == 3
    assert_batch_unchanged(factory_seed, factory_snapshot)

    assert tuple(parameter.requires_grad for parameter in model.parameters()) == gradient_flags
    assert frozen.requires_grad is False and frozen.grad is None
    assert tuple(module.training for module in model.modules()) == module_modes
    model.train()
    with pytest.raises(RuntimeError, match="modes changed"):
        runner(input_batches[0][1])
    model.eval()
