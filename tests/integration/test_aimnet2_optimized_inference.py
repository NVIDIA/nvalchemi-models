# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Qualify AIMNet2 optimized inference through prepared execution and predictors."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from typing import Literal
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch._inductor import config as inductor_config
from torch.profiler import ProfilerActivity, profile

from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.execution import prepare_execution, validate_execution
from nvalchemi_models.geometry import matrix_geometry
from nvalchemi_models.models.aimnet2._cute import _dispatch
from nvalchemi_models.models.aimnet2._cute._dispatch import InferenceRoute
from nvalchemi_models.models.aimnet2._interaction_input import _assemble
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests._support.families import AIMNET2
from tests._support.families.aimnet2 import (
    canonical_aimnet2_outputs,
    make_optimized_aimnet2,
    require_optimized_aimnet2,
)
from tests._support.family_test_data import LIFECYCLE_ZERO_EDGES, TWO_ATOM_PERIODIC
from tests._support.scenarios import DERIVATIVE_VALUE_SCENARIO
from tools._e2e import build_periodic_inputs

_REQUEST = PotentialRequest(("energy", "forces", "stress", "charges", "spin_charges"))
_CUTE_OP_PREFIX = "nvalchemi_models::aimnet2_cute_"


def _assert_efs_environment_path(
    replay, *, fused_adjoint: bool | None, empty_neighbors: bool = False
) -> None:
    events = Counter({event.key: event.count for event in replay.key_averages()})
    ops = Counter(
        {
            name.removeprefix(_CUTE_OP_PREFIX): count
            for name, count in events.items()
            if name.startswith(_CUTE_OP_PREFIX)
        }
    )
    warp_seen = bool(
        events["nvalchemi_models::conv_sv_2d_sp_fwd"]
        or events["nvalchemi_models::conv_sv_2d_sp_bwd"]
    )
    if fused_adjoint is None:
        assert not ops
        if not empty_neighbors:
            # Compiled Python dispatch can omit Warp's forward profiler event.
            assert warp_seen
    else:
        assert not warp_seen
        expected = Counter(
            initial_environment=1,
            paired_environment=2,
            initial_geometry_adjoint=1,
            projection_adjoint=3,
        )
        if fused_adjoint:
            expected["fused_paired_adjoint"] = 2
        else:
            expected.update(feature_adjoint=2, paired_adjoint=2)
        assert ops == expected


def _profile_efs_call(evaluate, batch, monkeypatch):
    # Inductor's Python custom-op bridge can omit the portable assembly's
    # profiler event. Observe its registered kernel during execution.
    portable_kernel = _assemble._backend_fns[None]
    portable_shapes = []

    def observe_portable_assembly(*args, **kwargs):
        result = portable_kernel(*args, **kwargs)
        portable_shapes.append(result.shape)
        return result

    with monkeypatch.context() as context, profile(activities=[ProfilerActivity.CPU]) as replay:
        context.setitem(_assemble._backend_fns, None, observe_portable_assembly)
        outputs = evaluate(batch)
    return outputs, replay, portable_shapes


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize("variant", ("aimnet2", "aimnet2-nse"))
@inductor_config.patch({"triton.cudagraphs": False})
def test_optimized_aimnet2_uses_architecture_default_for_unlisted_gpu(
    monkeypatch: pytest.MonkeyPatch, variant: Literal["aimnet2", "aimnet2-nse"]
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(1729)
    require_optimized_aimnet2(device, variant=variant, device_name="Unlisted NVIDIA GPU")
    model = make_optimized_aimnet2(device, variant=variant)
    properties = torch.cuda.get_device_properties(device)
    unlisted = SimpleNamespace(
        name="Unlisted NVIDIA GPU",
        major=properties.major,
        minor=properties.minor,
        multi_processor_count=properties.multi_processor_count,
        shared_memory_per_block=properties.shared_memory_per_block,
    )
    with monkeypatch.context() as context:
        context.setattr(torch.cuda, "get_device_properties", lambda device: unlisted)
        execution = prepare_execution(model, mode="optimized")

    prepared = execution._call_model
    assert prepared._cute_environments.route.paired_fused_reverse_edges > 0
    norm_width = 24 if variant == "aimnet2-nse" else 0
    assert prepared._nse_norm_width == norm_width
    assert model._nse_norm_width == 0
    if norm_width:
        for canonical, optimized in zip(
            model.interactions[1:], prepared.interactions[1:], strict=True
        ):
            canonical_weight = canonical[0].weight.detach()
            torch.testing.assert_close(optimized[0].weight, canonical_weight, rtol=0, atol=0)
            packed = optimized[0]._norms_first_weight
            assert not packed.requires_grad
            torch.testing.assert_close(
                packed,
                torch.cat(
                    (
                        canonical_weight[:, 738:],
                        canonical_weight[:, 706:738],
                        canonical_weight[:, :706],
                    ),
                    dim=1,
                ),
                rtol=0,
                atol=0,
            )
    batch = AIMNET2.encode(TWO_ATOM_PERIODIC, device, "lattice_shifts")
    batch["charge"].fill_(0.25)
    batch["spin"].fill_(0.625)
    expected = canonical_aimnet2_outputs(model, batch, _REQUEST)
    with torch.no_grad():
        predictor = make_predictor(execution, batch, _REQUEST, compile_derivatives=True)
        assert predictor.report.selected_implementations == ("cute", "cute")
        first = predictor(batch)
        actual, replay, portable_shapes = _profile_efs_call(predictor, batch, monkeypatch)
    torch.testing.assert_close(first, expected, rtol=1e-3, atol=1e-5)
    _assert_efs_environment_path(replay, fused_adjoint=True)
    assert not portable_shapes
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-5)


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize("variant", ("aimnet2", "aimnet2-nse"))
@pytest.mark.parametrize("compile_derivatives", (False, True))
@inductor_config.patch({"triton.cudagraphs": False})
def test_optimized_aimnet2_predictor_reuses_route_across_matrix_batches(
    variant: Literal["aimnet2", "aimnet2-nse"],
    compile_derivatives: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(1729)
    route = require_optimized_aimnet2(device, variant=variant)
    model = make_optimized_aimnet2(device, variant=variant, atomic_numbers=(1, 8, 14))
    properties = torch.cuda.get_device_properties(device)
    # Both staging arrays are aligned at 112 slots. Set the reported limit to
    # their combined FP32 size plus 3072 bytes of projected-vector scratch.
    shared_memory_limit = 4 * 112 * (route.paired_radial_pitch + 4) + 3072
    assert shared_memory_limit <= properties.shared_memory_per_block
    bounded_properties = SimpleNamespace(
        name=properties.name,
        major=properties.major,
        minor=properties.minor,
        multi_processor_count=properties.multi_processor_count,
        shared_memory_per_block=shared_memory_limit,
    )
    with monkeypatch.context() as context:
        context.setattr(torch.cuda, "get_device_properties", lambda device: bounded_properties)
        execution = prepare_execution(model, mode="optimized")
    prepared_route = execution._call_model._cute_environments.route

    example = AIMNET2.encode(TWO_ATOM_PERIODIC, device, "lattice_shifts")
    example["charge"].fill_(0.25)
    example["spin"].fill_(0.625)
    boundary = build_periodic_inputs(cutoff=model.config.cutoff, device=device)
    del boundary["edge_index"], boundary["lattice_shifts"]
    assert boundary["neighbor_matrix"].shape == (15, 112)
    boundary["charge"] = example["charge"].new_tensor([0.25, -0.375])
    boundary["spin"] = example["spin"].new_tensor([0.625, -0.875])
    neutral = {
        **boundary,
        "charge": torch.zeros_like(boundary["charge"]),
        "spin": torch.zeros_like(boundary["spin"]),
    }
    over_limit = {
        **boundary,
        "neighbor_matrix": F.pad(boundary["neighbor_matrix"], (0, 1), value=15),
        "neighbor_matrix_shifts": F.pad(boundary["neighbor_matrix_shifts"], (0, 0, 0, 1)),
    }
    wrapped = {
        **example,
        "positions": example["positions"].clone(),
        "neighbor_matrix_shifts": example["neighbor_matrix_shifts"].clone(),
    }
    wrapped["positions"][1, 0] += wrapped["cell"][0, 0, 0]
    wrapped["neighbor_matrix_shifts"][0, 0, 0] = -1
    wrapped["neighbor_matrix_shifts"][1, 0, 0] = 1
    no_wrap = {**wrapped, "neighbor_matrix_shifts": example["neighbor_matrix_shifts"]}
    assert not torch.allclose(
        canonical_aimnet2_outputs(model, wrapped, _REQUEST)["forces"],
        canonical_aimnet2_outputs(model, no_wrap, _REQUEST)["forces"],
        rtol=1e-3,
        atol=1e-5,
    )
    empty = AIMNET2.encode(LIFECYCLE_ZERO_EDGES, device, "lattice_shifts")

    with torch.no_grad():
        predictor = make_predictor(
            execution, example, _REQUEST, compile_derivatives=compile_derivatives
        )
    assert predictor.report.selected_implementations == ("cute", "cute")
    assert execution.report.selected_implementations == predictor.report.selected_implementations
    assert execution.report.derivatives.input_adjoints
    assert execution.report.transforms.fullgraph_derivatives_required
    with pytest.raises(ValueError, match="parameter gradients"):
        validate_execution(model, _REQUEST, execution=execution, training=True)

    def execute_eager(batch):
        inputs, geometry = matrix_geometry(batch, forces=True, stress=True)
        return resolve_outputs(
            execution(inputs), geometry, _REQUEST, spec=model.spec, create_graph=False
        )

    for case, batch, use_cute in (
        ("initial", example, True),
        ("wrapped", wrapped, True),
        ("empty", empty, False),
        ("neutral_reproducer", neutral, True),
        ("at_shared_memory_limit", boundary, True),
        ("above_shared_memory_limit", over_limit, False),
        ("restored_boundary", boundary, True),
        ("replayed", example, True),
    ):
        expected = canonical_aimnet2_outputs(model, batch, _REQUEST)
        with torch.no_grad():
            first = predictor(batch)
        if case == "initial":
            with torch.no_grad():
                inputs, _ = matrix_geometry(batch)
                direct_warm = execution(inputs)
            with torch.autocast("cuda"):
                with pytest.raises(RuntimeError, match="CUDA autocast"):
                    predictor(batch)
                with pytest.raises(RuntimeError, match="CUDA autocast"):
                    execution(inputs)
            with torch.no_grad():
                torch.testing.assert_close(execution(inputs), direct_warm)
        with torch.no_grad():
            actual, replay, portable_shapes = _profile_efs_call(predictor, batch, monkeypatch)
        _assert_efs_environment_path(
            replay,
            fused_adjoint=bool(prepared_route.paired_fused_reverse_edges) if use_cute else None,
            empty_neighbors=case == "empty",
        )
        nse_fallback = variant == "aimnet2-nse" and not use_cute
        expected_portable_shapes = [(batch["positions"].shape[0], 762)] * 2 if nse_fallback else []
        assert portable_shapes == expected_portable_shapes
        if nse_fallback and compile_derivatives:
            eager, eager_replay, eager_portable_shapes = _profile_efs_call(
                execute_eager, batch, monkeypatch
            )
            _assert_efs_environment_path(
                eager_replay, fused_adjoint=None, empty_neighbors=case == "empty"
            )
            assert not eager_portable_shapes
            torch.testing.assert_close(eager, expected, rtol=1e-3, atol=1e-5)
        for phase, result in (("first", first), ("warm", actual)):
            for name in _REQUEST.outputs:
                torch.testing.assert_close(
                    result[name],
                    expected[name],
                    rtol=1e-3,
                    atol=1e-5,
                    msg=lambda message: f"{case} {phase} {name}\n{message}",
                )
                assert not result[name].requires_grad
        if variant == "aimnet2":
            assert torch.equal(actual["spin_charges"], torch.zeros_like(actual["charges"]))
        for output, target in (("charges", "charge"), ("spin_charges", "spin")):
            if output == "spin_charges" and variant == "aimnet2":
                continue
            # NSE regularizes the correction toward the requested targets.
            # Compare the resulting totals against the canonical model.
            totals, canonical_totals = (
                torch.zeros_like(batch[target], dtype=torch.float64).index_add_(
                    0, batch["batch_idx"], result[output].double()
                )
                for result in (actual, expected)
            )
            torch.testing.assert_close(
                totals,
                canonical_totals,
                atol=1e-5,
                rtol=1e-3,
                msg=lambda message: f"{case} graph totals for {output}\n{message}",
            )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("variant", "counted", "unroll", "pitch", "reverse_edges", "projection_schedule"),
    (
        pytest.param("aimnet2", True, 1, 16, 0, "serial_p", id="counted-split"),
        pytest.param("aimnet2-nse", False, 2, 18, 0, "serial_p", id="uncounted-split-unroll2"),
        pytest.param("aimnet2-nse", True, 1, 18, 4, "lane_p", id="fused-reverse4-lane-p"),
    ),
)
def test_optimized_aimnet2_forced_launch_routes(
    monkeypatch: pytest.MonkeyPatch,
    variant: Literal["aimnet2", "aimnet2-nse"],
    counted: bool,
    unroll: int,
    pitch: int,
    reverse_edges: int,
    projection_schedule: str,
) -> None:
    device = torch.device("cuda")
    require_optimized_aimnet2(device, variant=variant)
    model = make_optimized_aimnet2(device, variant=variant)
    threads = 128 if projection_schedule == "lane_p" else 256
    route = InferenceRoute(
        initial_projection_schedule=projection_schedule,
        initial_projection_threads=threads,
        paired_counted=counted,
        paired_unroll=unroll,
        paired_radial_pitch=pitch,
        paired_fused_reverse_edges=reverse_edges,
    )
    monkeypatch.setattr(_dispatch, "select_route", lambda *args, **kwargs: route)
    execution = prepare_execution(model, mode="optimized")

    from nvalchemi_models.models.aimnet2._cute import (
        _inference_convsv_feature_vjp_kernels as feature_kernels,
    )
    from nvalchemi_models.models.aimnet2._cute import (
        _inference_invariants_kernels as invariants_kernels,
    )
    from nvalchemi_models.models.aimnet2._cute import (
        _inference_paired_projected_kernels as paired_kernels,
    )
    from nvalchemi_models.models.aimnet2._cute import (
        _inference_projected_kernels as projected_kernels,
    )

    # Warm the complete forward and reverse with two atoms at the same padded
    # width. The three-atom call below must reuse the CuTe kernels even when
    # it needs more thread blocks.
    small = AIMNET2.encode(TWO_ATOM_PERIODIC, device, "lattice_shifts")
    small["neighbor_matrix"] = F.pad(small["neighbor_matrix"], (0, 2), value=-1)
    small["neighbor_matrix_shifts"] = F.pad(small["neighbor_matrix_shifts"], (0, 0, 0, 2))
    inputs, geometry = matrix_geometry(small, forces=True, stress=True)
    warm = resolve_outputs(
        execution(inputs), geometry, _REQUEST, spec=model.spec, create_graph=False
    )
    torch.testing.assert_close(
        warm, canonical_aimnet2_outputs(model, small, _REQUEST), rtol=1e-3, atol=1e-5
    )

    batch = AIMNET2.encode(DERIVATIVE_VALUE_SCENARIO, device, "lattice_shifts")
    # Two live slots and a sentinel exercise both unrolled slots and the
    # final partial block of the fused reverse launch.
    batch["neighbor_matrix"] = F.pad(batch["neighbor_matrix"], (0, 1), value=-1)
    batch["neighbor_matrix_shifts"] = F.pad(batch["neighbor_matrix_shifts"], (0, 0, 0, 1))
    batch["charge"].fill_(0.25)
    batch["spin"].fill_(0.625)
    expected = canonical_aimnet2_outputs(model, batch, _REQUEST)
    inputs, geometry = matrix_geometry(batch, forces=True, stress=True)
    assert execution.report.selected_implementations == ("cute", "cute")

    # Observe the actual launchers, including the arguments that distinguish
    # specializations with the same registered custom-op name.
    with (
        patch.object(
            projected_kernels.cute, "compile", wraps=projected_kernels.cute.compile
        ) as compile_kernel,
        patch.object(projected_kernels, "launch", wraps=projected_kernels.launch) as projected,
        patch.object(
            invariants_kernels,
            "launch_projected_vjp",
            wraps=invariants_kernels.launch_projected_vjp,
        ) as projection,
        patch.object(
            feature_kernels,
            "launch_radial_recompute_outgoing_feature_vjp",
            wraps=feature_kernels.launch_radial_recompute_outgoing_feature_vjp,
        ) as feature,
        patch.object(paired_kernels, "launch_first", wraps=paired_kernels.launch_first) as split,
        patch.object(
            paired_kernels,
            "launch_first_with_features",
            wraps=paired_kernels.launch_first_with_features,
        ) as fused,
    ):
        actual = resolve_outputs(
            execution(inputs), geometry, _REQUEST, spec=model.spec, create_graph=False
        )

    compile_kernel.assert_not_called()
    projected_parameters = [
        (
            call.kwargs["trusted_counts"],
            call.kwargs["consumer_unroll"],
            call.kwargs.get("radial_pitch", 16),
        )
        for call in projected.call_args_list
    ]
    assert projected_parameters == [
        (True, 1, 16),
        (counted, unroll, pitch),
        (counted, unroll, pitch),
    ]
    assert Counter(
        (call.kwargs["schedule"], call.kwargs["threads"]) for call in projection.call_args_list
    ) == Counter([("lane_p", 128), ("lane_p", 128), (projection_schedule, threads)])
    assert [call.kwargs["edges_per_cta"] for call in fused.call_args_list] == (
        [reverse_edges] * 2 if reverse_edges else []
    )
    assert feature.call_count == split.call_count == (0 if reverse_edges else 2)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-5)


@pytest.mark.cuda
def test_optimized_aimnet2_counted_producer_bounds_neighbor_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(1729)
    route = require_optimized_aimnet2(device, variant="aimnet2")
    assert route.paired_counted
    model = make_optimized_aimnet2(device, variant="aimnet2")
    batch = AIMNET2.encode(TWO_ATOM_PERIODIC, device, "lattice_shifts")
    batch["num_neighbors"] = batch["num_neighbors"].new_tensor([10, -1])
    inputs, geometry = matrix_geometry(batch, forces=True, stress=True)

    monkeypatch.setattr(
        _dispatch,
        "select_route",
        lambda *args, **kwargs: replace(route, paired_fused_reverse_edges=0),
    )
    execution = prepare_execution(model, mode="optimized")
    from nvalchemi_models.models.aimnet2._cute import (
        _inference_convsv_feature_vjp_kernels as feature_kernels,
    )
    from nvalchemi_models.models.aimnet2._cute import (
        _inference_paired_projected_kernels as paired_kernels,
    )

    # Torch may omit the eager split operators from its CPU profile. Count
    # calls to the actual implementation launchers with their work intact.
    with (
        patch.object(
            feature_kernels,
            "launch_radial_recompute_outgoing_feature_vjp",
            wraps=feature_kernels.launch_radial_recompute_outgoing_feature_vjp,
        ) as feature_adjoint,
        patch.object(
            paired_kernels, "launch_first", wraps=paired_kernels.launch_first
        ) as paired_adjoint,
        patch.object(
            paired_kernels,
            "launch_first_with_features",
            wraps=paired_kernels.launch_first_with_features,
        ) as fused_adjoint,
    ):
        actual = resolve_outputs(
            execution(inputs), geometry, _REQUEST, spec=model.spec, create_graph=False
        )
    assert feature_adjoint.call_count == paired_adjoint.call_count == 2
    assert fused_adjoint.call_count == 0
    expected = canonical_aimnet2_outputs(model, batch, _REQUEST)
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-5)
