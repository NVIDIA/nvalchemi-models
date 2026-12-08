# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference and SM80/SM90 dynamic-shape checks for the MACE pair VJP."""

from __future__ import annotations

import inspect
from dataclasses import fields

import pytest
import torch
from torch import nn

from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp import (
    DESCRIPTOR_SPECS,
    LAYER_SPECS,
    PAIRS_PER_CTA_BY_DESCRIPTOR,
    bridge,
    pair_weight_vjp_descriptor,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp import (
    _cute as pair_vjp_cute,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp import (
    specs as pair_vjp_specs,
)
from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.reference import (
    pair_weight_vjp_reference,
)
from nvalchemi_models.nn._geometry import (
    cartesian_shifts,
    deform_positions_and_cell,
    edge_vectors_and_distances,
)

_ARCHITECTURE_CASES = (
    pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
    pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
)


def _fake_exact_inner() -> nn.Module:
    inner_type = type(
        "SegmentedPolynomialFromUniform1dJit",
        (nn.Module,),
        {"__module__": pair_vjp_specs._INNER_MODULE},
    )
    return inner_type()


def _fake_exact_outer(inner: nn.Module) -> nn.Module:
    outer_type = type(
        "SegmentedPolynomial",
        (nn.Module,),
        {"__module__": pair_vjp_specs._OUTER_MODULE},
    )
    outer = outer_type()
    outer.method = "uniform_1d"
    outer.num_inputs = 3
    outer.num_outputs = 1
    outer.add_module("m", inner)
    return outer


def _configured_exact_inner(spec) -> nn.Module:
    """Build the exact upstream fields consumed by descriptor derivation."""
    inner = _fake_exact_inner()
    inner.num_inputs = 3
    inner.num_outputs = 1
    inner.num_operands = [4]
    inner.num_operations = 1
    inner.operations = (0, 1, 2, 3)
    inner.path_indices_start = (0,)
    inner.path_coefficients_start = (0,)
    inner.path_indices = tuple(
        value for path in spec.paths for value in (path.weight, path.node, path.edge, path.output)
    )
    inner.path_coefficients = tuple(path.coefficient for path in spec.paths)
    inner.math_dtype = torch.float32
    inner.buffer_num_segments = (
        spec.weight_segments,
        spec.node_segments,
        spec.edge_segments,
        spec.output_segments,
    )
    inner.operand_extent = spec.channels
    inner.buffer_dim = (1, 1, 0, 1)
    inner.dtypes = [0, 1, 2, 0]
    inner.num_paths = [len(spec.paths)]
    return inner


def _pair_major_graph(pair_count: int, node_count: int) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(991 + pair_count)
    forward_sender = torch.randint(
        node_count,
        (pair_count,),
        generator=generator,
        dtype=torch.int32,
    )
    forward_receiver = torch.randint(
        node_count,
        (pair_count,),
        generator=generator,
        dtype=torch.int32,
    )
    sender = torch.cat((forward_sender, forward_receiver))
    receiver = torch.cat((forward_receiver, forward_sender))
    pair_ids = torch.arange(pair_count, dtype=torch.int64).repeat(2)
    return sender, receiver, pair_ids


def _polynomial_reference(
    pair_weights: torch.Tensor,
    node: torch.Tensor,
    edge: torch.Tensor,
    sender: torch.Tensor,
    receiver: torch.Tensor,
    pair_ids: torch.Tensor,
    spec,
) -> torch.Tensor:
    """Small Torch oracle for the locked segmented-polynomial descriptor."""
    sender64 = sender.to(torch.int64)
    receiver64 = receiver.to(torch.int64)
    output_segments: list[torch.Tensor] = []
    for output_segment in range(spec.output_segments):
        result = node.new_zeros((node.shape[0], spec.channels))
        for path in spec.paths:
            if path.output != output_segment:
                continue
            weight_values = pair_weights[
                pair_ids,
                path.weight * spec.channels : (path.weight + 1) * spec.channels,
            ]
            node_values = node[
                sender64,
                path.node * spec.channels : (path.node + 1) * spec.channels,
            ]
            messages = (
                weight_values * node_values * edge[:, path.edge : path.edge + 1] * path.coefficient
            )
            result = result.index_add(0, receiver64, messages)
        output_segments.append(result)
    return torch.cat(output_segments, dim=1)


@pytest.mark.parametrize("spec", DESCRIPTOR_SPECS.values(), ids=lambda spec: spec.descriptor)
def test_reference_matches_complete_polynomial_autograd(spec) -> None:
    """Prove the direct kernel's algebra against an independent forward graph."""
    torch.manual_seed(1201 + spec.channels + spec.weight_segments)
    pair_count = 3
    node_count = 5
    sender, receiver, pair_ids = _pair_major_graph(pair_count, node_count)
    pair_weights = torch.randn(pair_count, spec.weight_width, requires_grad=True)
    node = torch.randn(node_count, spec.node_width)
    edge = torch.randn(2 * pair_count, spec.edge_width)
    grad_output = torch.randn(node_count, spec.output_width)
    output = _polynomial_reference(
        pair_weights,
        node,
        edge,
        sender,
        receiver,
        pair_ids,
        spec,
    )
    (expected,) = torch.autograd.grad(output, pair_weights, grad_output)
    actual = pair_weight_vjp_reference(
        grad_output,
        node,
        edge,
        sender,
        receiver,
        spec,
    )
    torch.testing.assert_close(actual, expected, rtol=3.0e-6, atol=3.0e-6)


@pytest.mark.parametrize("spec", DESCRIPTOR_SPECS.values(), ids=lambda spec: spec.descriptor)
def test_bridge_replaces_only_pair_weight_derivative(
    monkeypatch: pytest.MonkeyPatch,
    spec,
) -> None:
    """Keep native node/edge gradients while replacing only d(pair weights)."""
    torch.manual_seed(1301 + spec.channels + spec.weight_segments)
    pair_count = 3
    node_count = 5
    sender, receiver, pair_ids = _pair_major_graph(pair_count, node_count)
    originals = (
        torch.randn(pair_count, spec.weight_width),
        torch.randn(node_count, spec.node_width),
        torch.randn(2 * pair_count, spec.edge_width),
    )
    grad_output = torch.randn(node_count, spec.output_width)

    baseline = tuple(value.clone().requires_grad_(True) for value in originals)
    baseline_output = _polynomial_reference(
        *baseline,
        sender,
        receiver,
        pair_ids,
        spec,
    )
    baseline_grads = torch.autograd.grad(baseline_output, baseline, grad_output)

    split = tuple(value.clone().requires_grad_(True) for value in originals)
    raw_output = _polynomial_reference(
        split[0].detach(),
        split[1],
        split[2],
        sender,
        receiver,
        pair_ids,
        spec,
    )

    def reference_op(
        output_adjoint,
        node_features,
        edge_features,
        source,
        destination,
        descriptor,
        channels,
    ):
        assert descriptor == spec.descriptor
        assert channels == spec.channels
        return pair_weight_vjp_reference(
            output_adjoint,
            node_features,
            edge_features,
            source,
            destination,
            spec,
        )

    monkeypatch.setattr(bridge, "pair_weight_vjp_descriptor", reference_op)
    bridged = bridge.PairWeightGradientBridge.apply(
        raw_output,
        split[0],
        split[1],
        split[2],
        sender,
        receiver,
        spec.descriptor,
        spec.channels,
    )
    split_grads = torch.autograd.grad(bridged, split, grad_output)
    for actual, expected in zip(split_grads, baseline_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=3.0e-6, atol=3.0e-6)


def test_bridge_preserves_periodic_force_and_stress_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse one radial row without losing position, cell, or strain gradients."""
    spec = LAYER_SPECS[0]
    dtype = torch.float64
    pair_count = 3
    forward_edges = torch.tensor(
        ((0, 0, 2), (1, 2, 2)),
        dtype=torch.int32,
    )
    edge_index = torch.cat((forward_edges, forward_edges.flip(0)), dim=1)
    sender, receiver = edge_index
    unit_shifts_forward = torch.tensor(
        ((0, 0, 0), (1, -1, 0), (0, 0, 1)),
        dtype=torch.int32,
    )
    unit_shifts = torch.cat((unit_shifts_forward, -unit_shifts_forward), dim=0)
    pair_ids = torch.arange(pair_count, dtype=torch.int64).repeat(2)
    directed_ids = torch.arange(2 * pair_count, dtype=torch.int64)
    batch = torch.zeros(3, dtype=torch.int64)

    generator = torch.Generator().manual_seed(1401)
    node_features = torch.randn(
        (3, spec.node_width),
        dtype=dtype,
        generator=generator,
    )
    readout = 0.01 * torch.randn(
        (3, spec.output_width),
        dtype=dtype,
        generator=generator,
    )
    frequencies = torch.linspace(0.15, 0.95, spec.weight_width, dtype=dtype)
    phases = torch.linspace(-0.2, 0.3, spec.weight_width, dtype=dtype)
    initial_positions = torch.tensor(
        ((0.2, 0.3, 0.4), (1.1, 0.7, 0.5), (0.8, 1.4, 1.2)),
        dtype=dtype,
    )
    initial_cell = torch.tensor(
        (((3.1, 0.2, -0.1), (0.4, 2.8, 0.3), (-0.2, 0.5, 3.4)),),
        dtype=dtype,
    )

    def reference_op(
        output_adjoint,
        saved_nodes,
        saved_edges,
        source,
        destination,
        descriptor,
        channels,
    ):
        assert descriptor == spec.descriptor
        assert channels == spec.channels
        return pair_weight_vjp_reference(
            output_adjoint,
            saved_nodes,
            saved_edges,
            source,
            destination,
            spec,
        )

    monkeypatch.setattr(bridge, "pair_weight_vjp_descriptor", reference_op)

    def evaluate(*, reuse_pairs: bool) -> tuple[torch.Tensor, ...]:
        positions = initial_positions.clone().requires_grad_(True)
        cell = initial_cell.clone().requires_grad_(True)
        strain = torch.tensor(
            (((0.03, -0.02, 0.01), (0.04, -0.01, 0.02), (-0.03, 0.01, 0.02)),),
            dtype=dtype,
            requires_grad=True,
        )
        deformed_positions, deformed_cell = deform_positions_and_cell(
            positions,
            cell,
            batch,
            strain,
        )
        shifts = cartesian_shifts(unit_shifts, deformed_cell, edge_index, batch)
        edge_vectors, distances = edge_vectors_and_distances(
            deformed_positions,
            edge_index,
            shifts,
        )
        edge_features = torch.cat(
            (
                edge_vectors,
                edge_vectors.square(),
                torch.sin(edge_vectors),
                torch.cos(edge_vectors),
                distances.unsqueeze(-1),
                edge_vectors[:, 0:1] * edge_vectors[:, 1:2],
                edge_vectors[:, 1:2] * edge_vectors[:, 2:3],
                edge_vectors[:, 2:3] * edge_vectors[:, 0:1],
            ),
            dim=1,
        )

        radial_distances = distances[:pair_count] if reuse_pairs else distances
        radial_weights = torch.sin(
            radial_distances.unsqueeze(-1) * frequencies + phases
        ) + 0.05 * radial_distances.square().unsqueeze(-1)
        indices = pair_ids if reuse_pairs else directed_ids
        output = _polynomial_reference(
            radial_weights.detach() if reuse_pairs else radial_weights,
            node_features,
            edge_features,
            sender,
            receiver,
            indices,
            spec,
        )
        if reuse_pairs:
            output = bridge.PairWeightGradientBridge.apply(
                output,
                radial_weights,
                node_features,
                edge_features,
                sender,
                receiver,
                spec.descriptor,
                spec.channels,
            )
        energy = (output * readout).sum() + 1.0e-4 * output.square().sum()
        position_grad, strain_grad, cell_grad = torch.autograd.grad(
            energy,
            (positions, strain, cell),
        )
        stress = strain_grad / torch.det(cell).abs().view(-1, 1, 1)
        return energy.detach(), -position_grad, stress, cell_grad

    baseline = evaluate(reuse_pairs=False)
    reused = evaluate(reuse_pairs=True)

    torch.testing.assert_close(reused[2], reused[2].mT, rtol=0, atol=1.0e-12)
    for actual, expected in zip(reused, baseline, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2.0e-11, atol=2.0e-11)


def test_only_the_active_descriptor_pair_weight_vjp_op_is_registered() -> None:
    assert not hasattr(torch.ops.nvalchemi_models, "mace_fastf32_pair_weight_vjp")
    assert hasattr(torch.ops.nvalchemi_models, "mace_fastf32_pair_weight_vjp_descriptor")


def test_cute_source_has_no_pair_table_or_pair_count_compile_key() -> None:
    """Lock arithmetic reciprocal addressing and dynamic P compilation."""
    source = inspect.getsource(pair_vjp_cute)
    assert "pair_edges" not in source
    assert "edge_row = pair + pair_side * real_pair_count" in source
    assert tuple(field.name for field in fields(pair_vjp_cute._CompileKey)) == (
        "device_index",
        "architecture",
        "descriptor",
        "channels",
        "pairs_per_cta",
        "pair_features",
        "layouts",
    )
    assert PAIRS_PER_CTA_BY_DESCRIPTOR == {
        "simple_l3_c96": 8,
        "simple_l3_c128": 8,
        "mixed_l3_c128": 1,
    }


def test_identical_small_descriptors_share_compile_cache_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two Small interaction ordinals produce the same descriptor cache key."""
    spec = DESCRIPTOR_SPECS["simple_l3_c96"]
    tensors = (
        torch.empty((5, spec.output_width)),
        torch.empty((5, spec.node_width)),
        torch.empty((6, spec.edge_width)),
        torch.empty((6,), dtype=torch.int32),
        torch.empty((6,), dtype=torch.int32),
        torch.empty((3, spec.weight_width)),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (9, 0))

    interaction0 = pair_vjp_cute._compile_key(
        tensors,
        spec.descriptor,
        spec.channels,
        8,
        False,
    )
    interaction1 = pair_vjp_cute._compile_key(
        tensors,
        spec.descriptor,
        spec.channels,
        8,
        False,
    )

    assert interaction0 == interaction1
    cache = {interaction0: object()}
    assert cache[interaction1] is cache[interaction0]


def test_descriptor_algebra_is_shared_and_derived_from_live_cueq() -> None:
    """Share simple-L3 algebra while preserving exact channel identities."""
    simple96 = DESCRIPTOR_SPECS["simple_l3_c96"]
    simple128 = DESCRIPTOR_SPECS["simple_l3_c128"]
    mixed128 = DESCRIPTOR_SPECS["mixed_l3_c128"]

    assert simple96.algebra is simple128.algebra
    assert simple96.paths is simple128.paths
    assert mixed128.algebra is not simple96.algebra
    for spec in DESCRIPTOR_SPECS.values():
        assert pair_vjp_specs.derive_and_validate_spec(_configured_exact_inner(spec)) is spec
        outer = _fake_exact_outer(_configured_exact_inner(spec))
        assert (
            pair_vjp_specs.derive_and_validate_spec(
                outer,
                descriptor=spec.descriptor,
                channels=spec.channels,
            )
            is spec
        )
        assert outer.m is not None


def test_descriptor_rejects_unsupported_channel_width_and_changed_path() -> None:
    """Fail closed on an unqualified width or any change to the live algebra."""
    spec = DESCRIPTOR_SPECS["simple_l3_c96"]
    wrong_width = _configured_exact_inner(spec)
    wrong_width.operand_extent = 64
    with pytest.raises(RuntimeError, match="unsupported cuEq descriptor"):
        pair_vjp_specs.derive_and_validate_spec(wrong_width)

    changed_path = _configured_exact_inner(spec)
    coefficients = list(changed_path.path_coefficients)
    coefficients[0] += 1.0e-5
    changed_path.path_coefficients = tuple(coefficients)
    with pytest.raises(RuntimeError, match="simple_l3_c96 changed.*scalar path 0"):
        pair_vjp_specs.derive_and_validate_spec(changed_path)


def test_descriptor_rejects_monkey_patched_inner_forward() -> None:
    """A nested inner override would invalidate the direct derivative."""
    inner = _fake_exact_inner()
    inner.forward = lambda *_args, **_kwargs: None

    with pytest.raises(RuntimeError, match="inner cuEq primitive.*monkey-patched forward"):
        pair_vjp_specs._unwrap_uniform_module(_fake_exact_outer(inner))


def test_descriptor_rejects_hooks_on_direct_inner_primitive() -> None:
    """The directly accepted inner layout must be as strict as the wrapper."""
    inner = _fake_exact_inner()
    inner.register_forward_hook(lambda *_args: None)

    with pytest.raises(RuntimeError, match="inner cuEq primitive.*hooks"):
        pair_vjp_specs._unwrap_uniform_module(inner)


@pytest.mark.parametrize(
    ("failure", "expected_cause"),
    (
        ("missing", AttributeError),
        ("wrong_type", TypeError),
        ("malformed", ValueError),
        ("overflow", OverflowError),
    ),
)
def test_descriptor_schema_probe_normalizes_expected_mismatches(
    failure: str,
    expected_cause: type[Exception],
) -> None:
    """Turn malformed upstream schema fields into explicit incompatibility."""
    inner = _fake_exact_inner()
    if failure == "wrong_type":
        inner.num_inputs = object()
    elif failure == "malformed":
        inner.num_inputs = "not-an-integer"
    elif failure == "overflow":
        inner.num_inputs = float("inf")

    with pytest.raises(
        pair_vjp_specs._UnsupportedPairVJPDescriptor,
        match="descriptor schema could not be parsed",
    ) as caught:
        pair_vjp_specs.derive_and_validate_spec(inner, 0)

    assert isinstance(caught.value.__cause__, expected_cause)


@pytest.mark.parametrize("failure_type", (RuntimeError, IndexError))
def test_descriptor_schema_probe_does_not_hide_programming_failures(
    failure_type: type[Exception],
) -> None:
    """Keep programming/runtime failures visible after positive preflight."""
    inner = _fake_exact_inner()

    def fail(_instance: nn.Module) -> int:
        raise failure_type("synthetic descriptor programming failure")

    type(inner).num_inputs = property(fail)
    with pytest.raises(failure_type, match="synthetic descriptor programming failure") as caught:
        pair_vjp_specs.derive_and_validate_spec(inner, 0)
    assert type(caught.value) is failure_type


@pytest.fixture(params=_ARCHITECTURE_CASES)
def pair_vjp_device(request: pytest.FixtureRequest) -> torch.device:
    """Select one exact architecture supported by the strict-FP32 kernel."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    expected_capability = request.param
    if capability != expected_capability:
        pytest.skip(
            f"requires exact sm_{expected_capability[0]}{expected_capability[1]}, "
            f"found sm_{capability[0]}{capability[1]}"
        )
    return device


def _cuda_operands(spec, pair_count: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    node_count = 17
    edge_count = 2 * pair_count
    sender = torch.randint(node_count, (edge_count,), dtype=torch.int32, device=device)
    receiver = torch.randint(node_count, (edge_count,), dtype=torch.int32, device=device)
    node = torch.randn((node_count, spec.node_width), device=device)
    edge = torch.randn((edge_count, spec.edge_width), device=device)
    grad_output = torch.randn((node_count, spec.output_width), device=device)
    return grad_output, node, edge, sender, receiver


@pytest.mark.cuda
@pytest.mark.parametrize("pair_count", (19, 23))
@pytest.mark.parametrize("spec", DESCRIPTOR_SPECS.values(), ids=lambda spec: spec.descriptor)
def test_cute_matches_reference_for_dynamic_pair_tails(
    spec,
    pair_count: int,
    pair_vjp_device: torch.device,
) -> None:
    """Exercise both qualified layer schedules on changing non-tile-aligned P."""
    device = pair_vjp_device
    operands = _cuda_operands(spec, pair_count, device)
    expected = pair_weight_vjp_reference(*operands, spec)
    actual = pair_weight_vjp_descriptor(
        *operands,
        spec.descriptor,
        spec.channels,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(actual, expected, rtol=3.0e-5, atol=3.0e-5)


@pytest.mark.cuda
@pytest.mark.compile
def test_custom_op_fullgraph_reuses_one_artifact_across_pair_counts(
    pair_vjp_device: torch.device,
) -> None:
    """Compile A→B→A pair counts without specializing the CuTe plan on P."""
    device = pair_vjp_device
    spec = DESCRIPTOR_SPECS["simple_l3_c96"]

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled(*operands):
        return pair_weight_vjp_descriptor(
            *operands,
            spec.descriptor,
            spec.channels,
        )

    cache = pair_vjp_cute._get_compiled
    torch.cuda.synchronize(device)
    cache.clear()
    for pair_count in (19, 23, 19):
        operands = _cuda_operands(spec, pair_count, device)
        expected = pair_weight_vjp_reference(*operands, spec)
        actual = compiled(*operands)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(actual, expected, rtol=3.0e-5, atol=3.0e-5)
    assert cache.cache_info().currsize == 1
