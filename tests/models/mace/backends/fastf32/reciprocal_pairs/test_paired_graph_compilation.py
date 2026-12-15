# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Outer compiler capture must inline the unchanged CUDA int32 pair math."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext
from torch.overrides import TorchFunctionMode

import nvalchemi_models.compilation as compilation
from nvalchemi_models.models.mace._kernels.reciprocal_pairs import paired_graph
from nvalchemi_models.models.mace._pair_potentials import CovalentRadiiPolynomialEnvelope
from nvalchemi_models.nn._geometry import edge_vectors_and_distances
from nvalchemi_models.nn._pair_potentials import ZBLRepulsion


def _canonical_tensors(edge_index, shifts) -> tuple[torch.Tensor, torch.Tensor]:
    paired = paired_graph.canonicalize_reciprocal_full_coo(
        edge_index, shifts, validate_reciprocity=False
    )
    return paired.edge_index, paired.shifts


def _cpu_graph(repetitions):
    # Include an ordinary pair and a periodic self-image pair, reverse first.
    edge_index = torch.tensor([[1, 2, 0, 2], [0, 2, 1, 2]], dtype=torch.int32)
    shifts = torch.tensor([[0, 0, 0], [-1, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=torch.int32)
    return edge_index.repeat(1, repetitions), shifts.repeat(repetitions, 1)


def _fake_cuda_inputs(mode, inputs):
    return tuple(
        FakeTensor(mode, torch.empty_like(value, device="meta"), torch.device("cuda:0"))
        for value in inputs
    )


class _FakeCudaBasicIndexing(TorchFunctionMode):
    """Avoid CPU-only Torch's C++ CUDA guard before fake slicing dispatch.

    Test-only normalization of this helper's indexing/copy methods into the
    exact ATen slice/select/copy operations. Device properties and math are real;
    this is not evidence of CUDA kernel execution.
    """

    def __torch_function__(self, function, types, args=(), kwargs=None):
        if function is torch.Tensor.copy_ and isinstance(args[0], FakeTensor):
            return torch.ops.aten.copy_.default(*args, **(kwargs or {}))
        if function is torch.Tensor.__getitem__ and isinstance(args[0], FakeTensor):
            value, index = args
            dimension = 0
            for part in index if isinstance(index, tuple) else (index,):
                if isinstance(part, int):
                    value = torch.ops.aten.select.int(value, dimension, part)
                else:
                    assert isinstance(part, slice)
                    value = torch.ops.aten.slice.Tensor(
                        value, dimension, part.start or 0, part.stop, part.step or 1
                    )
                    dimension += 1
            return value
        return function(*args, **(kwargs or {}))


@pytest.mark.parametrize("repetitions", (1, 2, 3))
def test_make_fx_fake_cuda_inlines_identical_int32_graph(repetitions):
    """Trace the real CUDA device branch on CPU, with actual ATen fake kernels."""
    inputs = _cpu_graph(repetitions)
    mode = FakeTensorMode()
    fake_inputs = _fake_cuda_inputs(mode, inputs)
    assert all(value.is_cuda for value in fake_inputs)
    with mode, _FakeCudaBasicIndexing():
        graph = make_fx(_canonical_tensors)(*fake_inputs)
        reference = make_fx(paired_graph._fixed_extent_pair_major_int32)(*fake_inputs)
    assert graph.code == reference.code
    expected = paired_graph._fixed_extent_pair_major_int32(*inputs)
    actual = graph(*inputs)
    for value, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, target, rtol=0, atol=0)


def test_eager_fake_cuda_still_dispatches_to_cached_compiler(monkeypatch):
    """Only an enclosing trace bypasses the existing cached eager CUDA route."""
    inputs = _cpu_graph(1)
    mode = FakeTensorMode()
    fake_inputs = _fake_cuda_inputs(mode, inputs)
    compiled = []

    def compiler(function, **options):
        compiled.append((function, options))
        return function

    paired_graph._compiled_fixed_extent_pair_major_int32.cache_clear()
    monkeypatch.setattr(torch, "compile", compiler)
    try:
        with mode, _FakeCudaBasicIndexing():
            _canonical_tensors(*fake_inputs)
            _canonical_tensors(*fake_inputs)
        assert len(compiled) == 1
        assert compiled[0] == (
            paired_graph._fixed_extent_pair_major_int32,
            {"dynamic": True, "fullgraph": True, "options": {"triton.cudagraphs": False}},
        )
    finally:
        paired_graph._compiled_fixed_extent_pair_major_int32.cache_clear()


@pytest.mark.parametrize("target_device", ("cpu", "cuda"))
def test_symbolic_make_fx_preserves_edge_count_and_reuses_shape_guards(target_device):
    """Real ShapeEnv predicates must admit other positive even edge counts."""
    inputs = _zbl_inputs(6)[1:3]
    shape_env = ShapeEnv(duck_shape=False)
    mode = FakeTensorMode(shape_env=shape_env)
    fake_inputs = tuple(
        mode.from_tensor(
            value,
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC] * value.ndim,
                dynamic_strides=[DimDynamic.DYNAMIC] * value.ndim,
            ),
        )
        for value in inputs
    )
    if target_device == "cuda":
        fake_inputs = tuple(
            FakeTensor(
                mode,
                torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device="meta"),
                torch.device("cuda:0"),
            )
            for value in fake_inputs
        )
    keys = ("edges", "shifts")
    symbols = compilation._input_shape_symbols(keys, fake_inputs)
    pair_counts = []

    def canonicalize(edges, shifts):
        paired = paired_graph.canonicalize_reciprocal_full_coo(
            edges, shifts, validate_reciprocity=False
        )
        pair_counts.append(paired.pair_count)
        return paired.edge_index, paired.shifts

    with _FakeCudaBasicIndexing():
        graph = make_fx(canonicalize, tracing_mode="symbolic")(*fake_inputs)
    guards = compilation._shape_guards(shape_env, symbols, dict(zip(keys, inputs, strict=True)))
    assert isinstance(pair_counts[0], torch.SymInt)
    for edge_count in (6, 8, 10, 12, 6, 8):
        live = _zbl_inputs(edge_count)[1:3]
        assert compilation._shape_guards_match(guards, dict(zip(keys, live, strict=True))), guards
        expected = paired_graph._fixed_extent_pair_major_int32(*live)
        for actual, target in zip(graph(*live), expected, strict=True):
            torch.testing.assert_close(actual, target, rtol=0, atol=0)
    for edges, shifts in (
        (torch.empty((2, 5)), torch.empty((5, 3))),
        (torch.empty((2, 8)), torch.empty((4, 3))),
        (
            torch.empty((2, 2 * (torch.iinfo(torch.int32).max + 1)), device="meta"),
            torch.empty((2 * (torch.iinfo(torch.int32).max + 1), 3), device="meta"),
        ),
    ):
        assert not compilation._shape_guards_match(guards, {"edges": edges, "shifts": shifts})


def _zbl_inputs(edge_count):
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.3, 0.4], [0.2, 1.3, 0.8], [1.4, 0.8, 0.2]],
        requires_grad=True,
    )
    forward = torch.tensor([[0, 1, 2, 0, 1, 2, 0], [1, 2, 3, 2, 3, 0, 3]], dtype=torch.int32)[
        :, : edge_count // 2
    ]
    edges = torch.cat((forward, forward.flip(0)), dim=1)
    shifts = torch.zeros((edge_count, 3), dtype=torch.int32)
    atomic_numbers = torch.tensor([11, 17, 11, 17], dtype=torch.int32)
    return positions, edges, shifts, atomic_numbers


@pytest.mark.parametrize("pair_count", (1, 2, 3, 4, 5, 6, 7))
def test_int32_pair_major_aligns_endpoint_rows_without_dummy_edges(pair_count):
    """Odd pair counts must not misalign the receiver pointer passed to custom ops."""
    _, edges, shifts, _ = _zbl_inputs(2 * pair_count)
    expected_edges, expected_shifts = _canonical_tensors(edges, shifts)
    paired_edges, paired_shifts = paired_graph._fixed_extent_pair_major_int32(edges, shifts)
    torch.testing.assert_close(paired_edges, expected_edges, rtol=0, atol=0)
    torch.testing.assert_close(paired_shifts, expected_shifts, rtol=0, atol=0)
    assert paired_edges.shape == (2, 2 * pair_count)
    assert paired_edges.stride() == (4 * ((pair_count + 2) // 2), 1)
    assert paired_shifts.shape == (2 * pair_count, 3)
    for row in paired_edges:
        assert row.is_contiguous()
        assert row.data_ptr() % 16 == 0
    assert not paired_edges.is_contiguous()
    assert paired_shifts.is_contiguous()


def test_aligned_pair_major_reuses_graph_across_pair_count_parity():
    """Storage alignment must not introduce an odd/even-pair specialization."""
    torch._dynamo.reset()
    graphs = []

    def counting_backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    compiled = torch.compile(
        paired_graph._fixed_extent_pair_major_int32,
        backend=counting_backend,
        dynamic=True,
        fullgraph=True,
    )
    for pair_count in (3, 4, 5, 6, 2, 7, 3):
        _, edges, shifts, _ = _zbl_inputs(2 * pair_count)
        actual_edges, actual_shifts = compiled(edges, shifts)
        expected_edges, expected_shifts = _canonical_tensors(edges, shifts)
        torch.testing.assert_close(actual_edges, expected_edges, rtol=0, atol=0)
        torch.testing.assert_close(actual_shifts, expected_shifts, rtol=0, atol=0)
        assert actual_edges.stride() == (4 * ((pair_count + 2) // 2), 1)
        for row in actual_edges:
            assert row.data_ptr() % 16 == 0
    assert len(graphs) == 1


@pytest.mark.parametrize("route", ("functionalize", "aot_eager"))
def test_endpoint_alignment_survives_functionalization(route):
    """AOT mutation removal must retain aligned rows, not merely eager layout."""
    torch._dynamo.reset()
    producer = paired_graph._fixed_extent_pair_major_int32
    if route == "aot_eager":
        producer = torch.compile(producer, backend="aot_eager", dynamic=True, fullgraph=True)
    for pair_count in (3, 4, 5, 6, 2, 7, 1):
        _, edges, shifts, _ = _zbl_inputs(2 * pair_count)
        if route == "functionalize":
            graph = make_fx(torch.func.functionalize(producer))(edges, shifts)
            actual_edges, actual_shifts = graph(edges, shifts)
        else:
            actual_edges, actual_shifts = producer(edges, shifts)
        expected_edges, expected_shifts = _canonical_tensors(edges, shifts)
        torch.testing.assert_close(actual_edges, expected_edges, rtol=0, atol=0)
        torch.testing.assert_close(actual_shifts, expected_shifts, rtol=0, atol=0)
        assert actual_edges.shape == (2, 2 * pair_count)
        assert actual_edges.stride() == (4 * ((pair_count + 2) // 2), 1)
        for row in actual_edges:
            assert row.is_contiguous()
            assert row.data_ptr() % 16 == 0


@pytest.mark.parametrize("edge_count", (2, 6, 10, 14))
def test_int32_pair_major_preserves_exact_outputs_and_layout_for_pair_tails(edge_count):
    """The compiled producer preserves the public CPU canonicalizer's contract."""
    _, edges, shifts, _ = _zbl_inputs(edge_count)
    expected = _canonical_tensors(edges, shifts)
    actual = paired_graph._fixed_extent_pair_major_int32(edges, shifts)
    for value, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, target, rtol=0, atol=0)
        assert value.dtype == target.dtype == torch.int32
        assert value.shape == target.shape
    assert actual[1].is_contiguous()
    for row in actual[0]:
        assert row.is_contiguous()
        assert row.data_ptr() % 16 == 0


def test_symbolic_int32_producer_unifies_geometry_and_zbl_joint_extents():
    """Full-edge forward and adjoint work must share the representative 2P extent.

    Allocating C0 endpoints/shifts with the input E instead of 2P breaks this:
    parity guards do not make those compiler-visible expressions identical.
    Trace the actual vectors[:P] then norm(P) feature path, not norm(E)[:P].
    """
    potential = ZBLRepulsion(envelope=CovalentRadiiPolynomialEnvelope(order=5, dtype=torch.float32))

    def joint(positions, edges, shifts, atomic_numbers):
        # Match the existing public canonicalizer precondition for the C0 producer.
        edge_count = edges.shape[1]
        if edge_count == 0 or edge_count % 2:
            raise ValueError("positive even edge count required")
        edges, shifts = paired_graph._fixed_extent_pair_major_int32(edges, shifts)
        vectors, _ = edge_vectors_and_distances(positions, edges, shifts)
        lengths = torch.linalg.vector_norm(vectors[: edges.shape[1] // 2], dim=1).unsqueeze(-1)
        distances = torch.cat((lengths, lengths), dim=0).squeeze(-1)
        energy = potential(distances, atomic_numbers, edges).sum()
        return energy, -torch.autograd.grad(energy, positions)[0]

    def reference(positions, edges, shifts, atomic_numbers):
        # Independent general CPU producer and full-edge geometry, without pair features.
        edges, shifts = _canonical_tensors(edges, shifts)
        _, distances = edge_vectors_and_distances(positions, edges, shifts)
        energy = potential(distances, atomic_numbers, edges).sum()
        return energy, -torch.autograd.grad(energy, positions)[0]

    inputs = _zbl_inputs(6)
    keys = ("positions", "edges", "shifts", "atomic_numbers")
    shape_env = ShapeEnv(duck_shape=False)
    mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=shape_env)
    fake_inputs = tuple(
        mode.from_tensor(
            value,
            symbolic_context=StatelessSymbolicContext(
                dynamic_sizes=[DimDynamic.DYNAMIC] * value.ndim,
                dynamic_strides=[DimDynamic.DYNAMIC] * value.ndim,
            ),
        )
        for value in inputs
    )
    symbols = compilation._input_shape_symbols(keys, fake_inputs)
    graph = make_fx(joint, tracing_mode="symbolic", _allow_non_fake_inputs=True)(*fake_inputs)
    graph.graph.eliminate_dead_code()
    graph.recompile()
    guards = compilation._shape_guards(shape_env, symbols, dict(zip(keys, inputs, strict=True)))
    for edge_count in (6, 8, 10, 12, 14, 6):
        live = _zbl_inputs(edge_count)
        assert compilation._shape_guards_match(guards, dict(zip(keys, live, strict=True))), guards
        torch.testing.assert_close(graph(*live), reference(*live))
    # P=1 is a distinct singleton shape family, not a replay claim for this P>=2 trace.
    torch.testing.assert_close(joint(*_zbl_inputs(2)), reference(*_zbl_inputs(2)))

    nodes = list(graph.graph.nodes)
    norms = [node for node in nodes if node.target == torch.ops.aten.linalg_vector_norm.default]
    assert len(norms) == 1
    pair_extent = norms[0].meta["val"].shape[0]
    assert isinstance(pair_extent, torch.SymInt)
    full_extent = 2 * pair_extent.node.expr

    def assert_full_extent(node, dimension=0):
        extent = node.meta["val"].shape[dimension]
        expression = extent.node.expr if isinstance(extent, torch.SymInt) else extent
        assert expression == full_extent, (node.target, node.name, expression, full_extent)

    # Endpoint gathers feed both position geometry and the real ZBL/covalent envelope.
    gathers = [node for node in nodes if node.target == torch.ops.aten.index_select.default]
    assert len(gathers) >= 6
    for node in gathers:
        assert_full_extent(node)
    feature_vectors = norms[0].args[0]
    assert feature_vectors.target == torch.ops.aten.slice.Tensor
    assert_full_extent(feature_vectors.args[0])
    cats = [node for node in nodes if node.target == torch.ops.aten.cat.default]
    assert len(cats) == 1
    assert_full_extent(cats[0])
    exps = [node for node in nodes if node.target == torch.ops.aten.exp.default]
    assert len(exps) == 4
    for node in exps:
        assert_full_extent(node)

    # Include ZBL backward divisions and the scatter into full-edge geometry.
    energy = next(node for node in nodes if node.op == "output").args[0][0]
    divisions = [
        node
        for node in nodes
        if node.target == torch.ops.aten.div.Tensor and node.meta["val"].ndim == 1
    ]
    assert any(nodes.index(node) < nodes.index(energy) for node in divisions)
    assert any(nodes.index(node) > nodes.index(energy) for node in divisions)
    for node in divisions:
        assert_full_extent(node)
    geometry_adjoints = [
        node
        for node in nodes
        if node.target == torch.ops.aten.slice_backward.default and node.meta["val"].ndim == 2
    ]
    assert len(geometry_adjoints) == 1
    assert_full_extent(geometry_adjoints[0])
    position_adjoints = [node for node in nodes if node.target == torch.ops.aten.index_add.default]
    assert len(position_adjoints) == 2
    for node in position_adjoints:
        assert_full_extent(node.args[3])


@pytest.mark.parametrize(
    "edge_shape,shift_shape,message",
    (
        ((2, 0), (0, 3), "positive even"),
        ((2, 3), (3, 3), "positive even"),
        ((3, 4), (4, 3), "edge_index must have shape"),
        ((2, 4), (3, 3), "shifts must have shape"),
        ((2, 4), (4, 2), "shifts must have shape"),
    ),
)
def test_symbolic_support_retains_eager_invalid_shape_errors(edge_shape, shift_shape, message):
    with pytest.raises(ValueError, match=message):
        _canonical_tensors(
            torch.zeros(edge_shape, dtype=torch.int32),
            torch.zeros(shift_shape, dtype=torch.int32),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_make_fx_and_outer_dynamo_preserve_pair_math():
    """Exercise real-device tracing and eager cached execution on rebuilt lists."""
    outer = torch.compile(_canonical_tensors, backend="eager", fullgraph=True, dynamic=True)
    for repetitions in (1, 2, 3):
        inputs = tuple(value.cuda() for value in _cpu_graph(repetitions))
        expected = paired_graph._fixed_extent_pair_major_int32(*inputs)
        captured = make_fx(_canonical_tensors)(*inputs)
        for actual in (_canonical_tensors(*inputs), captured(*inputs), outer(*inputs)):
            for value, target in zip(actual, expected, strict=True):
                torch.testing.assert_close(value, target, rtol=0, atol=0)
