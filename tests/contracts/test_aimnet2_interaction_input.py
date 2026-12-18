# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify AIMNet2-NSE interaction layouts, derivatives, and frozen weights."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from nvalchemi_models.execution import _specialize_native_model
from nvalchemi_models.models.aimnet2 import AIMNet2Model
from nvalchemi_models.models.aimnet2._interaction_input import (
    _norms_first_interaction_input,
    portable_interaction_input,
)
from nvalchemi_models.models.aimnet2._local_environment import scalar_vector_invariants
from tests._support.families.aimnet2 import make_optimized_aimnet2


def _reference(features, atomic, channels, moments, projection):
    charge_environment = scalar_vector_invariants(moments, projection)
    return torch.cat((features.flatten(start_dim=1), atomic, channels, charge_environment), dim=-1)


@pytest.mark.compile
@pytest.mark.parametrize(
    ("device", "route"),
    (
        pytest.param("cpu", "portable", id="portable-cpu"),
        pytest.param("cuda", "portable", marks=pytest.mark.cuda, id="portable-cuda"),
        pytest.param("cpu", "norms_first", id="norms-first-cpu"),
        pytest.param("cuda", "norms_first", marks=pytest.mark.cuda, id="norms-first-cuda"),
    ),
)
def test_compiled_nse_interaction_preserves_762_columns_and_adjoints(
    device: str, route: str
) -> None:
    generator = torch.Generator(device=device).manual_seed(29)

    def operand(*shape):
        return torch.randn(*shape, device=device, generator=generator).requires_grad_()

    rows = 15
    operands = (
        operand(rows, 16, 16),
        operand(rows, 448),
        operand(rows, 2),
        operand(rows, 2, 16, 4),
        operand(2, 16, 12),
    )
    cotangent = torch.randn(rows, 1524, device=device, generator=generator)[:, ::2]
    leading_norms = route == "norms_first"
    assembly = _norms_first_interaction_input if leading_norms else portable_interaction_input

    def reference(*args):
        values = _reference(*args)
        if leading_norms:
            return torch.cat((values[:, 738:], values[:, 706:738], values[:, :706]), dim=-1)
        return values

    def evaluate(assemble, arrays, adjoint):
        output = assemble(*arrays)
        return output, torch.autograd.grad(output, arrays, adjoint)

    graph = make_fx(lambda *args: evaluate(assembly, args[:-1], args[-1]), tracing_mode="symbolic")(
        *operands, cotangent
    )
    targets = [node.target for node in graph.graph.nodes]
    forward_op = torch.ops.nvalchemi_models.aimnet2_portable_interaction_input.default
    assert targets.count(forward_op) == (0 if leading_norms else 1)

    compiled = torch.compile(graph, fullgraph=True, dynamic=True)
    with torch.no_grad():
        actual, actual_gradients = compiled(*operands, cotangent)
    expected, expected_gradients = evaluate(reference, operands, cotangent)
    assert actual.shape == (rows, 762)
    assert actual.stride() == (762, 1)
    norms = slice(None, 24) if leading_norms else slice(738, None)
    rest = slice(24, None) if leading_norms else slice(None, 738)
    torch.testing.assert_close(actual[:, rest], expected[:, rest], rtol=0, atol=0)
    torch.testing.assert_close(actual[:, norms], expected[:, norms], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_gradients, expected_gradients, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("norm_width", "supported_matrix", "chunks"),
    ((24, True, (56, 256, 448, 2)), (24, False, (24, 32, 706)), (0, False, ())),
)
def test_nse_capture_preserves_portable_fallback_and_prepared_layout(
    norm_width, supported_matrix, chunks
) -> None:
    def evaluate(features, atomic, channels, moments, projection):
        def paired(*_):
            return atomic, moments

        owner = SimpleNamespace(
            charge_channels=2,
            charge_projection=projection,
            _nse_norm_width=norm_width,
            _packed_paired_environment=paired,
        )
        return AIMNet2Model._paired_interaction_input(
            owner,
            features,
            channels,
            None,
            None,
            {"paired_environment": paired},
            () if supported_matrix else None,
        )

    # FX tracing can consult the CUDA device even when the inputs are fake.
    with FakeTensorMode():
        operands = tuple(
            torch.empty(shape, device="cuda:0")
            for shape in ((15, 16, 16), (15, 448), (15, 2), (15, 2, 16, 4), (2, 16, 12))
        )
        graph = make_fx(evaluate)(*operands)

    nodes = tuple(graph.graph.nodes)
    portable = torch.ops.nvalchemi_models.aimnet2_portable_interaction_input.default
    assert sum(node.target == portable for node in nodes) == (0 if supported_matrix else 1)
    result = nodes[-2]
    assert result.meta["val"].shape == (15, 762)
    if chunks:
        assert result.target == torch.ops.aten.cat.default
        assert tuple(piece.meta["val"].shape[1] for piece in result.args[0]) == chunks
        if supported_matrix:
            invariants = result.args[0][0]
            assert invariants.target == torch.ops.aten.cat.default
            assert tuple(piece.meta["val"].shape[1] for piece in invariants.args[0]) == (24, 32)
    else:
        assert result.target == portable

    generator = torch.Generator().manual_seed(71)
    values = tuple(
        torch.randn(operand.shape, generator=generator, requires_grad=True) for operand in operands
    )
    actual = graph(*values)
    expected = _reference(*values)
    if norm_width:
        expected = torch.cat((expected[:, 738:], expected[:, 706:738], expected[:, :706]), dim=-1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    cotangent = torch.randn(actual.shape, generator=generator)
    torch.testing.assert_close(
        torch.autograd.grad(actual, values, cotangent),
        torch.autograd.grad(expected, values, cotangent),
    )


def test_prepared_nse_linears_keep_checkpoint_state_and_eager_results(tmp_path) -> None:
    generator = torch.Generator().manual_seed(43)
    canonical = make_optimized_aimnet2(torch.device("cpu"))
    snapshot = _specialize_native_model(canonical)
    state = snapshot.state_dict()
    original_buffers = set(dict(snapshot.named_buffers()))
    snapshot._pack_nse_interactions()

    assert canonical._nse_norm_width == 0
    assert snapshot._nse_norm_width == 24
    assert tuple(snapshot.state_dict()) == tuple(state)
    buffers = dict(snapshot.named_buffers())
    packed_names = tuple(f"interactions.{index}.0._norms_first_weight" for index in (1, 2))
    assert set(buffers) - original_buffers == set(packed_names)
    assert sum(buffers[name].numel() * buffers[name].element_size() for name in packed_names) == (
        3_121_152
    )
    for index, name in zip((1, 2), packed_names, strict=True):
        original = canonical.interactions[index][0]
        packed = snapshot.interactions[index][0]
        assert packed.weight is not original.weight and not packed.weight.requires_grad
        assert buffers[name].is_contiguous() and not buffers[name].requires_grad
        weight = original.weight
        torch.testing.assert_close(
            buffers[name],
            torch.cat((weight[:, 738:], weight[:, 706:738], weight[:, :706]), dim=-1),
            rtol=0,
            atol=0,
        )
        values = torch.randn(15, 762, generator=generator)
        leading = torch.cat((values[:, 738:], values[:, 706:738], values[:, :706]), dim=-1)
        torch.testing.assert_close(packed(leading), original(values), rtol=1e-5, atol=3e-6)
    torch.testing.assert_close(snapshot.state_dict(), state, rtol=0, atol=0)

    checkpoint = tmp_path / "snapshot.safetensors"
    snapshot.save_checkpoint(checkpoint)
    restored = AIMNet2Model.from_checkpoint(checkpoint, device="cpu")
    assert restored.config == canonical.config
    assert restored._nse_norm_width == 0
    assert set(dict(restored.named_buffers())) == original_buffers
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    torch.testing.assert_close(restored.state_dict(), canonical.state_dict(), rtol=0, atol=0)
