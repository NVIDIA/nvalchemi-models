# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU wiring checks; numerical CuTe qualification is a separate GPU gate."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nvalchemi_models.models.mace import _layers
from nvalchemi_models.models.mace.model import MACEModel
from nvalchemi_models.nn._cueq.ops import BucketedSegmentedPolynomial


class _Polynomial(nn.Module):
    def forward(self, inputs, input_indices, output_shapes, output_indices, **kwargs):
        self.call = (inputs, input_indices, output_shapes, output_indices, kwargs)
        return [inputs[1] + 1]


class _Convolution(nn.Module):
    def __init__(self, polynomial):
        super().__init__()
        self.segmented_polynomial = polynomial
        self.transpose_in1 = self.transpose_in2 = self.transpose_out = None

    def forward(self, *args):
        self.native_args = args
        return args[0] + 7


def test_exact_row_helper_preserves_default_convolution_call():
    operation = _Convolution(_Polynomial())
    x, sh, w = torch.ones(3, 2), torch.ones(4, 2), torch.ones(4, 2)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    result = _layers._apply_edge_tensor_product(operation, x, sh, w, edges, None)
    torch.testing.assert_close(result, x + 7)
    assert operation.native_args[0] is x
    assert not hasattr(operation.segmented_polynomial, "call")


def test_exact_rows_bypass_only_the_native_bucket_wrapper():
    polynomial = _Polynomial()
    operation = _Convolution(
        BucketedSegmentedPolynomial(polynomial, bucket_size=256, always_pad=True)
    )
    x, sh, w = torch.ones(3, 2), torch.ones(4, 2), torch.ones(4, 2)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    result = _layers._apply_edge_tensor_product(operation, x, sh, w, edges, 3)
    torch.testing.assert_close(result, x + 1)
    assert polynomial.call[0][1] is x
    assert polynomial.call[4] == {}


def test_pair_feature_helper_forwards_private_contract_and_checks_extent():
    polynomial = _Polynomial()
    operation = _Convolution(polynomial)
    x, sh, w = torch.ones(3, 2), torch.ones(2, 2), torch.ones(2, 2)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    _layers._apply_edge_tensor_product(operation, x, sh, w, edges, 3, True)
    assert polynomial.call[4] == {"_exact_rows": 3, "_fastf32_pair_features": True}
    with pytest.raises(RuntimeError, match="extent"):
        _layers._apply_edge_tensor_product(operation, x, sh, w, edges, 4, True)


def test_installed_bucket_subclass_keeps_its_optimized_dispatch():
    # Production TP replacements inherit the native bucket class but override
    # forward. Unwrapping by isinstance would discard our optimized operation.
    class InstalledPolynomial(BucketedSegmentedPolynomial):
        def forward(self, inputs, input_indices, output_shapes, output_indices, **options):
            self.options = options
            return [inputs[1] + 2]

    polynomial = InstalledPolynomial(_Polynomial(), bucket_size=256, always_pad=True)
    operation = _Convolution(polynomial)
    x, sh, w = torch.ones(3, 2), torch.ones(2, 2), torch.ones(2, 2)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    result = _layers._apply_edge_tensor_product(operation, x, sh, w, edges, 3, True)
    torch.testing.assert_close(result, x + 2)
    assert polynomial.options == {"_exact_rows": 3, "_fastf32_pair_features": True}
    assert not hasattr(polynomial.segmented_polynomial, "call")


def test_pair_density_matches_expanded_directed_values_and_gradients():
    values = torch.tensor([[2.0], [3.0]], requires_grad=True)
    receivers = torch.tensor([1, 2, 0, 1])
    paired = _layers._scatter_density(values, receivers, 3, pair_features=True)
    native = _layers._scatter_density(
        torch.cat((values, values)), receivers, 3, pair_features=False
    )
    torch.testing.assert_close(paired, native)
    gp = torch.autograd.grad(paired.square().sum(), values, retain_graph=True)[0]
    gn = torch.autograd.grad(native.square().sum(), values)[0]
    torch.testing.assert_close(gp, gn)


class _Radial(nn.Module):
    def forward(self, lengths, numbers, edges):
        self.rows = lengths.shape[0]
        self.edges = edges
        return lengths, None


class _Interaction(nn.Module):
    def forward(self, **kwargs):
        self.call = kwargs
        return kwargs["node_feats"], None


class _Product(nn.Module):
    def forward(self, **kwargs):
        return kwargs["node_feats"]


class _Pair(nn.Module):
    def forward(self, lengths, numbers, edges):
        self.lengths = lengths
        return torch.zeros(numbers.shape[0])


class _Energy(nn.Module):
    def atomic_and_total_energy(self, energy, numbers, batch, count, **kwargs):
        return energy, energy.sum().reshape(1)


def _model():
    model = MACEModel.__new__(MACEModel)
    nn.Module.__init__(model)
    model._config = SimpleNamespace(pair_repulsion=True)
    model.model_dtype = torch.float32
    model.spherical_harmonics = nn.Identity()
    model.radial_embedding = _Radial()
    model.node_embedding = nn.Embedding(2, 1)
    model.interactions = nn.ModuleList([_Interaction()])
    model.products = nn.ModuleList([_Product()])
    model.readouts = nn.ModuleList([nn.Identity()])
    model.pair_repulsion_fn = _Pair()
    model.energy_head = _Energy()
    return model


@pytest.mark.parametrize("paired", [False, True])
def test_private_forward_hooks_preserve_pair_lengths_and_pass_owned_plan(paired):
    model = _model()
    edges = torch.tensor([[0, 1, 1, 2], [1, 2, 0, 1]])
    vectors = torch.tensor([[1.0, 0, 0], [2.0, 0, 0], [-1.0, 0, 0], [-2.0, 0, 0]])
    prepared = SimpleNamespace(
        atomic_numbers=torch.tensor([1, 8, 1]),
        species_index=torch.tensor([0, 1, 0]),
        product_species_index=torch.tensor([0, 1, 0]),
        batch_idx=torch.zeros(3, dtype=torch.int32),
        num_graphs=1,
    )
    skip = object()
    plan = SimpleNamespace(rows=3, bound_skips=(skip,)) if paired else None
    model._forward_impl(
        edges,
        prepared,
        vectors,
        _fastf32_system_plan=plan,
        _fastf32_exact_rows=3 if paired else None,
        _fastf32_pair_features=paired,
    )
    assert model.radial_embedding.rows == (2 if paired else 4)
    torch.testing.assert_close(model.pair_repulsion_fn.lengths, torch.tensor([1.0, 2.0, 1.0, 2.0]))
    call = model.interactions[0].call
    if paired:
        assert call["_fastf32_skip_plan"] is skip
        assert call["_fastf32_pair_features"] is True
    else:
        assert "_fastf32_skip_plan" not in call


def test_optimized_hook_is_lazy_and_delegates_only_on_explicit_preparation(monkeypatch):
    import sys
    from types import ModuleType

    marker = object()
    module = ModuleType("nvalchemi_models.models.mace._backends.fastf32.execution")
    calls = []

    def prepare(model, *, example_inputs):
        calls.append((model, example_inputs))
        return marker

    module.prepare_optimized_mace = prepare
    monkeypatch.setitem(sys.modules, module.__name__, module)
    model = _model()
    example = {"atomic_numbers": torch.tensor([1])}
    assert model._prepare_optimized_execution(example_inputs=example) is marker
    assert calls == [(model, example)]
