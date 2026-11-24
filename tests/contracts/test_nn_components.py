# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public shape, dtype, layout, and numerical contracts for shared nn components."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import nvalchemi_models.nn as nn_namespace
from nvalchemi_models.models import SevenNetConfig
from nvalchemi_models.models.mace._pair_potentials import CovalentRadiiPolynomialEnvelope
from nvalchemi_models.nn import _o3 as o3
from nvalchemi_models.nn import _radial as radial
from nvalchemi_models.nn import _so2 as so2
from nvalchemi_models.nn._charges import alpha_beta_to_charge_spin, charge_spin_to_alpha_beta
from nvalchemi_models.nn._cueq.ops import BucketedSegmentedPolynomial
from nvalchemi_models.nn._elements import COVALENT_RADII
from nvalchemi_models.nn._embedding import SpeciesEmbedding
from nvalchemi_models.nn._energy import AtomicEnergyHead
from nvalchemi_models.nn._geometry import cartesian_shifts, edge_vectors_and_distances
from nvalchemi_models.nn._graph import resolve_batch_ptr, scatter_sum, sum_nodes_by_graph
from nvalchemi_models.nn._mlp import MLP
from nvalchemi_models.nn._pair_potentials import ZBLRepulsion
from nvalchemi_models.nn._so2 import DegreeToOrderLayout
from nvalchemi_models.nn._species import SpeciesLookup
from nvalchemi_models.nn._units import BOHR_TO_ANGSTROM, HARTREE_TO_EV


def test_private_nn_subpackage_exports_are_importable() -> None:
    assert nn_namespace.__all__ == ()
    for module in (radial, o3, so2):
        assert all(hasattr(module, name) for name in module.__all__)


def test_bucketed_segmented_polynomial_fake_trace_replays_dynamic_row_counts() -> None:
    try:
        from torch.fx.experimental.dynamic_spec import ShapeVar, TensorSpec
    except ImportError:
        pytest.skip("explicit TensorSpec dynamic tracing is unavailable in this PyTorch")

    from torch.fx.experimental.proxy_tensor import make_fx

    class PassThroughSegmentedPolynomial(nn.Module):
        def forward(self, inputs, input_indices=None, output_shapes=None, output_indices=None):
            return [inputs[0]]

    class CaptureBucketedInput(torch.fx.Interpreter):
        def run_node(self, node):
            result = super().run_node(node)
            if node.target == torch.ops.aten.cat.default:
                self.bucketed_input = result
            return result

    def sample(num_rows: int) -> torch.Tensor:
        return torch.linspace(-0.5, 0.5, num_rows * 4, dtype=torch.float64).reshape(num_rows, 4)

    for always_pad in (False, True):
        wrapper = BucketedSegmentedPolynomial(
            PassThroughSegmentedPolynomial(), bucket_size=64, always_pad=always_pad
        )

        def make_apply(polynomial_wrapper: BucketedSegmentedPolynomial):
            def apply(features: torch.Tensor) -> torch.Tensor:
                return polynomial_wrapper([features], {0: None}, {0: features}, [0])[0]

            return apply

        traced = make_fx(
            make_apply(wrapper),
            tracing_mode="fake",
            dynamic_shapes={"features": TensorSpec([ShapeVar("nodes", min=1), 4])},
            _error_on_data_dependent_ops=True,
        )(sample(4))

        for num_rows in (1, 4, 5, 64, 65):
            expected_rows = ((num_rows + int(always_pad) + 63) // 64) * 64
            actual_features = sample(num_rows).requires_grad_()
            expected_features = actual_features.detach().clone().requires_grad_()
            interpreter = CaptureBucketedInput(traced)
            actual = interpreter.run(actual_features)
            bucketed_input = interpreter.bucketed_input
            expected = F.pad(
                expected_features,
                (0, 0, 0, expected_rows - num_rows),
            )

            assert bucketed_input.shape == (expected_rows, 4)
            assert torch.equal(bucketed_input, expected)
            assert actual.shape == (num_rows, 4)
            assert torch.equal(actual, actual_features)

            force = torch.linspace(
                0.25, 1.25, bucketed_input.numel(), dtype=bucketed_input.dtype
            ).reshape_as(bucketed_input)
            actual_gradient = torch.autograd.grad((bucketed_input * force).sum(), actual_features)[
                0
            ]
            expected_gradient = torch.autograd.grad((expected * force).sum(), expected_features)[0]
            assert torch.equal(actual_gradient, expected_gradient)


def test_radial_components_preserve_distance_dtype_and_feature_shape() -> None:
    distances = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float32)
    gaussian = radial.ShiftedGaussianBasis.from_uniform_interval(0.0, 3.0, 3)
    bessel = radial.BesselBasis(3.0, 3)
    embedding = radial.RadialEmbedding(gaussian, radial.CosineCutoff(3.0))

    gaussian_features = gaussian(distances)
    bessel_features = bessel(distances)
    embedded, envelope = embedding(distances)

    assert gaussian_features.shape == bessel_features.shape == embedded.shape == (3, 3)
    assert gaussian_features.dtype == bessel_features.dtype == embedded.dtype == torch.float32
    assert envelope is None
    assert torch.all(embedded[-1] == 0)

    for cutoff in (
        radial.CosineCutoff(3.0),
        radial.ExponentialCutoff(3.0),
        radial.PolynomialCutoff(3.0),
        radial.XPLORCutoff(3.0, onset=2.0),
    ):
        values = cutoff(distances)
        assert values.shape == distances.shape
        assert values.dtype == distances.dtype
        assert values[-1] == 0


def test_radial_function_and_module_forms_evaluate_the_same_contract() -> None:
    distances = torch.tensor([0.25, 1.5, 3.0], dtype=torch.float32)
    gaussian = radial.ShiftedGaussianBasis.from_uniform_interval(0.0, 3.0, 3)
    torch.testing.assert_close(
        gaussian(distances),
        torch.exp(-gaussian.width * (distances[:, None] - gaussian.centers).square()),
    )

    bessel = radial.BesselBasis(3.0, 3)
    torch.testing.assert_close(
        bessel(distances),
        radial.bessel_basis(distances, bessel.frequencies, bessel.prefactor),
    )

    cutoff = torch.tensor(3.0)
    cases = (
        (radial.CutoffFunctionConfig(kind="cosine"), radial.CosineCutoff(3.0)),
        (radial.CutoffFunctionConfig(kind="exponential"), radial.ExponentialCutoff(3.0)),
        (
            radial.CutoffFunctionConfig(kind="polynomial", order=4),
            radial.PolynomialCutoff(3.0, order=4),
        ),
        (
            radial.CutoffFunctionConfig(kind="xplor", onset=2.0),
            radial.XPLORCutoff(3.0, onset=2.0),
        ),
    )
    for config, module in cases:
        functional = radial.make_cutoff_function(config)
        torch.testing.assert_close(functional(distances, cutoff), module(distances))


@pytest.mark.parametrize(
    ("config", "module_type"),
    (
        (radial.CutoffFunctionConfig(kind="cosine"), radial.CosineCutoff),
        (radial.CutoffFunctionConfig(kind="polynomial", order=4), radial.PolynomialCutoff),
        (
            radial.CutoffFunctionConfig(kind="xplor", onset=1.5),
            radial.XPLORCutoff,
        ),
        (radial.CutoffFunctionConfig(kind="exponential"), radial.ExponentialCutoff),
    ),
)
def test_cutoff_factory_returns_stateful_modules_with_matching_values_and_gradients(
    config: radial.CutoffFunctionConfig, module_type: type[torch.nn.Module]
) -> None:
    distances = torch.tensor([0.5, 1.5, 2.5, 3.0], dtype=torch.float64, requires_grad=True)
    module = radial.make_cutoff(config, 3.0, dtype=torch.float64)
    functional = radial.make_cutoff_function(config)

    assert isinstance(module, module_type)
    observed = module(distances)
    reference = functional(distances, torch.tensor(3.0, dtype=torch.float64))
    torch.testing.assert_close(observed, reference)
    observed_grad = torch.autograd.grad(observed.sum(), distances, retain_graph=True)[0]
    reference_grad = torch.autograd.grad(reference.sum(), distances)[0]
    torch.testing.assert_close(observed_grad, reference_grad)
    assert observed[-1] == 0


def test_unchecked_species_lookup_does_not_extract_input_scalars() -> None:
    class RejectScalarExtraction(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                raise AssertionError("unchecked component extracted a tensor scalar")
            return func(*args, **(kwargs or {}))

    lookup = SpeciesLookup((1, 8))
    assert not lookup.validate_inputs
    atomic_numbers = torch.tensor([1, 8], dtype=torch.int32)

    with RejectScalarExtraction():
        indices = lookup(atomic_numbers)

    assert indices.tolist() == [0, 1]


@pytest.mark.compile
def test_checked_species_lookup_make_fx_capture_skips_value_checks() -> None:
    from torch.fx.experimental.proxy_tensor import make_fx

    lookup = SpeciesLookup((1, 8), validate_inputs=True)
    atomic_numbers = torch.tensor([1, 8], dtype=torch.int32)
    traced_lookup = make_fx(lookup)(atomic_numbers)
    assert traced_lookup(atomic_numbers).tolist() == [0, 1]


def test_checked_species_lookup_rejects_invalid_atomic_numbers() -> None:
    lookup = SpeciesLookup((1, 8), validate_inputs=True)

    with pytest.raises(ValueError, match="positive atomic numbers"):
        lookup(torch.tensor([0], dtype=torch.int32))
    with pytest.raises(ValueError, match="not present in config.atomic_numbers"):
        lookup(torch.tensor([6], dtype=torch.int32))


def test_agnesi_transform_uses_directed_edge_layout() -> None:
    distances = torch.tensor([[1.0], [1.5]], dtype=torch.float32)
    atomic_numbers = torch.tensor([1, 8], dtype=torch.int32)
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)

    transform = radial.AgnesiTransform()
    transformed = transform(distances, atomic_numbers, edge_index)

    assert transformed.shape == distances.shape
    assert transformed.dtype == distances.dtype
    assert torch.all((0 < transformed) & (transformed <= 1))
    torch.testing.assert_close(
        transformed,
        radial.agnesi_transform(
            distances,
            atomic_numbers,
            edge_index,
            transform.q,
            transform.p,
            transform.a,
            transform.covalent_radii,
        ),
    )


def test_o3_components_obey_declared_flat_irrep_layouts() -> None:
    irreps = o3.Irreps.parse("2x0e + 1x1o")
    assert irreps.dim == 5
    assert irreps.slices() == [slice(0, 2), slice(2, 5)]
    assert str(o3.spherical_harmonics_irreps(2)) == "1x0e+1x1o+1x2e"

    features = torch.randn(4, irreps.dim)
    linear = o3.EquivariantLinear(irreps, irreps, biases=True)
    embedding = SpeciesEmbedding(num_species=3, output_width=irreps.dim)
    activated = o3.ScalarActivation(o3.Irreps.parse("2x0e"), [F.silu])
    gated = o3.GatedEquivariantBlock(
        o3.Irreps.parse("1x0e"),
        [F.silu],
        o3.Irreps.parse("1x0e"),
        [F.silu],
        o3.Irreps.parse("1x1o"),
    )
    mlp = o3.FullyConnectedNet([3, 4, 2], act=F.silu)

    assert linear(features).shape == features.shape
    assert linear(features).dtype == features.dtype
    assert embedding(torch.tensor([0, 2], dtype=torch.int32)).shape == (2, irreps.dim)
    assert activated(torch.randn(4, 2)).shape == (4, 2)
    assert gated(torch.randn(4, gated.irreps_in.dim)).shape == (4, gated.irreps_out.dim)
    assert mlp(torch.randn(4, 3)).shape == (4, 2)


def test_o3_linear_and_gate_are_equivariant_for_vector_features() -> None:
    rotation = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )

    irreps = o3.Irreps.parse("2x0e + 1x1o")
    features = torch.randn(5, irreps.dim)
    rotated_features = features.clone()
    rotated_features[:, 2:] = features[:, 2:] @ rotation.mT
    linear = o3.EquivariantLinear(irreps, irreps, biases=True)
    output = linear(features)
    rotated_output = linear(rotated_features)
    expected = output.clone()
    expected[:, 2:] = output[:, 2:] @ rotation.mT
    torch.testing.assert_close(rotated_output, expected)

    gate = o3.GatedEquivariantBlock(
        o3.Irreps.parse("1x0e"),
        [F.silu],
        o3.Irreps.parse("1x0e"),
        [torch.sigmoid],
        o3.Irreps.parse("1x1o"),
    )
    gate_input = torch.randn(5, gate.irreps_in.dim)
    rotated_gate_input = gate_input.clone()
    rotated_gate_input[:, 2:] = gate_input[:, 2:] @ rotation.mT
    gate_output = gate(gate_input)
    expected_gate_output = gate_output.clone()
    expected_gate_output[:, 1:] = gate_output[:, 1:] @ rotation.mT
    torch.testing.assert_close(gate(rotated_gate_input), expected_gate_output)


def test_public_geometry_helpers_keep_directed_edge_and_batch_shapes() -> None:
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    shifts = torch.zeros((2, 3))
    vectors, distances = edge_vectors_and_distances(positions, edge_index, shifts)

    assert vectors.shape == (2, 3)
    assert distances.shape == (2,)
    assert vectors.dtype == distances.dtype == positions.dtype
    torch.testing.assert_close(distances, torch.ones(2))


def test_species_lookup_preserves_configured_order_and_reserves_zero() -> None:
    lookup = SpeciesLookup((8, 0, 1), reserve_zero=True, validate_inputs=True)
    indices = lookup(torch.tensor([1, 8], dtype=torch.int32))

    assert indices.dtype == torch.int32
    assert indices.tolist() == [2, 0]
    assert lookup.state_dict() == {}
    with pytest.raises(ValueError, match="positive"):
        lookup(torch.tensor([0], dtype=torch.int32))
    with pytest.raises(ValueError, match="not present"):
        lookup(torch.tensor([6], dtype=torch.int32))


def test_species_embedding_uses_scaled_rows_for_compact_indices() -> None:
    embedding = SpeciesEmbedding(num_species=3, output_width=2)
    indices = torch.tensor([2, 0, 2], dtype=torch.int32)

    output = embedding(indices)
    expected = F.embedding(indices, embedding.weight) * (3**-0.5)

    assert output.shape == (3, 2)
    torch.testing.assert_close(output, expected)


def test_species_equivariant_linear_selects_scaled_public_equivariant_maps() -> None:
    irreps = o3.Irreps.parse("2x0e + 1x1o")
    layer = o3.SpeciesEquivariantLinear(irreps, irreps, num_species=3, layout="mul_ir")
    reference = o3.EquivariantLinear(irreps, irreps, layout="mul_ir")
    features = torch.randn(3, irreps.dim)
    species_index = torch.tensor([2, 0, 1], dtype=torch.int32)

    observed = layer(features, species_index)
    expected = torch.stack(
        [
            reference(features[index : index + 1], weight=layer.weight[species_index[index]])[0]
            for index in range(features.shape[0])
        ]
    ) * (3**-0.5)

    torch.testing.assert_close(observed, expected)


def test_species_equivariant_linear_supports_arbitrary_leading_dimensions_and_gradients() -> None:
    torch.manual_seed(29)
    irreps = o3.Irreps.parse("2x0e + 1x1o")
    layer = o3.SpeciesEquivariantLinear(irreps, irreps, num_species=3, layout="mul_ir").to(
        dtype=torch.float64
    )
    for leading_shape in ((2, 3), (2, 2, 3)):
        features = torch.randn(
            (*leading_shape, irreps.dim), dtype=torch.float64, requires_grad=True
        )
        species_index = (
            torch.arange(math.prod(leading_shape), dtype=torch.int32).reshape(leading_shape)
            % layer.num_species
        )

        observed = layer(features, species_index)
        flat_features = features.reshape(-1, irreps.dim)
        flat_species = species_index.reshape(-1)
        expected = torch.stack(
            [
                layer.linear(flat_features[index : index + 1], weight=layer.weight[species])[0]
                for index, species in enumerate(flat_species)
            ]
        ).reshape(*leading_shape, irreps.dim) * (layer.num_species**-0.5)
        torch.testing.assert_close(observed, expected)

        cotangent = torch.randn_like(observed)
        observed_gradients = torch.autograd.grad(
            (observed * cotangent).sum(), (features, layer.weight), retain_graph=True
        )
        expected_gradients = torch.autograd.grad(
            (expected * cotangent).sum(), (features, layer.weight)
        )
        for actual, reference in zip(observed_gradients, expected_gradients, strict=True):
            torch.testing.assert_close(actual, reference)

        with pytest.raises(ValueError, match="match the leading feature dimensions"):
            layer(features, species_index[..., :-1])


def test_shifted_gaussian_basis_uniform_factory_preserves_public_defaults() -> None:
    legacy = radial.ShiftedGaussianBasis.from_uniform_interval(0.0, 6.0, 32)
    assert legacy.centers[0] == 0
    assert legacy.centers[-1] < 6.0
    assert legacy.width == pytest.approx((32 / 6.0) ** 2)
    assert set(legacy.state_dict()) == {"centers", "width"}
    assert legacy(torch.tensor([0.0, 3.0])).shape == (2, 32)

    included = radial.ShiftedGaussianBasis.from_uniform_interval(
        0.0,
        6.0,
        32,
        endpoint="include",
        width_coefficient=0.125,
        persistent=False,
    )
    torch.testing.assert_close(included.centers, torch.linspace(0.0, 6.0, 32))
    assert included.centers[-1] == 6.0
    assert included.width == pytest.approx(0.125 * (31 / 6.0) ** 2)
    assert included.state_dict() == {}


def test_polynomial_cutoff_matches_independent_values_and_gradients() -> None:
    distances = torch.linspace(0.0, 1.2, 17, dtype=torch.float32, requires_grad=True)
    cutoff = torch.tensor(1.1, dtype=torch.float32)
    order = 5
    scaled = distances / cutoff
    p = float(order)
    a = -(p + 1.0) * (p + 2.0) / 2.0
    b = p * (p + 2.0)
    c = -p * (p + 1.0) / 2.0
    expected = torch.where(
        scaled < 1,
        1.0 + scaled**p * (a + scaled * (b + c * scaled)),
        torch.zeros_like(scaled),
    )

    observed = radial.polynomial_cutoff(distances, cutoff, order, factored=True)
    module = radial.PolynomialCutoff(1.1, order=order, factored=True)
    torch.testing.assert_close(observed, expected, atol=0, rtol=0)
    torch.testing.assert_close(module(distances), expected, atol=0, rtol=0)
    observed_grad = torch.autograd.grad(observed.sum(), distances, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected.sum(), distances)[0]
    torch.testing.assert_close(observed_grad, expected_grad, atol=0, rtol=0)


def test_mlp_and_public_graph_reductions_match_direct_references() -> None:
    mlp = MLP((3, 4, 2), activation=nn.SiLU)
    values = torch.randn(5, 3, requires_grad=True)
    output = mlp(values)
    assert output.shape == (5, 2)
    output.square().sum().backward()
    assert values.grad is not None

    source = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    index = torch.tensor([0, 0, 2], dtype=torch.int64)
    expected_scatter = torch.tensor([[4.0, 6.0], [0.0, 0.0], [5.0, 6.0], [0.0, 0.0]])
    torch.testing.assert_close(scatter_sum(source, index, 4), expected_scatter)

    node_values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    batch = torch.tensor([0, 0, 2], dtype=torch.int32)
    graph_sums = sum_nodes_by_graph(node_values, batch, 4, dtype=torch.float64)
    assert graph_sums.dtype == torch.float64
    torch.testing.assert_close(graph_sums, torch.tensor([3.0, 0.0, 3.0, 0.0], dtype=torch.float64))


def test_energy_calibration_reduces_public_atomic_values_and_references() -> None:
    head = AtomicEnergyHead(
        atomic_numbers=(1, 8),
        scale=2.0,
        bias=0.5,
        reference=3.0,
        graph_offset=1.0,
    )
    neural = torch.tensor([1.0, 2.0, 3.0])
    atomic_numbers = torch.tensor([1, 8, 1], dtype=torch.int32)
    batch = torch.tensor([0, 0, 1], dtype=torch.int32)

    atomic, totals = head.atomic_and_total_energy(neural, atomic_numbers, batch, 2)
    expected_totals = torch.tensor([14.0, 10.5], dtype=torch.float64)
    torch.testing.assert_close(totals, expected_totals)
    torch.testing.assert_close(
        head.total_energy(neural, atomic_numbers, batch, 2),
        expected_totals,
    )
    assert atomic.dtype == torch.float64


def test_charge_spin_conversions_are_inverse_for_graph_targets() -> None:
    charge = torch.tensor([2.0, -1.0])
    spin = torch.tensor([0.0, 1.0])
    alpha_beta = charge_spin_to_alpha_beta(charge, spin)

    assert alpha_beta.shape == (2, 2)
    torch.testing.assert_close(alpha_beta, torch.tensor([[1.0, 1.0], [0.0, -1.0]]))
    recovered_charge, recovered_spin = alpha_beta_to_charge_spin(alpha_beta)
    torch.testing.assert_close(recovered_charge, charge)
    torch.testing.assert_close(recovered_spin, spin)


def _zbl_reference(distances: torch.Tensor, z_sender: torch.Tensor, z_receiver: torch.Tensor):
    screening_length = 0.4543 * 0.529 / (z_sender**0.3 + z_receiver**0.3)
    x = distances / screening_length
    screening = (
        0.1818 * torch.exp(-3.2 * x)
        + 0.5099 * torch.exp(-0.9423 * x)
        + 0.2802 * torch.exp(-0.4028 * x)
        + 0.02817 * torch.exp(-0.2016 * x)
    )
    return 0.5 * HARTREE_TO_EV * BOHR_TO_ANGSTROM * z_sender * z_receiver * screening / distances


@pytest.mark.parametrize(
    "atomic_dtype",
    (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64),
)
def test_zbl_returns_receiver_energies_with_half_pair_accounting_and_envelope(
    atomic_dtype: torch.dtype,
) -> None:
    distances = torch.tensor([1.2, 1.2], dtype=torch.float64, requires_grad=True)
    atomic_numbers = torch.tensor([1, 8], dtype=atomic_dtype)
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    z_sender = torch.tensor([1.0, 8.0], dtype=torch.float64)
    z_receiver = torch.tensor([8.0, 1.0], dtype=torch.float64)
    pair = _zbl_reference(distances, z_sender, z_receiver)

    observed = ZBLRepulsion(dtype=torch.float64)(distances, atomic_numbers, edge_index)
    torch.testing.assert_close(observed, pair)
    torch.testing.assert_close(observed.sum(), pair.sum())
    observed_gradient = torch.autograd.grad(observed.sum(), distances, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(pair.sum(), distances)[0]
    torch.testing.assert_close(observed_gradient, expected_gradient)

    seen: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def envelope(r: torch.Tensor, sender: torch.Tensor, receiver: torch.Tensor) -> torch.Tensor:
        seen.append((r, sender, receiver))
        return torch.full_like(r, 0.25)

    enveloped = ZBLRepulsion(envelope=envelope, dtype=torch.float64)(
        distances, atomic_numbers, edge_index
    )
    torch.testing.assert_close(enveloped, observed * 0.25)
    assert len(seen) == 1
    assert seen[0][0].shape == seen[0][1].shape == seen[0][2].shape == (2,)

    mace_envelope = CovalentRadiiPolynomialEnvelope(order=5, dtype=torch.float64)
    mace_enveloped = ZBLRepulsion(envelope=mace_envelope, dtype=torch.float64)(
        distances, atomic_numbers, edge_index
    )
    radius_by_atomic_number = torch.tensor(COVALENT_RADII, dtype=distances.dtype)
    wide_atomic_numbers = atomic_numbers.to(dtype=torch.int64)
    sender_radii = radius_by_atomic_number.index_select(
        0, wide_atomic_numbers.index_select(0, edge_index[0])
    )
    receiver_radii = radius_by_atomic_number.index_select(
        0, wide_atomic_numbers.index_select(0, edge_index[1])
    )
    factors = radial.polynomial_cutoff(distances, sender_radii + receiver_radii, order=5)
    envelope_pair = _zbl_reference(distances, z_sender, z_receiver) * factors
    expected_mace = torch.zeros_like(observed).index_add_(0, edge_index[1], envelope_pair)
    torch.testing.assert_close(mace_enveloped, expected_mace)
    mace_gradient = torch.autograd.grad(mace_enveloped.sum(), distances, retain_graph=True)[0]
    expected_mace_gradient = torch.autograd.grad(expected_mace.sum(), distances)[0]
    torch.testing.assert_close(mace_gradient, expected_mace_gradient)

    with pytest.raises(ValueError, match="one value per edge"):
        ZBLRepulsion(envelope=lambda r, _zs, _zr: r.new_ones(()))(
            distances, atomic_numbers, edge_index
        )


@pytest.mark.parametrize("atomic_dtype", (torch.bool, torch.float32, torch.float64))
def test_zbl_rejects_non_integer_atomic_numbers(atomic_dtype: torch.dtype) -> None:
    atomic_numbers = torch.tensor([1, 8], dtype=atomic_dtype)
    with pytest.raises(TypeError, match="atomic_numbers must use an integer dtype"):
        ZBLRepulsion()(
            torch.tensor([1.2, 1.2]),
            atomic_numbers,
            torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        )


def test_geometry_cutoffs_units_and_public_species_constants() -> None:
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    batch = torch.zeros(2, dtype=torch.int64)
    cell = torch.eye(3).unsqueeze(0) * 4
    unit_shifts = torch.tensor([[1, 0, 0], [-1, 0, 0]], dtype=torch.int32)
    shifts = cartesian_shifts(unit_shifts, cell, edge_index, batch)
    vectors, distances = edge_vectors_and_distances(positions, edge_index, shifts)
    assert vectors.shape == (2, 3)
    assert distances.shape == (2,)
    assert shifts.tolist() == [[4.0, 0.0, 0.0], [-4.0, 0.0, 0.0]]

    cutoff_default = SevenNetConfig(atomic_numbers=(1,)).cutoff_function
    assert cutoff_default.kind == "polynomial"
    assert cutoff_default.order == 6
    distances = torch.tensor([0.5, 2.0, 3.5])
    radius = torch.tensor(4.0)
    for config in (
        cutoff_default,
        radial.CutoffFunctionConfig(kind="polynomial", order=4),
        radial.CutoffFunctionConfig(kind="xplor", onset=2.0),
    ):
        function = radial.make_cutoff_function(config)
        assert function(distances, radius).shape == distances.shape

    assert len(COVALENT_RADII) == 119
    assert COVALENT_RADII[1] > 0
    assert BOHR_TO_ANGSTROM == pytest.approx(0.5291772105638411)
    assert HARTREE_TO_EV == pytest.approx(27.211386024367243)


def test_resolve_batch_ptr_computes_missing_pointer_with_empty_systems() -> None:
    batch_idx = torch.tensor([0, 0, 2, 2, 2], dtype=torch.int32)
    expected = torch.tensor([0, 2, 2, 5], dtype=torch.int32)

    for num_systems in (None, 3):
        count, pointer = resolve_batch_ptr(batch_idx, num_systems)
        assert count == 3
        assert pointer.dtype == torch.int32
        assert torch.equal(pointer, expected)

    count, pointer = resolve_batch_ptr(batch_idx, 4)
    assert count == 4
    assert pointer.dtype == torch.int32
    assert torch.equal(pointer, torch.tensor([0, 2, 2, 5, 5], dtype=torch.int32))

    supplied = torch.tensor([0, 2, 2, 5], dtype=torch.int32)
    count, pointer = resolve_batch_ptr(batch_idx, None, supplied)
    assert count == 3
    assert pointer is supplied
    count, pointer = resolve_batch_ptr(batch_idx, 3, supplied)
    assert count == 3
    assert pointer is supplied


def test_resolve_batch_ptr_handles_empty_batch_and_rejects_shape_mismatch() -> None:
    empty = torch.empty(0, dtype=torch.int64)

    count, pointer = resolve_batch_ptr(empty)
    assert count == 0
    assert pointer.dtype == torch.int32
    assert pointer.tolist() == [0]
    count, pointer = resolve_batch_ptr(empty, 2)
    assert count == 2
    assert pointer.dtype == torch.int32
    assert pointer.tolist() == [0, 0, 0]

    with pytest.raises(ValueError, match="num_systems"):
        resolve_batch_ptr(
            torch.tensor([0, 0, 1], dtype=torch.int32),
            3,
            torch.tensor([0, 2, 3], dtype=torch.int32),
        )


def test_degree_layout_and_so3_layers_support_degrees_above_two() -> None:
    layout = DegreeToOrderLayout(lmax=3, mmax=1)
    assert layout.to_m.shape == (10, 16)
    assert layout.m_size == (4, 3)
    assert torch.all(layout.to_m.sum(dim=-1) == 1)
    torch.testing.assert_close(
        DegreeToOrderLayout(lmax=2, mmax=1).to_m.argmax(dim=-1),
        torch.tensor([0, 2, 6, 3, 7, 1, 5]),
    )

    linear = o3.SO3Linear(2, 3, lmax=3)
    values = torch.randn(4, 16, 2, requires_grad=True)
    output = linear(values)
    degree_index = torch.tensor([0] + [1] * 3 + [2] * 5 + [3] * 7)
    weights = linear.weight.index_select(0, degree_index)
    expected = torch.einsum("nki,koi->nko", values, weights)
    expected[:, :1] += linear.bias
    assert output.shape == (4, 16, 3)
    torch.testing.assert_close(output, expected)
    probe = torch.randn_like(output)
    output_gradients = torch.autograd.grad(
        (output * probe).sum(), (values, linear.weight, linear.bias), retain_graph=True
    )
    expected_gradients = torch.autograd.grad(
        (expected * probe).sum(), (values, linear.weight, linear.bias)
    )
    for output_gradient, expected_gradient in zip(
        output_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(output_gradient, expected_gradient)

    norm = o3.SO3RMSNorm(lmax=3, num_channels=2)
    assert norm(torch.randn(2, 16, 2)).shape == (2, 16, 2)

    gate = o3.SO3Gate(lmax=3, mmax=1, num_channels=2)
    gate_scalars = torch.randn(2, 6)
    gate_inputs = torch.randn(2, 10, 2)
    gated = gate(gate_scalars, gate_inputs)
    gate_values = gate_scalars.sigmoid().reshape(2, 3, 2)
    expected_gate = torch.cat(
        (
            F.silu(gate_inputs[:, :1]),
            gate_inputs[:, 1:4] * gate_values[:, :1],
            gate_inputs[:, 4:7] * gate_values[:, 1:2],
            gate_inputs[:, 7:] * gate_values[:, 2:3],
        ),
        dim=1,
    )
    torch.testing.assert_close(gated, expected_gate)


def test_so3_gate_handles_m_major_layout() -> None:
    gate = o3.SO3Gate(lmax=2, mmax=1, num_channels=2, m_prime=True)
    scalars = torch.randn(2, 4, requires_grad=True)
    features = torch.randn(2, 7, 2, requires_grad=True)
    observed = gate(scalars, features)
    gate_values = scalars.sigmoid().reshape(2, 2, 2)
    gate_indices = torch.tensor([0, 1, 0, 1, 0, 1])
    expected = torch.cat(
        (
            F.silu(features[:, :1]),
            features[:, 1:] * gate_values.index_select(1, gate_indices),
        ),
        dim=1,
    )
    torch.testing.assert_close(observed, expected)
    probe = torch.randn_like(observed)
    observed_gradients = torch.autograd.grad(
        (observed * probe).sum(), (scalars, features), retain_graph=True
    )
    expected_gradients = torch.autograd.grad((expected * probe).sum(), (scalars, features))
    for observed_gradient, expected_gradient in zip(
        observed_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(observed_gradient, expected_gradient)


def test_so3_rms_norm_matches_degree_balanced_component_rule() -> None:
    torch.manual_seed(23)
    norm = o3.SO3RMSNorm(lmax=2, num_channels=3)
    features = torch.randn(2, 9, 3, requires_grad=True)
    observed = norm(features)

    centered = features.clone()
    centered[:, :1] -= centered[:, :1].mean(dim=-1, keepdim=True)
    degree = torch.tensor([0] + [1] * 3 + [2] * 5)
    balance = torch.tensor([1.0 / (3 * (2 * int(value) + 1)) for value in degree])
    rms = (centered.square() * balance[None, :, None]).sum(dim=1, keepdim=True)
    rms = torch.rsqrt(rms.mean(dim=-1, keepdim=True) + norm.eps)
    expected = centered * rms * norm.affine_weight.index_select(0, degree)
    expected[:, :1] += norm.affine_bias
    torch.testing.assert_close(observed, expected)
    probe = torch.randn_like(observed)
    observed_gradients = torch.autograd.grad(
        (observed * probe).sum(),
        (features, norm.affine_weight, norm.affine_bias),
        retain_graph=True,
    )
    expected_gradients = torch.autograd.grad(
        (expected * probe).sum(), (features, norm.affine_weight, norm.affine_bias)
    )
    for observed_gradient, expected_gradient in zip(
        observed_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(observed_gradient, expected_gradient)


def _real_l2_polynomial_values(points: torch.Tensor) -> torch.Tensor:
    """Evaluate an independent orthonormal traceless-quadratic basis."""
    x, y, z = points.unbind(dim=-1)
    root_two = math.sqrt(2.0)
    root_six = math.sqrt(6.0)
    return torch.stack(
        (
            root_two * x * z,
            root_two * x * y,
            (2.0 * y.square() - x.square() - z.square()) / root_six,
            root_two * y * z,
            (z.square() - x.square()) / root_two,
        ),
        dim=-1,
    )


def _l2_matrix_from_quadratic_polynomials(rotation: torch.Tensor) -> torch.Tensor:
    points = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=rotation.dtype,
        device=rotation.device,
    )
    basis = _real_l2_polynomial_values(points)
    rotated_points = torch.einsum("eji,pj->epi", rotation, points)
    rotated_basis = _real_l2_polynomial_values(rotated_points)
    return torch.einsum("ip,epj->eij", torch.linalg.pinv(basis), rotated_basis)


def test_wigner_rotation_matches_y_alignment_and_independent_l2_basis() -> None:
    with pytest.raises(ValueError, match="lmax up to 4"):
        o3.SO3WignerRotation(5)

    vectors = torch.tensor(
        [[0.31, 0.93, -0.19], [-0.30, -0.95, 0.10], [0.55, 0.15, 0.82]],
        dtype=torch.float64,
    )
    gamma = torch.tensor([0.23, -0.61, 0.47], dtype=torch.float64)
    rotation_module = o3.SO3WignerRotation(2).to(dtype=torch.float16)
    wigner, inverse = rotation_module(vectors, gamma)
    assert wigner.dtype == inverse.dtype == torch.float64

    identity = torch.eye(9, dtype=torch.float64).expand(vectors.shape[0], -1, -1)
    torch.testing.assert_close(wigner @ inverse, identity, atol=2e-12, rtol=2e-12)
    rotation = wigner[:, 1:4, 1:4]
    aligned = rotation @ vectors.unsqueeze(-1)
    expected_y = torch.zeros_like(aligned)
    expected_y[:, 1, 0] = torch.linalg.vector_norm(vectors, dim=-1)
    torch.testing.assert_close(aligned, expected_y, atol=2e-12, rtol=2e-12)

    expected_l2 = _l2_matrix_from_quadratic_polynomials(rotation)
    torch.testing.assert_close(wigner[:, 4:9, 4:9], expected_l2, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("lmax", (2, 4))
def test_wigner_rotation_has_finite_axis_derivatives(lmax: int) -> None:
    vectors = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, -1.0e-8],
            [1.0, 0.0, 1.0e-8],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    gamma = torch.cat(
        (
            torch.linspace(-0.4, 0.7, vectors.shape[0] - 2, dtype=torch.float64),
            torch.zeros(2, dtype=torch.float64),
        )
    ).requires_grad_()
    wigner, inverse = o3.SO3WignerRotation(lmax)(vectors, gamma)
    identity = torch.eye((lmax + 1) ** 2, dtype=torch.float64).expand(vectors.shape[0], -1, -1)
    torch.testing.assert_close(wigner @ inverse, identity, atol=2e-12, rtol=2e-12)
    assert (wigner[-2] - wigner[-1]).abs().max() > 1.0

    coefficients = (
        torch.arange((lmax + 1) ** 4, dtype=torch.float64).reshape(
            1, (lmax + 1) ** 2, (lmax + 1) ** 2
        )
        / (lmax + 1) ** 4
    )
    scalar = (wigner * coefficients).sum() + (inverse * coefficients.flip((-1,))).sum()
    grad_vectors, grad_gamma = torch.autograd.grad(scalar, (vectors, gamma), create_graph=True)
    mixed = torch.autograd.grad(grad_vectors.sum(), gamma, retain_graph=True)[0]
    second = torch.autograd.grad(grad_vectors.sum(), vectors)[0]
    assert torch.isfinite(grad_vectors).all()
    assert torch.isfinite(grad_gamma).all()
    assert torch.isfinite(mixed).all()
    assert torch.isfinite(second).all()

    empty_wigner, empty_inverse = o3.SO3WignerRotation(lmax)(vectors[:0], gamma[:0])
    assert empty_wigner.shape == empty_inverse.shape == (0, (lmax + 1) ** 2, (lmax + 1) ** 2)


def test_wigner_l1_y_row_matches_normalized_direction_through_second_derivatives() -> None:
    rotation = o3.SO3WignerRotation(1)
    vectors = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.31, -0.46, 0.82],
        ],
        dtype=torch.float64,
    )

    def y_row(vector: torch.Tensor) -> torch.Tensor:
        gamma = vector.new_tensor([0.37])
        wigner, _ = rotation(vector.unsqueeze(0), gamma)
        return wigner[0, 2, 1:4]

    for vector in vectors:
        actual = y_row(vector)
        expected = F.normalize(vector, dim=-1)
        torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)

        actual_jacobian = torch.autograd.functional.jacobian(y_row, vector)
        expected_jacobian = torch.autograd.functional.jacobian(
            lambda value: F.normalize(value, dim=-1), vector
        )
        torch.testing.assert_close(actual_jacobian, expected_jacobian, atol=2e-11, rtol=2e-11)

        actual_hessian = torch.stack(
            [
                torch.autograd.functional.hessian(
                    lambda value, component=i: y_row(value)[component], vector
                )
                for i in range(3)
            ]
        )
        expected_hessian = torch.stack(
            [
                torch.autograd.functional.hessian(
                    lambda value, component=i: F.normalize(value, dim=-1)[component], vector
                )
                for i in range(3)
            ]
        )
        torch.testing.assert_close(actual_hessian, expected_hessian, atol=3e-10, rtol=3e-10)


@pytest.mark.parametrize("lmax", range(5))
def test_rotation_composition_and_inverse(lmax: int) -> None:
    rotation = o3.SO3WignerRotation(lmax)
    vectors = torch.tensor([[0.31, 0.93, -0.19], [-0.3, -0.95, 0.1]], dtype=torch.float64)
    gamma = torch.tensor([0.23, -0.61], dtype=torch.float64)
    first, inverse = rotation(vectors, gamma)
    size = (lmax + 1) ** 2
    torch.testing.assert_close(first @ inverse, torch.eye(size).double().expand(2, -1, -1))

    # Recover the direction and roll of a composed Cartesian rotation through
    # the public vector/roll interface, then check every harmonic block.
    cartesian, _ = o3.SO3WignerRotation(1)(vectors, gamma)
    product = cartesian[0, 1:4, 1:4] @ cartesian[1, 1:4, 1:4]
    direction = product[1].unsqueeze(0)
    base, _ = o3.SO3WignerRotation(1)(direction, gamma.new_zeros(1))
    roll = product @ base[0, 1:4, 1:4].mT
    angle = torch.atan2(roll[0, 2], roll[0, 0]).reshape(1)
    composed, _ = rotation(direction, angle)
    torch.testing.assert_close(composed[0], first[0] @ first[1], atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("lmax", (3, 4))
def test_rotation_first_and_second_derivatives(lmax: int) -> None:
    rotation = o3.SO3WignerRotation(lmax)
    vector = torch.tensor([[0.31, -0.46, 0.82]], dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor([0.37], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v, g: rotation(v, g)[0], (vector, gamma))
    assert torch.autograd.gradgradcheck(lambda v, g: rotation(v, g)[0], (vector, gamma))


def test_rotation_coefficients_keep_float64_values_across_casts() -> None:
    rotation = o3.SO3WignerRotation(4)
    vector = torch.tensor([[0.31, -0.46, 0.82]], dtype=torch.float64)
    gamma = torch.tensor([0.37], dtype=torch.float64)
    expected = rotation(vector, gamma)
    rotation.half().float()
    assert not rotation.state_dict()
    assert all(buffer.dtype == torch.float64 for buffer in rotation.buffers())
    for actual, reference in zip(rotation(vector, gamma), expected, strict=True):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
