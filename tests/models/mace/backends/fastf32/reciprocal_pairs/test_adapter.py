# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU structural contracts for topology-independent reciprocal wrappers."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch
from torch import nn

import nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter as adapter
from nvalchemi_models.models.mace._kernels.reciprocal_pairs import (
    canonicalize_reciprocal_full_coo,
    pair_major_edge_to_pair,
)
from nvalchemi_models.models.mace._layers import (
    RealAgnosticDensityInteractionBlock,
    RealAgnosticDensityResidualInteractionBlock,
    RealAgnosticResidualInteractionBlock,
)
from nvalchemi_models.models.mace.model import MACEModel
from nvalchemi_models.models.mace.spec import MACEMessagePassingSpec, MACESpec
from nvalchemi_models.nn._cueq.ops import BucketedSegmentedPolynomial
from nvalchemi_models.nn._geometry import (
    cartesian_shifts,
    deform_positions_and_cell,
    edge_vectors_and_distances,
)
from nvalchemi_models.nn._o3.nonlinear import FullyConnectedNet
from nvalchemi_models.nn._radial.basis import BesselBasis
from nvalchemi_models.nn._radial.cutoffs import PolynomialCutoff
from nvalchemi_models.nn._radial.embedding import RadialEmbedding
from nvalchemi_models.nn._radial.transforms import AgnesiTransform


class _FakeSegmentedPolynomial(nn.Module):
    def __init__(self, marker: float) -> None:
        super().__init__()
        self.marker = marker
        self.last_pair_ids: torch.Tensor | None = None

    def forward(
        self,
        inputs: list[torch.Tensor],
        input_indices: dict[int, torch.Tensor],
        output_shapes: dict[int, torch.Tensor],
        output_indices: dict[int, torch.Tensor],
    ) -> list[torch.Tensor]:
        pair_weights, node_features, edge_features = inputs
        pair_ids = input_indices[0].to(torch.int64)
        sender = input_indices[1].to(torch.int64)
        receiver = output_indices[0].to(torch.int64)
        self.last_pair_ids = pair_ids
        messages = pair_weights.index_select(0, pair_ids)
        messages = messages + node_features.index_select(0, sender) + edge_features
        output = torch.zeros_like(output_shapes[0])
        return [output.index_add(0, receiver, messages * self.marker)]


class _FakeConv(nn.Module):
    def __init__(self, marker: float) -> None:
        super().__init__()
        self.segmented_polynomial = BucketedSegmentedPolynomial(
            _FakeSegmentedPolynomial(marker),
            bucket_size=1,
            always_pad=False,
        )


def _fake_interaction(
    interaction_type: type[nn.Module],
    marker: float,
    widths: tuple[int, ...],
) -> nn.Module:
    interaction = interaction_type.__new__(interaction_type)
    nn.Module.__init__(interaction)
    interaction.conv_tp_weights = FullyConnectedNet(
        list(widths),
        torch.nn.functional.silu,
    )
    interaction.conv_tp = _FakeConv(marker)
    return interaction


class _FakeMACE(MACEModel):
    def __init__(
        self,
        widths: tuple[tuple[int, ...], ...],
        *,
        transform: str = "Agnesi",
        interaction_types: tuple[type[nn.Module], type[nn.Module]] = (
            RealAgnosticDensityInteractionBlock,
            RealAgnosticDensityResidualInteractionBlock,
        ),
    ) -> None:
        nn.Module.__init__(self)
        self.inference_mode = "fastf32"
        self.radial_embedding = RadialEmbedding(
            BesselBasis(5.0, num_basis=widths[0][0]),
            PolynomialCutoff(5.0, order=5),
            transform=AgnesiTransform() if transform == "Agnesi" else None,
            apply_cutoff=True,
        )
        self.interactions = nn.ModuleList(
            (
                _fake_interaction(interaction_types[0], 1.0, widths[0]),
                _fake_interaction(interaction_types[1], 2.0, widths[1]),
            )
        )
        radial_names = tuple(
            f"interactions.{index}.conv_tp_weights" for index in range(len(widths))
        )
        tensor_product_names = tuple(
            f"interactions.{index}.conv_tp.segmented_polynomial" for index in range(len(widths))
        )
        message_passing = MACEMessagePassingSpec(
            radial_mlp_module_names=radial_names,
            radial_projection_module_names=tuple(
                f"{name}.layer{len(layer_widths) - 2}"
                for name, layer_widths in zip(radial_names, widths, strict=True)
            ),
            tensor_product_module_names=tensor_product_names,
            symmetric_contraction_module_names=tuple(
                f"products.{index}.symmetric_contractions" for index in range(len(widths))
            ),
            radial_mlp_widths=widths,
        )
        mace_spec = MACESpec(
            model_dtype="float32",
            cueq_layout="ir_mul",
            atomic_numbers=(1, 8),
            hidden_irreps="128x0e + 128x1o",
            num_interactions=len(widths),
            correlation=3,
            num_radial_basis=widths[0][0],
            radial_mlp_hidden_channels=widths[0][1:-1],
            distance_transform=transform,
            interaction_module_types=tuple(
                f"{interaction_type.__module__}.{interaction_type.__qualname__}"
                for interaction_type in interaction_types
            ),
            product_module_types=("test.Product",) * len(widths),
            shared_linear_module_names=(),
            shared_linear_roles=(),
            indexed_skip_module_names=(),
            message_passing=message_passing,
        )
        object.__setattr__(self, "_fastf32_mace_spec", mace_spec)
        nn.Module.train(self, False)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> _FakeMACE:
    """Return a small CPU shell while bypassing only CUDA preparation checks."""
    widths = ((2, 3, 1), (2, 4, 1))
    monkeypatch.setattr(adapter, "_validate_model", lambda _model: None)
    return _FakeMACE(widths)


@pytest.mark.parametrize("capability", ((8, 0), (9, 0)))
def test_adapter_accepts_qualified_architectures(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
) -> None:
    """Keep the shared reciprocal wrapper available on exact SM80 and SM90."""
    model = _FakeMACE(((10, 64, 64, 64, 512), (10, 64, 64, 64, 1280)))
    model.model_dtype = torch.float32
    model.requires_grad_(False)
    monkeypatch.setattr(type(model), "device", property(lambda _model: torch.device("cuda")))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: capability)

    adapter._validate_model(model)


def test_adapter_rejects_unqualified_architecture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed instead of silently using C0+C1 on an unqualified GPU."""
    model = _FakeMACE(((10, 64, 64, 64, 512), (10, 64, 64, 64, 1280)))
    model.model_dtype = torch.float32
    model.requires_grad_(False)
    monkeypatch.setattr(type(model), "device", property(lambda _model: torch.device("cuda")))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 6))

    with pytest.raises(RuntimeError, match="exact SM80 or SM90"):
        adapter._validate_model(model)


def _run_fake_cueq(
    module: nn.Module,
    pair_count: int,
    *,
    exact_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    pair_weights = torch.arange(1, pair_count + 1, dtype=torch.float32).unsqueeze(1)
    nodes = torch.zeros((3, 1))
    edge_features = torch.zeros((2 * pair_count, 1))
    sender = torch.arange(2 * pair_count, dtype=torch.int32).remainder(3)
    receiver = torch.arange(2 * pair_count - 1, -1, -1, dtype=torch.int32).remainder(3)
    output = module(
        [pair_weights, nodes, edge_features],
        {1: sender},
        {0: nodes},
        {0: receiver},
        _exact_rows=exact_rows,
    )[0]
    inner: Any = module.segmented_polynomial
    assert inner.last_pair_ids is not None
    return output, inner.last_pair_ids


def test_install_preserves_state_and_binds_no_graph(model: _FakeMACE) -> None:
    """Retain the qualified MPA behavior, checkpoint state, and no graph binding."""
    parameters_before = dict(model.named_parameters())
    buffers_before = dict(model.named_buffers())
    keys_before = tuple(model.state_dict())

    info = adapter.install_fastf32_reciprocal_radial(model)

    assert info.mace_spec is model._fastf32_mace_spec
    assert info.interaction_normalization == "density"
    assert info.distance_transform == "Agnesi"
    assert info.mlp_module_names == model._fastf32_mace_spec.radial_mlp_module_names
    assert info.mlp_widths == model._fastf32_mace_spec.radial_mlp_widths
    assert info.segmented_module_names == model._fastf32_mace_spec.tensor_product_module_names
    assert info.layout == "[forward P][reverse P]"
    assert not hasattr(info, "pair_weight_vjp_schedule")
    assert not any("graph" in name for name in vars(model) if "fastf32" in name)
    assert tuple(model.state_dict()) == keys_before
    assert dict(model.named_parameters()).keys() == parameters_before.keys()
    assert dict(model.named_buffers()).keys() == buffers_before.keys()
    assert all(
        dict(model.named_parameters())[name] is value for name, value in parameters_before.items()
    )
    assert all(dict(model.named_buffers())[name] is value for name, value in buffers_before.items())


def test_rejects_residual_substitution_for_removed_plain_topology(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeMACE(
        ((8, 512), (8, 1280)),
        transform="None",
        interaction_types=(
            RealAgnosticResidualInteractionBlock,
            RealAgnosticResidualInteractionBlock,
        ),
    )
    monkeypatch.setattr(adapter, "_validate_model", lambda _model: None)
    before = tuple(model.named_modules())
    with pytest.raises(RuntimeError, match="exact current native density"):
        adapter.install_fastf32_reciprocal_radial(model)
    assert tuple(model.named_modules()) == before


def test_density_none_k8_descriptor_installs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep K=8 reciprocal components reusable with current native density types."""
    widths = ((8, 512), (8, 1280))
    model = _FakeMACE(
        widths,
        transform="None",
    )
    monkeypatch.setattr(adapter, "_validate_model", lambda _model: None)

    info = adapter.install_fastf32_reciprocal_radial(
        model,
        mace_spec=model._fastf32_mace_spec,
    )

    assert info.mace_spec is model._fastf32_mace_spec
    assert info.interaction_normalization == "density"
    assert info.distance_transform == "None"
    assert info.mlp_widths == widths
    assert all(
        type(model.get_submodule(name)) is adapter._PairRowsFullyConnectedNet
        for name in info.mlp_module_names
    )
    assert adapter.validate_fastf32_reciprocal_radial(model) is info


def test_density_none_k8_uniform_384_descriptor_reuses_the_same_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep reciprocal reuse independent of the radial output width."""
    widths = ((8, 64, 64, 64, 384), (8, 64, 64, 64, 384))
    model = _FakeMACE(
        widths,
        transform="None",
    )
    monkeypatch.setattr(adapter, "_validate_model", lambda _model: None)

    info = adapter.install_fastf32_reciprocal_radial(
        model,
        mace_spec=model._fastf32_mace_spec,
    )

    assert info.mace_spec is model._fastf32_mace_spec
    assert info.mlp_widths == widths
    assert all(
        type(model.get_submodule(name)) is adapter._PairRowsFullyConnectedNet
        for name in info.mlp_module_names
    )
    assert adapter.validate_fastf32_reciprocal_radial(model) is info


@pytest.mark.parametrize("downstream", ("full", "hidden"))
def test_downstream_radial_wrapper_preserves_reciprocal_contract(
    monkeypatch: pytest.MonkeyPatch,
    downstream: str,
) -> None:
    """Accept only composed wrappers that retain the pair-row module contract."""
    model = _FakeMACE(((10, 64, 64, 64, 512), (10, 64, 64, 64, 1280)))
    monkeypatch.setattr(adapter, "_validate_model", lambda _model: None)
    info = adapter.install_fastf32_reciprocal_radial(model)
    if downstream == "full":
        from nvalchemi_models.models.mace._backends.fastf32.radial.full_chain.adapter import (
            _FullRadialMLP as wrapper_type,
        )
    else:
        from nvalchemi_models.models.mace._backends.fastf32.radial.hidden_chain.adapter import (
            _HiddenRadialMLP as wrapper_type,
        )

    for name in info.mlp_module_names:
        source = model.get_submodule(name)
        parent_name, _, attribute = name.rpartition(".")
        setattr(
            model.get_submodule(parent_name),
            attribute,
            wrapper_type.from_source(source, object()),
        )

    assert all(
        isinstance(model.get_submodule(name), adapter._PairRowsFullyConnectedNet)
        for name in info.mlp_module_names
    )
    assert adapter.validate_fastf32_reciprocal_radial(model) is info


def test_validator_rejects_unrelated_fully_connected_subclass(model: _FakeMACE) -> None:
    """Do not broaden reciprocal validation to arbitrary radial MLP subclasses."""
    info = adapter.install_fastf32_reciprocal_radial(model)
    name = info.mlp_module_names[0]
    parent_name, _, attribute = name.rpartition(".")
    source = model.get_submodule(name)

    class _UnrelatedRadial(FullyConnectedNet):
        pass

    unrelated = _UnrelatedRadial(list(source.hs), torch.nn.functional.silu)
    setattr(model.get_submodule(parent_name), attribute, unrelated)

    with pytest.raises(RuntimeError, match="replacement changed"):
        adapter.validate_fastf32_reciprocal_radial(model)


def test_rejects_equal_but_stale_spec(
    model: _FakeMACE,
) -> None:
    """Require object identity, not merely value equality, for lifecycle records."""
    stale_spec = replace(model._fastf32_mace_spec)
    sources = tuple(
        model.get_submodule(name) for name in model._fastf32_mace_spec.radial_mlp_module_names
    )

    with pytest.raises(RuntimeError, match="stale MACESpec"):
        adapter.install_fastf32_reciprocal_radial(model, mace_spec=stale_spec)

    assert not adapter.reciprocal_radial_is_installed(model)
    assert all(
        model.get_submodule(name) is source
        for name, source in zip(
            model._fastf32_mace_spec.radial_mlp_module_names,
            sources,
            strict=True,
        )
    )


def test_one_install_accepts_changed_pair_counts(model: _FakeMACE) -> None:
    """Infer P from each call rather than retaining the first edge shape."""
    adapter.install_fastf32_reciprocal_radial(model)
    radial = model.interactions[0].conv_tp_weights
    source = torch.randn((3, 2))
    first = torch.cat((source[:2], source[:2]), dim=0)
    second = torch.cat((source, source), dim=0)
    torch.testing.assert_close(radial(first), FullyConnectedNet.forward(radial, source[:2]))
    torch.testing.assert_close(radial(second), FullyConnectedNet.forward(radial, source))

    segmented = model.interactions[0].conv_tp.segmented_polynomial
    _, ids_two = _run_fake_cueq(segmented, 2)
    _, ids_three = _run_fake_cueq(segmented, 3)
    torch.testing.assert_close(ids_two, torch.tensor((0, 1, 0, 1)))
    torch.testing.assert_close(ids_three, torch.tensor((0, 1, 2, 0, 1, 2)))


def test_indexed_wrapper_keeps_native_cueq_weight_autograd(model: _FakeMACE) -> None:
    """Let cuEq accumulate both reciprocal directions into each pair weight."""
    adapter.install_fastf32_reciprocal_radial(model)
    pair_count = 3
    pair_weights = torch.arange(
        1,
        pair_count + 1,
        dtype=torch.float32,
    ).unsqueeze(1)
    pair_weights.requires_grad_(True)
    nodes = torch.zeros((3, 1))
    edges = torch.zeros((2 * pair_count, 1))
    sender = torch.arange(2 * pair_count, dtype=torch.int32).remainder(3)
    receiver = torch.arange(
        2 * pair_count - 1,
        -1,
        -1,
        dtype=torch.int32,
    ).remainder(3)
    segmented = model.interactions[0].conv_tp.segmented_polynomial
    result = segmented(
        [pair_weights, nodes, edges],
        {1: sender},
        {0: nodes},
        {0: receiver},
    )[0]
    result.sum().backward()

    torch.testing.assert_close(pair_weights.grad, torch.full_like(pair_weights, 2.0))


def test_pair_reuse_preserves_energy_force_and_stress_gradients() -> None:
    """Share symmetric radial weights without changing first geometry derivatives."""
    full_edge_index = torch.tensor(
        ((2, 0, 1, 3, 1, 1), (1, 1, 2, 1, 0, 3)),
        dtype=torch.int32,
    )
    full_unit_shifts = torch.tensor(
        (
            (0, 0, 0),
            (-1, 0, 0),
            (0, 0, 0),
            (0, 0, 0),
            (1, 0, 0),
            (0, 0, 0),
        ),
        dtype=torch.int32,
    )
    paired = canonicalize_reciprocal_full_coo(
        full_edge_index,
        full_unit_shifts,
        validate_reciprocity=True,
    )
    cell = torch.tensor(
        (((4.0, 0.2, 0.1), (0.0, 3.7, 0.3), (0.1, 0.0, 4.2)),),
        dtype=torch.float64,
    )
    batch = torch.zeros(4, dtype=torch.int32)
    initial_positions = torch.tensor(
        ((0.2, 0.3, 0.4), (1.1, 0.7, 0.5), (2.0, 1.3, 0.8), (0.6, 2.1, 1.7)),
        dtype=torch.float64,
    )

    def geometry_energy(
        positions: torch.Tensor,
        strain: torch.Tensor,
        edge_index: torch.Tensor,
        unit_shifts: torch.Tensor,
        *,
        reuse_pairs: bool,
    ) -> torch.Tensor:
        deformed_positions, deformed_cell = deform_positions_and_cell(
            positions,
            cell,
            batch,
            strain,
        )
        shifts = cartesian_shifts(unit_shifts, deformed_cell, edge_index, batch)
        vectors, distances = edge_vectors_and_distances(
            deformed_positions,
            edge_index,
            shifts,
        )
        radial_weights = torch.stack((torch.exp(-distances), distances.square()), dim=1)
        if reuse_pairs:
            pair_ids = pair_major_edge_to_pair(
                paired.pair_count,
                dtype=torch.int64,
                device=positions.device,
            )
            radial_weights = radial_weights[: paired.pair_count].index_select(0, pair_ids)
        consumers = torch.stack(
            (
                0.25 + vectors[:, 0].square() + 0.1 * vectors[:, 1].square(),
                0.5 + vectors[:, 2].square(),
            ),
            dim=1,
        )
        return (radial_weights * consumers).sum()

    native_positions = initial_positions.clone().requires_grad_(True)
    native_strain = torch.zeros((1, 3, 3), dtype=torch.float64, requires_grad=True)
    native_energy = geometry_energy(
        native_positions,
        native_strain,
        full_edge_index,
        full_unit_shifts,
        reuse_pairs=False,
    )
    native_force_grad, native_stress_grad = torch.autograd.grad(
        native_energy,
        (native_positions, native_strain),
    )

    paired_positions = initial_positions.clone().requires_grad_(True)
    paired_strain = torch.zeros((1, 3, 3), dtype=torch.float64, requires_grad=True)
    paired_energy = geometry_energy(
        paired_positions,
        paired_strain,
        paired.edge_index,
        paired.shifts,
        reuse_pairs=True,
    )
    paired_force_grad, paired_stress_grad = torch.autograd.grad(
        paired_energy,
        (paired_positions, paired_strain),
    )

    torch.testing.assert_close(paired_energy, native_energy)
    torch.testing.assert_close(paired_force_grad, native_force_grad)
    torch.testing.assert_close(paired_stress_grad, native_stress_grad)


def test_exact_row_dispatch_keeps_pair_indexing(model: _FakeMACE) -> None:
    """Thread Track-B exact-row execution through the indexed cuEq wrapper."""
    adapter.install_fastf32_reciprocal_radial(model)
    segmented = model.interactions[0].conv_tp.segmented_polynomial

    output, pair_ids = _run_fake_cueq(segmented, 3, exact_rows=3)

    assert output.shape == (3, 1)
    torch.testing.assert_close(pair_ids, torch.tensor((0, 1, 2, 0, 1, 2)))


def test_rejects_non_pair_major_shapes_and_int64_endpoints(model: _FakeMACE) -> None:
    """Fail before a malformed graph reaches pair-indexed cuEq."""
    adapter.install_fastf32_reciprocal_radial(model)
    radial = model.interactions[0].conv_tp_weights
    with pytest.raises(ValueError, match="2P"):
        radial(torch.randn((5, 2)))

    segmented = model.interactions[0].conv_tp.segmented_polynomial
    with pytest.raises(TypeError, match="int32"):
        segmented(
            [torch.randn((2, 1)), torch.zeros((3, 1)), torch.zeros((4, 1))],
            {1: torch.tensor((0, 1, 2, 0), dtype=torch.int64)},
            {0: torch.zeros((3, 1))},
            {0: torch.tensor((0, 1, 2, 0), dtype=torch.int32)},
        )


@pytest.mark.parametrize("attribute", ("basis", "cutoff"))
def test_rejects_unqualified_radial_component_type(
    model: _FakeMACE,
    attribute: str,
) -> None:
    """Reciprocal reuse requires the exact distance-only MPA radial modules."""
    setattr(model.radial_embedding, attribute, nn.Identity())
    with pytest.raises(RuntimeError, match=rf"radial_embedding\.{attribute}"):
        adapter.install_fastf32_reciprocal_radial(model)


def test_rejects_transform_that_disagrees_with_spec(model: _FakeMACE) -> None:
    """Fail closed when an Agnesi descriptor no longer matches the live module."""
    model.radial_embedding.transform = None

    with pytest.raises(RuntimeError, match="requires exactly AgnesiTransform"):
        adapter.install_fastf32_reciprocal_radial(model)


def test_rejects_agnesi_transform_for_none_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not silently transform distances for a plain-MACE None descriptor."""
    model = _FakeMACE(
        ((8, 512), (8, 1280)),
        transform="None",
    )
    model.radial_embedding.transform = AgnesiTransform()
    monkeypatch.setattr(adapter, "_validate_model", lambda _model: None)

    with pytest.raises(RuntimeError, match="requires transform=None"):
        adapter.install_fastf32_reciprocal_radial(model)


@pytest.mark.parametrize("attribute", ("basis", "cutoff", "transform"))
def test_rejects_radial_component_hooks(model: _FakeMACE, attribute: str) -> None:
    """Do not discard user-visible behavior by evaluating only one direction."""
    component = getattr(model.radial_embedding, attribute)
    component.register_forward_hook(lambda _module, _inputs, output: output)
    with pytest.raises(RuntimeError, match="hooks"):
        adapter.install_fastf32_reciprocal_radial(model)


def test_post_commit_validation_failure_rolls_back(
    model: _FakeMACE,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restore every source module and model registry after a late validation failure."""
    target_names = (
        *model._fastf32_mace_spec.radial_mlp_module_names,
        *model._fastf32_mace_spec.tensor_product_module_names,
    )
    sources = {name: model.get_submodule(name) for name in target_names}
    parameters_before = dict(model.named_parameters())
    buffers_before = dict(model.named_buffers())
    state_keys_before = tuple(model.state_dict())

    def fail_validation(
        _model: MACEModel,
        *,
        mace_spec: MACESpec | None = None,
    ) -> adapter.FastF32ReciprocalRadialInstallInfo:
        del mace_spec
        raise RuntimeError("synthetic post-commit validation failure")

    monkeypatch.setattr(adapter, "validate_fastf32_reciprocal_radial", fail_validation)

    with pytest.raises(RuntimeError, match="synthetic post-commit"):
        adapter.install_fastf32_reciprocal_radial(model)

    assert not adapter.reciprocal_radial_is_installed(model)
    assert all(model.get_submodule(name) is source for name, source in sources.items())
    assert tuple(model.state_dict()) == state_keys_before
    assert all(
        dict(model.named_parameters())[name] is value for name, value in parameters_before.items()
    )
    assert all(dict(model.named_buffers())[name] is value for name, value in buffers_before.items())
