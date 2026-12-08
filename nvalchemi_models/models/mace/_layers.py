# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Developed using MACE source as an implementation reference:
# https://github.com/ACEsuit/mace
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

# The marked tensor-product path helper and MACE blocks follow the reference
# implementation in ACEsuit/mace (mace-torch 0.3.16), under MIT:
# https://github.com/ACEsuit/mace/tree/v0.3.16/mace/modules
# Sources: blocks.py and irreps_tools.py; authors Ilyes Batatia and Gregor Simm.
# The path helper is credited there as based on mir-group/nequip.
# Changes in this implementation use compact species indices, cuEquivariance operations, and
# invocation-local operation selection. NVIDIA additions are Apache-2.0.
# See .licenses/Third_party_attr_source.txt, "MACE blocks and helpers".

"""Neural-network building blocks composing a MACE model.

This module defines the layers that the model assembles into a network:

- Embeddings and energy bookkeeping: :class:`~nvalchemi_models.nn._embedding.SpeciesEmbedding` and
:class:`~nvalchemi_models.nn._energy.AtomicEnergyHead`.
- Readouts: :class:`LinearReadoutBlock` and :class:`NonLinearReadoutBlock`.
- Message-passing interactions: the :class:`InteractionBlock` base and its
  ``RealAgnostic*`` variants.
- Many-body features: :class:`EquivariantProductBasisBlock`.

MACE-MPA-0 fixes the residual interaction and nonlinear final readout in the
family builder; this module contains their implementation pieces.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import nn

from nvalchemi_models.nn._cueq.config import CueqConfig
from nvalchemi_models.nn._cueq.ops import (
    BucketedSegmentedPolynomial,
    ReshapeIrreps,
    make_edge_tensor_product_convolution,
    make_equivariant_linear,
    make_symmetric_contraction,
)
from nvalchemi_models.nn._graph import scatter_sum
from nvalchemi_models.nn._o3.irreps import Irrep, Irreps
from nvalchemi_models.nn._o3.linear import SpeciesEquivariantLinear
from nvalchemi_models.nn._o3.nonlinear import FullyConnectedNet


def _apply_indexed_skip(
    skip: nn.Module,
    features: torch.Tensor,
    species_index: torch.Tensor,
    plan: object | None,
) -> torch.Tensor:
    """Pass a predictor-owned schedule only to an installed indexed skip."""
    if plan is None:
        return skip(features, species_index)
    return skip(features, species_index, _fastf32_plan=plan)


def _apply_edge_tensor_product(
    operation: nn.Module,
    node_feats: torch.Tensor,
    edge_attrs: torch.Tensor,
    tp_weights: torch.Tensor,
    edge_index: torch.Tensor,
    exact_rows: int | None,
    pair_features: bool = False,
) -> torch.Tensor:
    """Use exact rows only inside the authenticated MACE optimized route.

    Native calls remain unchanged. Optimized calls reproduce the existing
    convolution's layout wiring and bypass its native atom-capacity wrapper;
    the pair-feature ABI never escapes into shared cuEquivariance wrappers.
    """
    if exact_rows is None and not pair_features:
        return operation(node_feats, edge_attrs, tp_weights, edge_index)
    if exact_rows is None or node_feats.shape[0] != exact_rows:
        raise RuntimeError("the optimized convolution extent does not match its system plan")
    if operation.transpose_in1 is not None:
        node_feats = operation.transpose_in1(node_feats)
    if operation.transpose_in2 is not None:
        edge_attrs = operation.transpose_in2(edge_attrs)
    polynomial = operation.segmented_polynomial
    # Installed MACE TP adapters subclass this wrapper but supply their own
    # optimized forward. Only the unmodified native wrapper may be unwrapped.
    native_bucket = type(polynomial) is BucketedSegmentedPolynomial
    if native_bucket:
        polynomial = polynomial.segmented_polynomial
    arguments = (
        [tp_weights, node_feats, edge_attrs],
        {1: edge_index[0]},
        {0: node_feats},
        {0: edge_index[1]},
    )
    if native_bucket:
        if pair_features:
            raise RuntimeError("native tensor products do not accept pair-major features")
        output = polynomial(*arguments)[0]
    else:
        options = {"_exact_rows": exact_rows}
        if pair_features:
            options["_fastf32_pair_features"] = True
        output = polynomial(*arguments, **options)[0]
    if operation.transpose_out is not None:
        output = operation.transpose_out(output)
    return output


def _scatter_density(
    edge_density: torch.Tensor,
    receiver: torch.Tensor,
    num_nodes: int,
    *,
    pair_features: bool,
) -> torch.Tensor:
    """Reuse each pair density at both endpoints without expanding features."""
    if not pair_features:
        return scatter_sum(edge_density, receiver, num_nodes)
    pairs = edge_density.shape[0]
    return scatter_sum(edge_density, receiver[:pairs], num_nodes) + scatter_sum(
        edge_density, receiver[pairs:], num_nodes
    )


def _selected_operation(
    operation_table: Mapping[str, Callable[..., Any]] | None,
    operation_path: str | None,
    canonical: Callable[..., Any],
) -> Callable[..., Any]:
    """Select a path-local callable or preserve the canonical MACE operation.

    Parameters
    ----------
    operation_table : mapping of str to callable or None
        Immutable invocation-local alternatives supplied by prepared execution.
    operation_path : str or None
        Exact private operation path for the current layer call.
    canonical : callable
        Existing fused operation stored on the layer.

    Returns
    -------
    callable
        Candidate registered at ``operation_path`` or the original fused
        implementation when no candidate is present.

    Notes
    -----
    This lookup never assigns to the module or changes weight layout, state,
    checkpoint keys, or construction-time operation selection.
    """
    if operation_table is None or operation_path is None:
        return canonical
    return operation_table.get(operation_path, canonical)


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
def _tp_out_irreps_with_instructions(
    irreps1: Irreps,
    irreps2: Irreps,
    target_irreps: Irreps,
) -> tuple[Irreps, list[tuple[int, int, int, str, bool]]]:
    """Build MACE's weighted ``"uvu"`` tensor-product paths.

    Parameters
    ----------
    irreps1 : Irreps
        First input representation, whose multiplicities set output channels.
    irreps2 : Irreps
        Second input representation combined with ``irreps1`` by tensor product.
    target_irreps : Irreps
        Allowed output irreps; incompatible product paths are discarded.

    Returns
    -------
    tuple of Irreps and list of tuple
        Sorted output irreps and their weighted tensor-product instructions.
    """
    irreps_out_list: list[tuple[int, Irrep]] = []
    instructions: list[tuple[int, int, int, str, bool]] = []
    for i, (mul_in, ir_in) in enumerate(irreps1.items):
        for j, (_, ir_edge) in enumerate(irreps2.items):
            parity = ir_in.p * ir_edge.p
            for ell in range(abs(ir_in.ell - ir_edge.ell), ir_in.ell + ir_edge.ell + 1):
                ir_out = Irrep(ell=ell, p=parity)
                if ir_out in target_irreps:
                    output_index = len(irreps_out_list)
                    irreps_out_list.append((mul_in, ir_out))
                    instructions.append((i, j, output_index, "uvu", True))
    irreps_out, permutation = Irreps(irreps_out_list).sort()
    return irreps_out, sorted(
        [
            (i_in1, i_in2, permutation[i_out], mode, train)
            for i_in1, i_in2, i_out, mode, train in instructions
        ],
        key=lambda instruction: instruction[2],
    )


# SPDX-SnippetEnd


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class InteractionBlock(nn.Module):
    """Abstract base for message-passing interaction blocks.

    Subclasses implement :meth:`_setup` (building submodules) and :meth:`forward`
    (one round of message passing). The constructor stores the irreps and
    hyperparameters shared by all variants. Concrete variants differ in their
    residual ("skip") wiring, density normalization, and non-linearity.

    Parameters
    ----------
    species_index_irreps : Irreps
        Species attribute irreps.
    node_feats_irreps : Irreps
        Input node-feature irreps.
    edge_attrs_irreps : Irreps
        Edge attribute (spherical harmonics) irreps.
    edge_feats_irreps : Irreps
        Radial edge-feature irreps.
    target_irreps : Irreps
        Target message irreps.
    hidden_irreps : Irreps
        Output node-feature irreps.
    avg_num_neighbors : float
        Average neighbor count used to normalize messages.
    edge_irreps : Irreps or None
        Irreps the node features are lifted to before the tensor product; defaults
        to ``node_feats_irreps``.
    radial_mlp : list of int or None
        Hidden widths of the radial weight MLP; defaults to ``[64, 64, 64]``.
    cueq_config : CueqConfig
        Layout, dtype, and kernel-method source.

    """

    def __init__(
        self,
        species_index_irreps: Irreps,
        node_feats_irreps: Irreps,
        edge_attrs_irreps: Irreps,
        edge_feats_irreps: Irreps,
        target_irreps: Irreps,
        hidden_irreps: Irreps,
        avg_num_neighbors: float,
        edge_irreps: Irreps | None,
        radial_mlp: list[int] | None,
        cueq_config: CueqConfig,
    ) -> None:
        """Initialize shared irreps, neighbor normalization, and radial settings."""
        super().__init__()
        self.species_index_irreps = species_index_irreps
        self.node_feats_irreps = node_feats_irreps
        self.edge_attrs_irreps = edge_attrs_irreps
        self.edge_feats_irreps = edge_feats_irreps
        self.target_irreps = target_irreps
        self.hidden_irreps = hidden_irreps
        self.avg_num_neighbors = avg_num_neighbors
        self.radial_mlp = radial_mlp or [64, 64, 64]
        self.edge_irreps = edge_irreps or node_feats_irreps
        self.cueq_config = cueq_config
        self._setup()

    def _setup(self) -> None:
        """Build the variant-specific submodules. Implemented by subclasses."""
        raise NotImplementedError

    def forward(
        self,
        species_index: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: torch.Tensor | None = None,
        *,
        operation_table: Mapping[str, Callable[..., Any]] | None = None,
        operation_path: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one message-passing step. Implemented by subclasses.

        Parameters
        ----------
        species_index : torch.Tensor
            Compact int32 species indices of shape ``(num_nodes,)``.
        node_feats : torch.Tensor
            Node features of shape ``(num_nodes, node_feats_irreps.dim)``.
        edge_attrs : torch.Tensor
            Edge attributes (spherical harmonics).
        edge_feats : torch.Tensor
            Radial edge features.
        edge_index : torch.Tensor
            Edge index of shape ``(2, num_edges)``.
        cutoff : torch.Tensor or None, optional
            Cutoff envelope applied to weights/density when provided.
        operation_table : mapping of str to callable or None, optional
            Invocation-local alternatives supplied by prepared execution.
        operation_path : str or None, optional
            Exact private path of this block's ``conv_tp`` operation.

        Returns
        -------
        message : torch.Tensor
            Updated node features (reshaped to the contraction layout).
        sc : torch.Tensor or None
            Residual ("skip") contribution, or ``None`` for non-residual variants.

        """
        raise NotImplementedError


# SPDX-SnippetEnd


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class RealAgnosticResidualInteractionBlock(InteractionBlock):
    """Residual interaction: skip connection added after the symmetric contraction.

    Computes the skip term from the *input* node features before the convolution;
    the product block adds it after forming many-body features. This is the default
    interaction for the MPA/OFF families.
    """

    def _setup(self) -> None:
        """Construct the residual interaction's convolution and species skip."""
        self.linear_up = make_equivariant_linear(
            self.node_feats_irreps,
            self.edge_irreps,
            cueq_config=self.cueq_config,
        )
        irreps_mid, _ = _tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = make_edge_tensor_product_convolution(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            cueq_config=self.cueq_config,
        )
        input_dim = self.edge_feats_irreps.num_irreps
        self.conv_tp_weights = FullyConnectedNet(
            [input_dim, *self.radial_mlp, self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )
        self.irreps_out = self.target_irreps
        self.linear = make_equivariant_linear(
            irreps_mid,
            self.irreps_out,
            cueq_config=self.cueq_config,
        )
        self.skip_tp = SpeciesEquivariantLinear(
            self.node_feats_irreps,
            self.hidden_irreps,
            num_species=self.species_index_irreps.dim,
            layout=self.cueq_config.layout_str,
        )
        self.reshape = ReshapeIrreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        species_index: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: torch.Tensor | None = None,
        *,
        operation_table: Mapping[str, Callable[..., Any]] | None = None,
        operation_path: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute the message and the input-derived residual ``sc``.

        Parameters
        ----------
        species_index : torch.Tensor, shape (N,)
            Compact int32 species indices used by the residual transform.
        node_feats : torch.Tensor, shape (N, D_node)
            Input node features matching ``node_feats_irreps``.
        edge_attrs : torch.Tensor, shape (E, D_edge)
            Edge spherical harmonics matching ``edge_attrs_irreps``.
        edge_feats : torch.Tensor, shape (E, D_radial)
            Radial edge features used to predict tensor-product weights.
        edge_index : torch.Tensor, shape (2, E)
            Directed source/receiver atom indices.
        cutoff : torch.Tensor or None, shape (E,), optional
            Envelope multiplying edge weights and density terms when supplied.
        operation_table : mapping of str to callable or None, optional
            Invocation-local alternatives supplied by prepared execution.
        operation_path : str or None, optional
            Exact private path of this block's ``conv_tp`` operation.

        Returns
        -------
        tuple of torch.Tensor and torch.Tensor or None
            Updated node features and the input-derived species skip residual.
        """
        sc = self.skip_tp(node_feats, species_index)
        node_feats = self.linear_up(node_feats)
        tp_weights = self.conv_tp_weights(edge_feats)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
        message = _selected_operation(operation_table, operation_path, self.conv_tp)(
            node_feats, edge_attrs, tp_weights, edge_index
        )
        message = self.linear(message) / self.avg_num_neighbors
        return self.reshape(message), sc


# SPDX-SnippetEnd


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class RealAgnosticDensityInteractionBlock(InteractionBlock):
    """Non-residual interaction with learned per-node density normalization.

    Instead of dividing messages by the fixed ``avg_num_neighbors``, this variant
    learns a per-edge density (summed onto receivers) and normalizes by it.
    """

    def _setup(self) -> None:
        """Construct the density-normalized non-residual interaction modules."""
        self.linear_up = make_equivariant_linear(
            self.node_feats_irreps,
            self.edge_irreps,
            cueq_config=self.cueq_config,
        )
        irreps_mid, _ = _tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = make_edge_tensor_product_convolution(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            cueq_config=self.cueq_config,
        )
        input_dim = self.edge_feats_irreps.num_irreps
        self.conv_tp_weights = FullyConnectedNet(
            [input_dim, *self.radial_mlp, self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )
        self.irreps_out = self.target_irreps
        self.linear = make_equivariant_linear(
            irreps_mid,
            self.irreps_out,
            cueq_config=self.cueq_config,
        )
        self.skip_tp = SpeciesEquivariantLinear(
            self.irreps_out,
            self.irreps_out,
            num_species=self.species_index_irreps.dim,
            layout=self.cueq_config.layout_str,
        )
        self.density_fn = FullyConnectedNet(
            [input_dim, 1],
            torch.nn.functional.silu,
        )
        self.reshape = ReshapeIrreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        species_index: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: torch.Tensor | None = None,
        *,
        operation_table: Mapping[str, Callable[..., Any]] | None = None,
        operation_path: str | None = None,
        _fastf32_skip_plan: object | None = None,
        _fastf32_exact_rows: int | None = None,
        _fastf32_pair_features: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute the density-normalized message with the species skip folded in.

        Parameters
        ----------
        species_index : torch.Tensor, shape (N,)
            Compact int32 species indices used by the species transform.
        node_feats : torch.Tensor, shape (N, D_node)
            Input node features matching ``node_feats_irreps``.
        edge_attrs : torch.Tensor, shape (E, D_edge)
            Edge spherical harmonics matching ``edge_attrs_irreps``.
        edge_feats : torch.Tensor, shape (E, D_radial)
            Radial edge features used to predict messages and learned densities.
        edge_index : torch.Tensor, shape (2, E)
            Directed source/receiver atom indices.
        cutoff : torch.Tensor or None, shape (E,), optional
            Envelope multiplying edge weights and learned densities when supplied.
        operation_table : mapping of str to callable or None, optional
            Invocation-local alternatives supplied by prepared execution.
        operation_path : str or None, optional
            Exact private path of this block's ``conv_tp`` operation.

        Returns
        -------
        tuple of torch.Tensor and None
            Density-normalized node features and ``None`` because this variant
            folds the species skip into the message.
        """
        receiver = edge_index[1]
        num_nodes = node_feats.shape[0]
        node_feats = self.linear_up(node_feats)
        tp_weights = self.conv_tp_weights(edge_feats)
        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
            edge_density = edge_density * cutoff
        density = _scatter_density(
            edge_density, receiver, num_nodes, pair_features=_fastf32_pair_features
        )
        message = _apply_edge_tensor_product(
            _selected_operation(operation_table, operation_path, self.conv_tp),
            node_feats,
            edge_attrs,
            tp_weights,
            edge_index,
            _fastf32_exact_rows,
            _fastf32_pair_features,
        )
        message = self.linear(message) / (density + 1)
        message = _apply_indexed_skip(self.skip_tp, message, species_index, _fastf32_skip_plan)
        return self.reshape(message), None


# SPDX-SnippetEnd


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class RealAgnosticDensityResidualInteractionBlock(InteractionBlock):
    """Residual interaction with learned per-node density normalization.

    Combines the residual skip of
    :class:`RealAgnosticResidualInteractionBlock` with the learned density
    normalization of :class:`RealAgnosticDensityInteractionBlock`.
    """

    def _setup(self) -> None:
        """Construct the density-normalized residual interaction modules."""
        self.linear_up = make_equivariant_linear(
            self.node_feats_irreps,
            self.edge_irreps,
            cueq_config=self.cueq_config,
        )
        irreps_mid, _ = _tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = make_edge_tensor_product_convolution(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            cueq_config=self.cueq_config,
        )
        input_dim = self.edge_feats_irreps.num_irreps
        self.conv_tp_weights = FullyConnectedNet(
            [input_dim, *self.radial_mlp, self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )
        self.irreps_out = self.target_irreps
        self.linear = make_equivariant_linear(
            irreps_mid,
            self.irreps_out,
            cueq_config=self.cueq_config,
        )
        self.skip_tp = SpeciesEquivariantLinear(
            self.node_feats_irreps,
            self.hidden_irreps,
            num_species=self.species_index_irreps.dim,
            layout=self.cueq_config.layout_str,
        )
        self.density_fn = FullyConnectedNet(
            [input_dim, 1],
            torch.nn.functional.silu,
        )
        self.reshape = ReshapeIrreps(self.irreps_out, cueq_config=self.cueq_config)

    def forward(
        self,
        species_index: torch.Tensor,
        node_feats: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_index: torch.Tensor,
        cutoff: torch.Tensor | None = None,
        *,
        operation_table: Mapping[str, Callable[..., Any]] | None = None,
        operation_path: str | None = None,
        _fastf32_skip_plan: object | None = None,
        _fastf32_exact_rows: int | None = None,
        _fastf32_pair_features: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute the density-normalized message and input-derived residual ``sc``.

        Parameters
        ----------
        species_index : torch.Tensor, shape (N,)
            Compact int32 species indices used by the residual transform.
        node_feats : torch.Tensor, shape (N, D_node)
            Input node features matching ``node_feats_irreps``.
        edge_attrs : torch.Tensor, shape (E, D_edge)
            Edge spherical harmonics matching ``edge_attrs_irreps``.
        edge_feats : torch.Tensor, shape (E, D_radial)
            Radial edge features used to predict messages and learned densities.
        edge_index : torch.Tensor, shape (2, E)
            Directed source/receiver atom indices.
        cutoff : torch.Tensor or None, shape (E,), optional
            Envelope multiplying edge weights and learned densities when supplied.
        operation_table : mapping of str to callable or None, optional
            Invocation-local alternatives supplied by prepared execution.
        operation_path : str or None, optional
            Exact private path of this block's ``conv_tp`` operation.

        Returns
        -------
        tuple of torch.Tensor and torch.Tensor or None
            Density-normalized node features and the input-derived skip residual.
        """
        receiver = edge_index[1]
        num_nodes = node_feats.shape[0]
        sc = _apply_indexed_skip(self.skip_tp, node_feats, species_index, _fastf32_skip_plan)
        node_feats = self.linear_up(node_feats)
        tp_weights = self.conv_tp_weights(edge_feats)
        edge_density = torch.tanh(self.density_fn(edge_feats) ** 2)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
            edge_density = edge_density * cutoff
        density = _scatter_density(
            edge_density, receiver, num_nodes, pair_features=_fastf32_pair_features
        )
        message = _apply_edge_tensor_product(
            _selected_operation(operation_table, operation_path, self.conv_tp),
            node_feats,
            edge_attrs,
            tp_weights,
            edge_index,
            _fastf32_exact_rows,
            _fastf32_pair_features,
        )
        message = self.linear(message) / (density + 1)
        return self.reshape(message), sc


# SPDX-SnippetEnd


def scalar_irreps(count: int) -> Irreps:
    """Return scalar irreps ``"<count>x0e"``.

    Parameters
    ----------
    count : int
        Number of even scalar channels.

    Returns
    -------
    Irreps
        Parsed scalar representation with the requested multiplicity.
    """
    return Irreps.parse(f"{count}x0e")


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class EquivariantProductBasisBlock(nn.Module):
    """Form many-body node features via a symmetric contraction plus linear mix.

    Applies a species-indexed symmetric contraction (the operation that raises the
    body order of MACE features) followed by an equivariant linear, optionally
    adding the residual ``sc`` from the interaction block.

    Parameters
    ----------
    node_feats_irreps : Irreps
        Input node-feature irreps.
    target_irreps : Irreps
        Output irreps.
    correlation : int
        Body-order correlation degree of the symmetric contraction.
    use_sc : bool
        Whether to add the residual ``sc`` from the interaction block.
    num_elements : int
        Number of species (weight sets); forced to 1 when ``use_agnostic_product``.
    use_reduced_cg : bool or None
        Use the reduced Clebsch-Gordan basis for the contraction.
    cueq_config : CueqConfig
        Layout, dtype, and kernel-method source.
    use_agnostic_product : bool, default False
        Use a single species-agnostic weight set instead of per-element weights.

    """

    def __init__(
        self,
        node_feats_irreps: Irreps,
        target_irreps: Irreps,
        correlation: int,
        use_sc: bool,
        num_elements: int,
        use_reduced_cg: bool | None,
        cueq_config: CueqConfig,
        *,
        use_agnostic_product: bool = False,
    ) -> None:
        """Initialize the product basis from irreps, correlation, and species settings."""
        super().__init__()
        self.use_sc = use_sc
        if use_agnostic_product:
            num_elements = 1
        self.symmetric_contractions = make_symmetric_contraction(
            node_feats_irreps,
            target_irreps,
            correlation,
            cueq_config=cueq_config,
            num_elements=num_elements,
            original_mace=not bool(use_reduced_cg),
        )
        self.linear = make_equivariant_linear(
            target_irreps,
            target_irreps,
            cueq_config=cueq_config,
        )
        self.cueq_config = cueq_config

    def forward(
        self,
        node_feats: torch.Tensor,
        sc: torch.Tensor | None,
        species_index: torch.Tensor,
        *,
        operation_table: Mapping[str, Callable[..., Any]] | None = None,
        operation_path: str | None = None,
    ) -> torch.Tensor:
        """Form many-body features and optionally add the residual.

        Parameters
        ----------
        node_feats : torch.Tensor
            Node features (reshaped contraction layout) from the interaction block.
        sc : torch.Tensor or None
            Residual ("skip") contribution; added when ``use_sc`` is ``True``.
        species_index : torch.Tensor
            Compact int32 species indices selecting the per-element contraction
            weights.
        operation_table : mapping of str to callable or None, optional
            Invocation-local alternatives supplied by prepared execution.
        operation_path : str or None, optional
            Exact private path of this block's ``symmetric_contractions`` operation.

        Returns
        -------
        torch.Tensor
            Updated node features of shape ``(num_nodes, target_irreps.dim)``.

        """
        node_feats = _selected_operation(
            operation_table, operation_path, self.symmetric_contractions
        )(node_feats.flatten(1), species_index)
        if self.use_sc and sc is not None:
            return self.linear(node_feats) + sc
        return self.linear(node_feats)


# SPDX-SnippetEnd
