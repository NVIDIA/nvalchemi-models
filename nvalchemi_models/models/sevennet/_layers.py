# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Developed using SevenNet source as an implementation reference:
# https://github.com/MDIL-SNU/SevenNet
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

"""Bounded cuEquivariance layers for SevenNet."""

from __future__ import annotations

import torch
from torch import nn

from nvalchemi_models.models.sevennet._cueq import sevennet_edge_tensor_product_conv
from nvalchemi_models.nn._cueq.config import CueqConfig
from nvalchemi_models.nn._cueq.ops import make_equivariant_linear
from nvalchemi_models.nn._o3.irreps import Irrep, Irreps
from nvalchemi_models.nn._o3.linear import SpeciesEquivariantLinear
from nvalchemi_models.nn._o3.nonlinear import FullyConnectedNet, GatedEquivariantBlock


def _sevennet_convolution_irreps(
    irreps_x: Irreps, irreps_filter: Irreps, irreps_out: Irreps
) -> Irreps:
    """Retain every source/filter path through the destination's maximum degree.

    Parameters
    ----------
    irreps_x : Irreps
        Node-feature input representation.
    irreps_filter : Irreps
        Edge-filter representation combined with each node irrep.
    irreps_out : Irreps
        Requested representation setting the maximum retained degree.

    Returns
    -------
    Irreps
        Sorted convolution representation containing compatible paths.
    """
    max_ell = max(irrep.ell for _, irrep in irreps_out.items)
    items: list[tuple[int, Irrep]] = []
    for multiplicity, x_irrep in irreps_x.items:
        for _, filter_irrep in irreps_filter.items:
            parity = x_irrep.p * filter_irrep.p
            for ell in range(
                abs(x_irrep.ell - filter_irrep.ell),
                x_irrep.ell + filter_irrep.ell + 1,
            ):
                irrep = Irrep(ell, parity)
                if ell <= max_ell:
                    items.append((multiplicity, irrep))
    return Irreps(items).sort()[0]


class SevenNetInteractionBlock(nn.Module):
    """Pinned SevenNet self-connection, convolution, residual, and gate sequence.

    Parameters
    ----------
    irreps_x : Irreps
        Node-feature representation entering the interaction.
    irreps_filter : Irreps
        Edge spherical-harmonic representation.
    irreps_out : Irreps
        Requested representation after message passing and gating.
    radial_channels : int
        Width of the radial input to the edge-weight network.
    num_species : int
        Species-table size for NequIP-style self-connections.
    self_connection_type : str
        Self-connection form, ``"linear"`` or ``"nequip"``.
    cueq_config : CueqConfig
        cuEquivariance layout, dtype, group, and kernel settings.
    denominator : float, optional
        Initial message denominator. Defaults to ``1.0``.
    train_denominator : bool, optional
        Whether the denominator is a trainable parameter. Defaults to ``False``.
    num_tasks : int or None, optional
        Modal task-channel count required when modal injection is enabled.
    use_modal_self_inter_intro : bool, optional
        Whether task features enter the first self-interaction. Defaults to ``False``.
    use_modal_self_inter_outro : bool, optional
        Whether task features enter the second self-interaction. Defaults to ``False``.
    """

    def __init__(
        self,
        irreps_x: Irreps,
        irreps_filter: Irreps,
        irreps_out: Irreps,
        *,
        radial_channels: int,
        num_species: int,
        self_connection_type: str,
        cueq_config: CueqConfig,
        denominator: float = 1.0,
        train_denominator: bool = False,
        num_tasks: int | None = None,
        use_modal_self_inter_intro: bool = False,
        use_modal_self_inter_outro: bool = False,
    ) -> None:
        """Initialize the prescribed interaction sequence and optional task conditioning."""
        super().__init__()
        if (use_modal_self_inter_intro or use_modal_self_inter_outro) and num_tasks is None:
            raise ValueError("modal interaction conditioning requires num_tasks")
        scalars = Irreps([(mul, irrep) for mul, irrep in irreps_out.items if irrep.ell == 0])
        gated = Irreps([(mul, irrep) for mul, irrep in irreps_out.items if irrep.ell > 0])
        gate_parity = 1 if any(irrep.p == 1 for _, irrep in scalars.items) else -1
        gates = Irreps([(mul, Irrep(0, gate_parity)) for mul, _ in gated.items])
        scalar_acts = [
            torch.nn.functional.silu if irrep.p == 1 else torch.tanh for _, irrep in scalars
        ]
        gate_acts = [torch.nn.functional.silu if irrep.p == 1 else torch.tanh for _, irrep in gates]
        self.gate = GatedEquivariantBlock(
            scalars, scalar_acts, gates, gate_acts, gated, layout=cueq_config.layout_str
        )
        gate_input = self.gate.irreps_in
        self.is_species_self_connection = self_connection_type == "nequip"
        if self_connection_type == "linear":
            self.self_connection_intro = make_equivariant_linear(
                irreps_x,
                gate_input,
                cueq_config=cueq_config,
            )
        elif self_connection_type == "nequip":
            self.self_connection_intro = SpeciesEquivariantLinear(
                irreps_x,
                gate_input,
                num_species=num_species,
                layout=cueq_config.layout_str,
            )
        else:
            raise ValueError("self_connection_type must be 'linear' or 'nequip'")
        self.use_modal_self_inter_intro = use_modal_self_inter_intro
        self.use_modal_self_inter_outro = use_modal_self_inter_outro
        task_irreps = Irreps([(num_tasks, Irrep(0, 1))]) if num_tasks is not None else None
        self_interaction_1_input = (
            Irreps([*irreps_x.items, *task_irreps.items])
            if use_modal_self_inter_intro and task_irreps is not None
            else irreps_x
        )
        self.self_interaction_1 = make_equivariant_linear(
            self_interaction_1_input,
            irreps_x,
            cueq_config=cueq_config,
        )
        requested_convolution_irreps = _sevennet_convolution_irreps(
            irreps_x, irreps_filter, irreps_out
        )
        self.convolution = sevennet_edge_tensor_product_conv(
            irreps_x,
            irreps_filter,
            requested_convolution_irreps,
            cueq_config=cueq_config,
        )
        self.convolution_irreps = self.convolution.irreps_out
        self.weight_nn = FullyConnectedNet(
            [radial_channels, 64, 64, self.convolution.weight_numel],
            act=torch.nn.functional.silu,
        )
        self.denominator = nn.Parameter(
            torch.tensor([denominator], dtype=torch.float32),
            requires_grad=train_denominator,
        )
        self_interaction_2_input = self.convolution_irreps.simplify()
        if use_modal_self_inter_outro and task_irreps is not None:
            self_interaction_2_input = Irreps([*self_interaction_2_input.items, *task_irreps.items])
        self.self_interaction_2 = make_equivariant_linear(
            self_interaction_2_input,
            gate_input,
            cueq_config=cueq_config,
        )

    def forward(
        self,
        species_index: torch.Tensor | None,
        node_features: torch.Tensor,
        edge_attrs: torch.Tensor,
        edge_radial: torch.Tensor,
        edge_index: torch.Tensor,
        modal_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the upstream-prescribed interaction ordering.

        Parameters
        ----------
        species_index : torch.Tensor or None, shape (N,)
            Compact species indices required for NequIP-style self-connections.
        node_features : torch.Tensor
            Per-node input features in ``irreps_x`` layout.
        edge_attrs : torch.Tensor
            Per-edge spherical-harmonic features in ``irreps_filter`` layout.
        edge_radial : torch.Tensor, shape (E, radial_channels)
            Per-edge radial features used to produce convolution weights.
        edge_index : torch.Tensor, shape (2, E)
            Canonical sender row 0 and receiver row 1, in edge-column order.
        modal_features : torch.Tensor or None
            Optional per-node task features required by enabled modal blocks.

        Returns
        -------
        torch.Tensor
            Updated gated node features in the configured output layout.
        """
        if self.is_species_self_connection:
            if species_index is None:
                raise ValueError("NequIP self-connection requires species_index")
            residual = self.self_connection_intro(node_features, species_index)
        else:
            residual = self.self_connection_intro(node_features)
        self_interaction_1_input = (
            torch.cat((node_features, modal_features), dim=-1)
            if self.use_modal_self_inter_intro
            else node_features
        )
        messages = self.convolution(
            self.self_interaction_1(self_interaction_1_input),
            edge_attrs,
            self.weight_nn(edge_radial),
            edge_index,
        )
        self_interaction_2_input = messages / self.denominator
        if self.use_modal_self_inter_outro:
            self_interaction_2_input = torch.cat((self_interaction_2_input, modal_features), dim=-1)
        return self.gate(self.self_interaction_2(self_interaction_2_input) + residual)
