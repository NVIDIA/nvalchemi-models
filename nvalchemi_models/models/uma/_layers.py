# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Developed using fairchem/UMA source as an implementation reference:
# https://github.com/facebookresearch/fairchem
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

"""Spectral UMA layers built from shared tensor primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from nvalchemi_models.nn._linear import ExpertMixtureLinear
from nvalchemi_models.nn._mlp import MLP
from nvalchemi_models.nn._o3 import (
    SO3Gate,
    SO3Linear,
    SO3RMSNorm,
)


def make_equivariant_linear(
    in_features: int,
    out_features: int,
    num_experts: int,
    *,
    bias: bool,
    dense: bool,
    validate_inputs: bool = True,
) -> nn.Module:
    """Construct one source-compatible dense or expert linear layer.

    Parameters
    ----------
    in_features : int
        Number of input channels.
    out_features : int
        Number of output channels.
    num_experts : int
        Expert count used when ``dense`` is false.
    bias : bool
        Whether the linear layer has a bias.
    dense : bool
        Whether to create a standard dense linear layer.

    Returns
    -------
    nn.Module
        ``nn.Linear`` for dense execution or ``ExpertMixtureLinear`` otherwise.
    """
    if dense:
        return nn.Linear(in_features, out_features, bias=bias)
    return ExpertMixtureLinear(
        in_features,
        out_features,
        num_experts,
        bias=bias,
        validate_inputs=validate_inputs,
    )


def _apply_linear(
    layer: nn.Module,
    values: torch.Tensor,
    coefficients: torch.Tensor,
    batch_ptr: torch.Tensor,
) -> torch.Tensor:
    """Apply a dense layer or its graph-routed expert equivalent.

    Parameters
    ----------
    layer : nn.Module
        Dense or expert linear module.
    values : torch.Tensor
        Input rows to transform.
    coefficients : torch.Tensor
        Expert weights for the corresponding graphs.
    batch_ptr : torch.Tensor
        Graph edge boundaries used to route edge rows.

    Returns
    -------
    torch.Tensor
        Transformed rows.
    """
    if isinstance(layer, ExpertMixtureLinear):
        return layer(values, coefficients, batch_ptr)
    if not isinstance(layer, nn.Linear):
        raise TypeError(f"expected a dense or expert linear layer, found {type(layer).__name__}")
    return F.linear(values, layer.weight, layer.bias)


class IndexedLinear(nn.Module):
    """Select one weight row from an indexed linear bank with shared bias.

    Parameters
    ----------
    in_features : int
        Number of input channels.
    out_features : int
        Number of output channels.
    num_indices : int
        Number of indexed weight rows.
    """

    def __init__(self, in_features: int, out_features: int, num_indices: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_indices, out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        bound = 1.0 / math.sqrt(in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        """Apply one indexed weight row and the shared bias.

        Parameters
        ----------
        values : torch.Tensor, shape (N, in_features)
            Input feature rows.
        index : torch.Tensor, scalar
            Selected weight-row index.

        Returns
        -------
        torch.Tensor, shape (N, out_features)
            Transformed feature rows.
        """
        weight = self.weight.index_select(0, index.reshape(1)).squeeze(0)
        return F.linear(values, weight, self.bias)


class EdgeDegreeEmbedding(nn.Module):
    """Radial edge-degree features rotated and summed onto receiver atoms.

    Parameters
    ----------
    sphere_channels : int
        Feature channels per spherical coefficient.
    lmax : int
        Maximum spherical degree.
    edge_input_channels : int
        Width of each edge feature row consumed by the radial MLP.
    radial_hidden_channels : Sequence of int
        Hidden widths of the radial MLP.
    rescale_factor : float
        Divisor applied to each rotated edge contribution.
    """

    def __init__(
        self,
        *,
        sphere_channels: int,
        lmax: int,
        edge_input_channels: int,
        radial_hidden_channels: Sequence[int],
        rescale_factor: float,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.lmax = lmax
        self.rescale_factor = rescale_factor
        radial_out = (lmax + 1) * sphere_channels
        self.rad_func = MLP(
            (edge_input_channels, *radial_hidden_channels, radial_out),
            activation=nn.SiLU,
            normalization=nn.LayerNorm,
            weight_initializer=nn.init.kaiming_uniform_,
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        scatter_target: torch.Tensor,
        wigner_inverse_envelope: torch.Tensor,
        *,
        radial_pre_fc3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Rotate radial m=0-order coefficients and sum them by receiver.

        Parameters
        ----------
        node_features : torch.Tensor, shape (N, Q, C)
            Existing node coefficients, with ``Q = (lmax + 1)**2`` and ``C`` channels.
        edge_features : torch.Tensor, shape (E, F)
            Per-edge radial and species features.
        scatter_target : torch.Tensor, shape (E,)
            Receiver node index for each directed edge.
        wigner_inverse_envelope : torch.Tensor, shape (E, Q, K)
            Receiver-frame inverse rotations multiplied by the radial envelope
            and reduced to the configured azimuthal orders.

        Returns
        -------
        torch.Tensor, shape (N, Q, C)
            Node coefficients with rotated edge-degree contributions added.

        Notes
        -----
        ``Q = (lmax + 1)**2`` is the full spherical coefficient count and
        ``K = sum(2 * min(l, mmax) + 1 for l in range(lmax + 1))`` is the
        retained coefficient count after azimuthal truncation.
        """
        radial_output = (
            self.rad_func(edge_features)
            if radial_pre_fc3 is None
            else self.rad_func[-1](radial_pre_fc3)
        )
        radial = radial_output.reshape(edge_features.shape[0], self.lmax + 1, self.sphere_channels)
        # Only azimuthal-order m=0 coefficients are present at initialization.
        rotated = torch.bmm(wigner_inverse_envelope[:, :, : self.lmax + 1], radial).to(
            node_features.dtype
        )
        return node_features.index_add(0, scatter_target, rotated / self.rescale_factor)


class SO2MConv(nn.Module):
    """One positive-m complex SO(2) linear, represented by a real GEMM.

    Parameters
    ----------
    m : int
        Positive azimuthal order represented by this convolution.
    lmax : int
        Maximum spherical degree.
    in_channels : int
        Input channels per coefficient.
    out_channels : int
        Output channels per coefficient.
    num_experts : int
        Expert count for routed execution.
    dense : bool
        Whether to use a standard dense linear map.
    """

    def __init__(
        self,
        *,
        m: int,
        lmax: int,
        in_channels: int,
        out_channels: int,
        num_experts: int,
        dense: bool,
        validate_inputs: bool,
    ) -> None:
        super().__init__()
        self.m = m
        self.num_l = lmax - m + 1
        self.out_channels = out_channels
        self.in_size = self.num_l * in_channels
        self.out_half = self.num_l * out_channels
        self.fc = make_equivariant_linear(
            self.in_size,
            2 * self.out_half,
            num_experts,
            bias=False,
            dense=dense,
            validate_inputs=validate_inputs,
        )

    def forward(
        self,
        values: torch.Tensor,
        coefficients: torch.Tensor,
        batch_ptr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the complex linear map to real and imaginary input rows.

        Parameters
        ----------
        values : torch.Tensor, shape (E, 2, Lm * Cin)
            Real and imaginary rows for this positive order.
        coefficients : torch.Tensor
            Per-graph expert weights, ignored by dense layers.
        batch_ptr : torch.Tensor, shape (B + 1,)
            Graph edge boundaries.

        Returns
        -------
        tuple of torch.Tensor
            Real and imaginary outputs, each with shape ``(E, Lm, Cout)``.
        """
        num_edges = values.shape[0]
        flat = values.reshape(num_edges * 2, self.in_size)
        output = _apply_linear(self.fc, flat, coefficients, batch_ptr * 2).reshape(
            num_edges, 2, 2, self.out_half
        )
        real = output[:, 0, 0] - output[:, 1, 1]
        imag = output[:, 1, 0] + output[:, 0, 1]
        return (
            real.reshape(num_edges, self.num_l, self.out_channels),
            imag.reshape(num_edges, self.num_l, self.out_channels),
        )


class SO2Convolution(nn.Module):
    """Source-layout SO(2) convolution for edge-wise message passing.

    Parameters
    ----------
    in_channels : int
        Input channels per spherical coefficient.
    out_channels : int
        Output channels per spherical coefficient.
    lmax : int
        Maximum spherical degree.
    mmax : int
        Maximum positive azimuthal order transformed by complex linears.
    num_experts : int
        Expert count for routed execution.
    dense : bool
        Whether to use standard dense linear maps.
    radial_widths : Sequence of int or None
        Radial MLP widths, or ``None`` to disable radial modulation.
    extra_m0_output_channels : int, optional
        Leading m=0 channels returned separately as a gate. Defaults to ``0``.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        lmax: int,
        mmax: int,
        num_experts: int,
        dense: bool,
        validate_inputs: bool,
        radial_widths: Sequence[int] | None,
        extra_m0_output_channels: int = 0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lmax = lmax
        self.mmax = mmax
        self.extra_m0_output_channels = extra_m0_output_channels
        m0_in = (lmax + 1) * in_channels
        self.m0_in_features = m0_in
        m0_out = (lmax + 1) * out_channels + extra_m0_output_channels
        self.fc_m0 = make_equivariant_linear(
            m0_in,
            m0_out,
            num_experts,
            bias=True,
            dense=dense,
            validate_inputs=validate_inputs,
        )
        self.so2_m_conv = nn.ModuleList(
            [
                SO2MConv(
                    m=m,
                    lmax=lmax,
                    in_channels=in_channels,
                    out_channels=out_channels,
                    num_experts=num_experts,
                    dense=dense,
                    validate_inputs=validate_inputs,
                )
                for m in range(1, mmax + 1)
            ]
        )
        self.m_split_sizes = [lmax + 1] + [2 * (lmax + 1 - m) for m in range(1, mmax + 1)]
        self.edge_split_sizes = [m0_in] + [(lmax + 1 - m) * in_channels for m in range(1, mmax + 1)]
        if radial_widths is None:
            self.rad_func = None
        else:
            self.rad_func = MLP(
                (*radial_widths, sum(self.edge_split_sizes)),
                activation=nn.SiLU,
                normalization=nn.LayerNorm,
                weight_initializer=nn.init.kaiming_uniform_,
            )

    def forward(
        self,
        values: torch.Tensor,
        edge_features: torch.Tensor | None,
        coefficients: torch.Tensor,
        batch_ptr: torch.Tensor,
        *,
        radial_pre_fc3: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply radial modulation and the configured per-order linear maps.

        Parameters
        ----------
        values : torch.Tensor, shape (E, Q, Cin)
            Edge coefficients arranged by spherical order, with ``Q`` determined
            by the configured ``lmax`` and ``mmax``.
        edge_features : torch.Tensor or None, shape (E, F)
            Radial inputs when this layer has a radial MLP; otherwise ``None``.
        coefficients : torch.Tensor
            Per-graph expert weights, ignored by dense layers.
        batch_ptr : torch.Tensor, shape (B + 1,)
            Graph edge boundaries.

        Returns
        -------
        tuple
            Output coefficients with shape ``(E, Lout, Cout)`` and an optional
            m=0 gate tensor with shape ``(E, extra_m0_output_channels)``.
        """
        num_edges = values.shape[0]
        by_m = values.split(self.m_split_sizes, dim=1)
        if self.rad_func is not None:
            if edge_features is None:
                raise ValueError("edge_features are required when the SO(2) layer has a radial MLP")
            radial_output = (
                self.rad_func(edge_features)
                if radial_pre_fc3 is None
                else self.rad_func[-1](radial_pre_fc3)
            )
            radial_by_m = radial_output.split(self.edge_split_sizes, dim=1)
        else:
            radial_by_m = None

        m0 = by_m[0].reshape(num_edges, self.m0_in_features)
        if radial_by_m is not None:
            m0 = m0 * radial_by_m[0]
        m0_output = _apply_linear(self.fc_m0, m0, coefficients, batch_ptr)
        gate: torch.Tensor | None = None
        if self.extra_m0_output_channels:
            gate = m0_output[:, : self.extra_m0_output_channels]
            m0_output = m0_output[:, self.extra_m0_output_channels :]
        outputs = [m0_output.reshape(num_edges, self.lmax + 1, self.out_channels)]

        for m, conv in enumerate(self.so2_m_conv, start=1):
            m_values = by_m[m].reshape(num_edges, 2, conv.in_size)
            if radial_by_m is not None:
                m_values = m_values * radial_by_m[m].unsqueeze(1)
            real, imag = conv(m_values, coefficients, batch_ptr)
            outputs.extend((real, imag))
        return torch.cat(outputs, dim=1), gate


class Edgewise(nn.Module):
    """Two SO(2) linears with gating, inverse rotation, and receiver scatter.

    Parameters
    ----------
    sphere_channels : int
        Input and output channels per spherical coefficient.
    hidden_channels : int
        Intermediate channels used by the gated message map.
    lmax : int
        Maximum spherical degree.
    mmax : int
        Maximum positive azimuthal order transformed by complex linears.
    edge_input_channels : int
        Per-edge feature width supplied to the radial MLP.
    radial_hidden_channels : Sequence of int
        Hidden widths of the edge radial MLP.
    num_experts : int
        Expert count for routed linear layers.
    dense : bool
        Whether to use standard dense linear layers.
    """

    def __init__(
        self,
        *,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
        edge_input_channels: int,
        radial_hidden_channels: Sequence[int],
        num_experts: int,
        dense: bool,
        validate_inputs: bool,
    ) -> None:
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.so2_conv_1 = SO2Convolution(
            in_channels=2 * sphere_channels,
            out_channels=hidden_channels,
            lmax=lmax,
            mmax=mmax,
            num_experts=num_experts,
            dense=dense,
            validate_inputs=validate_inputs,
            radial_widths=(edge_input_channels, *radial_hidden_channels),
            extra_m0_output_channels=lmax * hidden_channels,
        )
        self.act = SO3Gate(lmax=lmax, mmax=mmax, num_channels=hidden_channels, m_prime=True)
        self.so2_conv_2 = SO2Convolution(
            in_channels=hidden_channels,
            out_channels=sphere_channels,
            lmax=lmax,
            mmax=mmax,
            num_experts=num_experts,
            dense=dense,
            validate_inputs=validate_inputs,
            radial_widths=None,
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: torch.Tensor,
        wigner_inverse_envelope: torch.Tensor,
        coefficients: torch.Tensor,
        batch_ptr: torch.Tensor,
        *,
        radial_pre_fc3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build edge messages and scatter them onto receiver nodes.

        Parameters
        ----------
        node_features : torch.Tensor, shape (N, Q, C)
            Spherical node coefficients.
        edge_features : torch.Tensor, shape (E, F)
            Per-edge radial and species features.
        edge_index : torch.Tensor, shape (2, E)
            Directed source and receiver indices.
        wigner : torch.Tensor, shape (E, K, Q)
            Edge-frame rotations reduced to the configured azimuthal orders.
        wigner_inverse_envelope : torch.Tensor, shape (E, Q, K)
            Inverse rotations multiplied by the radial cutoff envelope and reduced
            to the configured azimuthal orders.
        coefficients : torch.Tensor
            Per-graph expert weights, ignored by dense layers.
        batch_ptr : torch.Tensor, shape (B + 1,)
            Graph edge boundaries.

        Returns
        -------
        torch.Tensor, shape (N, Q, C)
            Receiver-scattered edge messages.

        Notes
        -----
        ``Q = (lmax + 1)**2`` is the full spherical coefficient count and
        ``K = sum(2 * min(l, mmax) + 1 for l in range(lmax + 1))`` is the
        retained coefficient count after azimuthal truncation.
        """
        source = node_features.index_select(0, edge_index[0])
        target = node_features.index_select(0, edge_index[1])
        edge_input = torch.bmm(wigner, torch.cat((source, target), dim=-1))
        if radial_pre_fc3 is None:
            message, gate = self.so2_conv_1(edge_input, edge_features, coefficients, batch_ptr)
        else:
            message, gate = self.so2_conv_1(
                edge_input,
                edge_features,
                coefficients,
                batch_ptr,
                radial_pre_fc3=radial_pre_fc3,
            )
        if gate is None:
            gate = message.new_empty((message.shape[0], 0))
        message = self.act(gate, message)
        message, _ = self.so2_conv_2(message, None, coefficients, batch_ptr)
        rotated = torch.bmm(wigner_inverse_envelope, message)
        result = node_features.new_zeros(node_features.shape)
        return result.index_add(0, edge_index[1], rotated)


class SpectralAtomwise(nn.Module):
    """Scalar-gated full spherical linear feed-forward block.

    Parameters
    ----------
    sphere_channels : int
        Input and output channels per spherical coefficient.
    hidden_channels : int
        Intermediate channels in the spherical linears.
    lmax : int
        Maximum spherical degree.
    """

    def __init__(
        self,
        *,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
    ) -> None:
        super().__init__()
        self.scalar_mlp = nn.Sequential(
            nn.Linear(sphere_channels, lmax * hidden_channels), nn.SiLU()
        )
        self.so3_linear_1 = SO3Linear(sphere_channels, hidden_channels, lmax, bias=True)
        self.act = SO3Gate(lmax=lmax, mmax=lmax, num_channels=hidden_channels, m_prime=False)
        self.so3_linear_2 = SO3Linear(hidden_channels, sphere_channels, lmax, bias=True)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Apply scalar gates and the full spherical feed-forward maps.

        Parameters
        ----------
        values : torch.Tensor, shape (N, L, C)
            Node coefficients, with ``L = (lmax + 1)**2``.

        Returns
        -------
        torch.Tensor, shape (N, L, C)
            Updated spherical node coefficients.
        """
        gates = self.scalar_mlp(values[:, 0])
        return self.so3_linear_2(self.act(gates, self.so3_linear_1(values)))


class SpectralBlock(nn.Module):
    """One residual UMA block with centered degree-balanced RMS norms.

    Parameters
    ----------
    sphere_channels : int
        Spherical feature width per coefficient.
    hidden_channels : int
        Intermediate feature width.
    lmax : int
        Maximum spherical degree.
    mmax : int
        Maximum positive azimuthal order transformed by complex linears.
    edge_input_channels : int
        Per-edge feature width supplied to radial message layers.
    radial_hidden_channels : Sequence of int
        Hidden widths of the radial MLPs.
    num_experts : int
        Expert count for routed linear layers.
    normalization_eps : float
        Epsilon used by spherical RMS normalization.
    dense : bool
        Whether to use standard dense linear layers.
    """

    def __init__(
        self,
        *,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
        edge_input_channels: int,
        radial_hidden_channels: Sequence[int],
        num_experts: int,
        normalization_eps: float,
        dense: bool,
        validate_inputs: bool,
    ) -> None:
        super().__init__()
        self.norm_1 = SO3RMSNorm(
            lmax,
            sphere_channels,
            eps=normalization_eps,
            affine=True,
            centering=True,
        )
        self.edge_wise = Edgewise(
            sphere_channels=sphere_channels,
            hidden_channels=hidden_channels,
            lmax=lmax,
            mmax=mmax,
            edge_input_channels=edge_input_channels,
            radial_hidden_channels=radial_hidden_channels,
            num_experts=num_experts,
            dense=dense,
            validate_inputs=validate_inputs,
        )
        self.norm_2 = SO3RMSNorm(
            lmax,
            sphere_channels,
            eps=normalization_eps,
            affine=True,
            centering=True,
        )
        self.atom_wise = SpectralAtomwise(
            sphere_channels=sphere_channels,
            hidden_channels=hidden_channels,
            lmax=lmax,
        )

    def forward(
        self,
        values: torch.Tensor,
        edge_features: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: torch.Tensor,
        wigner_inverse_envelope: torch.Tensor,
        system_embedding: torch.Tensor,
        batch: torch.Tensor,
        coefficients: torch.Tensor,
        batch_ptr: torch.Tensor,
        *,
        fastf32_call=None,
        fastf32_index: int = 0,
        canonical_radial_pre_fc3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the two normalized residual message-passing sublayers.

        Parameters
        ----------
        values : torch.Tensor, shape (N, Q, C)
            Current spherical node coefficients.
        edge_features : torch.Tensor, shape (E, F)
            Per-edge radial and species features.
        edge_index : torch.Tensor, shape (2, E)
            Directed source and receiver indices.
        wigner : torch.Tensor, shape (E, K, Q)
            Edge-frame rotations reduced to the configured azimuthal orders.
        wigner_inverse_envelope : torch.Tensor, shape (E, Q, K)
            Inverse rotations multiplied by the radial cutoff envelope and reduced
            to the configured azimuthal orders.
        system_embedding : torch.Tensor, shape (B, C)
            Per-structure charge, spin, and task conditioning features.
        batch : torch.Tensor, shape (N,)
            Structure index for each node.
        coefficients : torch.Tensor
            Per-structure expert weights, ignored by dense layers.
        batch_ptr : torch.Tensor, shape (B + 1,)
            Edge-row boundaries used for expert routing.

        Returns
        -------
        torch.Tensor, shape (N, Q, C)
            Updated spherical node coefficients.

        Notes
        -----
        ``Q = (lmax + 1)**2`` is the full spherical coefficient count and
        ``K = sum(2 * min(l, mmax) + 1 for l in range(lmax + 1))`` is the
        retained coefficient count after azimuthal truncation.
        """
        residual = values
        inverse_power = fastf32_call is not None
        normalized = self.norm_1(values, inverse_power=inverse_power)
        scalar = normalized[:, :1] + system_embedding.index_select(0, batch)[:, None]
        normalized = torch.cat((scalar, normalized[:, 1:]), dim=1)
        if fastf32_call is None:
            if canonical_radial_pre_fc3 is None:
                update = self.edge_wise(
                    normalized,
                    edge_features,
                    edge_index,
                    wigner,
                    wigner_inverse_envelope,
                    coefficients,
                    batch_ptr,
                )
            else:
                update = self.edge_wise(
                    normalized,
                    edge_features,
                    edge_index,
                    wigner,
                    wigner_inverse_envelope,
                    coefficients,
                    batch_ptr,
                    radial_pre_fc3=canonical_radial_pre_fc3,
                )
        else:
            update = fastf32_call.edgewise(fastf32_index, normalized)
        values = residual + update
        residual = values
        values = residual + self.atom_wise(self.norm_2(values, inverse_power=inverse_power))
        return values


class DatasetEnergyMLP(nn.Module):
    """Dense dataset-row readout, selected on-device for the complete batch.

    Parameters
    ----------
    channels : int
        Width of the scalar node features.
    num_readout_slots : int
        Number of task-specific readout rows for routed layers.
    dense : bool, optional
        Whether to instantiate ordinary ``nn.Linear`` layers. Defaults to
        ``False`` for task-row routed layers.
    """

    def __init__(self, channels: int, num_readout_slots: int, *, dense: bool = False) -> None:
        super().__init__()
        self.dense = dense
        self._fastf32_backend = None
        self.energy_block = nn.Sequential(
            (
                nn.Linear(channels, channels)
                if dense
                else IndexedLinear(channels, channels, num_readout_slots)
            ),
            nn.SiLU(),
            (
                nn.Linear(channels, channels)
                if dense
                else IndexedLinear(channels, channels, num_readout_slots)
            ),
            nn.SiLU(),
            (nn.Linear(channels, 1) if dense else IndexedLinear(channels, 1, num_readout_slots)),
        )

    def forward(self, values: torch.Tensor, readout_slot: torch.Tensor) -> torch.Tensor:
        """Select a task row for the node-energy MLP and return scalar energies.

        Parameters
        ----------
        values : torch.Tensor, shape (N, C)
            Scalar node features.
        readout_slot : torch.Tensor, scalar
            Readout row selected for this model call.

        Returns
        -------
        torch.Tensor, shape (N,)
            Per-node scalar energy contributions.
        """
        if self._fastf32_backend is not None:
            return self._fastf32_backend.readout(self, values, readout_slot)
        if self.dense:
            return self.energy_block(values).squeeze(-1)
        values = self.energy_block[0](values, readout_slot)
        values = self.energy_block[1](values)
        values = self.energy_block[2](values, readout_slot)
        values = self.energy_block[3](values)
        return self.energy_block[4](values, readout_slot).squeeze(-1)

    def specialize_to(
        self,
        dense_readout: DatasetEnergyMLP,
        readout_slot: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return the selected readout-row parameters for a dense counterpart.

        Parameters
        ----------
        dense_readout : DatasetEnergyMLP
            Dense target with the same layer structure.
        readout_slot : torch.Tensor, scalar
            Task row to materialize.

        Returns
        -------
        dict of str to torch.Tensor
            Dense state entries for the selected task row.
        """
        if self.dense or not dense_readout.dense:
            raise ValueError("readout specialization requires an expert source and dense target")
        if readout_slot.ndim != 0:
            raise ValueError("readout_slot must be a scalar tensor")
        source_layers = tuple(self.energy_block)
        dense_layers = tuple(dense_readout.energy_block)
        if len(source_layers) != len(dense_layers):
            raise RuntimeError("source and dense UMA readouts have different layer counts")

        transformed: dict[str, torch.Tensor] = {}
        for index, (source_layer, dense_layer) in enumerate(
            zip(source_layers, dense_layers, strict=True)
        ):
            if isinstance(source_layer, IndexedLinear):
                if not isinstance(dense_layer, nn.Linear):
                    raise RuntimeError(f"dense UMA readout layer {index} must be nn.Linear")
                selected_weight = source_layer.weight.index_select(
                    0, readout_slot.reshape(1)
                ).squeeze(0)
                transformed[f"energy_block.{index}.weight"] = selected_weight.detach()
                if (source_layer.bias is None) != (dense_layer.bias is None):
                    raise RuntimeError(f"dense UMA readout layer {index} has incompatible bias")
                if source_layer.bias is not None:
                    transformed[f"energy_block.{index}.bias"] = source_layer.bias.detach()
            elif type(source_layer) is not type(dense_layer):
                raise RuntimeError(
                    f"source and dense UMA readout layer {index} have different types"
                )
        return transformed
