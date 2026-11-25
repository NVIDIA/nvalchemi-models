# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Developed using SevenNet source as an implementation reference:
# https://github.com/MDIL-SNU/SevenNet
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

# The marked ordering helpers and mixed-multiplicity polynomial construction
# follow sevenn/nn/cue_helper.py at SevenNet commit
# 8d9905cc4f4b7ca93be02b37a263785add53c759 (0.13.0), under MIT:
# https://github.com/MDIL-SNU/SevenNet/blob/8d9905cc4f4b7ca93be02b37a263785add53c759/sevenn/nn/cue_helper.py
# Upstream credits the O3_e3nn ordering class to MACE (mace/tools/cg.py).
# Changes in this implementation rename that class, retain cuEquivariance coefficients, and
# separate polynomial construction from the convolution module with local
# representation adapters, validation errors and transformation metadata.
# NVIDIA additions are Apache-2.0. See .licenses/Third_party_attr_source.txt,
# "SevenNet representation and convolution helpers".

"""Private SevenNet-local adapters for cuEquivariance 0.11.1."""

from __future__ import annotations

import itertools
import math

import cuequivariance as cue
import cuequivariance_torch as cuet
import torch
from torch import nn

from nvalchemi_models.nn._cueq.config import CueqConfig
from nvalchemi_models.nn._cueq.irreps import cue_irreps
from nvalchemi_models.nn._cueq.ops import channelwise_tensor_product_output_irreps
from nvalchemi_models.nn._o3.irreps import Irreps

__all__ = (
    "SevenNetO3",
    "channelwise_tensor_product_polynomial",
    "sevennet_edge_tensor_product_conv",
)


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2024 Yutack Park
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class SevenNetO3(cue.O3):
    """Match SevenNet's e3nn irrep ordering while retaining CUE coefficients."""

    def __mul__(rep1, rep2):  # pylint: disable=no-self-argument
        """Return product irreps using SevenNet's ordering-aware representation type."""
        return [SevenNetO3(l=irrep.l, p=irrep.p) for irrep in cue.O3.__mul__(rep1, rep2)]

    def __lt__(rep1, rep2):  # pylint: disable=no-self-argument
        """Order irreps by degree then parity, as SevenNet's CUE adapter does."""
        rep2 = rep1._from(rep2)
        return (rep1.l, rep1.p) < (rep2.l, rep2.p)

    @classmethod
    def iterator(cls):
        """Yield O3 irreps in SevenNet's e3nn iteration order."""
        for ell in itertools.count(0):
            yield cls(l=ell, p=(-1) ** ell)
            yield cls(l=ell, p=-((-1) ** ell))


# SPDX-SnippetEnd


def channelwise_tensor_product_polynomial(
    irreps_in1: Irreps,
    irreps_in2: Irreps,
    irreps_out: Irreps,
    *,
    cueq_config: CueqConfig,
) -> tuple[cue.EquivariantPolynomial, Irreps, dict[str, object]]:
    """Build the normalized channel-wise polynomial, output order, and metadata.

    Parameters
    ----------
    irreps_in1 : Irreps
        First tensor-product input representation.
    irreps_in2 : Irreps
        Second tensor-product input representation.
    irreps_out : Irreps
        Requested output representation.
    cueq_config : CueqConfig
        cuEquivariance group, layout, dtype, and method selection.

    Returns
    -------
    tuple of cue.EquivariantPolynomial, Irreps, dict[str, object]
        Normalized polynomial, matching output representation, and transformation
        metadata describing any layout reshaping.
    """
    descriptor = cue.descriptors.channelwise_tensor_product(
        cue_irreps(cueq_config.group, irreps_in1),
        cue_irreps(cueq_config.group, irreps_in2),
        cue_irreps(cueq_config.group, irreps_out),
    )
    flattened = descriptor.flatten_coefficient_modes().squeeze_modes()
    output_irreps = channelwise_tensor_product_output_irreps(
        irreps_in1,
        irreps_in2,
        irreps_out,
        cueq_config=cueq_config,
    )
    # SPDX-SnippetBegin
    # SPDX-License-Identifier: Apache-2.0 AND MIT
    # SPDX-SnippetCopyrightText: Copyright (c) 2024 Yutack Park
    # SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
    multiplicities = [multiplicity for multiplicity, _ in irreps_in1.items]
    transformation = ["flatten_coefficient_modes", "squeeze_modes"]
    if len(set(multiplicities)) == 1:
        polynomial = flattened.polynomial
    else:
        if cueq_config.layout != cue.mul_ir:
            raise ValueError("mixed multiplicity convolution requires the mul_ir layout")
        gcd = math.gcd(*multiplicities)
        polynomial = descriptor.polynomial.flatten_modes("ijk").squeeze_modes("v")
        polynomial = polynomial.apply_fn(
            lambda operation, data: (operation, data.split_mode("u", gcd))
        )
        if not polynomial.all_same_segment_shape():
            raise ValueError("mixed multiplicity convolution failed uniform segment splitting")
        # SPDX-SnippetEnd
        transformation.extend(["flatten_modes(ijk)", "squeeze_modes(v)", f"split_mode(u,{gcd})"])
    metadata = {
        "transformation": {"steps": transformation},
        "descriptor_inputs": [str(operand.layout) for operand in descriptor.inputs],
        "descriptor_outputs": [str(operand.layout) for operand in descriptor.outputs],
    }
    return polynomial, output_irreps, metadata


class _SevenNetEdgeTensorProductConv(nn.Module):
    """Compute edge tensor products and scatter them onto destination nodes.

    Parameters
    ----------
    segmented_polynomial : torch.nn.Module
        Compiled segmented tensor-product program.
    irreps_in1, irreps_in2, irreps_out : Irreps
        Representation layouts for both inputs and the node output.
    weight_numel : int
        Number of radial edge weights consumed by the polynomial.
    transpose_in1, transpose_in2, transpose_out : torch.nn.Module or None
        Optional layout conversions applied around the polynomial.
    """

    def __init__(
        self,
        segmented_polynomial: nn.Module,
        *,
        irreps_in1: Irreps,
        irreps_in2: Irreps,
        irreps_out: Irreps,
        weight_numel: int,
        transpose_in1: nn.Module | None,
        transpose_in2: nn.Module | None,
        transpose_out: nn.Module | None,
    ) -> None:
        """Store the compiled tensor-product program and representation layout.

        Parameters
        ----------
        segmented_polynomial : torch.nn.Module
            Segmented cuEquivariance tensor-product program.
        irreps_in1, irreps_in2, irreps_out : Irreps
            Input and output representation layouts.
        weight_numel : int
            Number of edge-conditioned tensor-product weights.
        transpose_in1, transpose_in2, transpose_out : torch.nn.Module or None
            Optional layout-conversion modules around the compiled program.
        """
        super().__init__()
        self.segmented_polynomial = segmented_polynomial
        self.irreps_in1 = irreps_in1
        self.irreps_in2 = irreps_in2
        self.irreps_out = irreps_out
        self.weight_numel = weight_numel
        self.transpose_in1 = transpose_in1
        self.transpose_in2 = transpose_in2
        self.transpose_out = transpose_out

    def forward(
        self,
        node_features: torch.Tensor,
        edge_attrs: torch.Tensor,
        radial_weights: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Gather sender features and scatter messages onto receiver atoms.

        Parameters
        ----------
        node_features : torch.Tensor, shape (N, D_in)
            Per-node features for the first tensor-product operand.
        edge_attrs : torch.Tensor, shape (E, D_edge)
            Per-edge spherical-harmonic features for the second operand.
        radial_weights : torch.Tensor, shape (E, W)
            Edge-conditioned tensor-product weights.
        edge_index : torch.Tensor, shape (2, E)
            Canonical sender row 0 and receiver row 1, in edge-column order.

        Returns
        -------
        torch.Tensor, shape (N, D_out)
            Tensor-product messages summed onto destination nodes.
        """
        if edge_index.shape[1] == 0:
            return node_features.new_zeros((node_features.shape[0], self.irreps_out.dim))
        if self.transpose_in1 is not None:
            node_features = self.transpose_in1(node_features)
        if self.transpose_in2 is not None:
            edge_attrs = self.transpose_in2(edge_attrs)
        scatter_index = edge_index[1]
        # SegmentedPolynomialNaive forwards output_indices to scatter_add_,
        # whose supported index dtype is int64 in this backend path.
        if self.segmented_polynomial.method == "naive":
            scatter_index = scatter_index.to(torch.int64)
        output = self.segmented_polynomial(
            [radial_weights, node_features, edge_attrs],
            {1: edge_index[0]},
            {0: node_features},
            {0: scatter_index},
        )[0]
        if self.transpose_out is not None:
            output = self.transpose_out(output)
        return output


def _multiplicity_one_layout_identity(irreps: Irreps) -> bool:
    """Return whether ``mul_ir`` and ``ir_mul`` have identical flat ordering.

    Parameters
    ----------
    irreps : Irreps
        Representation whose multiplicities determine whether both layouts
        produce the same flattened coefficient order.

    Returns
    -------
    bool
        Whether every irrep has multiplicity one.
    """
    return all(multiplicity == 1 for multiplicity, _ in irreps.items)


def sevennet_edge_tensor_product_conv(
    irreps_in1: Irreps,
    irreps_in2: Irreps,
    irreps_out: Irreps,
    *,
    cueq_config: CueqConfig,
) -> nn.Module:
    """Build SevenNet's correctness-first channelwise convolution.

    Parameters
    ----------
    irreps_in1 : Irreps
        Node-feature representation for the first operand.
    irreps_in2 : Irreps
        Edge-attribute representation for the second operand.
    irreps_out : Irreps
        Requested node output representation.
    cueq_config : CueqConfig
        cuEquivariance group, layout, dtype, and kernel method settings.

    Returns
    -------
    torch.nn.Module
        Configured module computing weighted edge tensor products and receiver sums.
    """
    polynomial, descriptor_output_irreps, _ = channelwise_tensor_product_polynomial(
        irreps_in1,
        irreps_in2,
        irreps_out,
        cueq_config=cueq_config,
    )
    method = cueq_config.tensor_product_method
    # Keep the explicit naive path CPU-capable when CUDA extensions are installed.
    transpose_fallback = True if method == "naive" else None
    if method == "uniform_1d" and not polynomial.all_same_segment_shape():
        method = "naive"
    transpose_in1 = None
    transpose_in2 = None
    transpose_out = None
    if cueq_config.layout != cue.ir_mul:
        transpose_in1 = cuet.TransposeIrrepsLayout(
            cue_irreps(cueq_config.group, irreps_in1),
            source=cueq_config.layout,
            target=cue.ir_mul,
            use_fallback=transpose_fallback,
        )
    if cueq_config.layout != cue.ir_mul and not _multiplicity_one_layout_identity(irreps_in2):
        transpose_in2 = cuet.TransposeIrrepsLayout(
            cue_irreps(cueq_config.group, irreps_in2),
            source=cueq_config.layout,
            target=cue.ir_mul,
            use_fallback=transpose_fallback,
        )
    if cueq_config.layout != cue.ir_mul:
        transpose_out = cuet.TransposeIrrepsLayout(
            cue_irreps(cueq_config.group, descriptor_output_irreps),
            source=cue.ir_mul,
            target=cueq_config.layout,
            use_fallback=transpose_fallback,
        )
    segmented_polynomial = cuet.SegmentedPolynomial(
        polynomial,
        math_dtype=cueq_config.math_dtype,
        method=method,
    )
    return _SevenNetEdgeTensorProductConv(
        segmented_polynomial,
        irreps_in1=irreps_in1,
        irreps_in2=irreps_in2,
        irreps_out=descriptor_output_irreps,
        weight_numel=polynomial.inputs[0].size,
        transpose_in1=transpose_in1,
        transpose_in2=transpose_in2,
        transpose_out=transpose_out,
    )
