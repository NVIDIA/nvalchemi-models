# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native equivariant linear implementation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from nvalchemi_models.nn._o3.irreps import Irreps
from nvalchemi_models.nn._spherical_layout import degree_indices, validate_degrees

__all__ = ("EquivariantLinear", "SO3Linear", "SpeciesEquivariantLinear")


@dataclass(frozen=True)
class _Instruction:
    """One weighted path connecting an input to an output irrep group."""

    i_in: int
    i_out: int
    path_shape: tuple[int, ...]
    path_weight: float


def _prod(values: tuple[int, ...]) -> int:
    """Return the product of integer dimensions (``1`` for an empty tuple).

    Parameters
    ----------
    values : tuple of int
        Dimensions to multiply.

    Returns
    -------
    int
        Product of ``values``.
    """
    result = 1
    for value in values:
        result *= value
    return result


class EquivariantLinear(nn.Module):
    """Apply a weighted equivariant map along the final feature axis.

    The map connects equal irreps, applies per-output path normalization, and
    optionally adds scalar output biases. Its parameter layout is stable for
    converted checkpoints.

    Parameters
    ----------
    irreps_in : Irreps
        Representation of the input feature axis.
    irreps_out : Irreps
        Representation of the output feature axis.
    biases : bool, default False
        Whether to learn additive biases for scalar output irreps.
    layout : {``"mul_ir"``, ``"ir_mul"``}, default ``"mul_ir"``
        Ordering of multiplicity and irrep components within flattened blocks.
    """

    def __init__(
        self,
        irreps_in: Irreps,
        irreps_out: Irreps,
        *,
        biases: bool = False,
        layout: Literal["mul_ir", "ir_mul"] = "mul_ir",
    ) -> None:
        """Initialize the equivariant map and optional scalar output biases.

        ``layout`` specifies whether multiplicity or irrep components vary
        fastest within each flattened irrep block.
        """
        super().__init__()
        self.layout = layout
        instructions: list[_Instruction] = []
        for i_in, (mul_in, ir_in) in enumerate(irreps_in.items):
            for i_out, (mul_out, ir_out) in enumerate(irreps_out.items):
                if ir_in == ir_out:
                    instructions.append(
                        _Instruction(
                            i_in=i_in,
                            i_out=i_out,
                            path_shape=(mul_in, mul_out),
                            path_weight=1.0,
                        )
                    )

        def alpha(ins: _Instruction) -> float:
            total = sum(irreps_in[item.i_in][0] for item in instructions if item.i_out == ins.i_out)
            return 1.0 if total == 0 else float(total)

        instructions = [
            _Instruction(
                i_in=ins.i_in,
                i_out=ins.i_out,
                path_shape=ins.path_shape,
                path_weight=alpha(ins) ** -0.5,
            )
            for ins in instructions
        ]

        bias_flags = [biases and ir.is_scalar() for _, ir in irreps_out.items]
        instructions.extend(
            _Instruction(
                i_in=-1,
                i_out=i_out,
                path_shape=(mul * ir.dim,),
                path_weight=1.0,
            )
            for i_out, (bias, (mul, ir)) in enumerate(
                zip(bias_flags, irreps_out.items, strict=True)
            )
            if bias
        )

        self.irreps_in = irreps_in
        self.irreps_out = irreps_out
        self.instructions = instructions
        self.weight_numel = sum(_prod(ins.path_shape) for ins in instructions if ins.i_in != -1)
        self.bias_numel = sum(_prod(ins.path_shape) for ins in instructions if ins.i_in == -1)

        if self.weight_numel > 0:
            self.weight = nn.Parameter(torch.empty(self.weight_numel))
        else:
            self.register_buffer("weight", torch.empty(0), persistent=False)

        if self.bias_numel > 0:
            self.bias = nn.Parameter(torch.zeros(self.bias_numel))
        else:
            self.register_buffer("bias", torch.empty(0), persistent=False)

        if self.irreps_out.dim > 0:
            output_mask = torch.cat(
                [
                    torch.ones(mul * ir.dim)
                    if any(ins.i_out == i_out and 0 not in ins.path_shape for ins in instructions)
                    else torch.zeros(mul * ir.dim)
                    for i_out, (mul, ir) in enumerate(irreps_out.items)
                ]
            )
        else:
            output_mask = torch.ones(0)
        self.register_buffer("output_mask", output_mask, persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights from a unit normal and biases to zero."""
        if self.weight.numel() > 0:
            nn.init.normal_(self.weight)
        if self.bias.numel() > 0:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        features: torch.Tensor,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the equivariant map to features with optional supplied state.

        Parameters
        ----------
        features : torch.Tensor
            Input features with shape ``(..., irreps_in.dim)``.
        weight : torch.Tensor or None, optional
            Flat path weights with the same layout as this module's parameter.
            ``None`` uses the module's own weight.
        bias : torch.Tensor or None, optional
            Flat scalar-output biases matching this module's bias layout.
            ``None`` uses the module's own bias.

        Returns
        -------
        torch.Tensor
            Output features with shape ``(..., irreps_out.dim)``.
        """
        if weight is None:
            weight = self.weight
        if bias is None:
            bias = self.bias

        leading = features.shape[:-1]
        x = features.reshape(-1, self.irreps_in.dim)
        batch = x.shape[0]

        if len(self.irreps_in) == 1:
            mul, ir = self.irreps_in.items[0]
            x_groups = [
                x.reshape(batch, mul, ir.dim)
                if self.layout == "mul_ir"
                else x.reshape(batch, ir.dim, mul)
            ]
        else:
            x_groups = [
                x.narrow(-1, sl.start, sl.stop - sl.start).reshape(
                    (batch, mul, ir.dim) if self.layout == "mul_ir" else (batch, ir.dim, mul)
                )
                for sl, (mul, ir) in zip(self.irreps_in.slices(), self.irreps_in.items, strict=True)
            ]

        flat_weight_index = 0
        flat_bias_index = 0
        out_by_group: dict[int, list[torch.Tensor]] = {
            i_out: [] for i_out in range(len(self.irreps_out))
        }

        for ins in self.instructions:
            mul_out, ir_out = self.irreps_out.items[ins.i_out]
            if ins.i_in == -1:
                b = bias.narrow(-1, flat_bias_index, _prod(ins.path_shape))
                flat_bias_index += _prod(ins.path_shape)
                out_by_group[ins.i_out].append(
                    (ins.path_weight * b).reshape(1, mul_out * ir_out.dim)
                )
                continue

            mul_in, ir_in = self.irreps_in.items[ins.i_in]
            if mul_in * ir_in.dim == 0 or mul_out * ir_out.dim == 0:
                continue

            path_nweight = _prod(ins.path_shape)
            w = weight.narrow(-1, flat_weight_index, path_nweight).reshape(
                *weight.shape[:-1], *ins.path_shape
            )
            w = w.to(dtype=x.dtype)
            flat_weight_index += path_nweight
            if w.ndim == 2:
                ein_out = (
                    torch.einsum("uw,zui->zwi", w, x_groups[ins.i_in])
                    if self.layout == "mul_ir"
                    else torch.einsum("uw,ziu->ziw", w, x_groups[ins.i_in])
                )
            elif w.ndim == 3 and w.shape[0] == batch:
                ein_out = (
                    torch.einsum("zuw,zui->zwi", w, x_groups[ins.i_in])
                    if self.layout == "mul_ir"
                    else torch.einsum("zuw,ziu->ziw", w, x_groups[ins.i_in])
                )
            else:
                raise ValueError("weight must be flat or provide one flat row per input")
            out_by_group[ins.i_out].append(
                (ins.path_weight * ein_out).reshape(batch, mul_out * ir_out.dim)
            )

        out_parts: list[torch.Tensor] = []
        for i_out, (mul_out, ir_out) in enumerate(self.irreps_out.items):
            if mul_out == 0:
                continue
            tensors = out_by_group[i_out]
            if not tensors:
                out_parts.append(x.new_zeros(batch, mul_out * ir_out.dim))
            elif len(tensors) == 1:
                out_parts.append(tensors[0])
            else:
                summed = tensors[0]
                for tensor in tensors[1:]:
                    summed = summed + tensor
                out_parts.append(summed)
        out = torch.cat(out_parts, dim=-1) if len(out_parts) > 1 else out_parts[0]
        return out.reshape(*leading, self.irreps_out.dim)


class SpeciesEquivariantLinear(nn.Module):
    """Select one equivariant linear weight matrix per input species.

    Parameters
    ----------
    irreps_in : Irreps
        Representation of each input feature row.
    irreps_out : Irreps
        Representation of each output feature row.
    num_species : int
        Number of species-specific weight rows.
    layout : {``"mul_ir"``, ``"ir_mul"``}
        Feature layout used by the equivariant contraction.
    """

    def __init__(
        self,
        irreps_in: Irreps,
        irreps_out: Irreps,
        *,
        num_species: int,
        layout: Literal["mul_ir", "ir_mul"],
    ) -> None:
        """Initialize a compact species weight table and stateless contraction."""
        super().__init__()
        self.irreps_in = irreps_in
        self.irreps_out = irreps_out
        self.num_species = num_species
        self.linear = EquivariantLinear(irreps_in, irreps_out, layout=layout)
        self.linear.register_parameter("weight", None)
        self.linear_weight_numel = int(self.linear.weight_numel)
        self.output_scale = num_species**-0.5
        self.weight = nn.Parameter(torch.empty(num_species, self.linear_weight_numel))
        nn.init.normal_(self.weight)

    def forward(self, features: torch.Tensor, species_index: torch.Tensor) -> torch.Tensor:
        """Apply the equivariant map selected by each compact species index.

        Parameters
        ----------
        features : torch.Tensor
            Input features with shape ``(..., irreps_in.dim)``.
        species_index : torch.Tensor
            Compact species indices with shape matching the leading feature
            dimensions and values in ``[0, num_species)``.

        Returns
        -------
        torch.Tensor
            Output features with shape ``(..., irreps_out.dim)``.
        """
        if features.ndim < 1 or features.shape[-1] != self.irreps_in.dim:
            raise ValueError(
                f"features must end with the input irrep dimension {self.irreps_in.dim}"
            )
        if species_index.shape != features.shape[:-1]:
            raise ValueError("species_index must match the leading feature dimensions")

        flat_species_index = species_index.reshape(-1)
        selected_weight = torch.index_select(self.weight, 0, flat_species_index)
        return self.linear(features, weight=selected_weight) * self.output_scale


class SO3Linear(nn.Module):
    """Apply a learned channel map independently at every spherical degree.

    Inputs and outputs use ``[..., K, C]`` with degree-major real harmonic
    components. The optional shared bias is added to the degree-zero component
    only, preserving rotational equivariance.

    Parameters
    ----------
    in_features : int
        Number of input channels per harmonic component.
    out_features : int
        Number of output channels per harmonic component.
    lmax : int
        Maximum spherical degree; any non-negative degree is supported.
    bias : bool, default True
        Whether to add a shared bias to the degree-zero component.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        lmax: int,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__()
        validate_degrees(lmax)
        if in_features <= 0 or out_features <= 0:
            raise ValueError("feature widths must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.lmax = lmax
        self.weight = nn.Parameter(torch.empty(lmax + 1, out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        self.register_buffer("_degree_indices", degree_indices(lmax), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Use the source SO(3) linear layer's uniform initialization."""
        bound = 1.0 / math.sqrt(self.in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Transform the channel dimension independently at each degree.

        Parameters
        ----------
        features : torch.Tensor
            Harmonic features with shape ``(..., (lmax + 1)**2, in_features)``.

        Returns
        -------
        torch.Tensor
            Features with shape ``(..., (lmax + 1)**2, out_features)``.

        Raises
        ------
        ValueError
            If the harmonic or channel dimensions do not match this layer.
        """
        expected = (self.lmax + 1) ** 2
        if features.ndim < 2 or features.shape[-2:] != (expected, self.in_features):
            raise ValueError(f"features must end in ({expected}, {self.in_features})")
        component_weight = self.weight.index_select(0, self._degree_indices)
        output = torch.einsum("...ki,koi->...ko", features, component_weight)
        if self.bias is not None:
            output = torch.cat((output[..., :1, :] + self.bias, output[..., 1:, :]), dim=-2)
        return output
