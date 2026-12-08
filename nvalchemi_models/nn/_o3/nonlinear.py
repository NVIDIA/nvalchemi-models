# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The marked scalar-activation and variance-preserving MLP portions follow
# e3nn 0.4.4, e3nn/nn/_activation.py and e3nn/nn/_fc.py, under MIT:
# https://github.com/e3nn/e3nn/tree/0.4.4/e3nn/nn
# Changes in this implementation split parity detection into a helper, use local irreps and
# activation normalization, and store the MLP in a local module.
# NVIDIA additions are Apache-2.0. See .licenses/Third_party_attr_source.txt,
# "e3nn activations and MLP".
# The separately marked normalization cache and GatedEquivariantBlock follow
# MACE 0.3.16, mace/modules/gate.py (an upstream e3nn Gate replacement), under MIT:
# https://github.com/ACEsuit/mace/blob/v0.3.16/mace/modules/gate.py
# Changes in this implementation add a SiLU shortcut and per-group scalar activations and use
# this implementation's representation order. See "MACE blocks and helpers" in that notice.

"""Scalar/gated equivariant activations and a variance-preserving MLP.

This module provides non-linear building blocks for equivariant readouts and
interactions:

- :class:`ScalarActivation` applies activations to scalar (``0e``) irreps only,
  tracking the resulting parity.
- :class:`GatedEquivariantBlock` gates higher-``l`` irreps by learned scalar
  gates so equivariance is preserved.
- :class:`FullyConnectedNet` is a variance-preserving (``normalize2mom``) MLP.

Activations are rescaled by their ``normalize2mom`` constant so that, for unit-
variance inputs, outputs also have unit second moment.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from nvalchemi_models.nn._o3.irreps import Irrep, Irreps
from nvalchemi_models.nn._spherical_layout import degree_indices, validate_degrees

__all__ = (
    "ScalarActivation",
    "GatedEquivariantBlock",
    "FullyConnectedNet",
    "SO3Gate",
    "SO3RMSNorm",
)


ActFn = Callable[[torch.Tensor], torch.Tensor]
"""Type alias for an activation function ``Tensor -> Tensor``."""
MaybeActFn = Callable[[torch.Tensor], torch.Tensor] | None
"""Type alias for an optional activation function (``None`` means identity)."""

_SILU_NORMALIZE2MOM: float = 1.6791767923989418
"""``normalize2mom`` rescaling constant for SiLU.

This is the second-moment normalization factor such that ``silu(x) * cst`` has
unit variance for ``x ~ N(0, 1)``. The value is a fixed numerical constant.
"""

_NORM_CACHE: dict[int, float] = {}


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Euclidean neural networks (e3nn) Copyright (c) 2020, The Regents of the University of California, through Lawrence Berkeley National Laboratory (subject to receipt of any required approvals from the U.S. Dept. of Energy), Ecole Polytechnique Federale de Lausanne (EPFL), Free University of Berlin and Kostiantyn Lapchevskyi. All rights reserved.
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
def _parity_of_activation(act: ActFn) -> int:
    """Estimate activation parity by comparing values at paired inputs.

    Parameters
    ----------
    act : ActFn
        Activation function evaluated at a fixed set of positive and negative
        scalar values.

    Returns
    -------
    int
        ``1`` when the sampled outputs are even, ``-1`` when they are odd, or
        ``0`` when neither relation matches the tolerance.
    """
    x = torch.linspace(0, 10, 256)
    a1, a2 = act(x), act(-x)
    if (a1 - a2).abs().max() < 1e-5:
        return 1
    if (a1 + a2).abs().max() < 1e-5:
        return -1
    return 0


# SPDX-SnippetEnd


def _normalize_act(act: ActFn) -> ActFn:
    """Wrap SiLU with its ``normalize2mom`` rescaling.

    Parameters
    ----------
    act : ActFn
        Activation to normalize. Only ``torch.nn.functional.silu`` is supported.

    Returns
    -------
    ActFn
        SiLU multiplied by its stored second-moment normalization constant.

    Raises
    ------
    ValueError
        If ``act`` is not the supported SiLU function.
    """
    if act is torch.nn.functional.silu:
        cst = _SILU_NORMALIZE2MOM

        def normalized(x: torch.Tensor) -> torch.Tensor:
            return act(x) * cst

        return normalized
    raise ValueError(f"unsupported activation: {act!r}")


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Euclidean neural networks (e3nn) Copyright (c) 2020, The Regents of the University of California, through Lawrence Berkeley National Laboratory (subject to receipt of any required approvals from the U.S. Dept. of Energy), Ecole Polytechnique Federale de Lausanne (EPFL), Free University of Berlin and Kostiantyn Lapchevskyi. All rights reserved.
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class ScalarActivation(nn.Module):
    """Apply per-group activations to scalar irreps, preserving equivariance.

    For each irreps entry an optional activation is applied. Activations may only
    be applied to scalar (``ell == 0``) irreps; the output parity is updated from
    the activation's parity. Entries with ``act=None`` pass through unchanged.

    Parameters
    ----------
    irreps_in : Irreps
        Input irreps; one activation is paired with each entry.
    acts : sequence of (callable or None)
        Per-entry activations. Must have the same length as ``irreps_in``.

    Raises
    ------
    ValueError
        If the number of activations differs from the number of irreps entries,
        if an activation is applied to a non-scalar irrep, or if parity is
        violated.

    """

    def __init__(self, irreps_in: Irreps, acts: Sequence[MaybeActFn]) -> None:
        """Initialize one optional activation for each input irrep entry."""
        super().__init__()
        if len(irreps_in) != len(acts):
            raise ValueError(f"irreps/acts length mismatch: {irreps_in!s}, {acts!r}")
        normalized_acts = [_normalize_act(act) if act is not None else None for act in acts]
        irreps_out_items: list[tuple[int, Irrep]] = []
        for (mul, ir_in), act in zip(irreps_in.items, normalized_acts, strict=True):
            if act is not None:
                if ir_in.ell != 0:
                    raise ValueError(
                        "Activation: cannot apply an activation function to a non-scalar input."
                    )
                p_act = _parity_of_activation(act)
                p_out = p_act if ir_in.p == -1 else ir_in.p
                if p_out == 0:
                    raise ValueError(
                        "Activation: the parity is violated! The input scalar is odd but the "
                        "activation is neither even nor odd."
                    )
                irreps_out_items.append((mul, Irrep(ell=0, p=p_out)))
            else:
                irreps_out_items.append((mul, ir_in))
        self.irreps_in = irreps_in
        self.irreps_out = Irreps(irreps_out_items)
        self._acts = normalized_acts

    def forward(self, features: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Apply the per-group activations along ``dim``.

        Parameters
        ----------
        features : torch.Tensor
            Feature tensor whose ``dim`` axis matches ``irreps_in.dim``.
        dim : int, default -1
            Axis along which the irreps are laid out.

        Returns
        -------
        torch.Tensor
            Activated features with the same shape as ``features``.

        """
        output: list[torch.Tensor] = []
        index = 0
        for (mul, ir), act in zip(self.irreps_in.items, self._acts, strict=True):
            width = mul if act is not None else mul * ir.dim
            chunk = features.narrow(dim, index, width)
            output.append(act(chunk) if act is not None else chunk)
            index += mul * ir.dim
        if len(output) > 1:
            return torch.cat(output, dim=dim)
        if len(output) == 1:
            return output[0]
        return torch.zeros_like(features)


# SPDX-SnippetEnd


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
def _normalize2mom_cst(fn: Callable[[torch.Tensor], torch.Tensor]) -> float:
    """Return the constant ``c`` such that ``c * fn`` has unit second moment.

    For a standard-normal input ``z``, returns ``E[fn(z)**2] ** -0.5`` so that
    ``c * fn(z)`` has unit second moment. The ``silu`` value is taken from a
    committed constant; other functions are estimated once via Monte Carlo and
    cached by function identity.

    Parameters
    ----------
    fn : callable
        The activation function.

    Returns
    -------
    float
        The normalization constant.

    """
    if fn is torch.nn.functional.silu:
        return _SILU_NORMALIZE2MOM
    key = id(fn)
    cached = _NORM_CACHE.get(key)
    if cached is not None:
        return cached
    gen = torch.Generator(device="cpu").manual_seed(0)
    z = torch.randn(1_000_000, generator=gen, dtype=torch.float64)
    second_moment = fn(z).pow(2).mean()
    result = second_moment.pow(-0.5).item()
    _NORM_CACHE[key] = result
    return result


# SPDX-SnippetEnd


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class GatedEquivariantBlock(nn.Module):
    """Gated non-linearity that preserves O3 equivariance.

    Scalars are passed through scalar activations directly, while each higher-``l``
    ("gated") irrep is multiplied by a learned scalar gate (after a gate
    activation). Multiplying an equivariant feature by a scalar keeps it
    equivariant, so non-linearity is introduced without breaking symmetry. Inputs
    are expected as the sorted/simplified direct sum
    ``irreps_scalars + irreps_gates + irreps_gated``.

    Parameters
    ----------
    irreps_scalars : Irreps
        Scalar irreps passed through ``act_scalars``.
    act_scalars : sequence of (callable or None)
        Activations for the scalar irreps.
    irreps_gates : Irreps
        Scalar irreps used as gates (one gate channel per gated multiplicity).
    act_gates : sequence of (callable or None)
        Activations applied to the gates.
    irreps_gated : Irreps
        Higher-``l`` irreps to be gated.
    layout : {"mul_ir", "ir_mul"}, default "mul_ir"
        Memory layout of the gated irreps.

    Raises
    ------
    ValueError
        If ``layout`` is not one of the supported values.

    """

    def __init__(
        self,
        irreps_scalars: Irreps,
        act_scalars: Sequence[Callable[[torch.Tensor], torch.Tensor] | None],
        irreps_gates: Irreps,
        act_gates: Sequence[Callable[[torch.Tensor], torch.Tensor] | None],
        irreps_gated: Irreps,
        layout: str = "mul_ir",
    ) -> None:
        """Initialize scalar, gate, and gated irreps in the requested layout."""
        super().__init__()
        if layout not in ("mul_ir", "ir_mul"):
            raise ValueError(f"layout must be 'mul_ir' or 'ir_mul', got '{layout}'")
        self._layout_is_ir_mul = layout == "ir_mul"
        irreps_in_ordered = irreps_scalars + irreps_gates + irreps_gated
        self._irreps_in = irreps_in_ordered.simplify()
        self._irreps_out = (
            self._compute_scalar_output_irreps(irreps_scalars, act_scalars) + irreps_gated
        )
        self.irreps_scalars = irreps_scalars
        self.irreps_gates = irreps_gates
        self.irreps_gated = irreps_gated
        n_scalar_groups = len(irreps_scalars)
        n_gate_groups = len(irreps_gates)
        scalar_sorted_indices: list[int] = []
        gate_sorted_indices: list[int] = []
        gated_sorted_indices: list[int] = []
        for sorted_idx in range(len(irreps_in_ordered)):
            orig = sorted_idx
            if orig < n_scalar_groups:
                scalar_sorted_indices.append(sorted_idx)
            elif orig < n_scalar_groups + n_gate_groups:
                gate_sorted_indices.append(sorted_idx)
            else:
                gated_sorted_indices.append(sorted_idx)
        group_offsets: list[int] = []
        offset = 0
        for mul, ir in irreps_in_ordered.items:
            group_offsets.append(offset)
            offset += mul * ir.dim
        self._s_start = group_offsets[scalar_sorted_indices[0]] if scalar_sorted_indices else 0
        self._s_len = sum(
            irreps_in_ordered[i][0] * irreps_in_ordered[i][1].dim for i in scalar_sorted_indices
        )
        self._g_start = group_offsets[gate_sorted_indices[0]] if gate_sorted_indices else 0
        self._g_len = sum(
            irreps_in_ordered[i][0] * irreps_in_ordered[i][1].dim for i in gate_sorted_indices
        )
        gate_offset_by_gated_orig: list[int] = []
        cum = 0
        for mul, _ in irreps_gated.items:
            gate_offset_by_gated_orig.append(cum)
            cum += mul
        gated_info: list[tuple[int, int, int, int, int]] = []
        for si in gated_sorted_indices:
            mul, ir = irreps_in_ordered.items[si]
            gated_orig_idx = si - n_scalar_groups - n_gate_groups
            gated_info.append(
                (
                    group_offsets[si],
                    mul * ir.dim,
                    ir.dim,
                    mul,
                    gate_offset_by_gated_orig[gated_orig_idx],
                )
            )
        self._gated_info = gated_info
        if len(act_scalars) == 1 and len(irreps_scalars) > 1:
            act_scalars = list(act_scalars) * len(irreps_scalars)
        if len(act_gates) == 1 and len(irreps_gates) > 1:
            act_gates = list(act_gates) * len(irreps_gates)
        self._scalar_info = [
            (
                group_offsets[index],
                irreps_in_ordered.items[index][0],
                act,
                _normalize2mom_cst(act) if act is not None else 1.0,
            )
            for index, act in zip(scalar_sorted_indices, act_scalars, strict=True)
        ]
        self._act_gate = act_gates[0] if act_gates and act_gates[0] is not None else None
        self._gate_cst = _normalize2mom_cst(self._act_gate) if self._act_gate else 1.0

    @staticmethod
    def _compute_scalar_output_irreps(
        irreps_scalars: Irreps, act_scalars: Sequence[Callable[[torch.Tensor], torch.Tensor] | None]
    ) -> Irreps:
        """Compute scalar output irreps and update activation parity.

        Parameters
        ----------
        irreps_scalars : Irreps
            Scalar input representation entries.
        act_scalars : sequence of callable or None
            Per-entry activations. A single activation is repeated across all
            entries when multiple scalar entries are supplied.

        Returns
        -------
        Irreps
            Output scalar irreps with parity updated according to each
            activation; entries with no activation retain their input parity.
        """
        if len(act_scalars) == 1 and len(irreps_scalars) > 1:
            act_scalars = list(act_scalars) * len(irreps_scalars)
        out: list[tuple[int, Irrep]] = []
        for (mul, ir_in), act in zip(irreps_scalars.items, act_scalars, strict=True):
            if act is not None:
                p_act = _parity_of_activation(act)
                p_out = p_act if ir_in.p == -1 else ir_in.p
                out.append((mul, Irrep(ell=0, p=p_out)))
            else:
                out.append((mul, ir_in))
        return Irreps(out)

    @property
    def irreps_in(self) -> Irreps:
        """Sorted, simplified input irreps (scalars + gates + gated)."""
        return self._irreps_in

    @property
    def irreps_out(self) -> Irreps:
        """Output irreps (activated scalars + gated irreps)."""
        return self._irreps_out

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Apply scalar activations and gate the higher-``l`` irreps.

        Parameters
        ----------
        features : torch.Tensor
            Input of shape ``(..., irreps_in.dim)``.

        Returns
        -------
        torch.Tensor
            Output of shape ``(..., irreps_out.dim)``.

        """
        scalar_parts = []
        for scalar_start, scalar_len, scalar_act, scalar_cst in self._scalar_info:
            scalars = features.narrow(-1, scalar_start, scalar_len)
            if scalar_act is not None:
                scalars = scalar_act(scalars) * scalar_cst
            scalar_parts.append(scalars)
        scalars = torch.cat(scalar_parts, dim=-1)
        if not self._gated_info:
            return scalars
        gates = features.narrow(-1, self._g_start, self._g_len)
        if self._act_gate is not None:
            gates = self._act_gate(gates) * self._gate_cst
        gated_parts: list[torch.Tensor] = []
        for gd_start, gd_len, ir_dim, mul, g_off in self._gated_info:
            gated_chunk = features.narrow(-1, gd_start, gd_len)
            gate_chunk = gates.narrow(-1, g_off, mul)
            batch_shape = features.shape[:-1]
            if self._layout_is_ir_mul:
                gated_3d = gated_chunk.reshape(*batch_shape, ir_dim, mul)
                result = (gated_3d * gate_chunk.unsqueeze(-2)).reshape(*batch_shape, ir_dim * mul)
            else:
                gated_3d = gated_chunk.reshape(*batch_shape, mul, ir_dim)
                result = (gated_3d * gate_chunk.unsqueeze(-1)).reshape(*batch_shape, mul * ir_dim)
            gated_parts.append(result)
        return torch.cat([scalars, *gated_parts], dim=-1)


# SPDX-SnippetEnd


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Euclidean neural networks (e3nn) Copyright (c) 2020, The Regents of the University of California, through Lawrence Berkeley National Laboratory (subject to receipt of any required approvals from the U.S. Dept. of Energy), Ecole Polytechnique Federale de Lausanne (EPFL), Free University of Berlin and Kostiantyn Lapchevskyi. All rights reserved.
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class _Layer(nn.Module):
    """One variance-preserving linear layer of :class:`FullyConnectedNet`.

    Weights are stored unit-normal and rescaled at forward time by the fan-in and
    the input/output variances through second-moment normalization.

    Parameters
    ----------
    h_in, h_out : int
        Input and output widths.
    act : callable or None
        Optional (already normalized) activation.
    var_in, var_out : float
        Target input and output variances used for the weight scaling.

    """

    def __init__(
        self,
        h_in: int,
        h_out: int,
        act: Callable[[torch.Tensor], torch.Tensor] | None,
        var_in: float,
        var_out: float,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(h_in, h_out))
        nn.init.normal_(self.weight)
        self.act = act
        self.h_in = h_in
        self.h_out = h_out
        self.var_in = var_in
        self.var_out = var_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the variance-scaled linear map and optional activation.

        Parameters
        ----------
        x : torch.Tensor
            Input features with shape ``(..., h_in)``.

        Returns
        -------
        torch.Tensor
            Output features with shape ``(..., h_out)`` after the configured
            variance scaling and activation.
        """
        if self.act is not None:
            w = self.weight / (self.h_in * self.var_in) ** 0.5
            x = x @ w
            x = self.act(x)
            x = x * self.var_out**0.5
        else:
            w = self.weight / (self.h_in * self.var_in / self.var_out) ** 0.5
            x = x @ w
        return x


# SPDX-SnippetEnd


def _normalize_activation(
    act: Callable[[torch.Tensor], torch.Tensor] | None,
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Wrap ``act`` with its ``normalize2mom`` constant; pass ``None`` through.

    Only ``torch.nn.functional.silu`` is supported.

    Parameters
    ----------
    act : callable or None
        Activation to normalize, or ``None`` to leave the layer linear.

    Returns
    -------
    callable or None
        The supported normalized SiLU activation, or ``None``.

    Raises
    ------
    ValueError
        If ``act`` is neither ``None`` nor the supported SiLU function.
    """
    if act is None:
        return None
    if act is torch.nn.functional.silu:
        cst = _SILU_NORMALIZE2MOM

        def normalized(x: torch.Tensor) -> torch.Tensor:
            return act(x) * cst

        return normalized
    raise ValueError(f"unsupported activation for FullyConnectedNet: {act!r}")


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Euclidean neural networks (e3nn) Copyright (c) 2020, The Regents of the University of California, through Lawrence Berkeley National Laboratory (subject to receipt of any required approvals from the U.S. Dept. of Energy), Ecole Polytechnique Federale de Lausanne (EPFL), Free University of Berlin and Kostiantyn Lapchevskyi. All rights reserved.
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class FullyConnectedNet(nn.Module):
    """Variance-preserving MLP for radial and equivariant weight networks.

    A stack of :class:`_Layer` modules with the given activation between hidden
    layers. By default the final layer has no activation (``out_act=False``). This
    is suitable for producing tensor-product weights in equivariant interactions.

    Parameters
    ----------
    hs : list of int
        Layer widths ``[in, hidden_1, ..., out]``.
    act : callable or None, optional
        Activation between layers (only ``silu`` is supported).
    variance_in, variance_out : float, default 1.0
        Target variances of the network input and output.
    out_act : bool, default False
        Whether to apply the activation after the final layer.

    """

    def __init__(
        self,
        hs: list[int],
        act: Callable[[torch.Tensor], torch.Tensor] | None = None,
        *,
        variance_in: float = 1.0,
        variance_out: float = 1.0,
        out_act: bool = False,
    ) -> None:
        """Initialize a variance-preserving MLP from the supplied layer widths."""
        super().__init__()
        self.hs = list(hs)
        normalized_act = _normalize_activation(act)
        var_in = variance_in
        for i, (h1, h2) in enumerate(zip(self.hs, self.hs[1:], strict=False)):
            if i == len(self.hs) - 2:
                var_out = variance_out
                layer_act = normalized_act if out_act else None
            else:
                var_out = 1.0
                layer_act = normalized_act
            layer = _Layer(h1, h2, layer_act, var_in, var_out)
            setattr(self, f"layer{i}", layer)
            var_in = var_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the MLP across the final feature dimension.

        Parameters
        ----------
        x : torch.Tensor
            Input features with shape ``(..., hs[0])``.

        Returns
        -------
        torch.Tensor
            Output features with shape ``(..., hs[-1])``.
        """
        for i in range(len(self.hs) - 1):
            x = getattr(self, f"layer{i}")(x)
        return x


# SPDX-SnippetEnd


class SO3Gate(nn.Module):
    """Apply scalar SiLU and degree-specific sigmoid gates to spherical data.

    ``gating_scalars`` has shape ``[..., lmax*num_channels]`` and is reshaped
    into one gate vector for each degree ``1..lmax``. ``input_tensors`` and
    the result have shape ``[..., K, num_channels]``, where
    ``K=sum(2*min(l,mmax)+1 for l in 0..lmax)``. The degree-zero channels use
    SiLU directly. Higher-degree channels are multiplied by their degree's
    sigmoid gates.

    With ``m_prime=False``, coefficient blocks are degree-major, retaining
    ``m=-min(l,mmax),...,min(l,mmax)`` within each degree. With
    ``m_prime=True``, coefficients are M-major: all ``m=0`` components come
    first; for each positive ``m``, real ``+m`` components across degrees are
    followed by imaginary ``-m`` components. Both layouts reuse the same
    degree-specific gate for every retained component of that degree.
    Leading batch dimensions must match between the gates and input.

    Parameters
    ----------
    lmax : int
        Maximum spherical degree; any non-negative degree is supported.
    mmax : int
        Maximum retained absolute order, constrained to ``0 <= mmax <= lmax``.
    num_channels : int
        Number of channels in each spherical component.
    m_prime : bool, default False
        Whether input coefficients use M-major order instead of degree-major
        blocks.
    """

    def __init__(
        self,
        lmax: int,
        mmax: int,
        num_channels: int,
        m_prime: bool = False,
    ) -> None:
        super().__init__()
        validate_degrees(lmax, mmax)
        if num_channels <= 0:
            raise ValueError("num_channels must be positive")
        self.lmax = lmax
        self.mmax = mmax
        self.num_channels = num_channels
        self.m_prime = m_prime

        gate_indices: list[int] = []
        if m_prime:
            gate_indices.extend(range(lmax))
            for order in range(1, mmax + 1):
                by_degree = list(range(order - 1, lmax))
                gate_indices.extend(by_degree)
                gate_indices.extend(by_degree)
        else:
            for degree in range(1, lmax + 1):
                gate_indices.extend([degree - 1] * (2 * min(degree, mmax) + 1))
        self.register_buffer(
            "_gate_indices", torch.tensor(gate_indices, dtype=torch.int32), persistent=False
        )

    def forward(
        self,
        gating_scalars: torch.Tensor,
        input_tensors: torch.Tensor,
    ) -> torch.Tensor:
        """Apply SiLU to scalar channels and gates above degree zero.

        Parameters
        ----------
        gating_scalars : torch.Tensor
            Gate values with shape ``(..., lmax * num_channels)``.
        input_tensors : torch.Tensor
            Spherical features with shape ``(..., K, num_channels)``, where
            ``K = sum(2 * min(l, mmax) + 1 for l in 0..lmax)``.

        Returns
        -------
        torch.Tensor
            Gated spherical features with the same shape as ``input_tensors``.

        Raises
        ------
        ValueError
            If coefficient dimensions or leading batch dimensions do not match
            the layer configuration.
        """
        expected_gates = self.lmax * self.num_channels
        if gating_scalars.shape[-1] != expected_gates:
            raise ValueError(f"gating_scalars must end in {expected_gates} values")
        expected_components = sum(2 * min(degree, self.mmax) + 1 for degree in range(self.lmax + 1))
        if input_tensors.ndim < 2 or input_tensors.shape[-2:] != (
            expected_components,
            self.num_channels,
        ):
            raise ValueError(
                f"input_tensors must end in ({expected_components}, {self.num_channels})"
            )
        if gating_scalars.shape[:-1] != input_tensors.shape[:-2]:
            raise ValueError("gating_scalars and input_tensors leading shapes must match")

        gates = gating_scalars.reshape(
            *gating_scalars.shape[:-1], self.lmax, self.num_channels
        ).sigmoid()
        gates = gates.index_select(-2, self._gate_indices)
        scalar = F.silu(input_tensors[..., :1, :])
        higher = input_tensors[..., 1:, :] * gates
        return torch.cat((scalar, higher), dim=-2)


class SO3RMSNorm(nn.Module):
    """Normalize spherical-harmonic features with degree-balanced RMS scale.

    The implemented normalization matches UMA's component RMS rule: optionally
    center l=0 over channels, average each degree's squared components with
    weight ``1 / ((2*l+1)*(lmax+1))``, average over channels, and apply
    ``rsqrt(mean_square + eps)``. Affine scale is degree-specific and affine
    bias is restricted to l=0.

    Parameters
    ----------
    lmax : int
        Maximum spherical degree; any non-negative degree is supported.
    num_channels : int
        Number of channels in each harmonic component.
    eps : float, default 1e-5
        Positive stabilizer added to the degree-balanced mean square.
    affine : bool, default True
        Whether to apply learned degree-specific scales and an optional scalar
        bias.
    centering : bool, default True
        Whether to subtract the degree-zero channel mean before normalization.
        When affine, this also enables the learned scalar bias.
    """

    def __init__(
        self,
        lmax: int,
        num_channels: int,
        eps: float = 1e-5,
        affine: bool = True,
        centering: bool = True,
    ) -> None:
        super().__init__()
        validate_degrees(lmax)
        if num_channels <= 0:
            raise ValueError("num_channels must be positive")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.lmax = lmax
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.centering = centering
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(lmax + 1, num_channels))
            if centering:
                self.affine_bias = nn.Parameter(torch.zeros(num_channels))
            else:
                self.register_parameter("affine_bias", None)
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)

        degree_index = degree_indices(lmax)
        balance = torch.tensor(
            [[1.0 / ((2 * degree + 1) * (lmax + 1))] for degree in range(lmax + 1)],
            dtype=torch.float32,
        ).index_select(0, degree_index)
        self.register_buffer("_degree_indices", degree_index, persistent=False)
        self.register_buffer("_balance_weights", balance, persistent=False)

    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def forward(self, features: torch.Tensor, *, inverse_power: bool = False) -> torch.Tensor:
        """Normalize spherical features with degree-balanced RMS scale.

        Parameters
        ----------
        features : torch.Tensor
            Spherical features with shape ``(..., (lmax + 1)**2, num_channels)``.
        inverse_power : bool, default False
            Use a power of -0.5 for the inverse root, matching FastF32 UMA.

        Returns
        -------
        torch.Tensor
            Normalized features with the same shape as ``features``.

        Raises
        ------
        ValueError
            If harmonic or channel dimensions do not match this layer.
        """
        expected = (self.lmax + 1) ** 2
        if features.ndim < 2 or features.shape[-2:] != (expected, self.num_channels):
            raise ValueError(f"features must end in ({expected}, {self.num_channels})")

        centered = features
        if self.centering:
            centered = torch.cat(
                (
                    features[..., :1, :] - features[..., :1, :].mean(dim=-1, keepdim=True),
                    features[..., 1:, :],
                ),
                dim=-2,
            )
        balance = self._balance_weights.to(dtype=features.dtype)
        mean_square = torch.einsum("...kc,kq->...qc", centered.square(), balance)
        mean_square = mean_square.mean(dim=-1, keepdim=True)
        moment = mean_square + self.eps
        scale = moment.pow(-0.5) if inverse_power else torch.rsqrt(moment)
        if self.affine:
            degree_weight = self.affine_weight.index_select(0, self._degree_indices)
            scale = scale * degree_weight
        output = centered * scale
        if self.affine_bias is not None:
            output = torch.cat((output[..., :1, :] + self.affine_bias, output[..., 1:, :]), dim=-2)
        return output
