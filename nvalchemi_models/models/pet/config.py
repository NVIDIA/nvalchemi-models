# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated architecture configuration for native PET models.

Fields correspond to the model hyperparameters stored in published PET
checkpoints.
Options that are not implemented yet are rejected here rather than silently
ignored.
"""

from __future__ import annotations

__all__ = ("PETConfig",)

from typing import Literal, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

# The first probe in the adaptive cutoff grid, in Angstrom.
_GRID_MIN_PROBE_CUTOFF = 0.5


class PETConfig(BaseModel):
    """Frozen architecture configuration for PET.

    Parameters
    ----------
    atomic_numbers : tuple[int, ...]
        Required, sorted, unique, positive atomic numbers supported by the
        model. Their order defines the species index used by every embedding.
    self_atomic_energies : tuple[float, ...], optional
        Additive per-element reference energies in eV, in the same order as
        ``atomic_numbers``, stored as the composition model in PET
        checkpoints. The default is an empty tuple, which applies no
        reference shift.
    energy_scale : float, optional
        Dimensionless multiplier applied to the neural atomic energies before
        the reference shift, stored as the energy scaler in PET checkpoints.
        The default is ``1.0``.
    cutoff : float, optional
        Neighbor cutoff radius in Angstrom. The default is ``4.5``.
    cutoff_function : {"bump", "cosine"}, optional
        Smooth switching function applied over the last ``cutoff_width`` of the
        cutoff. The default is ``"bump"``.
    cutoff_width : float, optional
        Width in Angstrom of the switching region that ends at ``cutoff``. The
        default is ``0.5``.
    d_pet : int, optional
        Edge-token width used by the attention layers. The default is ``128``.
    d_node : int, optional
        Node-feature width. When it differs from ``d_pet``, each attention
        layer contracts and expands the central token. The default is ``256``.
    d_head : int, optional
        Hidden width of the node and edge readout heads. The default is ``128``.
    d_feedforward : int, optional
        Hidden width of the edge-token feed-forward block. The default is
        ``256``.
    num_heads : int, optional
        Number of attention heads. ``d_pet`` must be divisible by this value.
        The default is ``8``.
    num_attention_layers : int, optional
        Transformer layers inside each GNN layer. The default is ``2``.
    num_gnn_layers : int, optional
        Message-passing layers. The default is ``2``.
    normalization : {"rms_norm", "layer_norm"}, optional
        Normalization used inside the transformer layers. The default is
        ``"rms_norm"``.
    activation : {"swiglu", "silu"}, optional
        Feed-forward activation inside the transformer layers. The default is
        ``"swiglu"``.
    transformer_type : {"pre_ln", "post_ln"}, optional
        Transformer variant, which sets where each attention and
        feed-forward block applies normalization:
        - ``"pre_ln"``: to the block input, ``x + block(norm(x))``.
        - ``"post_ln"``: to the residual sum, ``norm(x + block(x))``.
        The default is ``"pre_ln"``.
    featurizer_type : {"feedforward", "residual"}, optional
        How GNN layers are combined and read out. Only ``"feedforward"`` is
        implemented. The default is ``"feedforward"``.
    attention_temperature : float, optional
        Divides the attention logits. The default is ``1.0``.
    num_neighbors_adaptive : float or None, optional
        Target smoothed neighbor count of adaptive per-atom cutoffs. Each atom
        gets its own cutoff, at most ``cutoff``, and an edge is kept when it
        lies within the mean cutoff of its two atoms. The default, ``None``,
        uses the fixed ``cutoff`` for every atom.
    adaptive_cutoff_method : {"solver", "grid"}, optional
        How adaptive cutoffs are chosen: by solving for the target count
        (``"solver"``), or by weighting a grid of probe cutoffs (``"grid"``,
        used by older checkpoints). The default is ``"solver"``.
    adaptive_cutoff_width : float, optional
        Width in Angstrom of the bump that smooths the neighbor count when
        choosing adaptive cutoffs. Edges are still switched off over
        ``cutoff_width``. The default is ``1.0``.

    Raises
    ------
    ValueError
        If the element vocabulary, reference energies, widths, or cutoff
        settings are inconsistent.
    NotImplementedError
        If an option that is not implemented yet is requested.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    atomic_numbers: tuple[int, ...]
    self_atomic_energies: tuple[float, ...] = ()
    energy_scale: PositiveFloat = 1.0
    cutoff: PositiveFloat = 4.5
    cutoff_function: Literal["bump", "cosine"] = "bump"
    cutoff_width: PositiveFloat = 0.5
    d_pet: PositiveInt = 128
    d_node: PositiveInt = 256
    d_head: PositiveInt = 128
    d_feedforward: PositiveInt = 256
    num_heads: PositiveInt = 8
    num_attention_layers: PositiveInt = 2
    num_gnn_layers: PositiveInt = 2
    normalization: Literal["rms_norm", "layer_norm"] = "rms_norm"
    activation: Literal["swiglu", "silu"] = "swiglu"
    transformer_type: Literal["pre_ln", "post_ln"] = "pre_ln"
    featurizer_type: Literal["feedforward", "residual"] = "feedforward"
    attention_temperature: PositiveFloat = 1.0
    num_neighbors_adaptive: PositiveFloat | None = None
    adaptive_cutoff_method: Literal["solver", "grid"] = "solver"
    adaptive_cutoff_width: PositiveFloat = Field(
        default=1.0, validation_alias=AliasChoices("adaptive_cutoff_width", "cutoff_width_adaptive")
    )

    @model_validator(mode="after")
    def _validate_architecture(self) -> Self:
        """Check cross-field consistency and reject unimplemented features."""
        numbers = self.atomic_numbers
        if not numbers:
            raise ValueError("atomic_numbers must be non-empty")
        if any(number <= 0 for number in numbers):
            raise ValueError("atomic_numbers must be positive")
        if list(numbers) != sorted(set(numbers)):
            raise ValueError("atomic_numbers must be sorted and unique")
        if self.self_atomic_energies and len(self.self_atomic_energies) != len(numbers):
            raise ValueError("self_atomic_energies must match atomic_numbers in length")
        if self.d_pet % self.num_heads != 0:
            raise ValueError("d_pet must be divisible by num_heads")
        if self.cutoff_width >= self.cutoff:
            raise ValueError("cutoff_width must be smaller than cutoff")
        if (
            self.num_neighbors_adaptive is not None
            and self.adaptive_cutoff_method == "grid"
            and self.cutoff <= _GRID_MIN_PROBE_CUTOFF
        ):
            raise ValueError(f"grid adaptive cutoffs require cutoff > {_GRID_MIN_PROBE_CUTOFF}")
        if self.featurizer_type != "feedforward":
            raise NotImplementedError("PET currently supports only featurizer_type='feedforward'")
        return self

    @property
    def num_species(self) -> int:
        """Number of supported elements, which sizes every species embedding."""
        return len(self.atomic_numbers)

    @property
    def head_dim(self) -> int:
        """Per-head attention width, ``d_pet // num_heads``."""
        return self.d_pet // self.num_heads
