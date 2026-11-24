# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Equivariant layers for flat irreps and dense real SO(3) features.

Flat layers use an ``Irreps``-ordered final feature axis. ``SO3*`` layers use
``[..., (lmax + 1) ** 2, channels]`` in degree-major real-harmonic order.
``FullyConnectedNet`` is the e3nn-compatible weight network used by tensor
products and remains the exception to the layer-type naming rule.
"""

from nvalchemi_models.nn._o3.irreps import Irrep, Irreps, spherical_harmonics_irreps
from nvalchemi_models.nn._o3.linear import EquivariantLinear, SO3Linear, SpeciesEquivariantLinear
from nvalchemi_models.nn._o3.nonlinear import (
    FullyConnectedNet,
    GatedEquivariantBlock,
    ScalarActivation,
    SO3Gate,
    SO3RMSNorm,
)
from nvalchemi_models.nn._o3.rotation import SO3WignerRotation

__all__ = (
    "EquivariantLinear",
    "FullyConnectedNet",
    "GatedEquivariantBlock",
    "Irrep",
    "Irreps",
    "ScalarActivation",
    "SO3Gate",
    "SO3Linear",
    "SO3RMSNorm",
    "SO3WignerRotation",
    "SpeciesEquivariantLinear",
    "spherical_harmonics_irreps",
)
