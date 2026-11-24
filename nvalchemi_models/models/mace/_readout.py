# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Developed using MACE source as an implementation reference:
# https://github.com/ACEsuit/mace
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

# The marked readout blocks follow mace/modules/blocks.py in ACEsuit/mace
# (mace-torch 0.3.16), under MIT; authors Ilyes Batatia and Gregor Simm:
# https://github.com/ACEsuit/mace/blob/v0.3.16/mace/modules/blocks.py
# Changes in this implementation use local irreps, activation and cuEquivariance adapters and
# omit upstream multi-head selection. NVIDIA additions are Apache-2.0.
# See .licenses/Third_party_attr_source.txt, "MACE blocks and helpers".

"""Reusable scalar and equivariant atomwise readout actors."""

from __future__ import annotations

import torch
from torch import nn

from nvalchemi_models.nn._cueq.config import CueqConfig
from nvalchemi_models.nn._cueq.ops import make_equivariant_linear
from nvalchemi_models.nn._o3.irreps import Irreps
from nvalchemi_models.nn._o3.nonlinear import ScalarActivation

__all__ = (
    "LinearReadoutBlock",
    "NonLinearReadoutBlock",
)


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class LinearReadoutBlock(nn.Module):
    """Linearly map node features to scalar readout values.

    Parameters
    ----------
    irreps_in : Irreps
        Input feature representation.
    irrep_out : Irreps
        Output representation for the linear map.
    cueq_config : CueqConfig
        cuEquivariance layout and kernel settings for the layer.
    """

    def __init__(
        self,
        irreps_in: Irreps,
        irrep_out: Irreps,
        cueq_config: CueqConfig,
    ) -> None:
        """Initialize a linear readout from ``irreps_in`` to ``irrep_out``."""
        super().__init__()
        self.linear = make_equivariant_linear(
            irreps_in=irreps_in, irreps_out=irrep_out, cueq_config=cueq_config
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the readout.

        Parameters
        ----------
        x : torch.Tensor
            Node feature rows in the configured input representation.

        Returns
        -------
        torch.Tensor
            Node-wise linear readout values.
        """
        return self.linear(x)


# SPDX-SnippetEnd


# SPDX-SnippetBegin
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-SnippetCopyrightText: Copyright (c) 2022 ACEsuit/mace
# SPDX-SnippetCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
class NonLinearReadoutBlock(nn.Module):
    """Two-layer SiLU atomwise equivariant readout.

    Parameters
    ----------
    irreps_in : Irreps
        Input feature representation.
    mlp_irreps : Irreps
        Hidden feature representation between the two linear maps.
    gate_name : str or None
        Scalar gate activation name; ``None`` selects SiLU.
    irrep_out : Irreps
        Output representation for the second linear map.
    cueq_config : CueqConfig
        cuEquivariance layout and kernel settings for both linear maps.
    """

    def __init__(
        self,
        irreps_in: Irreps,
        mlp_irreps: Irreps,
        gate_name: str | None,
        irrep_out: Irreps,
        cueq_config: CueqConfig,
    ) -> None:
        """Initialize the two-layer readout with the supplied irreps and activation."""
        super().__init__()
        self.hidden_irreps = mlp_irreps
        self.linear_1 = make_equivariant_linear(
            irreps_in=irreps_in, irreps_out=mlp_irreps, cueq_config=cueq_config
        )
        self.non_linearity = ScalarActivation(
            mlp_irreps,
            acts=[_resolve_gate(gate_name)],
        )
        self.linear_2 = make_equivariant_linear(
            irreps_in=mlp_irreps, irreps_out=irrep_out, cueq_config=cueq_config
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply linear, activation, then linear.

        Parameters
        ----------
        x : torch.Tensor
            Node feature rows in the configured input representation.

        Returns
        -------
        torch.Tensor
            Node-wise output after the hidden activation and second linear map.
        """
        return self.linear_2(self.non_linearity(self.linear_1(x)))


# SPDX-SnippetEnd


def _resolve_gate(gate_name: str | None):
    if gate_name is None or gate_name == "silu":
        return torch.nn.functional.silu
    if gate_name == "sigmoid":
        return torch.nn.functional.sigmoid
    raise ValueError(f"unsupported gate: {gate_name}")
