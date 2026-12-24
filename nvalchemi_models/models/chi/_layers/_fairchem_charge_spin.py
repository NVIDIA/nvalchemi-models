# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT AND Apache-2.0

"""Atomic-number and charge / spin embedding helpers adapted from FairChem.

Origin: FairChem release ``fairchem_core-2.22.0``,
commit ``bb0a062a9a08d8b3ad3995aca5b9765e07804990``,
``src/fairchem/core/models/allscaip/modules/input_block.py::InputBlock``,
``src/fairchem/core/models/uma/nn/embedding.py::ChgSpinEmbedding`` and
``src/fairchem/core/models/escaip/utils/nn_utils.py::get_linear``.
Chi embeds charge and spin per atom on the packed ``(P, N)`` layout with the linear
``lin_emb`` form, bias-free linear layers, an RMSNorm after each embedding and the
``atom_mask``. The original FairChem portions remain MIT; NVIDIA modifications are licensed
under ``Apache-2.0``. The inherited MIT license is reproduced in
``.licenses/FairChem-MIT.txt``.

``ChiEmbedding`` (``_network.py``) builds and owns the modules under its own attribute names
(``atomic_embedding``, ``node_linear``, ``charge_embedding``, ``spin_embedding``,
``charge_spin_linear`` and their norms), in its own order; these helpers only build and run
them.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from nvalchemi_models.models.chi._layers.activations import activation


def init_atomic_embedding(atomic_embedding: nn.Embedding) -> None:
    """The atomic-number embedding's initialisation: uniform in [-0.001, 0.001]."""
    nn.init.uniform_(atomic_embedding.weight.data, -0.001, 0.001)


def linear_activation(in_features: int, out_features: int, hidden_act: str) -> nn.Sequential:
    """A bias-free linear layer followed by its activation (``node_linear``, ``charge_spin_linear``)."""
    return nn.Sequential(
        nn.Linear(in_features, out_features, bias=False),
        activation(hidden_act),
    )


def charge_spin_linear_embedding(hidden_size: int) -> nn.Linear:
    """The linear charge or spin embedding: one scalar per atom to ``hidden_size``."""
    return nn.Linear(in_features=1, out_features=hidden_size)


def charge_spin_embedding(
    owner: nn.Module,
    charge: torch.Tensor,
    spin: torch.Tensor,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """The per-atom charge / spin embedding ``(P, N, hidden)`` of ``owner`` (a ``ChiEmbedding``).

    Spin 0 (no spin given) is mapped to -100 before the linear embedding; the result is
    masked by ``atom_mask``.
    """
    # Charge/spin embeddings (already per-atom from preprocessing).
    charge = charge.unsqueeze(-1)  # (P, N, 1)
    charge_embedding = owner.charge_embedding(charge)  # (P, N, hidden)
    charge_embedding = owner.charge_norm(charge_embedding)

    spin = spin.unsqueeze(-1)  # (P, N, 1)
    spin = torch.where(spin == 0, torch.full_like(spin, -100.0), spin)
    spin_embedding = owner.spin_embedding(spin)  # (P, N, hidden)
    spin_embedding = owner.spin_norm(spin_embedding)

    charge_spin_embedding = owner.charge_spin_linear(
        torch.cat([charge_embedding, spin_embedding], dim=-1)
    )  # (P, N, hidden)
    charge_spin_embedding = owner.charge_spin_norm(charge_spin_embedding)

    return charge_spin_embedding * atom_mask.unsqueeze(-1)
