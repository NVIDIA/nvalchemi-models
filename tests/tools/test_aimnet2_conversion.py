# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for AIMNetCentral source and native configuration vocabularies."""

from __future__ import annotations

import torch

from tools.conversion.aimnet2 import _config_from_release, _release_payload


def _release_state() -> dict[str, torch.Tensor]:
    centers = torch.tensor((0.5, 1.0), dtype=torch.float32)
    state = {
        "aev.shifts_s": centers,
        "aev.shifts_v": centers.clone(),
        "aev.rc_s": torch.tensor(4.5),
        "aev.rc_v": torch.tensor(4.5),
        "aev.eta_s": torch.tensor(0.2),
        "aev.eta_v": torch.tensor(0.2),
        "outputs.atomic_shift.shifts.weight": torch.arange(16, dtype=torch.float32).reshape(16, 1),
        "afv.weight": torch.zeros((16, 4)),
        "conv_a.agh": torch.zeros((2, 2, 1)),
        "conv_q.agh": torch.zeros((1, 2, 1)),
        "outputs.srcoulomb.rc": torch.tensor(2.0),
    }
    for index in range(2):
        for layer, (input_width, output_width) in enumerate(((2, 3), (3, 2))):
            prefix = f"mlps.{index}.{layer}"
            state[f"{prefix}.weight"] = torch.zeros((output_width, input_width))
            state[f"{prefix}.bias"] = torch.zeros(output_width)
    for layer, (input_width, output_width) in enumerate(((2, 4), (4, 1))):
        prefix = f"outputs.energy_mlp.mlp.{layer}"
        state[f"{prefix}.weight"] = torch.zeros((output_width, input_width))
        state[f"{prefix}.bias"] = torch.zeros(output_width)
    return state


def test_release_source_metadata_maps_to_native_configuration_names() -> None:
    source_metadata = {
        "family": "aimnet2",
        "config": {
            "coulomb_sr_envelope": "cosine",
            "implemented_species": [1, 8],
        },
    }
    payload = _release_payload(source_metadata, _release_state())
    config = _config_from_release(payload)
    serialized = config.model_dump(mode="json")

    assert payload["implemented_species"] == [1, 8]
    assert payload["coulomb_sr_envelope"] == "cosine"
    assert "self_atomic_energies" not in payload
    assert config.self_atomic_energies == (1.0, 8.0)
    assert config.num_radial_basis == 2
    assert config.interaction_mlp_hidden_channels == ((3,), (3,))
    assert config.readout_mlp_hidden_channels == (4,)
    assert config.element_table_size == 16
    assert {
        "self_atomic_energies",
        "num_radial_basis",
        "interaction_mlp_hidden_channels",
        "readout_mlp_hidden_channels",
        "element_table_size",
    } <= serialized.keys()
    assert (
        not {
            "atomic_energy_shifts",
            "num_radial",
            "interaction_hidden",
            "readout_hidden",
            "num_types",
        }
        & serialized.keys()
    )
