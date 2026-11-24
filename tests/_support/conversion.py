# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Tiny trusted source data for conversion contract checks."""

import torch

from nvalchemi_models.models.aimnet2 import AIMNet2Config, AIMNet2Model


def aimnet2_export_tensors() -> dict[str, torch.Tensor]:
    config = AIMNet2Config(
        variant="aimnet2-nse",
        atomic_numbers=(1,),
        element_table_size=3,
        cutoff=3.0,
        radial_start=0.5,
        radial_centers=(0.5,),
        radial_width=1.0,
        num_radial_basis=1,
        feature_channels=2,
        num_vector_combinations=1,
        interaction_mlp_hidden_channels=((3,), (3,)),
        aim_channels=2,
        readout_mlp_hidden_channels=(2,),
        short_range_coulomb_cutoff=2.0,
    )
    model = AIMNet2Model(config, device="cpu")
    centers = model.radial_embedding.basis.centers.detach().cpu().clone()
    width = model.radial_embedding.basis.width.detach().cpu().clone()
    cutoff = torch.tensor(config.cutoff, dtype=torch.float32)
    state = {
        "aev.rc_s": cutoff,
        "aev.eta_s": width,
        "aev.shifts_s": centers,
        "aev.rc_v": cutoff.clone(),
        "aev.eta_v": width.clone(),
        "aev.shifts_v": centers.clone(),
        "afv.weight": model.embedding.weight.detach().cpu().clone(),
        "conv_a.agh": model.atomic_projection.detach().cpu().clone(),
        "conv_q.agh": model.charge_projection.detach().cpu().clone(),
        "outputs.atomic_shift.shifts.weight": torch.zeros((config.element_table_size, 1)),
        "outputs.srcoulomb.rc": torch.tensor(config.short_range_coulomb_cutoff),
    }
    for index, interaction in enumerate(model.interactions):
        state.update(
            {
                f"mlps.{index}.{name}": value.detach().cpu().clone()
                for name, value in interaction.state_dict().items()
            }
        )
    state.update(
        {
            f"outputs.energy_mlp.mlp.{name}": value.detach().cpu().clone()
            for name, value in model.energy.state_dict().items()
        }
    )
    return state
