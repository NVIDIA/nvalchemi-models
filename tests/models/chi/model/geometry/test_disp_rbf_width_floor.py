# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``disp_rbf_width_floor``: the embedding's Gaussian RBF width floor."""

from __future__ import annotations

import math

import pytest
import torch

from nvalchemi_models.models.chi._geometry.disp_basis import (
    GaussianRBF,
    _group_floors,
)
from nvalchemi_models.models.chi._settings import ChiSettings

CUTOFF, NUM_BASIS = 4.8, 128  # the v3 group-0 grid: spacing 0.0378 A
SPACING = CUTOFF / (NUM_BASIS - 1)


def _td_occupancy(rbf: GaussianRBF, d: float, r0: float) -> torch.Tensor:
    """``(M,)`` l=0 occupancy sum_j G_k(|r_j - d e_x|) of the centre atom of a tetrahedral cluster, the centre displaced by ``d`` along x."""
    u = torch.tensor(
        [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
        dtype=torch.float64,
    ) / math.sqrt(3.0)
    disp = r0 * u - torch.tensor([d, 0.0, 0.0], dtype=torch.float64)
    return rbf(disp.norm(dim=-1)).sum(0)


def test_default_widths_are_unchanged() -> None:
    rbf = GaussianRBF(NUM_BASIS, CUTOFF)
    assert torch.allclose(rbf.widths(), torch.full((NUM_BASIS,), SPACING), rtol=1e-6)


def test_config_floor_beats_the_checkpoint_buffer() -> None:
    rbf = GaussianRBF(NUM_BASIS, CUTOFF, width_floor=0.1)
    with torch.no_grad():
        rbf.log_width.fill_(math.log(SPACING))  # what a loaded v3 checkpoint carries
    assert torch.all(rbf.widths() >= 0.1 - 1e-9)
    wide = GaussianRBF(
        NUM_BASIS, 24.0, width_floor=0.1
    )  # a group already wider than the floor keeps its width
    assert torch.allclose(
        wide.widths(), torch.full((NUM_BASIS,), 24.0 / (NUM_BASIS - 1)), rtol=1e-6
    )


@pytest.mark.parametrize("r0", [2.30, 2.35, 2.40, 2.45])
def test_td_occupancy_is_flat_at_the_displacement_scale(r0: float) -> None:
    """At d = 0.03 A the trained width moves the occupancy of a Td site by >= 3x what the 0.1 A floor does (measured ratios 4.8-9 across r0 2.30-2.45) (max over the basis)."""
    narrow, floored = (
        GaussianRBF(NUM_BASIS, CUTOFF).double(),
        GaussianRBF(NUM_BASIS, CUTOFF, width_floor=0.1).double(),
    )
    d = 0.03
    dn = (_td_occupancy(narrow, d, r0) - _td_occupancy(narrow, 0.0, r0)).abs().max()
    df = (_td_occupancy(floored, d, r0) - _td_occupancy(floored, 0.0, r0)).abs().max()
    assert dn > 3.0 * df, (float(dn), float(df))


def test_floor_spec_forms_and_config_roundtrip() -> None:
    assert _group_floors(None, 2) == [0.0, 0.0]
    assert _group_floors(0.1, 2) == [0.1, 0.1]
    assert _group_floors([0.1, 0.2], 2) == [0.1, 0.2]
    with pytest.raises(ValueError):
        _group_floors([0.1], 2)
    assert ChiSettings().disp_rbf_width_floor is None
    cfg = ChiSettings(disp_rbf_width_floor=[0.1, 0.19])
    assert ChiSettings.from_dict(cfg.to_dict()).disp_rbf_width_floor == [0.1, 0.19]


# The embedding block of the PFT A1 export: the exports of every teacher fine-tune
# (PFT, r2SCAN main, MPtrj) carry this floor; a tree that drops the field builds a 0.038 A-wide group-0 basis (mp-830 restoring force
# -0.169 instead of -0.508 eV/A).
PFT_A1_EMBED = {
    "embed_cutoff_caps": [6.0, 30.0],
    "disp_rbf_count": 128,
    "embed_group_rbf_radius_scale": 0.8,
    "disp_rbf_width_floor": [0.1, 0.0],
}


def _group_widths(cfg: ChiSettings) -> list[torch.Tensor]:
    """The widths DispBasisEmbedding builds per embedding group (same construction: floor per group from the config)."""
    caps = [float(c) for c in cfg.embed_cutoff_caps]
    floors = _group_floors(getattr(cfg, "disp_rbf_width_floor", None), len(caps))
    return [
        GaussianRBF(
            cfg.disp_rbf_count, cfg.embed_group_rbf_radius_scale * cap, width_floor=f
        ).widths()
        for cap, f in zip(caps, floors, strict=True)
    ]


def test_pft_a1_config_loads_with_its_floor_and_changes_group0_only() -> None:
    cfg = ChiSettings.from_dict(dict(PFT_A1_EMBED))
    assert cfg.disp_rbf_width_floor == [0.1, 0.0]
    floored = _group_widths(cfg)
    legacy = _group_widths(
        ChiSettings.from_dict(
            {k: v for k, v in PFT_A1_EMBED.items() if k != "disp_rbf_width_floor"}
        )
    )
    assert torch.all(floored[0] >= 0.1 - 1e-9) and torch.all(legacy[0] < 0.05)
    assert torch.equal(
        floored[1], legacy[1]
    )  # the 30 A group's grid spacing (0.19 A) already exceeds its floor


def test_absent_floor_is_bit_identical_to_the_pre_floor_construction() -> None:
    cfg = ChiSettings.from_dict(
        {k: v for k, v in PFT_A1_EMBED.items() if k != "disp_rbf_width_floor"}
    )
    assert cfg.disp_rbf_width_floor is None
    for w, cap in zip(_group_widths(cfg), cfg.embed_cutoff_caps, strict=True):
        spacing = cfg.embed_group_rbf_radius_scale * float(cap) / (cfg.disp_rbf_count - 1)
        assert torch.equal(
            w, GaussianRBF(cfg.disp_rbf_count, cfg.embed_group_rbf_radius_scale * cap).widths()
        )
        assert math.isclose(float(w[0]), spacing, rel_tol=1e-6)
