# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import dm_fwd_kernel as _k
from chi_contract import check_dm_fwd as _contract_check_dm_fwd

workspace_floats = _k.workspace_floats


def run(
    nbr_disp,
    nbr_dist,
    nbr_col,
    pos,
    amask,
    sid,
    centers,
    width,
    eparams,
    group_mask,
    list_cutoff,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    occ,
    moment,
    gbox=None,
):
    _contract_check_dm_fwd(
        nbr_disp,
        nbr_dist,
        nbr_col,
        pos,
        amask,
        sid,
        centers,
        width,
        eparams,
        group_mask,
        list_cutoff,
        want_geom,
        want_params,
        tile_rowptr,
        tile_cols,
        occ,
        moment,
    )
    _k.run(
        nbr_disp,
        nbr_dist,
        nbr_col,
        pos,
        amask,
        sid,
        centers,
        width,
        eparams,
        group_mask,
        list_cutoff,
        want_geom,
        want_params,
        tile_rowptr,
        tile_cols,
        0,
        occ,
        moment,
        gbox,
    )
