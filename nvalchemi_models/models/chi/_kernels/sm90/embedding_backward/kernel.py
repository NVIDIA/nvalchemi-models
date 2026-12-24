# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import torch
from moments_rows import run_preinitialized as geometry_rows_run
from rbf_model_bins_cache import cached_model_state
from readout import run as readout_run

_LONG_RANGE_CUT: dict = {}


def _wide_check(nbr_dist, env_params, list_cutoff):
    """Wide-group-over-the-list mode (the sm100 contract): P = 1, M > 16, and every wide group's cutoff <= the list cutoff (the list holds every pair inside it): else the group would silently miss pairs."""
    p, n = int(nbr_dist.shape[0]), int(nbr_dist.shape[1])
    m = p * n
    if p != 1 or not 16 < m:
        raise ValueError(f"long_range_from_list: needs P=1 and M > 16 (got P={p}, M={m})")
    lc = float(list_cutoff)
    key = (env_params.data_ptr(), env_params._version, lc)
    if key not in _LONG_RANGE_CUT:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "long_range_from_list: the env_params check must run once outside graph capture"
            )
        cut = float(env_params.detach().reshape(-1, 3)[1:, 0].max())
        if not cut <= lc:
            raise ValueError(
                f"long_range_from_list: wide-group cutoff {cut} A exceeds the list cutoff {lc} A"
            )
        _LONG_RANGE_CUT[key] = cut


def run(
    dx0,
    dxn0,
    d_nbr_disp,
    dpos_acc,
    x0,
    occ,
    h_pre,
    p2_pre,
    node_pre,
    pos,
    cell,
    amask,
    sid,
    group_mask,
    nbr_disp,
    nbr_dist,
    nbr_col,
    tile_rowptr,
    tile_cols,
    w_mom0,
    w_occ0,
    w_mom1,
    w_occ1,
    w_post1,
    w_post2,
    g_disp,
    w_node,
    g_node,
    g_in0,
    rbf_centers,
    rbf_widths,
    env_params,
    eps,
    list_cutoff,
    dpos,
    virial,
    forces,
    stress,
    *,
    long_range_from_list=False,
    dpos_col=None,
):
    if dpos_col is not None:
        p, m, nc = int(nbr_dist.shape[0]), int(x0.shape[0]), int(dpos_col.shape[0])
        if long_range_from_list or p != 1 or nc < m or 3 * nc > 2**31 - 1:
            raise ValueError(
                f"owned-row mode: needs P=1, M <= NC, 3 NC < 2**31 and no long_range_from_list (got P={p}, M={m}, NC={nc})"
            )
        from owned_mode import run as _owned

        _owned(dx0, dxn0, d_nbr_disp, dpos_acc, x0, occ, h_pre, p2_pre, node_pre, pos, cell, amask, sid, group_mask, nbr_disp, nbr_dist,
               nbr_col, tile_rowptr, tile_cols, w_mom0, w_occ0, w_mom1, w_occ1, w_post1, w_post2, g_disp, w_node, g_node, g_in0,
               rbf_centers, rbf_widths, env_params, eps, list_cutoff, 1, 0, None, dpos, virial, forces, stress, dpos_col)  # fmt: skip
        return
    if long_range_from_list:
        _wide_check(nbr_dist, env_params, list_cutoff)
    m = x0.shape[0]
    acc_pos = torch.empty((m, 3), device=pos.device, dtype=torch.float64)
    acc_vir = torch.empty((cell.shape[0], 6), device=pos.device, dtype=torch.float64)
    windows, support, bins, model_records, bin_scales = cached_model_state(
        rbf_centers, rbf_widths, env_params, eps
    )
    partial, row_exponents, col_exponents, scaled_partials = readout_run(
        dx0,
        dxn0,
        x0,
        occ,
        h_pre,
        p2_pre,
        node_pre,
        amask,
        w_mom0,
        w_occ0,
        w_mom1,
        w_occ1,
        w_post1,
        w_post2,
        g_disp,
        w_node,
        g_node,
        g_in0,
        eps,
        acc_pos,
        acc_vir,
        rbf_centers,
        rbf_widths,
        windows,
        group_mask,
        env_params,
        support,
    )
    geometry = geometry_rows_run
    wide = {"long_range_from_list": True} if long_range_from_list else {}
    geometry(
        partial,
        occ,
        row_exponents,
        col_exponents,
        scaled_partials,
        nbr_disp,
        nbr_dist,
        nbr_col,
        pos,
        cell,
        amask,
        sid,
        rbf_centers,
        rbf_widths,
        env_params,
        group_mask,
        list_cutoff,
        d_nbr_disp,
        dpos_acc,
        dpos,
        virial,
        forces,
        stress,
        acc_pos,
        acc_vir,
        model_records,
        bins,
        bin_scales,
        **wide,
    )
