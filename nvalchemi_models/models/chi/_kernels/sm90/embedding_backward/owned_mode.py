# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FUSED_EMBEDDING embedding backward with the graph-parallel OWNED-ROW mode."""

import cuda.bindings.driver as cuda
import torch
from fold_pruned import cached_pruned_planes
from own_readout import run as readout_run
from owned_queue import run_owned_queue
from rbf_model_bins_cache import cached_model_state


def run(dx0, dxn0, d_nbr_disp, dpos_acc, x0, occ, h_pre, p2_pre, node_pre, pos, cell, amask, sid, group_mask, nbr_disp, nbr_dist, nbr_col,
        tile_rowptr, tile_cols, w_mom0, w_occ0, w_mom1, w_occ1, w_post1, w_post2, g_disp, w_node, g_node, g_in0, rbf_centers, rbf_widths,
        env_params, eps, list_cutoff, owned_rows, row_off, pos_col, dpos, virial, forces, stress, dpos_col):  # fmt: skip
    if int(owned_rows) != 1:
        raise ValueError(f"owned_mode.run serves owned_rows = 1 only (got {owned_rows})")
    nc = int(dpos_col.shape[0])
    dev = pos.device
    acc_col = torch.empty((nc, 3), device=dev, dtype=torch.float64)
    acc_vir = torch.empty((cell.shape[0], 6), device=dev, dtype=torch.float64)
    windows, support, bins, model_records, bin_scales = cached_model_state(
        rbf_centers, rbf_widths, env_params, eps
    )
    php, ehp, live_cols, fold_map = cached_pruned_planes(
        (w_post1, w_occ0, w_mom0, w_occ1, w_mom1),
        (rbf_centers, rbf_widths, env_params),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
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
        acc_col,
        acc_vir,
        rbf_centers,
        rbf_widths,
        windows,
        group_mask,
        env_params,
        support,
        pruned=(php, ehp, live_cols),
    )
    run_owned_queue(partial, occ, row_exponents, col_exponents, scaled_partials, nbr_disp, nbr_dist, nbr_col, pos, amask, sid,
                       env_params, group_mask, list_cutoff, d_nbr_disp, dpos_acc, acc_col, acc_vir, dpos, dpos_col, virial, forces,
                       stress, model_records, bins, bin_scales, fold_map)  # fmt: skip
