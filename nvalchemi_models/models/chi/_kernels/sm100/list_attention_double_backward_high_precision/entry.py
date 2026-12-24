# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Entry of ``list_attention_double_backward_high_precision`` on sm_100: the double backward of the six_term list attention on the rectangular call geometry (rows [row0, row0 + NR) of N columns, every size, raw sample ids, empty packs); ``gen_code`` is never read."""

import kernel as _w


def run(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
        dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o32, lse, go, dD, dd_q, dd_k, dd_v, dd_gq,
        dd_gk, dd_params, dd_nbr_disp, dd_pos, gen_code, g2_q, g2_k, g2_v, g2_gq, g2_gk, g2_params, g2_nbr_disp, g2_pos,
        g2_go, g2_dD):  # fmt: skip
    _w.run_rect(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
                dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o32, lse, go, dD, dd_q, dd_k,
                dd_v, dd_gq, dd_gk, dd_params, dd_nbr_disp, dd_pos, g2_q, g2_k, g2_v, g2_gq, g2_gk, g2_params,
                g2_nbr_disp, g2_pos, g2_go, g2_dD)  # fmt: skip
