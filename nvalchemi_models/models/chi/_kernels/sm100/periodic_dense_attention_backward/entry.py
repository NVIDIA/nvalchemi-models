# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Default-class (bf16) dense periodic attention backward over the contract-v3 tile tables, the release's call shape only."""

import periodic_bwd_large_n
import periodic_bwd_small_n

TAKES_VIEWS = True
MAX_ROWS = 32768


def run(q, k, v, o, lse, do, pos, cell, amask, sid, params, tile_rowptr, tile_cols, pt_rowptr, pt_cols, pt_lb,
        pt_off, pt_pair, pt_t, pt_b, pt_counts, scale, delta, periodic, layout, dq, dk, dv, dlb, dent_t, dent_b):  # fmt: skip
    n = int(q.shape[3])
    if n % 128:
        raise ValueError(
            f"attn_dense_periodic_tiles_bwd_bf16: {n} rows (the installed shapes are multiples of 128)"
        )
    if n > MAX_ROWS:
        raise ValueError(
            f"attn_dense_periodic_tiles_bwd_bf16: {n} rows exceed the column-side list capacity ({MAX_ROWS})"
        )
    impl = periodic_bwd_small_n if n <= 512 else periodic_bwd_large_n
    impl.run(q, k, v, o, lse, do, pos, cell, amask, sid, params, tile_rowptr, tile_cols, pt_rowptr, pt_cols, pt_lb,
             pt_off, pt_pair, pt_t, pt_b, pt_counts, scale, delta, periodic, layout, dq, dk, dv, dlb, dent_t, dent_b)  # fmt: skip
