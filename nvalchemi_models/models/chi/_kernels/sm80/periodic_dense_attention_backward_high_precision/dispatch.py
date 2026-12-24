# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fp32 (high-precision) tiles backward, Ampere: r2), under the bundle entry name, routed on N as the kernel's ``hybrid2_persist_dispatch``: N <= 8192 the hand-pruned persistent column kernel (``periodic_bwd_six_term_persistent``: the kernel's ``ws_pers_generic`` / ``ws_pers_prefetch`` behind one constexpr, N <= 256 included), 8192 < N <= 16384 ``persistent_large_n``."""

import periodic_bwd_six_term_persistent
import persistent_large_n


def run(*a):
    n = int(a[0].shape[3])
    if n > 16384:
        raise ValueError(
            f"periodic tiles fp32 bwd sm_80: {n} rows (served to 16384; the release refuses larger rows typed first)"
        )
    (persistent_large_n if n > 8192 else periodic_bwd_six_term_persistent).run(*a)
