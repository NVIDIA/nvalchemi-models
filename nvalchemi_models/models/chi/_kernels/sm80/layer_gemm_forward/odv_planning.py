# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import math

SHORT_ACCUM = True


def _tile_cost(m, n, k, k2, bm, bn, wk):
    """CTA-wave cost using the same device-rate model as the base planner."""
    waves = ((m // bm) * (n // bn) + 107) // 108
    payload = (bm + bn) * k * 2 + (bm * 4 + bn * 2) * k2
    byte_time = payload / 30e9
    mma_time = 2 * bm * bn * (k + k2) / 2e12
    dep_time = (k + k2) / (16 * wk) * 0.012e-6
    return waves * (max(byte_time, mma_time, dep_time) + 1.2e-6)


def _plan(m, n, k, k2):
    """Balance weight ingest, CTA waves, and the shortened K dependency."""
    best = None
    for bm in (16, 32, 64, 128):
        if m % bm:
            continue
        for bn in (32, 64, 128, 256):
            if n % bn:
                continue
            wm_base = 1 if bm == 16 else 2
            wn_base = min(bn // 16, 4 // wm_base)
            layouts = [(wm_base, wn_base, 8 // (wm_base * wn_base))]
            for wm1, wn1 in ((2, 4), (4, 2)):
                if bm % (wm1 * 16) == 0 and bn % (wn1 * 16) == 0:
                    layouts.append((wm1, wn1, 1))
            for wm, wn, wk in layouts:
                for bk in (64, 128, 256):
                    if k % bk or bk < 16 * wk:
                        continue
                    c_values = bm * bn // (32 * wm * wn)
                    mma_m = bm // (16 * wm)
                    mma_n = bn // (8 * wn)
                    reg_ring = min(2, bk // (16 * wk))
                    ab_registers = reg_ring * (4 * mma_m + 2 * mma_n)
                    prefetch_registers = 16 * mma_m
                    arithmetic_registers = (3 if SHORT_ACCUM else 2) * c_values
                    main_peak = arithmetic_registers + ab_registers + prefetch_registers + 28
                    tail_peak = 2 * c_values + ab_registers + prefetch_registers + 28
                    reduction_peak = (3 if wk > 1 else 2) * c_values + 28
                    registers = (max(main_peak, tail_peak, reduction_peak) + 7) // 8 * 8
                    ctas = (m // bm) * (n // bn)
                    for occ, budget in ((1, 150 * 1024), (2, 76 * 1024)):
                        register_limit = min(192, 65536 // (256 * occ) - 16)
                        if registers > register_limit:
                            continue
                        if 2 * (wk - 1) * bm * bn * 4 > budget:
                            continue
                        stages = min(8, k // bk, budget // ((bm + bn) * bk * 2))
                        if stages < 2:
                            continue
                        waves = math.ceil(ctas / (108 * occ))
                        byte_time = occ * ((bm + bn) * k * 2 + (bm * 4 + bn * 2) * k2) / 30e9
                        mma_time = occ * 2 * bm * bn * (k + k2) / 2e12
                        dep_time = (k + k2) / (16 * wk) * 0.012e-6
                        estimate = waves * (max(byte_time, mma_time, dep_time) + 1.2e-6)
                        estimate = max(estimate, (n * k * 2 + n * k2 * 2) / 1.4e12)
                        cfg = bm, bn, bk, wm, wn, wk, stages
                        if best is None or estimate < best[0]:
                            best = estimate, cfg
    return best[1]
