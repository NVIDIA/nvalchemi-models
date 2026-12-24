# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""o_dv (phase 1): two generic engines routed by (m, k, n)."""

import odv_generic as base
import odv_wide_k as unified


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    m, k = o.shape
    if k >= 3072 and 128 <= m < 256:
        return unified.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
    return base.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
