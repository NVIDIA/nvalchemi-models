# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fractional L2 policies through the public CuTe 4.9 API."""

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu.cache_policy import CachePolicy


def make_l2_policy(kind: str):
    """Retain fraction 1.0, primary priority, and default secondary priority."""
    priority = {
        "evict_first": cute.CacheEvictionPriority.EVICT_FIRST,
        "evict_last": cute.CacheEvictionPriority.EVICT_LAST,
        "evict_normal": cute.CacheEvictionPriority.EVICT_NORMAL,
    }[kind]
    return cutlass.Int64(CachePolicy(fraction=1.0, primary_priority=priority).ir_value())
