# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Nonaligned named barriers for the fused kernel's warp-specialized roles.

Legacy bar.sync/bar.arrive promise all-CTA convergence, which these separate
producer/MMA/visitor branches do not satisfy. PTX barrier.cta.* retains the
same participant counts and ordering without that invalid promise:
https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/primitives.html
"""

from __future__ import annotations

from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives


@dsl_user_op
def barrier_sync(*, barrier_id, number_of_threads, loc=None, ip=None):
    """Wait for the participating warps at a named CTA barrier."""
    primitives.barrier_cta_sync(
        barrier_id,
        thread_count=number_of_threads,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def barrier_arrive(*, barrier_id, number_of_threads, loc=None, ip=None):
    """Signal arrival without waiting; matching participant count is unchanged."""
    primitives.barrier_cta_arrive(
        barrier_id,
        number_of_threads,
        loc=loc,
        ip=ip,
    )
