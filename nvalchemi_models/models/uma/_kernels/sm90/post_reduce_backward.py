# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 UMA-S post-reduction adjoint schedule selection.

Dense graphs use target-owned warps and a compact shared prefix plane. Smaller
or sparse graphs use persistent edge ranges. Both consume the same native
inputs and publish the same gate and Wigner gradients.
"""


def uses_node_schedule(nodes: int, edges: int) -> bool:
    """Select the schedule family while keeping launch extents symbolic."""
    return nodes >= 1024 and edges >= 32 * nodes


def prepare_operation(*, node_owned: bool, sms: int, emit_row_scale: bool = False):
    """Return the device schedule and immutable table for cold preparation."""
    if node_owned:
        from .post_reduce_backward_node import _TABLE, _NodeVectorClassCache

        return _NodeVectorClassCache(stagger_cap=sms, emit_row_scale=emit_row_scale), _TABLE
    from .post_reduce_backward_persistent import _TABLE, _PostReduceGate

    return _PostReduceGate(
        grid_cap=2 * sms, wide_offsets=True, emit_row_scale=emit_row_scale
    ), _TABLE
