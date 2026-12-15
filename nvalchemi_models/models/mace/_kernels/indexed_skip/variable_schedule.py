# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build indexed-skip schedules for live batches without rebinding weights."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from nvalchemi_models._kernels.fastf32.validation import (
    custom_op_guard_state,
    is_compiler_visible_tracing,
)

from .custom_ops import fastf32_indexed_linear
from .plan import TILE_ROWS, PreparedIndexedLinear


def _capacity(species, boundaries):
    return (species.shape[0] + (TILE_ROWS - 1) * (boundaries.shape[0] - 1)) // TILE_ROWS


@torch.library.custom_op(
    "nvalchemi_models::_mace_variable_skip_tables",
    mutates_args=(),
    device_types="cuda",
)
def _build_skip_tables(
    species: Tensor,
    boundaries: Tensor,
    components: Tensor,
    counts: list[int],
    groups: list[int],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    import triton

    from .variable_schedule_kernel import emit_tasks

    route_count = boundaries.numel() - 1
    torch._assert_async(
        ((species >= 0) & (species < route_count)).all(), "unknown variable MACE species"
    )
    sorted_species, sort_order = torch.sort(species, stable=True)
    offsets = torch.searchsorted(sorted_species, boundaries, out_int32=True)
    permutation = sort_order.to(torch.int32)
    capacity = _capacity(species, boundaries)
    # Separate allocations ensure 16-byte bases. Inactive CTAs use a legal
    # group but have zero valid rows; the stock kernels skip their I/O stores.
    tables = tuple(species.new_zeros((capacity * count, 5)) for count in counts)
    block = 32
    emit_tasks[(route_count, 4, triton.cdiv(species.numel(), TILE_ROWS * block))](
        offsets,
        components,
        *tables,
        route_count,
        triton.next_power_of_2(route_count),
        TILE_ROWS,
        block,
        tuple(counts),
        tuple(groups),
        components.shape[1],
    )
    return permutation, *tables


@_build_skip_tables.register_fake
def _fake_skip_tables(species, boundaries, components, counts, groups):
    del components, groups
    capacity = _capacity(species, boundaries)
    return species.new_empty(species.shape), *(
        species.new_empty((capacity * count, 5)) for count in counts
    )


@dataclass(frozen=True)
class _LiveSkip:
    plan: PreparedIndexedLinear
    bound_species: Tensor
    permutation: Tensor
    forward_tasks: Tensor
    backward_tasks: Tensor
    zero_backward: bool

    @property
    def rows(self):
        return self.bound_species.shape[0]

    def _call_from_module(self, source, *, weight, weight_binding_metadata):
        if not is_compiler_visible_tracing():
            self.plan._check_prepared()
        weights = self.plan._weights
        guards, sentinels = custom_op_guard_state(weights.source_guards, weights.derived_guards)
        return fastf32_indexed_linear(
            source,
            weights.forward_big,
            weights.forward_small,
            weights.backward_big,
            weights.backward_small,
            self.permutation,
            self.forward_tasks,
            self.backward_tasks,
            weight,
            list(weight_binding_metadata),
            self.plan.block_k,
            self.plan.backward_block_k,
            self.plan.input_width,
            self.plan.output_width,
            self.plan.path_width,
            self.plan.route_count,
            self.plan.groups_per_route,
            False,
            self.zero_backward,
            guards,
            sentinels,
        )

    def __call__(self, source):
        return self._call_from_module(source, weight=None, weight_binding_metadata=())


@dataclass(frozen=True)
class _LiveSystemPlan:
    rows: int
    bound_skips: tuple[_LiveSkip, _LiveSkip]


class VariableSkipSchedule(nn.Module):
    """Static per-model geometry and fresh tensor operands for each invocation."""

    def __init__(self, model):
        super().__init__()
        from nvalchemi_models.models.mace._backends.fastf32.indexed_skip.adapter import (
            _installed_skip_modules,
        )

        self.plans = tuple(module._fastf32_prepared for module in _installed_skip_modules(model))
        if len(self.plans) != 2 or self.plans[0].route_count != self.plans[1].route_count:
            raise ValueError(
                "variable MACE requires two prepared skips with identical species routes"
            )
        components = []
        groups = []
        zero_backward = []
        for plan in self.plans:
            zero_backward.append(any(c.local_group < 0 for c in plan._backward_components))
            for direction in (plan._forward_components, plan._backward_components):
                components.append(
                    tuple(
                        (c.source_offset, c.destination_offset, c.local_group)
                        for c in direction
                        if c.local_group >= 0
                    )
                )
                groups.append(plan.groups_per_route)
        self.counts = tuple(map(len, components))
        self.groups = tuple(groups)
        self.zero_backward = tuple(zero_backward)
        if not all(self.counts):
            raise ValueError("variable MACE requires each skip direction to have real tasks")
        max_components = max(self.counts)
        self.register_buffer(
            "components",
            torch.tensor(
                [cs + ((0, 0, 0),) * (max_components - len(cs)) for cs in components],
                dtype=torch.int32,
                device=model.device,
            ),
        )
        self.register_buffer(
            "boundaries",
            torch.arange(self.plans[0].route_count + 1, dtype=torch.int32, device=model.device),
        )

    def bind(self, species):
        permutation, f0, b0, f1, b1 = _build_skip_tables(
            species, self.boundaries, self.components, list(self.counts), list(self.groups)
        )
        return _LiveSystemPlan(
            species.shape[0],
            (
                _LiveSkip(self.plans[0], species, permutation, f0, b0, self.zero_backward[0]),
                _LiveSkip(self.plans[1], species, permutation, f1, b1, self.zero_backward[1]),
            ),
        )
