# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""First-order W1 interface for RBF plus frozen element features.

The arbitrary-input `[E,288]` operator remains unchanged. This interface
accepts only the RBF component as differentiable and returns its `[E,32]`
adjoint. Concatenation stays visible to Torch/Inductor in Function.forward.
"""

from __future__ import annotations

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions as _check_guard_versions,
)
from nvalchemi_models.models.uma._kernels._prepared import (
    custom_op_guard_state as _custom_op_guard_state,
)
from nvalchemi_models.models.uma._kernels.dual_radial_w1 import uma_dual_radial_w1


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_rbf_w1_dx", mutates_args=(), device_types="cuda"
)
def rbf_w1_dx(
    grad_edge: Tensor,
    grad_message: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> Tensor:
    """Return only RBF derivatives; this is not the generic W1 derivative ABI."""
    _check_guard_versions(guard_tensors, guard_sentinels)
    from nvalchemi_models.models.uma._kernels.dispatch import run_rbf_backward

    return run_rbf_backward(
        grad_edge.detach().contiguous(),
        grad_message.detach().contiguous(),
        backward_big,
        backward_small,
    )


@rbf_w1_dx.register_fake
def _fake_rbf_w1_dx(
    grad_edge,
    grad_message,
    backward_big,
    backward_small,
    guard_tensors,
    guard_sentinels,
):
    return grad_edge.new_empty((grad_edge.shape[0], 32))


class _RBFComponents(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        rbf,
        source_z,
        target_z,
        forward_big,
        forward_small,
        backward_big,
        backward_small,
        bias,
        guard_tensors,
        guard_sentinels,
    ):
        ctx.guard_count = len(guard_tensors)
        ctx.save_for_backward(backward_big, backward_small, *guard_tensors, *guard_sentinels)
        # Function.forward runs without autograd. The existing opaque forward
        # therefore does not attach its full288 backward; cat remains traceable.
        source = torch.cat((rbf, source_z, target_z), dim=1)
        return uma_dual_radial_w1(
            source,
            forward_big,
            forward_small,
            backward_big,
            backward_small,
            bias,
            guard_tensors,
            guard_sentinels,
        )

    @staticmethod
    def backward(ctx, grad_edge, grad_message):
        # AOT traces this first-order backward with grad enabled internally.
        # Eager create_graph is rejected; model Hessians/training are rejected
        # at the component seam and by the existing backend validation.
        if not torch.compiler.is_compiling() and torch.is_grad_enabled():
            raise RuntimeError(
                "RBF W1 inference does not support create_graph or higher derivatives"
            )
        big, small, *guards = ctx.saved_tensors
        count = ctx.guard_count
        grad_rbf = rbf_w1_dx(
            grad_edge.contiguous(),
            grad_message.contiguous(),
            big,
            small,
            list(guards[:count]),
            list(guards[count:]),
        )
        return grad_rbf, None, None, None, None, None, None, None, None, None


def apply_rbf_components(rbf: Tensor, source_z: Tensor, target_z: Tensor, plan):
    """Apply a frozen UMA-S plan to explicit RBF and nondifferentiable Z bands."""
    if plan.spec.key != "uma-s":
        raise ValueError("RBF W1 adjoint supports UMA-S only")
    for name, value, width in (
        ("rbf", rbf, 32),
        ("source_z", source_z, 128),
        ("target_z", target_z, 128),
    ):
        if value.ndim != 2 or value.shape[1] != width or value.shape[0] != rbf.shape[0]:
            raise ValueError(f"{name} must have shape [edges, {width}]")
        if value.dtype != torch.float32 or value.device != plan.device or not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous FP32 on the prepared plan device")
    if source_z.requires_grad or target_z.requires_grad:
        raise ValueError("RBF-only W1 requires frozen, nondifferentiable element features")
    if not torch.compiler.is_compiling():
        from nvalchemi_models.models.uma._kernels._registry import get_backend
        from nvalchemi_models.models.uma._kernels.dispatch import supports_radial_element_partials

        if not supports_radial_element_partials(get_backend(plan.device), plan.spec):
            raise ValueError("RBF W1 adjoint requires a matched UMA-S backend")
        plan._check_prepared()
    guard_tensors, guard_sentinels = _custom_op_guard_state(
        plan.family_operands.source_guards, plan.family_operands.derived_guards
    )
    return _RBFComponents.apply(
        rbf,
        source_z,
        target_z,
        plan.family_operands.forward_big,
        plan.family_operands.forward_small,
        plan.family_operands.backward_big,
        plan.family_operands.backward_small,
        plan.family_operands.bias,
        guard_tensors,
        guard_sentinels,
    )
