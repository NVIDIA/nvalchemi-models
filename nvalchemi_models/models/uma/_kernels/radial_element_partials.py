# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact-order W1 element partials for frozen first-order UMA-S inference.

Only the RBF input is differentiable. Atomic IDs select eight separate BK32
partials prepared from the frozen embeddings and W1 bank. Their additions keep
the original order; the generic full288-input operator remains available.
"""

from __future__ import annotations

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
    is_compiler_visible_tracing,
)
from nvalchemi_models.models.uma._kernels._indices import compact_indices
from nvalchemi_models.models.uma._kernels._prepared import (
    TensorGuard,
    custom_op_guard_state,
)
from nvalchemi_models.models.uma._kernels.radial_rbf_adjoint import (
    rbf_w1_dx,
)


def _same_prepared_parameter(observed: Tensor, prepared: Tensor) -> bool:
    """Accept only the original tensor or its exact active stateless trace proxy."""
    if observed is prepared:
        return True
    if not is_compiler_visible_tracing():
        return False
    from torch._subclasses.fake_tensor import FakeTensor

    # make_fx(functional_call(...)) temporarily installs FakeTensor parameters.
    # The mode memoizes conversion by original tensor identity. Comparing that
    # exact proxy keeps replacement/alias tensors distinct instead of skipping
    # ownership validation for every tensor encountered during tracing. Read
    # only the existing memo: converting an unseen original here could create
    # untracked symbolic metadata while a different alias is being traced.
    return isinstance(observed, FakeTensor) and observed is (
        observed.fake_mode.fake_tensor_converter._get_memo(prepared)
    )


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_element_w1", mutates_args=(), device_types="cuda"
)
def element_w1(
    rbf: Tensor,
    source_ids: Tensor,
    target_ids: Tensor,
    partials: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    bias: Tensor,
    guard_tensors: list[Tensor],
    guard_sentinels: list[Tensor],
) -> tuple[Tensor, Tensor]:
    check_guard_versions(guard_tensors, guard_sentinels)
    from nvalchemi_models.models.uma._kernels.dispatch import run_element_forward

    return run_element_forward(
        rbf.detach(), source_ids, target_ids, partials, forward_big, forward_small, bias
    )


@element_w1.register_fake
def _fake_element_w1(
    rbf,
    source_ids,
    target_ids,
    partials,
    forward_big,
    forward_small,
    backward_big,
    backward_small,
    bias,
    guard_tensors,
    guard_sentinels,
):
    return rbf.new_empty((rbf.shape[0], 128)), rbf.new_empty((rbf.shape[0], 512))


def _setup_context(ctx, inputs, output):
    del output
    _, _, _, _, _, _, backward_big, backward_small, _, guards, sentinels = inputs
    ctx.guard_count = len(guards)
    ctx.save_for_backward(backward_big, backward_small, *guards, *sentinels)


def _backward(ctx, grad_edge, grad_message):
    if not torch.compiler.is_compiling() and torch.is_grad_enabled():
        raise RuntimeError(
            "Element W1 supports first-order inference, not create_graph or higher derivatives"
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
    return (
        grad_rbf,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        [None] * count,
        [None] * count,
    )


element_w1.register_autograd(_backward, setup_context=_setup_context)


class PreparedElementPartials:
    """One all-element table for one prepared bank and two embedding parameters."""

    def __init__(self, plan, source_parameter: Tensor, target_parameter: Tensor):
        from nvalchemi_models.models.uma._kernels._registry import get_backend
        from nvalchemi_models.models.uma._kernels.dispatch import (
            run_element_forward,
            supports_radial_element_partials,
        )

        if not supports_radial_element_partials(get_backend(plan.device), plan.spec):
            raise ValueError("Element W1 requires a matched UMA-S backend")
        for value in (source_parameter, target_parameter):
            if (
                value.ndim != 2
                or value.shape[1] != 128
                or value.dtype != torch.float32
                or value.device != plan.device
                or not value.is_contiguous()
                or value.requires_grad
            ):
                raise ValueError(
                    "Element embeddings must be frozen contiguous FP32 [species,128] on the plan device"
                )
        if source_parameter.shape != target_parameter.shape or source_parameter.shape[0] == 0:
            raise ValueError("Element embeddings must have equal positive row counts")
        plan._check_prepared()
        self.plan = plan
        self.source_parameter, self.target_parameter = (
            source_parameter,
            target_parameter,
        )
        self.embedding_guards = (
            TensorGuard.capture("source_embedding", source_parameter),
            TensorGuard.capture("target_embedding", target_parameter),
        )
        with torch.no_grad(), torch.cuda.device(plan.device):
            rows = source_parameter.shape[0]
            source = torch.cat(
                (
                    source_parameter.new_zeros((rows, 32)),
                    source_parameter,
                    target_parameter,
                ),
                dim=1,
            )
            ids = torch.zeros(rows, dtype=torch.int32, device=plan.device)
            unused_table = source.new_empty((1, 8, 640))
            chains = [
                torch.cat(
                    run_element_forward(
                        source,
                        ids,
                        ids,
                        unused_table,
                        plan.family_operands.forward_big,
                        plan.family_operands.forward_small,
                        plan.family_operands.bias,
                        partial_index=index,
                    ),
                    dim=1,
                )
                for index in range(1, 9)
            ]
            self.table = torch.stack(chains, dim=1).contiguous()
            self.table_guards = (TensorGuard.capture("element_partials", self.table),)
            # Preparation is outside model compilation and timed inference. Complete
            # it once so any later CUDA stream can read the immutable table without
            # a Python Event operation in the compiled prediction graph.
            ready = torch.cuda.Event()
            ready.record()
            ready.synchronize()

    def validate(self, plan, source_parameter, target_parameter):
        # In-place mutation is caught by tensor guards in every custom-op call.
        # These identity checks also catch replacement of a module Parameter or plan.
        if (
            plan is not self.plan
            or not _same_prepared_parameter(source_parameter, self.source_parameter)
            or not _same_prepared_parameter(target_parameter, self.target_parameter)
        ):
            raise RuntimeError(
                "Prepared W1 bank or embedding parameter identity changed; reprepare the model"
            )
        if source_parameter.requires_grad or target_parameter.requires_grad:
            raise ValueError("Element W1 requires frozen embedding parameters")
        if not torch.compiler.is_compiling():
            plan._check_prepared()
            for guard in (*self.embedding_guards, *self.table_guards):
                guard.check()

    def __call__(self, rbf, source_ids, target_ids, *, plan, source_parameter, target_parameter):
        source_ids = compact_indices(source_ids, name="source_ids")
        target_ids = compact_indices(target_ids, name="target_ids")
        self.validate(plan, source_parameter, target_parameter)
        if (
            rbf.ndim != 2
            or rbf.shape[1] != 32
            or rbf.dtype != torch.float32
            or rbf.device != plan.device
            or not rbf.is_contiguous()
        ):
            raise ValueError("RBF input must be contiguous FP32 [edges,32] on the plan device")
        for ids in (source_ids, target_ids):
            if (
                ids.shape != (rbf.shape[0],)
                or ids.dtype != torch.int32
                or ids.device != plan.device
                or not ids.is_contiguous()
            ):
                raise ValueError(
                    "Current atomic IDs must be contiguous int32 [edges] on the plan device"
                )
        guards, sentinels = custom_op_guard_state(
            plan.family_operands.source_guards,
            plan.family_operands.derived_guards,
            self.embedding_guards,
            self.table_guards,
        )
        return element_w1(
            rbf,
            source_ids,
            target_ids,
            self.table,
            plan.family_operands.forward_big,
            plan.family_operands.forward_small,
            plan.family_operands.backward_big,
            plan.family_operands.backward_small,
            plan.family_operands.bias,
            guards,
            sentinels,
        )
