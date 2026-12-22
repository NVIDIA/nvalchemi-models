# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare PET for optimized inference.

Build a frozen model with folded weights, fused attention, and FP16x3
projections. The packed weights depend only on the model, so the same
prepared model can run on different atomic systems.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.validation import validate_cuda_autocast_disabled
from nvalchemi_models.execution import OperationBinding, OperationCandidate

if TYPE_CHECKING:
    from nvalchemi_models.models.pet.model import PETModel
    from nvalchemi_models.potentials import PotentialOutputs

__all__: tuple[str, ...] = ()


class _PETOptimizedOwner(nn.Module):
    """Frozen folded PET running the fused attention and FP16x3 kernels."""

    def __init__(self, model: PETModel, max_slots: int) -> None:
        super().__init__()
        self.model = model
        self.spec = model.spec
        self.validate_inputs = model.validate_inputs
        self.canonical_derivatives = replace(
            model.canonical_derivatives,
            parameter_gradients=False,
            force_stress_parameter_gradients=False,
        )
        self.canonical_transforms = model.canonical_transforms
        self._max_slots = max_slots
        self.eval()

    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        self.model.validate_prepared_inputs(inputs, check_values=check_values)

    def _validate_optimized_context(self) -> None:
        """Reject CUDA autocast before any kernel launches."""
        validate_cuda_autocast_disabled()

    def _energy(self, inputs: Mapping[str, torch.Tensor]) -> PotentialOutputs:
        return self.model(inputs)

    def _build_execution_operations(self, *, mode, state, example_inputs):
        del example_inputs
        if mode != "optimized" or state != "specialized":
            raise ValueError("PET optimized operations require specialized optimized execution")
        return (
            OperationBinding(
                path="pet",
                canonical_name="native",
                canonical=self._energy,
                alternatives=(
                    OperationCandidate(
                        name="pet.fastf32",
                        operation=self._energy,
                        eligibility="eligible",
                        derivatives=self.canonical_derivatives,
                        transforms=self.canonical_transforms,
                        numerical_policy=(
                            "FP16x3 Linears with fused outputs where supported, fused SwiGLU, "
                            "fused attention with an FP32 core, folded inference weights, "
                            "and FP32 elsewhere"
                        ),
                        restrictions=(
                            "frozen inference with first input adjoints only",
                            f"at most {self._max_slots - 1} neighbor slots per atom "
                            f"({self._max_slots} with the central token)",
                            "Linears with widths not divisible by 32 stay FP32",
                        ),
                    ),
                ),
            ),
        )

    def _forward_with_operations(self, inputs, *, operation_table, halo=None):
        if halo is not None:
            raise ValueError("PET optimized execution does not support halo inputs")
        return operation_table["pet"](inputs)

    def forward(
        self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> PotentialOutputs:
        if halo is not None:
            raise ValueError("PET optimized execution does not support halo inputs")
        return self._energy(inputs)


def prepare_optimized_pet(
    model: PETModel, *, example_inputs: Mapping[str, torch.Tensor] | None, save_qkv: bool = True
) -> _PETOptimizedOwner:
    """Build the optimized owner from the runtime's private snapshot of ``model``.

    The owned model uses every folding rewrite, fused FP32 attention, and
    FP16x3 projections with gated activations and residual output fusion
    where supported. Preparation uses the device's registered backends and
    leaves the source model intact.

    Parameters
    ----------
    model : PETModel
        Specialized snapshot provided by ``prepare_execution``.
    example_inputs : mapping of str to torch.Tensor or None
        Unused; the owner does not depend on the system.
    save_qkv : bool, default=True
        Save attention projections for backward. Set to False to recompute
        them during backward and reduce memory use.

    Returns
    -------
    _PETOptimizedOwner
        Owner of the frozen optimized model.

    Raises
    ------
    ValueError
        If the device or model cannot run the kernels, with the reason. There
        is no fallback; use canonical execution instead. Without adaptive
        cutoffs the neighbor count comes from each batch, so a batch with more
        than 63 neighbors per atom raises at call time instead.
    """
    del example_inputs
    from nvalchemi_models._kernels.fastf32.fp16x3 import fp16x3_unsupported_reason
    from nvalchemi_models.models.pet._kernels.attention import attention_unsupported_reason
    from nvalchemi_models.models.pet._kernels.attention._ops import MAX_SLOTS
    from nvalchemi_models.models.pet._precision import apply_matmul_precision

    if not isinstance(save_qkv, bool):
        raise TypeError("PET override 'save_qkv' must be a bool")
    if model.device.type != "cuda":
        reason = f"a CUDA model, got {model.device}"
    else:
        reason = fp16x3_unsupported_reason(model.device) or attention_unsupported_reason(
            model.config.d_pet, model.config.num_heads, model.device
        )
    # Exact adaptive sizing has no static K'; the attention kernel checks the
    # K' + 1 tokens of each call instead and raises past MAX_SLOTS.
    if (
        reason is None
        and model.config.num_neighbors_adaptive is not None
        and model.adaptive_sizing == "capped"
    ):
        capacity, _ = model._adaptive_limits()
        if capacity >= MAX_SLOTS:
            reason = (
                f"max_adaptive_neighbors={capacity} exceeds the {MAX_SLOTS - 1} fused "
                f"attention neighbor slots ({MAX_SLOTS} with the central token)"
            )
    if reason is not None:
        raise ValueError(f"PET optimized requires the FP16x3 and fused attention kernels: {reason}")
    prepared, _ = apply_matmul_precision(
        model,
        scheme="fp16x3",
        fused=("attention",),
        fused_options={"attention": {"save_qkv": save_qkv, "residual": True}},
        fold=True,
        fp16x3_swiglu=True,
        fp16x3_residual=True,
    )
    return _PETOptimizedOwner(prepared, MAX_SLOTS)
