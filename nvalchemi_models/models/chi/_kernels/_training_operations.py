# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The training kernels: the registry specs and the entry rows of the double-backward, fused-norm and fused-SwiGLU ops.

Importing this module adds the specs to :data:`nvalchemi_models.models.chi._kernels._operations.CUTE_SPECS` and the entry
rows to :data:`nvalchemi_models.models.chi._kernels._layout.ENTRIES`; the training routes under
``_backends/cute/training`` import it, so a process that never trains never sees these ops.
"""

from __future__ import annotations

from nvalchemi_models.models.chi._kernels._layout import register_entries
from nvalchemi_models.models.chi._kernels._operations import (
    _BW,
    _HOPPER_AMPERE,
    CuteSpec,
    register_specs,
)

__all__ = ["TRAINING_ENTRIES", "TRAINING_SPECS"]

TRAINING_SPECS: tuple[CuteSpec, ...] = (
    CuteSpec(
        "displacement_moments_double_backward",
        "displacement_moments_double_backward",
        "dispatch.py",
        "disp-moments double backward (list form)",
        extra_capabilities=_BW + _HOPPER_AMPERE,
    ),
    CuteSpec(
        "list_attention_double_backward",
        "list_attention_double_backward",
        "entry.py",
        "bf16 list-attention double backward",
        strided=True,
        extra_capabilities=_HOPPER_AMPERE,
    ),
    CuteSpec(
        "list_attention_double_backward_high_precision",
        "list_attention_double_backward_high_precision",
        "entry.py",
        "six_term list-attention double backward (raw sample ids)",
        strided=True,
        extra_capabilities=_HOPPER_AMPERE,
    ),
    CuteSpec(
        "rmsnorm_hidden",
        "rmsnorm_hidden",
        "ampere_hopper_entry.py",
        "fused twice-differentiable RMSNorm, hidden kind, bf16-backbone rounding (fp32 x, bf16 y)",
        strided=True,
        extra_capabilities=_HOPPER_AMPERE,
    ),
    CuteSpec(
        "rmsnorm_query_key",
        "rmsnorm_query_key",
        "entry.py",
        "fused twice-differentiable RMSNorm, per-head query / key kind, bf16 (strided fused-projection view)",
        strided=True,
        extra_capabilities=_HOPPER_AMPERE,
    ),
    CuteSpec(
        "rmsnorm_hidden_high_precision",
        "rmsnorm_hidden_high_precision",
        "entry.py",
        "fused twice-differentiable RMSNorm, hidden kind, fp32 throughout",
        strided=True,
        extra_capabilities=_BW + _HOPPER_AMPERE,
    ),
    CuteSpec(
        "rmsnorm_query_key_high_precision",
        "rmsnorm_query_key_high_precision",
        "entry.py",
        "fused twice-differentiable RMSNorm, per-head query / key kind, fp32 throughout",
        strided=True,
        extra_capabilities=_BW + _HOPPER_AMPERE,
    ),
    CuteSpec(
        "rmsnorm_double_backward_high_precision",
        "rmsnorm_double_backward_high_precision",
        "rmsnorm_double_backward_kernels.py",
        "deterministic fp32 RMSNorm double backward for the hidden and query / key kinds",
        strided=True,
        extra_capabilities=_BW + _HOPPER_AMPERE,
    ),
    CuteSpec(
        "mlp_swiglu",
        "mlp_swiglu",
        "entry.py",
        "fused twice-differentiable SwiGLU, bf16 halves (named entries run_fwd / run_bwd / run_dbl_bwd)",
        strided=True,
        extra_capabilities=_HOPPER_AMPERE,
    ),
    CuteSpec(
        "mlp_swiglu_high_precision",
        "mlp_swiglu_high_precision",
        "swiglu_elementwise.py",
        "fused twice-differentiable SwiGLU, fp32 I/O (same named entries)",
        strided=True,
        extra_capabilities=_BW + _HOPPER_AMPERE,
    ),
)

TRAINING_ENTRIES: dict[tuple[str, str], str] = {
    ("common", "displacement_moments_double_backward"): "dispatch.py::run",
    ("common", "list_attention_double_backward"): "entry.py::run",
    ("sm90", "list_attention_double_backward"): "kernel.py::run",
    ("sm80", "list_attention_double_backward"): "kernel.py::run",
    ("common", "list_attention_double_backward_high_precision"): "entry.py::run",
    ("sm90", "list_attention_double_backward_high_precision"): "entry.py::run",
    ("sm80", "list_attention_double_backward_high_precision"): "entry.py::run",
    ("common", "rmsnorm_hidden"): "ampere_hopper_entry.py::run",
    ("sm100", "rmsnorm_hidden"): "rmsnorm_hidden_kernels.py::run",
    ("sm100", "rmsnorm_query_key"): "rmsnorm_query_key_kernels.py::run",
    ("sm90", "rmsnorm_query_key"): "entry.py::run",
    ("sm80", "rmsnorm_query_key"): "entry.py::run",
    ("common", "rmsnorm_hidden_high_precision"): "entry.py::run",
    ("common", "rmsnorm_query_key_high_precision"): "entry.py::run",
    ("common", "rmsnorm_double_backward_high_precision"): "rmsnorm_double_backward_kernels.py::run",
    (
        "sm80",
        "rmsnorm_double_backward_high_precision",
    ): "rmsnorm_double_backward_cp_async_kernels.py::run",
    ("sm100", "mlp_swiglu"): "entry.py",
    ("sm90", "mlp_swiglu"): "entry.py",
    ("sm80", "mlp_swiglu"): "entry.py",
    ("common", "mlp_swiglu_high_precision"): "swiglu_elementwise.py",
}

register_specs(TRAINING_SPECS)
register_entries(TRAINING_ENTRIES)
