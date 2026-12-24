# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A read-only view of the kernel switches the process currently holds."""

from __future__ import annotations

from typing import Any

from .. import switches

__all__ = ["kernel_switches"]


def kernel_switches() -> dict[str, Any]:
    """The kernel switches of this process, as a new dict (changing it changes nothing).

    * ``kernel_impl``: ``"auto"`` runs the CuTe kernels wherever they load, ``"reference"`` runs every kernel's torch reference.
    * ``kernel_precision``: the list-attention line the process defaults to, ``"bf16"`` or ``"six_term"`` (a network built for training
      carries its own line; this one is read by the parts that take no model, such as the displacement moments' torch double backward).
    * ``list_attn_capacity``: the image-list slot count the list kernels are configured for (1024 unless narrowed).
    * ``attn_cutoff_delta``: the width of the smooth attention cutoff taper, in angstrom.

    Preparing a model's optimized execution (``prepare_execution(model, mode="optimized")``) writes these process-wide, and each of its predict calls scopes
    them to the model's own values and restores the previous ones afterwards. Compare two models' values here before running both in one
    process; there is no setter.
    """
    return dict(switches.snapshot())
