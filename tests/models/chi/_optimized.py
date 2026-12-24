# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test helper: Chi's optimized execution (``prepare_execution(model, mode="optimized")``) and the snapshot it serves."""

from __future__ import annotations

from nvalchemi_models.execution import prepare_execution

_CLASS_IDS = {"default": "default", "high_precision": "high_precision"}


def class_id(value) -> str:
    """The test id of a precision class given by its internal route key (``"default"`` / ``"high_precision"``, or the internal enum): the public name."""
    return _CLASS_IDS.get(str(value), str(value))


def optimized(model, *, periodic_dense_route: str | None = None):
    """``(execution, serving)``: the prepared optimized callable and the optimized serving of the specialized ChiModel its owner serves
    (``activation.OptimizedServing``: its ``runtime`` / route report a test inspects after a call, ``_ensure_runtime``, ``_cache``,
    ``zero_copy_outputs``). ``periodic_dense_route`` overrides the release's per-arch ``auto`` route (a route A/B on one GPU)."""
    execution = prepare_execution(model, mode="optimized")
    owner = execution._call_model
    if periodic_dense_route is not None:
        owner.periodic_route = periodic_dense_route
    return execution, owner.serving
