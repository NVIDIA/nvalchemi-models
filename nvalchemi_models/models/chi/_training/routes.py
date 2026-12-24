# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preparing a Chi model for training, and the seam optional training routes plug into.

The canonical training path is plain torch autograd through the model: the bf16w decoder linears give their fp32 master weights a
gradient straight through the rounding (:mod:`nvalchemi_models.models.chi._layers.linear.layer_linear`) and a gradient head
differentiates its force and stress outputs with ``create_graph`` while the model is in training mode. Nothing here is needed to
train on that path beyond :func:`prepare_for_training` putting the model in training mode.

A *training route* replaces one part of that path by a faster implementation (fused norms, a fused weight-gradient kernel, a
compiled force backward...). Each route is a small frozen dataclass of its own module with the fields of that route only, and
implements :class:`TrainingRoute`: :meth:`TrainingRoute.apply` rewires the model and returns one line saying what it did and
what it left on the canonical path. A route a model or device does not admit reports that and changes nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import torch

__all__ = ["TrainingRoute", "prepare_for_training"]


@runtime_checkable
class TrainingRoute(Protocol):
    """One optional replacement of a part of the canonical training path."""

    def apply(self, model: torch.nn.Module) -> str:
        """Rewire ``model`` for this route; return a one-line report of what ran on it and what stayed canonical."""
        ...


def prepare_for_training(model: torch.nn.Module, routes: Sequence[TrainingRoute] = ()) -> list[str]:
    """Put ``model`` in training mode and apply ``routes`` in order; return their report lines.

    Which parameters train stays the caller's choice (``requires_grad`` before this call, as for the family's training runner):
    this function neither freezes nor unfreezes anything.
    """
    for route in routes:
        if not isinstance(route, TrainingRoute):
            raise TypeError(
                f"{type(route).__name__} is not a TrainingRoute (it has no apply(model))"
            )
    model.train()
    return [route.apply(model) for route in routes]
