# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Toolkit adapter for the native Models PET family."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import torch

from nvalchemi_models.models.pet import PETModel

from ._common import ToolkitWrapper


class PETWrapper(ToolkitWrapper):
    """Expose native PET through Toolkit's model and pipeline API.

    Parameters
    ----------
    native : PETModel
        Native model registered as a child. Its specification supplies the
        cutoff for a full, directed neighbor matrix. Every valid edge needs a
        reverse edge with the opposite displacement.
    execution : callable or None, optional
        Live execution prepared from the same native model.
    active_outputs : iterable of str, optional
        Initial output names, defaulting to energy and forces. Request
        ``neighbor_overflow`` to detect truncation with capped adaptive sizing.
    create_graph : bool, optional
        Retain the graph for requested force or stress derivatives.
    training : bool, optional
        Require parameter gradients and retain derivative graphs. With adaptive
        cutoffs, the native PET model must use exact sizing.
    """

    expected_model_type = PETModel
    expected_layout = "matrix"

    def __init__(
        self,
        native: PETModel,
        *,
        execution: Callable[..., Mapping[str, torch.Tensor]] | None = None,
        active_outputs: Iterable[str] = ("energy", "forces"),
        create_graph: bool = False,
        training: bool = False,
    ) -> None:
        """Construct the Toolkit adapter for one native PET matrix model."""
        super().__init__(
            native,
            execution=execution,
            active_outputs=active_outputs,
            create_graph=create_graph,
            training=training,
        )
