# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Toolkit adapter for the native Models UMA family."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import torch

from nvalchemi_models.models.uma import UMAModel

from ._common import ToolkitWrapper


class UMAWrapper(ToolkitWrapper):
    """Expose a native UMA model through Toolkit's model and pipeline API.

    Parameters
    ----------
    native : UMAModel
        Native UMA model. It is registered as the wrapper child, so optimizer
        parameters retain identity with the supplied model. Its public
        ``spec`` supplies the COO cutoff, conditioning and output recipes.
    task_name : str or None, optional
        Bind one public UMA task name when supplied. The name is resolved once
        through ``native.config.task_index``; otherwise each input must supply
        one task selector shared by every system in its batch.
    execution : callable or None, optional
        Optional callable returned by ``prepare_execution(native)``. Models
        verifies its native association and requested-output support before
        invocation with prepared inputs and ``halo=...``.
    active_outputs : iterable of str, optional
        Initial subset of declared output names, defaulting to energy and
        forces. The mutable Toolkit selection is read on every call.
    create_graph : bool, optional
        Retain the graph for requested force or stress derivatives; this does
        not change module mode or parameter trainability.
    training : bool, optional
        Require parameter gradients and retain derivative graphs independently
        of native module mode.

    Raises
    ------
    TypeError
        If ``native`` is not a module with a public ``ModelSpec`` or
        ``execution`` is not callable.
    ValueError
        If the model family, single COO relation, output recipes, or selected
        outputs do not satisfy the Toolkit adapter contract.
    """

    expected_model_type = UMAModel
    expected_layout = "coo"

    def __init__(
        self,
        native: UMAModel,
        *,
        execution: Callable[..., Mapping[str, torch.Tensor]] | None = None,
        task_name: str | None = None,
        active_outputs: Iterable[str] = ("energy", "forces"),
        create_graph: bool = False,
        training: bool = False,
    ) -> None:
        """Construct the Toolkit adapter for one native UMA COO model."""
        if task_name is not None and not isinstance(task_name, str):
            raise TypeError("task_name must be a string or None")
        bound_task_index = None
        if task_name is not None:
            if not isinstance(native, UMAModel):
                # Preserve the shared constructor's established family/type errors.
                super().__init__(
                    native,
                    execution=execution,
                    active_outputs=active_outputs,
                    create_graph=create_graph,
                    training=training,
                )
                return
            bound_task_index = native.config.task_index(task_name)
        super().__init__(
            native,
            execution=execution,
            active_outputs=active_outputs,
            create_graph=create_graph,
            training=training,
            _bound_task_index=bound_task_index,
        )
