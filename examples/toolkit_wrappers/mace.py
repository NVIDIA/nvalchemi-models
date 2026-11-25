# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Toolkit adapter for the native Models MACE family."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import torch

from nvalchemi_models.models.mace import MACEModel

from ._common import ToolkitWrapper


class MACEWrapper(ToolkitWrapper):
    """Expose a native MACE model through Toolkit's model and pipeline API.

    Parameters
    ----------
    native : MACEModel
        Native MACE model. It is registered as the wrapper child, so optimizer
        parameters retain identity with the supplied model. Its public
        ``spec`` supplies the COO cutoff and output recipes.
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

    expected_model_type = MACEModel
    expected_layout = "coo"

    def __init__(
        self,
        native: MACEModel,
        *,
        execution: Callable[..., Mapping[str, torch.Tensor]] | None = None,
        active_outputs: Iterable[str] = ("energy", "forces"),
        create_graph: bool = False,
        training: bool = False,
    ) -> None:
        """Construct the Toolkit adapter for one native MACE COO model."""
        super().__init__(
            native,
            execution=execution,
            active_outputs=active_outputs,
            create_graph=create_graph,
            training=training,
        )
