# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Building a network for training, and reading its backbone without the force backward.

A network binds some of its run-time options when it is *built*: the list-attention precision line and capacity on the attention
modules, and the decoder linears' GEMM implementation (``linear_gemm_impl``) on the linear layers. Assigning them to ``config`` afterwards
changes the record, not the modules. :func:`build_training_potential` builds the network with the options a training run asks for;
call :func:`~nvalchemi_models.models.chi._training.routes.prepare_for_training` on the result.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch

from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
from nvalchemi_models.models.chi._settings import ChiConfig, ChiRuntimeOptions, ChiSettings

__all__ = [
    "build_training_potential",
    "node_representations",
    "training_runtime",
    "without_force_vjp",
]


def training_runtime(*, high_precision: bool = False, **options: Any) -> ChiRuntimeOptions:
    """The run-time options of a training network.

    ``high_precision=False`` (default) is the bf16 line: list attention in bf16 and the decoder linears on the torch GEMM.
    ``high_precision=True`` selects the six-term list-attention line and bf16-weight decoder linears with the multi-term GEMM (the
    class used where energies and forces must stay accurate, e.g. a run that ends in a simulation). Every other field of
    :class:`ChiRuntimeOptions` is passed as a keyword; an explicit ``kernel_precision`` / ``linear_gemm_impl`` wins over the class.

    The image list is built 1024 slots wide (``lattice_max_neighbors=1024``, the serving default): that is the width the fused list
    layer is specialised to, and a narrower list takes the dense torch attention instead (the layer's contract,
    ``ChiSettings.list_attn_contract_violation``). A smaller value is accepted and takes that path.
    """
    options.setdefault("lattice_max_neighbors", 1024)
    if high_precision:
        options.setdefault("kernel_precision", "six_term")
        options.setdefault("linear_gemm_impl", "bf16w")
    return ChiRuntimeOptions(**options)


def build_training_potential(
    config: ChiConfig,
    runtime: ChiRuntimeOptions | None = None,
    *,
    device: torch.device | str | None = None,
) -> ChiForAtomisticsBase:
    """A fresh network of the construction ``config`` in training mode, with weights at their initial values.

    ``runtime`` (default :func:`training_runtime`) is bound at build: the attention modules carry its ``kernel_precision`` and
    ``list_attn_capacity``, the decoder linears its ``linear_gemm_impl``. The order of a training setup is: build the network here (load a
    state dict into it if warm-starting), then :func:`~nvalchemi_models.models.chi._training.routes.prepare_for_training` with the routes;
    a route never changes what was bound here.
    """
    if not isinstance(config, ChiConfig):
        raise TypeError(f"build_training_potential needs a ChiConfig, got {type(config).__name__}")
    runtime = training_runtime() if runtime is None else runtime
    settings = ChiSettings.from_construction(config, runtime)
    network = ChiForAtomisticsBase(settings)
    if device is not None:
        network = network.to(device)
    return network.train()


@contextlib.contextmanager
def without_force_vjp(model: ChiForAtomisticsBase) -> Iterator[ChiForAtomisticsBase]:
    """Inside the block ``model`` runs its plain backbone, not the registered force vjp (a route's compiled backward); the route is
    restored on exit, also on an exception."""
    held = model.force_vjp
    model.set_force_vjp(None)
    try:
        yield model
    finally:
        model.set_force_vjp(held)


def node_representations(model: ChiForAtomisticsBase, batch: Any) -> torch.Tensor:
    """The backbone's per-atom representations ``(packs, atoms, hidden)`` of a packed batch, without the heads and without the force
    backward of a registered route (an energy-only, hidden-state forward such as a teacher's)."""
    with without_force_vjp(model):
        return model._run_backbone(batch)["node_reps"]
