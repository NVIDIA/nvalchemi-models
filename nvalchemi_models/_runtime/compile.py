# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stateless FX tracing and dynamic compilation helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch._decomp import core_aten_decompositions
from torch.fx import GraphModule

__all__ = ("create_compiled_runner",)


def _normalize_symbolic_numel(graph_module: GraphModule) -> None:
    """Express FX element-count metadata through Dynamo's tensor method path.

    Parameters
    ----------
    graph_module : torch.fx.GraphModule
        Traced numerical graph rewritten in place before compilation.

    Notes
    -----
    Symbolic FX tracing can emit ``aten.sym_numel`` from tensor metadata even
    when its decomposition is enabled. A later size specialization can make
    that operator return a Python integer, which Dynamo rejects for an ATen
    call. ``Tensor.numel`` preserves both integer and symbolic results.
    """
    changed = False
    for node in graph_module.graph.nodes:
        if node.op == "call_function" and node.target is torch.ops.aten.sym_numel.default:
            node.op = "call_method"
            node.target = "numel"
            changed = True
    if changed:
        graph_module.graph.lint()
        graph_module.recompile()


def _decompose_silu_backward(
    graph_module: GraphModule,
    decompositions: Any | None = None,
) -> None:
    """Replace retained SiLU backward calls with Torch's core decomposition.

    Parameters
    ----------
    graph_module : torch.fx.GraphModule
        Symbolically traced derivative calculation.
    decompositions : mapping or None, optional
        Core ATen decompositions used by the symbolic trace. The core table is
        loaded when omitted.

    Returns
    -------
    None
        The supplied graph module is rewritten in place when matching nodes
        occur; it is unchanged when no SiLU backward node is present.

    Notes
    -----
    Some native model graphs retain ``aten.silu_backward`` nodes created by
    autograd even when the core decomposition table is supplied to ``make_fx``.
    Inductor cannot differentiate those nodes for parameter losses through
    energy-derived forces or stress. Expanding only those retained nodes with
    Torch's own decomposition keeps the derivative inside the compiled graph.
    """
    backward_op = torch.ops.aten.silu_backward.default
    graph = graph_module.graph
    nodes = tuple(
        node for node in graph.nodes if node.op == "call_function" and node.target == backward_op
    )
    if not nodes:
        return
    if decompositions is None:
        decompositions = core_aten_decompositions()
    decomposition = decompositions[backward_op]
    replaced = False
    for node in nodes:
        with graph.inserting_before(node):
            replacement = graph.call_function(decomposition, node.args, node.kwargs)
        node.replace_all_uses_with(replacement)
        graph.erase_node(node)
        replaced = True
    if replaced:
        graph.lint()
        graph_module.recompile()


def create_compiled_runner(
    fn: Callable[..., Any],
    *,
    fullgraph: bool = False,
) -> Callable[..., Any]:
    """Compile a stateless tensor function with dynamic shape guards.

    Parameters
    ----------
    fn : callable
        Tensor function to compile.
    fullgraph : bool, default False
        Whether TorchDynamo must capture the whole function in one graph.

    Returns
    -------
    callable
        A compiled function with dynamic-shape handling and a recompilation
        budget isolated from other runners.
    """
    # Family closures share code objects. Independently constructed runners
    # must not consume one another's recompilation budget.
    compile_kwargs: dict[str, Any] = {
        "dynamic": True,
        "fullgraph": fullgraph,
        "isolate_recompiles": True,
    }
    if isinstance(fn, GraphModule):
        _normalize_symbolic_numel(fn)
        _decompose_silu_backward(fn)
    return torch.compile(fn, **compile_kwargs)
