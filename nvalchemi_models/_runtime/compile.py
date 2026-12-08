# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stateless FX tracing and dynamic compilation helpers."""

from __future__ import annotations

import random
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch._decomp import core_aten_decompositions
from torch.fx import GraphModule

__all__ = ("create_compiled_runner",)


@contextmanager
def _preserve_rng_state(*, devices: Iterable[int], always_restore: bool) -> Iterator[None]:
    """Preserve setup RNG, or roll back failed numerical staging transactions.

    NumPy is observed only when its global random module is already imported.
    Explicit generator objects and concurrent RNG use are outside this scope.
    """
    cpu_state = torch.random.get_rng_state()
    cuda_states = {device: torch.cuda.get_rng_state(device) for device in sorted(set(devices))}
    python_state = random.getstate()
    numpy_random = sys.modules.get("numpy.random")
    numpy_state = None if numpy_random is None else numpy_random.get_state()
    failed = True
    try:
        yield
        failed = False
    finally:
        if failed or always_restore:
            torch.random.set_rng_state(cpu_state)
            for device, state in cuda_states.items():
                torch.cuda.set_rng_state(state, device)
            random.setstate(python_state)
            if numpy_random is not None:
                numpy_random.set_state(numpy_state)


def _default_inductor_backend(options: dict[str, Any] | None) -> Callable[..., Any]:
    """Use Torch's standard Inductor option normalization and reset contract."""
    configured = dict(options or {})
    use_aoti = configured.pop("use_aoti", False)
    # torch.compile consumes this itself, before its backend wrapper is built.
    configured.pop("guard_filter_fn", None)
    wrapper = (
        torch._TorchCompileAOTInductorWrapper if use_aoti else torch._TorchCompileInductorWrapper
    )
    return wrapper(mode=None, options=configured, dynamic=True)


class _RNGPreservingBackend:
    """Isolate actual lazy compiler invocation, not numerical graph replay."""

    def __init__(self, backend: Callable[..., Any]) -> None:
        self.backend = backend

    def __call__(self, graph: GraphModule, inputs: list[Any], **kwargs: Any) -> Any:
        values = (*graph.parameters(), *graph.buffers(), *inputs)
        devices = {
            value.device.index
            for value in values
            if isinstance(value, torch.Tensor)
            and value.device.type == "cuda"
            and value.device.index is not None
        }
        with _preserve_rng_state(devices=devices, always_restore=True):
            return self.backend(graph, inputs, **kwargs)

    def __getattr__(self, name: str) -> Any:
        # Keep native backend configuration/reset metadata discoverable.
        # Copy/pickle may probe an empty instance before restoring its backend.
        return getattr(object.__getattribute__(self, "backend"), name)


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
    compile_options: dict[str, Any] | None = None,
    preserve_setup_rng: bool = False,
) -> Callable[..., Any]:
    """Compile a stateless tensor function with dynamic shape guards.

    Parameters
    ----------
    fn : callable
        Tensor function to compile.
    fullgraph : bool, default False
        Whether TorchDynamo must capture the whole function in one graph.
    compile_options : dict of str to Any or None, optional
        Options forwarded to ``torch.compile``. ``None`` uses its defaults.
    preserve_setup_rng : bool, default False
        Opt-in optimized execution guard around actual lazy backend compilation.
        Numerical graph replay is not wrapped and advances its RNG normally.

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
    if compile_options is not None:
        compile_kwargs["options"] = compile_options
    if isinstance(fn, GraphModule):
        _normalize_symbolic_numel(fn)
        _decompose_silu_backward(fn)
    if preserve_setup_rng:
        # Passing the native wrapper as a callable preserves Inductor's option
        # handling. Do not forward its options twice through Torch's generic
        # callable-backend wrapper. guard_filter_fn belongs to Dynamo itself.
        options = compile_kwargs.pop("options", None)
        compile_kwargs["backend"] = _RNGPreservingBackend(_default_inductor_backend(options))
        if options is not None and "guard_filter_fn" in options:
            compile_kwargs["options"] = {"guard_filter_fn": options["guard_filter_fn"]}
    return torch.compile(fn, **compile_kwargs)
