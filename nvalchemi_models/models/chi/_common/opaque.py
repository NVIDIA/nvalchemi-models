# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Kernel launches that ``torch.compile`` can trace through: the CuTe bundles inside a compiled ``torch.func.vjp``.

The compiled force vjp of gradient-force training (registered with ``ChiForAtomisticsBase.set_force_vjp``) runs the decoder as
``torch.func.vjp`` INSIDE ``torch.compile``, and the training step's ``loss.backward()`` differentiates the vjp once more.
Measured on torch 2.12, the only composition that gives that double backward correctly with an opaque kernel is:

* the autograd function in the ``setup_context`` form (functorch transforms refuse the ``forward(ctx, ...)`` form), and
  registered with ``torch._dynamo.allow_in_graph`` -- Dynamo then places the function in the graph and AOTAutograd
  traces its forward AND backward (and the backward's own autograd function, i.e. the double backward). Without the
  registration Dynamo inlines the function and the double backward is SILENTLY dropped (wrong parameter gradients, no
  error); a ``torch.library`` custom op with ``register_autograd`` cannot be used either (its generated autograd function
  has no ``setup_context``: functorch rejects it eagerly and under fake tensors);
* every kernel launch inside those functions an OPAQUE ``torch.library`` custom op with a fake implementation (output
  buffers only: no kernel compile, no device read), so AOTAutograd traces it on fake tensors and Inductor calls the
  real launcher at run time.

:class:`OpaqueKernel` is that launch: OUTSIDE tracing it calls the launcher directly (eager, CUDA-graph capture and the
mega path run exactly the code they ran before, with no dispatcher hop), UNDER tracing it emits the custom op. The op's
real implementation runs with the autograd dispatch keys re-enabled (:func:`autograd_dispatch`), so a launcher whose
implementation differentiates internally (the torch-reference fallbacks, the tests' reference-math stand-in bundles)
still works when the compiled graph calls it.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
from collections.abc import Callable

import torch

__all__ = [
    "OpaqueKernel",
    "allow_in_graph",
    "autograd_dispatch",
    "misaligned",
    "runner_token",
    "tracing",
]

_NAMESPACE = "chi"


def tracing(*tensors) -> bool:
    """Whether this call is being TRACED (Dynamo, or AOTAutograd / make_fx on fake tensors), not executed."""
    if torch.compiler.is_compiling():
        return True
    return (
        torch._guards.detect_fake_mode(tuple(t for t in tensors if isinstance(t, torch.Tensor)))
        is not None
    )


@contextlib.contextmanager
def autograd_dispatch():
    """Re-enable the autograd dispatch keys a custom op's implementation runs without (``AutoDispatchBelowAutograd``), so
    an implementation may build and differentiate a graph of its own (a torch-reference launcher)."""
    keys = [
        k
        for k in (torch._C.DispatchKey.AutogradFunctionality, torch._C.DispatchKey.ADInplaceOrView)
        if torch._C._dispatch_tls_is_dispatch_key_excluded(k)
    ]
    for k in keys:
        torch._C._dispatch_tls_set_dispatch_key_excluded(k, False)
    try:
        yield
    finally:
        for k in keys:
            torch._C._dispatch_tls_set_dispatch_key_excluded(k, True)


def misaligned(x: torch.Tensor, align: int = 16) -> bool:
    """A base off ``align`` bytes. Unknowable while tracing (fake tensors): the compiled graph's launch re-checks the real
    buffers (:class:`OpaqueKernel` re-aligns them). Unwraps a functorch-wrapped tensor (the eager ``torch.func`` split)."""
    if tracing(x):
        return False
    while torch._C._functorch.is_functorch_wrapped_tensor(x):
        x = torch._C._functorch.get_unwrapped(x)
    return x.data_ptr() % align != 0


_RUNNERS: dict[str, object] = {}


def runner_token(runner: object, *, reference: object = None) -> str:
    """A STRING standing for a bundle runner, so the runner can ride through ``allow_in_graph`` autograd functions and a
    custom op's schema (strings are graph constants; arbitrary objects are not). ``str`` passes through (``"kernel"``:
    the launch resolves the bundle itself); ``reference`` (the module's torch runner) -> ``"reference"``; any other object
    (a test's stand-in, ``contract_check``'s runner) is registered under an id token. :func:`resolve_runner` inverts it."""
    if isinstance(runner, str):
        return runner
    if reference is not None and runner is reference:
        return "reference"
    tok = f"obj:{id(runner)}"
    _RUNNERS[tok] = runner
    return tok


def resolve_runner(token: str) -> object | None:
    """The runner registered under ``token`` (:func:`runner_token`), or None for ``"kernel"`` / ``"reference"``."""
    return _RUNNERS.get(token)


def _aligned(t: torch.Tensor, align: int = 16) -> torch.Tensor:
    """``t`` itself, or an aligned copy of a view whose base the compiled graph left off ``align`` bytes (the kernels'
    16-byte base contract; eager callers check it before the launch)."""
    return t if t.data_ptr() % align == 0 else t.clone()


class OpaqueKernel:
    """One kernel launch: ``launch(*args) -> tensor | tuple of tensors`` (type-annotated: the custom op's schema is
    inferred from it; fresh outputs, no input mutated) and ``fake(*args)`` returning outputs of the same shapes / dtypes
    from shape logic only. ``__call__`` runs ``launch`` directly unless :func:`tracing`.

    ``mutates_args`` / ``namespace``: the DESTINATION-passing form (the release inference bundles, ``_backends/cute/planning/compiled_ops.py``): the
    launch writes caller-owned buffers named in ``mutates_args`` and returns ``None`` (nothing to size: the fake is a
    no-op); alignment copies are then off (a copy of a destination would swallow the write)."""

    def __init__(
        self,
        name: str,
        launch: Callable,
        fake: Callable,
        *,
        mutates_args: tuple[str, ...] = (),
        namespace: str = _NAMESPACE,
    ):
        self.name = f"{namespace}::{name}"
        self.launch = launch
        self._argnames = tuple(inspect.signature(launch).parameters)
        schema = torch.library.infer_schema(launch, mutates_args=mutates_args)

        # the op's real implementation runs INSIDE the compiled graph's wrapper, where Dynamo's frame hook is still live: without
        # the disable it compiled the bundle host code and the CuTe DSL's own frames (recompiles of ``cutlass/_mlir_helpers``)
        @torch._dynamo.disable
        @functools.wraps(launch)
        def impl(*args):
            if not mutates_args:
                args = tuple(
                    _aligned(a) if isinstance(a, torch.Tensor) and a.numel() else a for a in args
                )
            with autograd_dispatch():
                return launch(*args)

        self.op = torch.library.custom_op(self.name, impl, mutates_args=mutates_args, schema=schema)
        self.op.register_fake(fake)

    def __call__(self, *args):
        if tracing(*args):
            return self.op(*args)
        return self.launch(*args)


def allow_in_graph(cls):
    """Register an autograd function (``setup_context`` form) with Dynamo as a graph node (see the module docstring)."""
    torch._dynamo.allow_in_graph(cls)
    return cls
