# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible SevenNet energy operator backed by the CuTe engine.

``sevennet_cute_energy`` returns per-system and per-atom energies; its autograd
formula gives the gradient with respect to ``edge_vectors`` from the per-edge
energy gradients the engine computes in the same call.

The engine (folded weights, kernels and graph plans) belongs to the prepared
owner of one frozen snapshot, which registers it here under an integer handle:
the operator only looks it up. The owner's state guards reject a snapshot whose
parameters changed, so the folded weights never go stale silently. Parameter
gradients and second derivatives are not provided; those requests belong to
canonical execution.
"""

from __future__ import annotations

import itertools
import threading
import weakref

import torch
from torch import Tensor  # Runtime custom-op schemas resolve this annotation.

__all__ = (
    "announce_neighbor_list",
    "cute_capable_device",
    "register_engine",
    "sevennet_cute_energy",
)

# handle -> engine, alive as long as an owner holds it. No lock: handles are unique and
# an entry is written once, before the handle reaches any operator call.
_ENGINES: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_HANDLES = itertools.count()
_ANNOUNCED = (
    threading.local()
)  # the neighbor list the owner authenticated for this thread's next call


def cute_capable_device(device: torch.device) -> bool:
    """Whether the CuTe kernels support ``device`` (CUDA, compute capability 8.x or 9.x)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device)[0] in (8, 9)


def register_engine(engine) -> int:
    """Register an owner's engine and return the handle its operator calls carry."""
    handle = next(_HANDLES)
    _ENGINES[handle] = engine
    return handle


def announce_neighbor_list(
    revision: int | None,
    *,
    images: bool,
    verify: bool,
    edge_index: Tensor,
    atomic_numbers: Tensor,
) -> None:
    """Tell the operator which neighbor-list revision the raw batch of the coming call is.

    The owner calls this outside every compiled calculation, where it sees the caller's
    tensors. The next operator call of this thread consumes the announcement, and
    accepts the revision only for inputs that still are those tensors' storage, so an
    announcement cannot be applied to another graph or to a later, unannounced call.
    A revision names a neighbor list, not an engine: a compiled calculation evaluates a
    private copy of the owner, whose engine receives the same announcement.
    """
    _ANNOUNCED.value = (
        revision,
        images,
        verify,
        weakref.ref(edge_index),
        weakref.ref(atomic_numbers),
    )


def _announced(edge_index: Tensor, atomic_numbers: Tensor):
    """(revision, images, verify) announced for exactly these operator inputs, else no guarantee."""
    value = getattr(_ANNOUNCED, "value", None)
    _ANNOUNCED.value = None  # one announcement serves one call: a later direct call has none
    if value is not None and value[0] is not None:
        # a live tensor owns its storage: the same address and layout is the same data
        for reference, tensor in ((value[3], edge_index), (value[4], atomic_numbers)):
            raw = reference()
            if (
                raw is None
                or raw.shape != tensor.shape
                or raw.dtype != tensor.dtype
                or raw.device != tensor.device
                or raw.data_ptr() != tensor.data_ptr()
            ):
                break
        else:
            return value[0], value[1], value[2]
    return None, False, False


@torch.library.custom_op(
    "nvalchemi_models::_sevennet_cute_energy",
    mutates_args=(),
    device_types="cuda",
)
def _energy_op(
    edge_vectors: Tensor,
    atomic_numbers: Tensor,
    batch_idx: Tensor,
    batch_ptr: Tensor,
    edge_index: Tensor,
    task_index: Tensor | None,
    handle: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Energies [B] and atomic energies [N] (fp64) and dE/d(edge_vectors) [E, 3] (fp32)."""
    from nvalchemi_models.models.sevennet._backends.cute.graph import Graph

    device = edge_vectors.device
    num_systems = batch_ptr.shape[0] - 1
    num_atoms = atomic_numbers.shape[0]
    num_edges = edge_vectors.shape[0]
    if num_atoms == 0:
        return (
            torch.zeros(num_systems, dtype=torch.float64, device=device),
            torch.zeros(0, dtype=torch.float64, device=device),
            torch.zeros(num_edges, 3, dtype=torch.float32, device=device),
        )
    engine = _ENGINES.get(handle)
    if engine is None:
        raise RuntimeError("the SevenNet CuTe engine of this operator call no longer exists")
    task = (
        task_index.reshape(()).long()
        if task_index is not None
        else torch.zeros((), dtype=torch.long, device=device)
    )
    # Engine convention: messages aggregate at dst (receiver); the vector points from dst to
    # src. The index tensors are passed as prepared (no per-call widening): a reused plan does
    # not read them, and planning widens what it needs.
    revision, images, verify = _announced(edge_index, atomic_numbers)
    graph = Graph(
        edge_vec=edge_vectors.detach().neg(),
        dst=edge_index[1],
        src=edge_index[0],
        Z=atomic_numbers,
        batch=batch_idx,
        modal=task.expand(num_systems).contiguous(),
        volume=torch.ones(num_systems, dtype=torch.float64, device=device),
        n_struct=num_systems,
        revision=revision,
        images=images,
        verify=verify,
    )
    energy, atomic, edge_grad = engine(graph)
    # d E / d edge_vectors = -(d E / d engine vector)
    return energy, atomic, edge_grad.neg().to(torch.float32)


@_energy_op.register_fake
def _energy_fake(
    edge_vectors,
    atomic_numbers,
    batch_idx,
    batch_ptr,
    edge_index,
    task_index,
    handle,
):
    num_systems = batch_ptr.shape[0] - 1
    return (
        edge_vectors.new_empty((num_systems,), dtype=torch.float64),
        edge_vectors.new_empty((atomic_numbers.shape[0],), dtype=torch.float64),
        edge_vectors.new_empty((edge_vectors.shape[0], 3), dtype=torch.float32),
    )


@torch.library.custom_op(
    "nvalchemi_models::_sevennet_cute_energy_backward",
    mutates_args=(),
    device_types="cuda",
)
def _energy_backward_op(
    grad_energy: Tensor,
    grad_atomic: Tensor,
    has_atomic: bool,
    edge_grad: Tensor,
    batch_idx: Tensor,
    batch_ptr: Tensor,
    edge_index: Tensor,
    edge_vectors: Tensor,
) -> Tensor:
    """Vector-Jacobian product for ``edge_vectors``.

    ``edge_vectors`` is not read; it makes the result depend on the vectors, so that a
    second derivative reaches this operator's autograd formula, which rejects it.

    Atomic energies are differentiated through their system totals: the atomic-energy
    cotangent (``grad_atomic``, read only when ``has_atomic``) must be uniform within
    each system (the derivative of a per-atom weighted sum is not available from the
    engine). The usual force and stress calculation differentiates the total energy
    alone: autograd then supplies no atomic-energy cotangent, and nothing is read back.
    """
    receiver_system = batch_idx[edge_index[1]]
    weight = grad_energy.to(torch.float64)
    if has_atomic:
        per_atom = grad_atomic.to(torch.float64)
        system = batch_idx.long()
        num_systems = batch_ptr.shape[0] - 1
        low = torch.full((num_systems,), float("inf"), dtype=torch.float64, device=per_atom.device)
        high = torch.full_like(low, -float("inf"))
        low = low.scatter_reduce(0, system, per_atom, "amin")
        high = high.scatter_reduce(0, system, per_atom, "amax")
        if bool(((high - low).abs() > 1e-12 * high.abs().clamp_min(1.0)).any()):
            raise NotImplementedError(
                "the CuTe SevenNet route differentiates atomic energies only through their "
                "system totals; use canonical execution for per-atom energy derivatives"
            )
        weight = weight + torch.where(torch.isfinite(low), low, torch.zeros_like(low))
    return (edge_grad.to(torch.float64) * weight[receiver_system, None]).to(edge_grad.dtype)


@_energy_backward_op.register_fake
def _energy_backward_fake(
    grad_energy, grad_atomic, has_atomic, edge_grad, batch_idx, batch_ptr, edge_index, edge_vectors
):
    return torch.empty_like(edge_grad)


def _setup_context(ctx, inputs, output):
    edge_vectors, _, batch_idx, batch_ptr, edge_index, *_ = inputs
    ctx.save_for_backward(output[2], batch_idx, batch_ptr, edge_index, edge_vectors)
    ctx.mark_non_differentiable(output[2])
    ctx.set_materialize_grads(False)


def _backward(ctx, grad_energy, grad_atomic, grad_edge):
    edge_grad, batch_idx, batch_ptr, edge_index, edge_vectors = ctx.saved_tensors
    if grad_energy is None:
        grad_energy = edge_grad.new_zeros(batch_ptr.shape[0] - 1, dtype=torch.float64)
    has_atomic = grad_atomic is not None
    grad_vectors = _energy_backward_op(
        grad_energy,
        grad_atomic if has_atomic else grad_energy,
        has_atomic,
        edge_grad,
        batch_idx,
        batch_ptr,
        edge_index,
        edge_vectors,
    )
    return grad_vectors, None, None, None, None, None, None


def _no_double_backward(ctx, grad):
    raise NotImplementedError(
        "the CuTe SevenNet route has no second derivatives; use canonical execution"
    )


torch.library.register_autograd(
    "nvalchemi_models::_sevennet_cute_energy", _backward, setup_context=_setup_context
)
torch.library.register_autograd(
    "nvalchemi_models::_sevennet_cute_energy_backward",
    _no_double_backward,
    setup_context=lambda ctx, inputs, output: None,
)


def sevennet_cute_energy(handle: int, inputs):
    """Evaluate ``(energy [B], atomic_energies [N])`` in float64 through the CuTe engine.

    ``handle`` comes from :func:`register_engine`.
    """
    energy, atomic, _ = _energy_op(
        inputs["edge_vectors"],
        inputs["atomic_numbers"],
        inputs["batch_idx"],
        inputs["batch_ptr"],
        inputs["edge_index"],
        inputs.get("task_index"),
        handle,
    )
    return energy, atomic
