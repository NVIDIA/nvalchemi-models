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

"""CUDA-graph trees on the compiled train step of a direct-head model.

A direct-head step (forward + loss, no autograd force) has static shapes in production (a fixed pack count), so the compiled step can
be replayed under Inductor's cudagraph trees. :class:`DirectStepCudaGraph` is the route; its fields are the knobs (no environment
variable is read). The route owns no model code: the caller hands :func:`prepare` the step function
``train_step(batch) -> {"loss": {name: tensor, ...}}`` (forward + loss of one batch), and gets back the callable to run this step.

The step is graphed only when it is safe:

* the memory guard (:func:`.cuda_graph_guard.decide`) decides once per process, before any recording, whether the pool fits next to
  the eager peak (the decision is the minimum over ranks, so every rank takes the same path);
* a shape cap: at most ``max_shapes`` recorded input signatures, further shapes run the plain compiled step, and each new signature
  gets its own eager prewarm first (a shape-keyed kernel cache first created inside a pool-bound warmup raises "tensor(s) in the
  cudagraph pool not tracked as outputs");
* evaluation always runs the plain step (rare, other shapes).

Gradient-head models are not covered (their force vjp has its own graph route, :class:`~.cuda_graph_guard.ForceVjpCudaGraph`).
"""

from __future__ import annotations

import dataclasses
import logging
import re
from collections.abc import Callable
from typing import Any

import torch

from . import cuda_graph_guard as guard

__all__ = [
    "DirectStepCudaGraph",
    "disable",
    "disable_direct_step_graph",
    "prepare",
    "prepare_direct_step_graph",
    "recover",
    "recover_direct_step_graph",
    "shutdown",
    "shutdown_direct_step_graph",
    "stats_line",
    "direct_step_graph_stats_line",
]

_LOG = logging.getLogger(__name__)
_WHAT = "the direct train step"
_RECOVERABLE = ("cudagraph pool", "not allocated in pool", "overwritten by a subsequent run")


@dataclasses.dataclass(frozen=True)
class DirectStepCudaGraph:
    """CUDA-graph trees on a direct-head model's compiled train step (apply with ``prepare_for_training``, then call :func:`prepare`
    once per step). ``enabled``: record the step under cudagraph trees. ``force``: skip the memory guard. ``pool_ratio`` /
    ``margin_gib`` / ``max_shapes``: as :class:`~.cuda_graph_guard.ForceVjpCudaGraph`. ``debug_allocator``: record the allocator's
    python stacks at the first graphed step and, on a recording failure, log the allocation that owns each ptr outside the pool.
    ``inductor_options``: extra ``torch.compile`` options as ``(key, value)`` pairs (a precision policy passes its own here).
    """

    enabled: bool = True
    force: bool = False
    pool_ratio: float = 0.15
    margin_gib: float = 4.0
    max_shapes: int = 4
    debug_allocator: bool = False
    inductor_options: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.pool_ratio < 0 or self.margin_gib < 0:
            raise ValueError("DirectStepCudaGraph: pool_ratio and margin_gib must be >= 0")
        if self.max_shapes < 1:
            raise ValueError("DirectStepCudaGraph: max_shapes must be >= 1")

    def apply(self, model) -> str:
        """Attach the route's state to the model (``model.direct_step_graph``); returns the route summary line."""
        if getattr(model, "_has_gradient_head", False):
            raise RuntimeError(
                "DirectStepCudaGraph covers direct-head models; a gradient head's force backward graphs through ForceVjpCudaGraph"
            )
        if self.enabled:
            guard.require_kernel_side("DirectStepCudaGraph")
        model.direct_step_graph = _State(self)
        if not self.enabled:
            return "direct step cuda graph: off"
        return (
            f"direct step cuda graph: on (pool ratio {self.pool_ratio}, margin {self.margin_gib} GiB, max {self.max_shapes} shapes"
            f"{', memory guard skipped' if self.force else ''})"
        )


class _State:
    """Per-model graph state: the decision, the recorded signatures, the step counters and the compiled step functions."""

    def __init__(self, route: DirectStepCudaGraph):
        self.route = route
        self.record: dict = {"on": None}
        self.shapes: set = set()
        self.steps = 0
        self.graphed = 0
        self.capped = 0
        self.fns: dict = {}


def _state(model) -> _State | None:
    return getattr(getattr(model, "module", model), "direct_step_graph", None)


def _rank() -> int:
    d = torch.distributed
    return d.get_rank() if d.is_available() and d.is_initialized() else 0


def stats_line(model) -> str:
    """One line for the log: this rank's graphed-step fraction, recorded signatures, state."""
    st = _state(model)
    n, g = st.steps, st.graphed
    on = {True: "ON", False: "OFF", None: "undecided"}[st.record["on"]]
    return (
        f"rank {_rank()}: direct step cudagraph {on}: {g}/{n} training steps graphed ({(100.0 * g / n) if n else 0.0:.0f} %), "
        f"{len(st.shapes)} signatures recorded, {st.capped} steps over the {st.route.max_shapes}-shape cap ran plain"
    )


def disable(model, reason: str) -> None:
    """Switch the graphs off for this model (one warning), and the force vjp's too. Used with gradient accumulation: the first
    microbatch's ``.grad`` would be a pool tensor that the next microbatch's replay overwrites."""
    st = _state(model)
    if st is not None:
        st.record["on"] = False
    guard.warn_once(
        "dcg-disabled",
        "rank %d: cudagraph trees OFF for the direct train step: %s",
        _rank(),
        reason,
    )
    guard.disable(reason)


def describe_pool_failure(msg: str) -> list[str]:
    """Debug aid: map the storage ptrs a "not allocated in pool" error names to the allocation that owns them (its python stack)."""
    ptrs = [int(x) for x in re.findall(r"\b(\d{9,})\b", msg.split("should be:")[-1])]
    lines: list[str] = []
    try:
        snap = torch.cuda.memory._snapshot()
    except Exception as e:  # noqa: BLE001
        return [f"no allocator snapshot: {e}"]
    for p in ptrs:
        hit = "no allocator segment (non-allocator memory)"
        for seg in snap["segments"]:
            if seg["address"] <= p < seg["address"] + seg["total_size"]:
                off = seg["address"]
                hit = f"segment {seg['address']:#x}: block not found"
                for blk in seg["blocks"]:
                    if off <= p < off + blk["size"]:
                        frames = " <- ".join(
                            f"{f['filename'].rsplit('/', 1)[-1]}:{f['line']}:{f['name']}"
                            for f in blk.get("frames", [])[:8]
                        )
                        hit = f"{blk['state']} size {blk['size']}: {frames or 'no stack (history off)'}"
                        break
                    off += blk["size"]
                break
        lines.append(f"ptr {p}: {hit}")
    return lines


def recover(model, exc: BaseException) -> bool:
    """A cudagraph-trees failure while RECORDING the step (the pool-tracking checks run after the eager warmup, before any capture):
    switch the graphs off for this model (one warning) so the caller can rerun the step with the plain compiled function
    :func:`prepare` returns next. False = not a cudagraph failure (re-raise)."""
    st = _state(model)
    msg = str(exc)
    if st is None or st.record["on"] is not True or not any(k in msg for k in _RECOVERABLE):
        return False
    st.record["on"] = False
    if st.route.debug_allocator:
        for line in describe_pool_failure(msg):
            guard.warn_once(f"dcg-debug-{line[:40]}", "cudagraph pool failure: %s", line)
    guard.warn_once(
        "dcg-recover",
        "rank %d: cudagraph trees OFF for the direct train step after a recording failure (this rank only: the other ranks keep "
        "their own state): %s",
        _rank(),
        msg[:200],
    )
    return True


def shutdown(model) -> None:
    """End of training: release the cudagraph pools COLLECTIVELY (all ranks, between barriers) before the process group and the CUDA
    context go away. Without it a multi-rank run can hang at process exit (the NCCL watchdog stuck in CudaEventDestroy)."""
    st = _state(model)
    if (st is None or st.record["on"] is not True) and guard.state()["on"] is not True:
        return
    dist = torch.distributed
    torch.cuda.synchronize()
    if st is not None:
        _LOG.info("%s", stats_line(model))
    if dist.is_available() and dist.is_initialized():
        flag = torch.tensor(
            [1 if st is not None and st.record["on"] else 0, st.graphed if st is not None else 0],
            device="cuda",
        )
        gathered = [torch.zeros_like(flag) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, flag)  # collective: every rank runs shutdown together
        on = [int(g[0]) for g in gathered]
        if len(set(on)) > 1 and _rank() == 0:
            _LOG.warning(
                "direct step cudagraph: ranks DISAGREE on the final on/off state %s (graphed steps per rank %s)",
                on,
                [int(g[1]) for g in gathered],
            )
        dist.barrier()
    from torch._inductor.cudagraph_trees import reset_cudagraph_trees

    reset_cudagraph_trees()
    torch.cuda.synchronize()
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _signature(batch) -> tuple:
    """The shapes the compiled graphs are specialised on (one recording per signature)."""
    fields = (
        vars(batch)
        if hasattr(batch, "__dict__")
        else {f: getattr(batch, f) for f in batch.__dataclass_fields__}
    )
    return tuple((k, tuple(v.shape)) for k, v in fields.items() if torch.is_tensor(v))


def _compiled(st: _State, train_step: Callable, graph: bool) -> Callable:
    """The train step compiled with / without cudagraph trees, kept on the model state (EMA deepcopies get their own)."""
    key = (train_step, graph)
    fn = st.fns.get(key)
    if fn is None:
        options = dict(st.route.inductor_options)
        if graph:
            options["triton.cudagraphs"] = True
            guard.hold_for_process(
                "direct_step_graph cudagraph trees"
            )  # the bundles' workspaces stay held (the trees record them)
        fn = st.fns[key] = torch.compile(train_step, fullgraph=False, options=options or None)
    return fn


def _eager_prewarm(model, train_step: Callable, batch) -> None:
    """One EAGER step + backward (``autograd.grad``: nothing accumulated), outside any cudagraph pool, so every lazily cached
    kernel-side tensor (parameter tails, dummies, shape-keyed workspaces) exists before the trees' warmup."""
    inner = getattr(model, "module", model)
    guard.warm_cache_tensors(
        next(inner.parameters()).device
    )  # placeholders of engine variants the eager step may not reach
    # the step flips ``pos.requires_grad_`` IN PLACE on the batch it is given: run it on a copy whose positions / cell are clones, or
    # the real step that follows would take the position-gradient route (a different backward than the un-graphed step's)
    adapted = inner.adapt_input(batch)
    if dataclasses.is_dataclass(adapted):
        clones = {
            f: getattr(adapted, f).detach().clone()
            for f in ("pos", "cell")
            if torch.is_tensor(getattr(adapted, f, None))
        }
        adapted = dataclasses.replace(adapted, **clones)
    out = train_step(adapted)
    loss = sum(v.float().sum() for v in out["loss"].values())
    torch.autograd.grad(loss, [p for p in inner.parameters() if p.requires_grad], allow_unused=True)
    torch.cuda.synchronize()


def prepare(model, train_step: Callable, batch, *, training: bool = True) -> Callable:
    """The function to run THIS step with: ``train_step`` compiled, under cudagraph trees when the guards allow (the step boundary is
    marked then). ``model`` is the module or the DDP wrapper around it, with the route applied; without the route, or off CUDA, or in
    evaluation, the plain compiled step is returned."""
    st = _state(model)
    inner = getattr(model, "module", model)
    if st is None:
        raise RuntimeError(
            "direct step graph: apply DirectStepCudaGraph to the model first (prepare_for_training)"
        )
    use = (
        training
        and st.route.enabled
        and torch.cuda.is_available()
        and next(inner.parameters()).is_cuda
    )
    if training:
        st.steps += 1
    if use and st.record["on"] is None and st.route.debug_allocator:
        torch.cuda.memory._record_memory_history(max_entries=200000, stacks="python")
    if use:
        sig = _signature(batch)
        guard.decide(
            st.route, lambda: _eager_prewarm(model, train_step, batch), _WHAT, state=st.record
        )
        use = bool(st.record["on"])
        if (
            use
            and sig not in st.shapes
            and not guard.admit_shape(
                st.route, sig, lambda: _eager_prewarm(model, train_step, batch), shapes=st.shapes
            )
        ):
            use = False
            st.capped += 1
    fn = _compiled(st, train_step, use)
    if use:
        st.graphed += 1
        torch.compiler.cudagraph_mark_step_begin()  # a new step: the previous step's graph outputs are dead
        guard.log_state()  # every 25th graphed call: recordings (flat = replaying) and memory
    if training and st.steps % 100 == 0:
        _LOG.info("%s", stats_line(model))
    return fn


# The training driver of the route under names that say what they act on (the short names above stay the module's own).
prepare_direct_step_graph = prepare
recover_direct_step_graph = recover
shutdown_direct_step_graph = shutdown
disable_direct_step_graph = disable
direct_step_graph_stats_line = stats_line
