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

"""The memory and shape guard of the CUDA-graph trees on the compiled force vjp.

:class:`ForceVjpCudaGraph` is the route that turns the graphs on for a :class:`~.force_vjp.CompiledForceVjp`;
its fields are the guard's knobs (no environment variable is read). The guard decides once per process, before any
recording, whether the graph pool fits next to the eager peak, and caps the number of recorded input shapes, so the
recordings (and the pool) cannot grow without bound. The decision is the minimum over ranks: every rank takes the same path.

The state is process-wide on purpose: Inductor's cudagraph trees share one pool per process.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable

import torch

__all__ = [
    "admit_shape",
    "hold_for_process",
    "kernel_side_registered",
    "register_kernel_side",
    "warm_cache_tensors",
    "log_state",
    "ForceVjpCudaGraph",
    "begin_shared_step",
    "decide",
    "disable",
    "mark_step",
    "reset",
    "state",
    "warn_once",
]

_LOG = logging.getLogger(__name__)

# The two things graph recording needs from the kernel side, registered by the backend that owns them (the model package imports no
# optimized package, not even lazily): ``hold_for_process(reason)`` keeps the bundles' workspaces alive for as long as a graph
# may replay them, ``warm_cache_tensors(device)`` creates the engines' lazily cached placeholder tensors outside any graph pool.
_KERNEL_SIDE: dict = {"hold_for_process": None, "warm_cache_tensors": None}

_STATE: dict = {"on": None, "shapes": set(), "warned": set(), "calls": 0}
# Several students in ONE step (a composite of models) share the graph pool: ``cudagraph_mark_step_begin`` kills every earlier
# graph output of the pool, so only the FIRST graphed region of a step may mark it. ``begin_shared_step`` re-arms the mark
# per composite forward; a single model never calls it and marks before every region.
_STEP: dict = {"shared": False, "marked": False}


def register_kernel_side(
    *, hold_for_process: Callable[[str], None], warm_cache_tensors: Callable
) -> None:
    """Register the kernel-side hooks graph recording needs (called by the backend that owns them; tests register stubs)."""
    _KERNEL_SIDE.update(hold_for_process=hold_for_process, warm_cache_tensors=warm_cache_tensors)


def kernel_side_registered() -> bool:
    return all(v is not None for v in _KERNEL_SIDE.values())


def require_kernel_side(route: str) -> None:
    """A graph route with nothing registered would record without its workspace hold and cache warm-up: refuse instead."""
    if not kernel_side_registered():
        raise RuntimeError(
            f"{route}: graph recording needs the kernel side's hold_for_process and warm_cache_tensors, registered with "
            "cuda_graph_guard.register_kernel_side; none is registered: import "
            "nvalchemi_models.models.chi._backends.cute.training.graph_kernel_side first, or use enabled=False"
        )


def hold_for_process(reason: str) -> None:
    """Keep the kernel bundles' workspaces alive for the rest of the process (the cudagraph trees record them)."""
    require_kernel_side("hold_for_process")
    _KERNEL_SIDE["hold_for_process"](reason)


def warm_cache_tensors(device) -> None:
    """Create the engines' lazily cached placeholder tensors now, outside any cudagraph record."""
    require_kernel_side("warm_cache_tensors")
    _KERNEL_SIDE["warm_cache_tensors"](device)


@dataclasses.dataclass(frozen=True)
class ForceVjpCudaGraph:
    """CUDA-graph trees on the compiled force vjp's head region (apply after :class:`~.force_vjp.CompiledForceVjp`).

    ``enabled``: record the region under cudagraph trees; the memory and shape guards can still fall back to the un-graphed
    compiled region. ``force``: skip the memory guard and also graph the two-region form (for comparing graphed and un-graphed runs).
    ``pool_ratio``: graph-pool bytes per byte of the eager region's peak allocation (the default 0.15 leaves
    headroom above the pool sizes seen on the shapes this route was run on). ``margin_gib``: extra free memory the pool needs. ``max_shapes``: recorded input-shape signatures before
    further shapes run un-graphed.
    """

    enabled: bool = True
    force: bool = False
    pool_ratio: float = 0.15
    margin_gib: float = 4.0
    max_shapes: int = 4

    def __post_init__(self) -> None:
        if self.pool_ratio < 0 or self.margin_gib < 0:
            raise ValueError("ForceVjpCudaGraph: pool_ratio and margin_gib must be >= 0")
        if self.max_shapes < 1:
            raise ValueError("ForceVjpCudaGraph: max_shapes must be >= 1")

    def apply(self, model) -> str:
        """Attach the graph settings to the model's force vjp; returns the route summary line."""
        if self.enabled:
            require_kernel_side("ForceVjpCudaGraph")
        split = getattr(model, "force_vjp", None)
        if split is None or not hasattr(split, "set_cuda_graph"):
            raise RuntimeError(
                "ForceVjpCudaGraph needs a CompiledForceVjp applied first (the graph records the split's compiled regions)"
            )
        split.set_cuda_graph(self if self.enabled else None)
        if not self.enabled:
            return "force vjp cuda graph: off"
        return (
            f"force vjp cuda graph: on (pool ratio {self.pool_ratio}, margin {self.margin_gib} GiB, "
            f"max {self.max_shapes} shapes{', memory guard skipped' if self.force else ''})"
        )


def reset() -> None:
    """Forget every decision and recorded shape (tests, and a process that rebuilds its models)."""
    _STATE.update(on=None, shapes=set(), warned=set(), calls=0)
    _STEP.update(shared=False, marked=False)


def state() -> dict:
    """The guard's decision (``on``: None = not decided yet) and the recorded shape count, for the route-engagement log."""
    return {"on": _STATE["on"], "shapes": len(_STATE["shapes"]), "calls": _STATE["calls"]}


def begin_shared_step() -> None:
    """Called once per step by a composite of models: the next graphed region marks the step, later ones do not."""
    _STEP["shared"] = True
    _STEP["marked"] = False


def mark_step() -> None:
    """Tell the trees a new step starts: the previous step's graph outputs are dead, so the trees replay instead of recording."""
    if _STEP["shared"]:
        if _STEP["marked"]:
            return
        _STEP["marked"] = True
    torch.compiler.cudagraph_mark_step_begin()


def warn_once(key: str, msg: str, *args) -> None:
    if key in _STATE["warned"]:
        return
    _STATE["warned"].add(key)
    _LOG.warning(msg, *args)


def disable(reason: str) -> None:
    """Switch the graphs off for this process (one warning). Used when graph outputs would be kept across steps: with gradient
    accumulation the first microbatch's ``.grad`` IS a pool tensor that the next microbatch's replay overwrites."""
    _STATE["on"] = False
    warn_once("disabled", "cudagraph trees OFF for the force vjp: %s", reason)


def decide(settings, prewarm: Callable[[], None], what: str, state: dict | None = None) -> bool:
    """Once per process, BEFORE any recording: run the eager prewarm, measure its peak, and decide whether the graph pool fits (no
    capture OOM, which can leave the pool in a bad state). The pool holds about the region's activations, so the need is
    ``pool_ratio x`` the eager peak plus the margin, against the free device memory (including the allocator's free cache). An OOM
    in the eager prewarm (outside any capture, safe to catch) means it does not fit either. The decision is the MIN over ranks.

    ``settings`` is any object with ``pool_ratio`` / ``margin_gib`` / ``force`` (the two graph routes). ``state`` is the caller's
    decision record (``{"on": None | bool}``; default: the force vjp's)."""
    state = _STATE if state is None else state
    if state.get("on") is not None:
        return bool(state["on"])
    fits, why = True, ""
    try:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        prewarm()
        peak = torch.cuda.max_memory_allocated() - base
        free = torch.cuda.mem_get_info()[0] + (
            torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        )
        need = settings.pool_ratio * peak + settings.margin_gib * 2**30
        why = f"eager region peak {peak / 2**30:.1f} GiB, pool need ~{need / 2**30:.1f} GiB, free {free / 2**30:.1f} GiB"
        if free < need and not settings.force:
            fits = False
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        fits, why = False, "the eager prewarm ran out of memory"
    ok = torch.tensor([1 if fits else 0], device="cuda")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
    on = bool(ok.item())
    if on:
        _LOG.info("cudagraph trees ON for %s (%s)", what, why)
    elif fits:
        warn_once(
            "mem-rank:" + what,
            "cudagraph trees OFF for %s: another rank's pool does not fit (this rank: %s)",
            what,
            why,
        )
    else:
        warn_once(
            "mem:" + what,
            "cudagraph trees OFF for %s, falling back to the un-graphed compiled region: %s",
            what,
            why,
        )
    state["on"] = on
    return on


def admit_shape(
    settings, signature: tuple, prewarm: Callable[[], None], shapes: set | None = None
) -> bool:
    """Whether a step with this input-shape signature may run under the graph. A new signature once ``max_shapes`` are recorded runs
    the un-graphed compiled region with one warning; a signature that grows after the first recording builds its shape-keyed kernel
    caches eagerly, outside the pool. ``shapes``: the caller's recorded signatures (default: the force vjp's)."""
    shapes = _STATE["shapes"] if shapes is None else shapes
    if signature not in shapes:
        if len(shapes) >= settings.max_shapes:
            warn_once(
                "shapes",
                "cudagraph trees: a step with new input shapes after %d recorded shapes runs un-graphed "
                "(max_shapes); further such steps are not logged",
                settings.max_shapes,
            )
            return False
        shapes.add(signature)
        prewarm()
    return True


def log_state(every: int = 25) -> None:
    """Every ``every`` graphed calls: the recording counters and the reserved memory (a recording count that keeps growing is a
    re-record storm; the pool is the memory cost of the graphs)."""
    _STATE["calls"] += 1
    if _STATE["calls"] % every != 1:
        return
    from torch._dynamo.utils import counters

    rec = {k: int(v) for k, v in counters["inductor"].items() if "cudagraph" in k}
    _LOG.info(
        "cudagraph trees: call %d recordings %s reserved %.1f GiB peak %.1f GiB",
        _STATE["calls"], rec, torch.cuda.memory_reserved() / 2**30, torch.cuda.max_memory_allocated() / 2**30,
    )  # fmt: skip
