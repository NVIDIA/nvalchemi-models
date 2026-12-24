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

"""A bundle's stage DAG and its hand-written CUDA-graph capture (design section 2c rule 1 and section 7 graph policy).

A bundle is a small dependency DAG of stage functions. The kernel generator optimises INTERNAL kernels only; the DAG and
:func:`capture_dag` are written by hand here: stable, small, reviewable. Independent branches (the list-heads || dense-group
attention once split kernels exist; today the backward's geometry-cotangent accumulation beside the qkv backward GEMM) run
on side streams, forked from and joined to the capture stream with events, so the captured graph carries real parallel
branches. ``Dag.run`` executes the same nodes in the fixed topological (insertion) order on ONE stream, so
``replay == eager`` is the contract (bitwise: concurrent nodes touch disjoint buffers, which the plans guarantee by giving
every branch its own workspace slices).

Typical use::

    dag = Dag()
    dag.add("s1", lambda: ..., branch=None)
    dag.add("attn_list", ..., deps=("s1",), branch="list")      # concurrent with attn_dense
    dag.add("attn_dense", ..., deps=("s1",), branch="dense")
    dag.add("s3a", ..., deps=("attn_list", "attn_dense"))
    dag.run()                                  # eager, one stream, insertion order
    cap = capture_dag(dag)                     # one CUDA graph, branches on side streams
    cap.replay()

Imports only stdlib and torch.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import torch

from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import count_graph

__all__ = ["CapturedDag", "Dag", "Node", "capture_dag", "check_stage_order"]


@dataclass(frozen=True)
class Node:
    """One stage: ``fn()`` launches its kernels on the current stream; ``deps`` are node names (all earlier nodes);
    ``branch`` names the side stream it runs on (``None`` = the main stream)."""

    name: str
    fn: Callable[[], object]
    deps: tuple[str, ...] = ()
    branch: str | None = None


@dataclass
class Dag:
    """Nodes in a topological order (a node's ``deps`` must already be added)."""

    nodes: list[Node] = field(default_factory=list)

    def add(
        self,
        name: str,
        fn: Callable[[], object],
        deps: Iterable[str] = (),
        branch: str | None = None,
    ) -> Node:
        if any(n.name == name for n in self.nodes):
            raise ValueError(f"duplicate DAG node {name!r}")
        deps = tuple(deps)
        known = {n.name for n in self.nodes}
        missing = [d for d in deps if d not in known]
        if missing:
            raise ValueError(f"DAG node {name!r}: dependencies {missing} are not earlier nodes")
        node = Node(name, fn, deps, branch)
        self.nodes.append(node)
        return node

    def extend(
        self,
        other: Dag,
        prefix: str = "",
        after: str | Iterable[str] | None = None,
        roots: dict | None = None,
    ) -> tuple[str, ...]:
        """Append ``other``'s nodes (names prefixed); nodes without a dependency wait on ``after`` (node name(s) of
        ``self``), or on ``roots[name]`` for the dependency-free nodes ``roots`` names (an earlier anchor: e.g. a layer's
        input-only prep rooted on the geometry). Returns the SINK names (nodes nothing in ``other`` depends on, prefixed):
        chain the next block on them."""
        after_t = (after,) if isinstance(after, str) else tuple(after or ())
        roots = roots or {}
        used = {d for n in other.nodes for d in n.deps}
        for n in other.nodes:
            root = roots.get(n.name)
            deps = tuple(prefix + d for d in n.deps) or (
                tuple(root) if root is not None else after_t
            )
            self.add(prefix + n.name, n.fn, deps, n.branch)
        return tuple(prefix + n.name for n in other.nodes if n.name not in used)

    def ancestors(self) -> dict[str, frozenset[str]]:
        """``node -> every node it transitively depends on`` (nodes are in topological order)."""
        anc: dict[str, frozenset[str]] = {}
        for n in self.nodes:
            acc: set[str] = set()
            for d in n.deps:
                acc.add(d)
                acc |= anc[d]
            anc[n.name] = frozenset(acc)
        return anc

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(n.name for n in self.nodes)

    @property
    def branches(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(n.branch for n in self.nodes if n.branch is not None))

    def run(self) -> None:
        """Eager: every node in insertion order on the current stream (no events, no side streams). Under an active profiler every node runs inside a
        ``dag.<name>`` range (the lsys stage breakdown)."""
        prof = torch.autograd._profiler_enabled()
        n = None
        try:
            for n in self.nodes:
                if prof:
                    with torch.profiler.record_function(f"dag.{n.name}"):
                        n.fn()
                else:
                    n.fn()
        except torch.OutOfMemoryError as exc:
            exc.stage = n.name  # which stage ran out of device memory (``OptimizedPipeline.run`` turns it into a typed refusal)
            raise

    def run_branched(self, streams: dict[str, torch.cuda.Stream] | None = None) -> None:
        """Eager with the real fork / join on side streams (what the graph captures); results are bitwise ``run``'s."""
        _drive(self, streams or {b: torch.cuda.Stream() for b in self.branches})


def _drive(dag: Dag, streams: dict[str, torch.cuda.Stream]) -> None:
    """Issue every node: a node on a branch waits (event) for the producers on other streams, then runs on its stream;
    at the end the main stream waits for every side stream (the join). Works eagerly and under graph capture."""
    main = torch.cuda.current_stream()
    done: dict[str, tuple[torch.cuda.Event, str | None]] = {}
    for n in dag.nodes:
        stream = streams[n.branch] if n.branch is not None else main
        for d in n.deps:
            ev, dbranch = done[d]
            if dbranch != n.branch:
                stream.wait_event(ev)
        with torch.cuda.stream(stream):
            n.fn()
            ev = torch.cuda.Event()
            ev.record(stream)
        done[n.name] = (ev, n.branch)
    for b, s in streams.items():
        if any(n.branch == b for n in dag.nodes):
            ev = torch.cuda.Event()
            ev.record(s)
            main.wait_event(ev)


def check_stage_order(dag: Dag, stages: Iterable[Iterable[str]]) -> None:
    """Prove a stage-lifetime arena overlay against the DAG: ``stages`` are lists of node names in time order; every node of
    stage ``i`` must be an ANCESTOR (a dependency path, not merely an earlier insertion) of every node of stage ``i + 1``.
    Then no node of one stage can run concurrently with a node of the next (side-stream branches included), so slices whose
    live ranges are confined to different stages may share storage. Raises ``RuntimeError`` naming the first offending pair."""
    anc = dag.ancestors()
    groups = [list(g) for g in stages]
    for a, b in zip(groups, groups[1:], strict=False):
        for nb in b:
            missing = [na for na in a if na not in anc[nb]]
            if missing:
                raise RuntimeError(
                    f"arena overlay: node {nb!r} is not ordered after {missing[0]!r} by a dependency path (side-stream branch)"
                )


class CapturedDag:
    """A captured bundle graph: :meth:`replay` launches it; the buffers it captured must be refilled in place."""

    def __init__(
        self, graph: torch.cuda.CUDAGraph, dag: Dag, streams: dict[str, torch.cuda.Stream]
    ) -> None:
        self.graph, self.dag, self.streams = graph, dag, streams

    def replay(self) -> None:
        self.graph.replay()


def capture_dag(
    dag: Dag,
    *,
    pool=None,
    stream: torch.cuda.Stream | None = None,
    warmup: int = 1,
) -> CapturedDag:
    """Capture ``dag`` into one CUDA graph, branches on side streams.

    ``warmup`` eager runs first (lazy kernel compiles / loads must not happen inside a capture). The nodes must not
    allocate, sync or compile (the plans pre-size every workspace in the arena); a node that does fails the capture.
    ``pool``: a ``torch.cuda.graph_pool_handle()`` to share with other graphs of the bundle (only the torch reference
    stages allocate; native stages use the arena)."""
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "capture_dag inside a torch.compile region: our CUDA-graph capture is off there (torch.compile's own "
            "cudagraphs, mode='reduce-overhead', handle graphs); capture at the call boundary instead"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("capture_dag needs CUDA")
    for _ in range(max(int(warmup), 0)):
        dag.run()
    torch.cuda.synchronize()
    streams = {b: torch.cuda.Stream() for b in dag.branches}
    g = torch.cuda.CUDAGraph()
    count_graph(
        g
    )  # live until collected: the bundles' workspaces it records are not freed meanwhile (graph_count)
    with torch.cuda.graph(g, pool=pool, stream=stream):
        _drive(dag, streams)
    return CapturedDag(g, dag, streams)
