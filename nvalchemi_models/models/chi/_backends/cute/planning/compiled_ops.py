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

"""``torch.compile``-friendly release inference: the bundle entry points as opaque ``torch.library`` custom ops.

Design:

* **Seven ops** (``opaque.OpaqueKernel`` launchers, the training path's pattern: the launcher itself in eager, the opaque
  custom op under tracing, shape-only fakes) in the ``chi_release`` namespace, one per bundle entry point, all with the SAME schema
  ``(handle: int, index: int, reads: Tensor[], tok: Tensor(a!)) -> ``; the ``outs`` listed below are the step's static
  buffers the stage WRITES (not schema arguments, see "Destination passing"):

  ===================== ======================================================================================
  ``embedding_fwd`` reads = the 8 batch tensors (pos, cell, pbc, Z, sample_id, dataset_id, charge, spin);
                        outs = [x0, xn0, overflow] (+ the layer-0 input norm; the geometry glue is part of the ``emb.*`` nodes)
  ``layer_fwd`` index = layer; reads = [x, xn]; outs = [x_out, xn_next] (per-phase chain)
  ``head_fwd`` reads = [x_last, sample_id, Z, dataset_id]; outs = the head outputs (+ the gradient step's
                        accumulator zeroing and the fused unit seed ``dE/dx``)
  ``layer_bwd`` index = layer; reads = [dx_out, dn]; outs = [dx, dxn, d_acc, dpos_acc] (+=)
  ``embedding_bwd`` reads = [dx0, dxn0, dx_res, cell, d_acc, p_acc]; outs = [forces, stress | none, virial, dpos]
                        (layer-0 input-norm backward and the force / stress assembly are folded in)
  ===================== ======================================================================================

* **Destination passing, not returned tensors; only ``tok`` is declared mutated.** Every output lives in the plan's
  pre-sized storage (arena slices and session output buffers) with a stable address: that is what the bundles'
  kernels, the layer ping-pong, the saved state and any CUDA graph rely on. Returning fresh tensors would allocate
  and copy every activation and break the ping-pong. Declaring the outputs in ``mutates_args`` was tried and does not
  work: functionalisation hands the op a CLONE of a mutated argument (measured under ``aot_eager``) and copies it back
  over the real buffer at the end of the graph, i.e. stale data over the results, unless Inductor happens to reinplace.
  So the ops write the session's own buffers (hidden state, like the arena scratch and the saved state) and the one
  declared mutation is the ``tok`` sequencing token (one int32, mutated by every op: a total order for the 8 + 2L ops of
  a step; the data chain ``x -> x_out -> ...`` already implies it, the token makes it unconditional and keeps the
  ops from being dead-code eliminated). The fakes return ``None`` (nothing to size); the plan-known shapes / dtypes /
  strides of the written buffers are the session's (``CompiledStep.spec``), checked by the CPU tests.
* **The plan is host state.** ``handle`` is an int key into :data:`_STEPS` (a registry of :class:`CompiledStep`); the
  plan, arena, weights and the stage DAG never enter the traced graph (the handle is a constant of the graph, guarded
  by Dynamo; a new bucket = a new handle = a new compile, see below).
* **No autograd registration:** inference calls the backward bundles explicitly (``layer_bwd`` ... in the chain).

Compile rules (all enforced / documented here):

1. Host-side work stays at the CALL BOUNDARY, outside the compiled region: plan lookup / re-plan, the list-capacity
   overflow read (:meth:`~.pipeline.OptimizedPipeline.check_overflow`, a host sync), eager ``run`` and our own CUDA-graph
   capture (:func:`~.dag.capture_dag`) each raise under ``torch.compiler.is_compiling``.
2. Inside a compiled region our ``capture_dag`` is OFF; graphs come from ``torch.compile(mode="reduce-overhead")``
   (cudagraph trees). That works because every buffer the ops touch is static: :class:`CompiledStep` marks them with
   ``torch._dynamo.mark_static_address``, and the kernels inside the ops are launched on the current stream during the
   cudagraph recording exactly as under ``capture_dag`` (same no-allocation / no-sync contract, after a warm-up).
3. Shapes: a bucket (``P, N, S, slots, gradient``) has ONE :class:`CompiledStep`; its inputs always have the bucket's
   padded shapes, so :meth:`CompiledStep.compile` uses ``dynamic=False`` (no automatic-dynamic recompile, positions-only
   steps never recompile). A new ``N`` bucket is a new step and one new compile. (Marking the padded dims dynamic would
   make one graph serve all buckets but would bake nothing about the plan; the handle int differs per bucket anyway, so
   it would specialise on it again.)
4. The ops bind the session's STATIC buffers: the tensors in ``reads`` are checked by address (first tensor of each
   list); they must be the buffers the step hands out. The step's static position / cell inputs are refilled at the call
   boundary (:meth:`CompiledStep.__call__`), never inside the region.

Exercised with torch 2.12.1 (cu130), 2.14.0 (cu126) and 2.15.0 (cu132); the ops are ``opaque.OpaqueKernel`` launchers
(``torch.library.custom_op`` / ``register_fake``; list-of-tensor mutation needs torch >= 2.5), so the floor is torch 2.5 (re-test on a new minor).

Imports only stdlib and torch (+ the sibling release modules).
"""

from __future__ import annotations

import itertools
import threading
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from nvalchemi_models.models.chi._common.opaque import OpaqueKernel, autograd_dispatch

if TYPE_CHECKING:
    from nvalchemi_models.models.chi._backends.cute.planning.pipeline import (
        PipelineOutputs,
        _Session,
    )

__all__ = ["NAMESPACE", "TORCH_TESTED", "CompiledStep", "release_step", "unregister_step"]

NAMESPACE = "chi_release"
TORCH_TESTED = ">=2.5 (tested 2.12.1+cu130, 2.14.0+cu126, 2.15.0+cu132)"

_STEPS: dict[int, CompiledStep] = {}
_COUNTER = itertools.count(1)
_LOCK = threading.Lock()


def release_step(handle: int) -> CompiledStep:
    try:
        return _STEPS[handle]
    except KeyError:
        raise RuntimeError(f"chi_release: unknown or released step handle {handle}") from None


def unregister_step(handle: int) -> None:
    with _LOCK:
        _STEPS.pop(handle, None)


def _same(a: Tensor, b: Tensor, what: str) -> None:
    if a.data_ptr() != b.data_ptr() or a.shape != b.shape:
        raise RuntimeError(
            f"chi_release: {what} is not the step's static buffer (shape/address mismatch)"
        )


class CompiledStep:
    """One bucket's step as a chain of ``chi_release`` ops. Build with :meth:`OptimizedPipeline.compiled_step`.

    ``step(pos, cell)`` refills the static position / cell buffers and runs ``embedding_fwd -> layer_fwd x L -> head_fwd
    [-> layer_bwd x L -> embedding_bwd]``, returning the plan's :class:`~.pipeline.PipelineOutputs` (stable buffers,
    overwritten by the next call: clone what you keep). Eagerly it dispatches the ops one by one; :meth:`compile`
    wraps the same function in ``torch.compile(fullgraph=True)``.
    """

    def __init__(self, sess: _Session, inputs) -> None:
        self.sess, self.inputs = sess, inputs
        self.plan = sess.plan
        sess.pin(
            self
        )  # an arena read by the registered ops is not evicted while the step lives (until close() drops it)
        dag = sess.dag(inputs)
        self.io = sess.stage_io
        self._nodes: dict[tuple, tuple] = {}
        names = {n.name: n.fn for n in dag.nodes}
        self._by_name = names
        self._dag = dag
        dev = sess.pipe.device
        self.tok = torch.zeros(1, dtype=torch.int32, device=dev)
        with _LOCK:
            self.handle = next(_COUNTER)
            _STEPS[self.handle] = self
        self._fn = None
        self._spec: dict[tuple[str, int], tuple[list[Tensor], list[Tensor]]] = {}
        self._build_specs()
        for t in self._all_static():
            torch._dynamo.mark_static_address(t)

    # -------------------------------------------------------------------------------------------- buffers
    def _build_specs(self) -> None:
        s, io, p = self.sess, self.io, self.plan
        a, o = self.inputs, s.outputs
        self._spec[("embedding_fwd", 0)] = (
            [a.pos, a.cell, a.pbc, a.atomic_numbers, a.sample_id, a.dataset_id, a.charge, a.spin],
            [s.emb_out.x0, s.emb_out.xn0, s.emb_out.overflow],
        )
        for i, (x, xn, x_out, xn_next) in enumerate(io.fwd):
            # fused chain: (x_in, pending) -> (x_in [written by the P2 prologue], pending, x_out [= the next x], xn_next)
            pend = [] if xn is None else [xn.x1, xn.y_mlp]
            self._spec[("layer_fwd", i)] = (
                [x, *pend],
                [x, x_out, *([] if xn_next is None else [xn_next])],
            )
        h_outs = [
            t
            for t in (
                o.energy,
                o.forces if not p.gradient else None,
                s.head_out.stress,
                s.head_out.d_energy_d_h,
            )
            if t is not None
        ]
        if p.gradient:
            h_outs += [s.d_acc, s.p_acc, s.dn_zero]
        self._spec[("head_fwd", 0)] = (
            [io.x_last, a.sample_id, a.atomic_numbers, a.dataset_id],
            h_outs,
        )
        for i, dx_in, dn_in, dx_new, dxn_new in io.bwd:
            self._spec[("layer_bwd", i)] = ([dx_in, dn_in], [dx_new, dxn_new, s.d_acc, s.p_acc])
        if p.gradient:
            outs = (
                [s.forces]
                + ([s.stress] if s.stress is not None else [])
                + [s.virial, s.emb_bwd_out.dpos]
            )
            self._spec[("embedding_bwd", 0)] = (
                [io.dx0, io.dxn0, io.dxres, a.cell, s.d_acc, s.p_acc],
                outs,
            )

    def _all_static(self) -> list[Tensor]:
        seen: dict[int, Tensor] = {}
        for r, o in self._spec.values():
            for t in (*r, *o):
                seen[id(t)] = t
        seen[id(self.tok)] = self.tok
        return list(seen.values())

    def spec(self, op: str, index: int = 0) -> tuple[list[Tensor], list[Tensor]]:
        """The ``(reads, outs)`` lists of one op call (the step's static buffers; what the chain passes)."""
        return self._spec[(op, index)]

    # -------------------------------------------------------------------------------------------- stages (host)
    def _group(self, key: tuple, pred) -> tuple:
        g = self._nodes.get(key)
        if g is None:
            g = self._nodes[key] = tuple(n.fn for n in self._dag.nodes if pred(n.name))
            if not g:
                raise RuntimeError(f"chi_release: stage {key} has no DAG nodes (plan mismatch)")
        return g

    def run_stage(self, op: str, index: int, reads: list[Tensor]) -> None:
        """Host body of every op: check the buffers, run the stage's DAG nodes in order on the current stream."""
        want_r, _ = self._spec[(op, index)]
        if reads and want_r:
            _same(reads[0], want_r[0], f"{op} reads[0]")
        if op == "embedding_fwd":
            g = self._group((op,), lambda n: n.startswith("emb.") or n == "xn0")
        elif op == "head_fwd":
            g = self._group((op,), lambda n: n in ("head_fwd", "bwd_init"))
        elif op == "embedding_bwd":
            g = self._group((op,), lambda n: n in ("norm0_bwd", "emb_bwd", "finish"))
        else:
            pre = ("l" if op == "layer_fwd" else "b") + f"{index}."
            g = self._group((op, index), lambda n: n.startswith(pre))
        # a custom-op body runs with grad mode off; the torch REFERENCE stages differentiate internally (autograd.grad),
        # exactly as under ``OptimizedPipeline.run`` -> restore grad mode for them (native kernels are indifferent)
        if self.sess.pipe.native:
            for fn in g:
                fn()
        else:  # the torch REFERENCE stages differentiate internally; custom-op bodies run below the autograd keys
            with autograd_dispatch():
                for fn in g:
                    fn()

    # -------------------------------------------------------------------------------------------- the chain
    def _chain(self) -> PipelineOutputs:
        h, tok, sess, p = self.handle, self.tok, self.sess, self.plan
        r, o = self._spec[("embedding_fwd", 0)]
        KERNELS["embedding_fwd"](h, 0, r, tok)
        lf, lb = KERNELS["layer_fwd"], KERNELS["layer_bwd"]
        for i in range(len(self.io.fwd)):
            r, o = self._spec[("layer_fwd", i)]
            lf(h, i, r, tok)
        r, o = self._spec[("head_fwd", 0)]
        KERNELS["head_fwd"](h, 0, r, tok)
        if p.gradient:
            for i, *_ in self.io.bwd:
                r, o = self._spec[("layer_bwd", i)]
                lb(h, i, r, tok)
            r, o = self._spec[("embedding_bwd", 0)]
            KERNELS["embedding_bwd"](h, 0, r, tok)
        return sess.outputs

    def compile(
        self, mode: str | None = None, *, fullgraph: bool = True, **kw: Any
    ) -> CompiledStep:
        """Wrap the step in ``torch.compile`` (``dynamic=False``: the bucket's shapes are static by construction).
        ``mode``: ``None`` (default), ``"reduce-overhead"`` (cudagraph trees), ... Returns ``self``."""
        self._fn = torch.compile(self._chain, fullgraph=fullgraph, dynamic=False, mode=mode, **kw)
        if mode in ("reduce-overhead", "max-autotune") or (kw.get("options") or {}).get(
            "triton.cudagraphs"
        ):
            # cudagraph trees record the bundles' workspaces and live in Inductor's tree manager, not in an object we can watch: count one
            # graph for the process (the bundles' retired / cached workspaces then stay held; growth keeps them bounded, see graph_count)
            from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import (
                hold_for_process,
            )

            hold_for_process("release.ops.CompiledStep cudagraph trees")
        return self

    def __call__(self, pos: Tensor, cell: Tensor) -> PipelineOutputs:
        # the static inputs are refilled HERE, at the call boundary: inside a compiled region the in-graph copy would be
        # functionalised into a fresh buffer and the ops would no longer read the static one
        self.inputs.pos.copy_(pos)
        self.inputs.cell.copy_(cell)
        return (self._fn or self._chain)()

    def close(self) -> None:
        unregister_step(self.handle)


# =================================================================================================== the ops
# ``opaque.OpaqueKernel`` (the training path's launcher): the launcher itself in eager (no dispatcher hop), an opaque
# ``chi_release::*`` custom op while ``torch.compile`` traces. Destination passing: outputs are mutated, the fake is a no-op.
_MUT = ("tok",)


def _noop_fake(handle: int, index: int, reads: list[Tensor], tok: Tensor) -> None:
    return None  # destination passing into the step's own buffers: nothing to size


def _stage_kernel(name: str) -> OpaqueKernel:
    def launch(handle: int, index: int, reads: list[Tensor], tok: Tensor) -> None:
        release_step(handle).run_stage(name, index, reads)

    launch.__name__ = name
    return OpaqueKernel(name, launch, _noop_fake, mutates_args=_MUT, namespace=NAMESPACE)


KERNELS: dict[str, OpaqueKernel] = {
    n: _stage_kernel(n)
    for n in (
        "embedding_fwd",
        "layer_fwd",
        "head_fwd",
        "layer_bwd",
        "embedding_bwd",
    )
}
OP_NAMES = tuple(KERNELS)
