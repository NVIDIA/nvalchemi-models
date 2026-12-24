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

"""The gradient head's forces as a vector-Jacobian product through the decoder, so the decoder can be compiled.

A gradient (autograd) head computes ``forces = -dE/dpos`` with ``torch.autograd.grad(..., create_graph=True)``; a training step
then backprops the force loss THROUGH that graph, a double backward, which AOTAutograd cannot take through a compiled forward.
:class:`CompiledForceVjp` splits the force leg with the chain rule at the decoder's output hidden states ``h``::

    forces = -(dE/dh) . (dh/dpos)
               ^ eager       ^ torch.func.vjp over the DECODER STACK

``torch.func.vjp`` returns a ``vjp_fn`` that is itself differentiable, so the ``dh/dpos`` leg enters the tape as a first-order
forward computation and the decoder becomes compilable. The head leg (``dE/dh``) stays eager and small; the preprocessing leg
(``d(primal)/dpos``) also stays eager and is closed by one final ``autograd.grad``.

The cut is ``layers + norm`` (the decoder), not the whole backbone: the embedding stays eager because its displacement route is a
custom autograd function that functorch rejects, and ``data_preprocess`` stays eager because it marks ``pos`` as a leaf in place.

The primal set is a correctness invariant
-----------------------------------------

Every differentiable route from ``pos`` (and the strain leaf) into the layers must be a primal; a primal set that omits one yields
plausible, non-zero, WRONG forces with no error. :func:`primal_names` is the one place that set is declared, and the closing step
fails closed: a primal whose decoder cotangent is ``None`` (route severed), or no primal connected to ``pos`` / the strain leaf,
raises. ``inputs_embeds`` is a primal too, and the closing ``autograd.grad`` takes ALL primals in ONE call: ``inputs_embeds`` is
itself a function of the distances, and autograd then SUMS the routes into ``pos`` instead of double-counting or dropping one.

The compiled path runs the decoder twice per step (energy forward, and inside the vjp region); the two passes are the same function
only when nothing in the decoder is stochastic in training mode, so a LoRA adapter with rank dropout (a fresh Bernoulli mask per
access) is refused with :class:`StochasticDecoderRefused`. The settings have no other stochastic train-mode layer
(no attention / hidden dropout, no stochastic depth); ``test_the_settings_have_no_stochastic_layer_field`` trips if one is added.

Two forms of the compiled step, picked by the model's heads:

- head in the region (the gradient group is the model's only head group): ``torch.func.vjp`` of decoder + the head's energy at
  cotangent 1, one decoder forward and one backward for both legs; the region returns the energy stack (parameter-connected: the
  energy leg), the primals' cotangents (the force leg) and the hidden states detached;
- two regions (a direct group next to the gradient group): a forward region and a vjp region; the energy-leg backward recomputes
  the forward (activation memory budget 0).

Not covered: the periodic dense ``image_sum`` columns (the layer loop below mirrors the plain one) raise.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
from collections.abc import Callable
from typing import Any, Literal

import torch

from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom

from . import cuda_graph_guard as guard

__all__ = [
    "DECODER_PRIMAL_FIELDS",
    "StochasticDecoderRefused",
    "LATTICE_PRIMAL_FIELDS",
    "BackboneSplit",
    "CompiledForceVjp",
    "HeadBatch",
    "primal_names",
]

_LOG = logging.getLogger(__name__)

# Differentiable ``ChiData`` fields the decoder reads directly. ``disp_pairwise`` and ``valid_mask`` are consumed by the embedding
# too, which stays eager on this cut; their contribution rides in through the ``inputs_embeds`` primal.
DECODER_PRIMAL_FIELDS = ("dist_pairwise", "disp_pairwise", "nbr_dist", "nbr_disp")
# The lattice-summed geometry enters every layer's attention bias / pair values through ``pos`` and the (strained) ``cell``;
# ``inv`` / ``pbc`` / ``amask`` / ``sid`` are constants (``inv`` only decides the integer image wrap).
LATTICE_PRIMAL_FIELDS = ("lattice_pos", "lattice_cell")


class StochasticDecoderRefused(ValueError):
    """The compiled force vjp runs the decoder twice per step; a stochastic train-mode op would make the reported force the gradient of
    a different energy than the one reported."""


def _refuse_stochastic_decoder(model) -> None:
    from nvalchemi_models.models.chi._layers.lora import LoRAWeight

    rank_dropout = [
        name for name, m in model.named_modules() if isinstance(m, LoRAWeight) and m.dropout > 0.0
    ]
    if rank_dropout:
        raise StochasticDecoderRefused(
            "CompiledForceVjp(compile=True) runs the decoder twice per step and needs it deterministic; these LoRA adapters draw a new "
            f"rank-dropout mask per access (set lora dropout to 0 or use compile=False): {rank_dropout[:3]}"
        )


@dataclasses.dataclass(frozen=True)
class CompiledForceVjp:
    """The forces of a gradient head as a vector-Jacobian product through the decoder (compiled or eager) (apply with ``prepare_for_training(model, [route, ...])``).

    ``compile``: run the regions through Inductor (training mode only; evaluation runs the same split eagerly, where there is no
    double backward). ``head_in_region``: ``"auto"`` puts the head's energy inside the region when it is compiled and the gradient
    group is the only head group, ``"always"`` also for the eager split, ``"never"`` keeps the head outside.
    ``forward_memory_budget`` / ``head_region_memory_budget``: AOTAutograd's activation memory budget of the two-region forward
    (0: its backward recomputes instead of holding a second decoder's activations; 1 keeps them, which can run out of memory on
    large packs) and of the single head region (1: no recompute, the activations stay resident). ``compile=True`` with ``"auto"`` is
    the speed path. ``compile=False`` (an eager split, for testing) and ``"never"`` (the two-region form) are not expected to beat the
    eager monolithic backward: choose them for a head that cannot sit in the compiled region, not for speed.
    ``fullgraph``: a graph break inside ``torch.func.vjp`` makes Dynamo run the whole region eagerly, so a break must raise.
    ``inductor_options``: extra ``torch.compile`` options as ``(key, value)`` pairs (a precision policy passes its own here).
    """

    compile: bool = True
    head_in_region: Literal["auto", "always", "never"] = "auto"
    forward_memory_budget: float = 0.0
    head_region_memory_budget: float = 1.0
    fullgraph: bool = True
    inductor_options: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.head_in_region not in ("auto", "always", "never"):
            raise ValueError(
                f"CompiledForceVjp.head_in_region must be auto, always or never, got {self.head_in_region!r}"
            )
        for name in ("forward_memory_budget", "head_region_memory_budget"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"CompiledForceVjp.{name} must be in [0, 1]")

    def apply(self, model) -> str:
        """Register the split on the model; returns the route summary line."""
        heads = list(model.heads.values())
        if not any(h.__class__.__name__ == "GradientStackedHeadGroup" for h in heads):
            raise RuntimeError(
                "CompiledForceVjp needs a gradient head group (an autograd force head)"
            )
        if self.compile:
            _refuse_stochastic_decoder(model)
        model.set_force_vjp(_Split(self))
        form = "head in the region" if self.head_in_region != "never" else "head eager"
        return f"force vjp: decoder vector-Jacobian product, {'compiled' if self.compile else 'eager'} ({form})"


@dataclasses.dataclass(frozen=True)
class BackboneSplit:
    """The decoder cut's forward value plus its (differentiable) transpose.

    ``hidden``: the decoder output the head consumes, position-detached (the vjp is taken at detached primals) but PARAMETER-connected,
    so the energy loss still trains every backbone parameter; None when the head runs inside the region. ``primals``: the LIVE,
    position-connected primals the head closes the chain rule over. ``apply(cotangent, create_graph)``: ``dE/dh -> (dE/d primal, ...)``;
    ``create_graph`` is True in training and False at inference, where a retained double-backward graph pins every decoder
    activation for as long as the caller holds the forces. ``head_region``: ``(head, batch, create_graph) -> (energy_stack,
    cotangents)`` replaces ``hidden`` + ``apply`` when the head is in the region; its (detached) hidden states land in ``outputs``.
    """

    hidden: torch.Tensor | None
    primals: tuple[torch.Tensor, ...]
    names: tuple[str, ...]
    apply: Callable[[torch.Tensor, bool], tuple[torch.Tensor | None, ...]] | None
    head_region: Callable | None = None
    outputs: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class HeadBatch:
    """The batch fields the gradient head's energy leg reads, handed to the head region instead of the whole batch: Dynamo guards
    on what a region reads, and the batch's host-side metadata changes every step."""

    sample_id: torch.Tensor
    dataset_id: torch.Tensor
    atom_mask: torch.Tensor
    natoms: torch.Tensor
    atomic_numbers: torch.Tensor
    meta: dict | None = None

    @classmethod
    def of(cls, batch) -> HeadBatch:
        return cls(
            sample_id=batch.sample_id,
            dataset_id=batch.dataset_id,
            atom_mask=batch.atom_mask,
            natoms=batch.natoms,
            atomic_numbers=batch.atomic_numbers,
            meta=getattr(batch, "meta", None),
        )


def primal_names(ids) -> tuple[str, ...]:
    """The differentiable inputs the decoder cut must take as vjp primals."""
    present = (name for name in DECODER_PRIMAL_FIELDS if getattr(ids, name, None) is not None)
    lattice = LATTICE_PRIMAL_FIELDS if getattr(ids, "lattice", None) is not None else ()
    return ("inputs_embeds", *present, *lattice)


def _primal_value(ids, name: str) -> torch.Tensor:
    if name == "lattice_pos":
        return ids.lattice.pos
    if name == "lattice_cell":
        return ids.lattice.cell
    return getattr(ids, name)


def _constants(ids, tile_csr: tuple | None):
    """``((inv, pbc, amask, sid) | None, nbr_col | None, tile_csr | None)``: the non-differentiable constants of the lattice
    geometry, of the image list and the dense group's tile CSR (built once per step OUTSIDE the regions: integer outputs from
    host-side compaction)."""
    lat = getattr(ids, "lattice", None)
    lat_const = None if lat is None else (lat.inv.detach(), lat.pbc, lat.amask, lat.sid)
    return (lat_const, getattr(ids, "nbr_col", None), tile_csr)


def _lattice_from(gmap: dict, const):
    """The differentiable ``LatticeGeom`` of a region, rebuilt from the pos / cell primals and flagged differentiable so the kernels
    take their grad-force path regardless of what ``requires_grad`` reports inside the transform."""
    if const is None or const[0] is None:
        return None
    inv, pbc, amask, sid = const[0]
    return LatticeGeom(
        pos=gmap["lattice_pos"],
        cell=gmap["lattice_cell"],
        inv=inv,
        pbc=pbc,
        amask=amask,
        sid=sid,
        differentiable=True,
    )


def _decoder_forward(
    backbone, attn_mask, names: tuple[str, ...], primals: tuple, *, head_mask=None, const=None
):
    """``ChiBackbone.forward`` minus the embedding: a pure tensors-in / tensor-out function (``torch.func.vjp`` needs a pytree of
    tensors at both ends). Keep in sync with ``ChiBackbone.forward``'s layer loop (the plain, non-checkpointed one)."""
    gmap = dict(zip(names, primals, strict=True))
    hidden = gmap["inputs_embeds"]
    lattice = _lattice_from(gmap, const)
    nbr_col = None if const is None else const[1]
    list_feats = backbone.list_features(gmap.get("nbr_dist"), gmap.get("nbr_disp"), nbr_col)
    tile_csr = None if const is None else const[2]
    if tile_csr is not None:
        list_feats = {**(list_feats or {}), "tile_csr": tile_csr}
    for layer in backbone.layers:
        hidden = layer(
            hidden,
            attention_mask=attn_mask,
            head_mask=head_mask,
            position_ids=None,
            dist_pairwise=gmap.get("dist_pairwise"),
            lattice=lattice,
            disp_pairwise=gmap.get("disp_pairwise"),
            nbr_dist=gmap.get("nbr_dist"),
            nbr_disp=gmap.get("nbr_disp"),
            nbr_col=nbr_col,
            list_feats=list_feats,
        )
    return backbone.norm(hidden)


def _pos_detached(ids):
    """A copy of ``ChiData`` with every differentiable field detached (the lattice geometry too)."""
    updates = {}
    for field in dataclasses.fields(ids):
        value = getattr(ids, field.name)
        if isinstance(value, torch.Tensor) and (value.requires_grad or value.grad_fn is not None):
            updates[field.name] = value.detach()
    lat = getattr(ids, "lattice", None)
    if lat is not None:
        updates["lattice"] = dataclasses.replace(
            lat,
            pos=lat.pos.detach(),
            cell=lat.cell.detach(),
            inv=lat.inv.detach(),
            differentiable=False,
        )
    return dataclasses.replace(ids, **updates)


def _raise_recompile_limit() -> None:
    """The compiled regions are shared by every layer and re-specialise per list width (the per-step compaction rounds the image
    list to 64 slots), so Dynamo's default of 8 cache entries per code object would silently fall back to eager after a few widths."""
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = max(
            torch._dynamo.config.accumulated_cache_size_limit, 1024
        )


def _memory_scope(budget: float):
    """The region's compile under AOTAutograd's activation memory budget (read when the region compiles, on its first call)."""
    if budget >= 1.0:
        return contextlib.nullcontext()
    return torch._functorch.config.patch(activation_memory_budget=budget)


def _compile(fn: Callable, route: CompiledForceVjp, cudagraph: bool) -> Callable:
    """One region through Inductor: static shapes, ``route.fullgraph``; ``cudagraph`` = cudagraph trees, scoped to the region
    (the process-wide switch reaches every compiled region, including the displacement embedding's backward, where it segfaults)."""
    options = dict(route.inductor_options)
    if cudagraph:
        options["triton.cudagraphs"] = True
        guard.hold_for_process(
            "force_vjp cudagraph trees"
        )  # the bundles' workspaces stay held (the trees record them)
    return torch.compile(fn, fullgraph=route.fullgraph, dynamic=False, options=options or None)


@functools.lru_cache(maxsize=16)
def _compiled_regions(
    route: CompiledForceVjp, names: tuple[str, ...], cudagraph: bool
) -> dict[str, Callable]:
    """Compiled ``fwd`` / ``vjp`` regions of the two-region form for one primal signature. Module-level (not per instance) so the
    compiled artifacts survive the ``deepcopy`` an EMA takes of the model; the backbone is an ARGUMENT for the same reason."""

    def fwd(backbone, attn_mask, head_mask, const, *primals):
        return _decoder_forward(
            backbone, attn_mask, names, primals, head_mask=head_mask, const=const
        )

    def apply_vjp(backbone, cotangent, create_graph, attn_mask, head_mask, const, *primals):
        # vjp() and vjp_fn() in ONE compiled region: handing the closure back out to eager Python loses grad_fn linkage. The
        # decoder forward is recomputed here (``hidden`` came from ``fwd``); both are compiled from the same source at the same
        # inputs, and the compiled-vs-eager parity test checks they agree. retain_graph / create_graph are passed explicitly:
        # vjp_fn defaults create_graph to is_grad_enabled(), which would build a double-backward graph at inference.
        def body(*p):
            return _decoder_forward(backbone, attn_mask, names, p, head_mask=head_mask, const=const)

        _out, fn = torch.func.vjp(body, *primals)
        # only the cotangents leave the region: returning the recomputed forward too would run the first-order backward once
        # more on its all-zero cotangent
        return fn(cotangent, create_graph, create_graph)

    _raise_recompile_limit()
    return {"fwd": _compile(fwd, route, cudagraph), "vjp": _compile(apply_vjp, route, cudagraph)}


def _head_region_impl(names: tuple[str, ...]) -> Callable:
    """The decoder AND the head's energy in ONE ``torch.func.vjp``: ``body`` maps the primals to the routed owning-slot energy
    ``sum_s E_phys[slot(s), s]`` (the scalar whose gradient is the force) with the energy stack and the hidden states as aux
    outputs. The vjp at cotangent 1 gives the primals' cotangents (the force leg, differentiable with ``create_graph``); the energy
    stack leaves the region parameter-connected (the energy leg). Both legs share ONE decoder forward and ONE decoder backward."""

    def region(backbone, head, hb, create_graph, autocast, attn_mask, head_mask, const, *primals):
        def body(*p):
            with torch.autocast("cuda", enabled=autocast[0], dtype=autocast[1]):
                hidden = _decoder_forward(
                    backbone, attn_mask, names, p, head_mask=head_mask, const=const
                )
            with torch.autocast("cuda", enabled=False):
                energy_stack, energy_phys = head.energy_from_hidden(hidden, hb)
                routed = head._route_energy(energy_phys, hb)[2]
            return routed.sum(), (energy_stack, hidden)

        energy, fn, (energy_stack, hidden) = torch.func.vjp(body, *primals, has_aux=True)
        cots = fn(torch.ones_like(energy), create_graph, create_graph)
        # hidden leaves detached (a grad-requiring output would cost the region's backward a zero cotangent's pass)
        return energy_stack, hidden.detach(), cots

    return region


@functools.lru_cache(maxsize=16)
def _compiled_head_region(
    route: CompiledForceVjp, names: tuple[str, ...], cudagraph: bool
) -> Callable:
    _raise_recompile_limit()
    return _compile(_head_region_impl(names), route, cudagraph)


def _shape_signature(const, det) -> tuple:
    """The input shapes that key one recording of the head region."""
    tile = const[2] if const is not None and const[2] is not None else ()
    return tuple(tuple(t.shape) for t in (*det, *tile) if torch.is_tensor(t))


_PREWARMED: set = set()


def _eager_prewarm(names, backbone, head, hb, autocast, attn_mask, head_mask, const, det) -> None:
    """Once per process and input-shape signature with the graphs on: one EAGER forward + double backward of the head region,
    outside any cudagraph pool, so every lazily cached kernel-side tensor (parameter tails, dummy operands, workspaces) exists
    before the trees' warmup runs. A tensor first allocated inside a pool-bound warmup is live and untracked, and the tree then
    raises "tensor(s) in the cudagraph pool not tracked as outputs". Parameter gradients are NOT accumulated (``autograd.grad``)."""
    key = (names, id(type(backbone)), _shape_signature(const, det))
    if key in _PREWARMED:
        return
    _PREWARMED.add(key)
    guard.warm_cache_tensors(
        det[0].device
    )  # the x6 engines' placeholder tensors, whichever variants the eager pass reaches
    # plain autograd (not torch.func.vjp: the opaque launchers refuse functorch wrapper tensors outside Dynamo)
    p = [t.detach().requires_grad_(True) if t.is_floating_point() else t for t in det]
    with torch.autocast("cuda", enabled=autocast[0], dtype=autocast[1]):
        hidden = _decoder_forward(
            backbone, attn_mask, names, tuple(p), head_mask=head_mask, const=const
        )
    with torch.autocast("cuda", enabled=False):
        energy_stack, energy_phys = head.energy_from_hidden(hidden, hb)
        routed = head._route_energy(energy_phys, hb)[2]
    diff = [t for t in p if t.requires_grad]
    cots = torch.autograd.grad(routed.sum(), diff, create_graph=True, allow_unused=True)
    loss = energy_stack.float().sum() + sum(c.float().sum() for c in cots if c is not None)
    params = [q for q in backbone.parameters() if q.requires_grad]
    if params:  # a run that trains only the heads has no backbone parameter to differentiate: nothing more to warm
        torch.autograd.grad(loss, params, allow_unused=True)
    torch.cuda.synchronize()


class _Split:
    """The model's registered force vjp: ``run_backbone`` replaces the plain decoder forward, ``stacked`` replaces the head's
    monolithic double-backward force leg."""

    def __init__(self, route: CompiledForceVjp):
        self.route = route
        self.cuda_graph: guard.ForceVjpCudaGraph | None = None

    def set_cuda_graph(self, settings: guard.ForceVjpCudaGraph | None) -> None:
        self.cuda_graph = settings

    # ---- backbone side -----------------------------------------------------------------------------------------------
    def run_backbone(self, model, input_ids, attn_mask, displacement, orig_cell) -> dict:
        """The dict every head consumes, with the decoder run as the vector-Jacobian product (``force_backward`` carries the transpose)."""
        route = self.route
        backbone = model.model
        head_mask = backbone.head_mask_for(input_ids)
        if backbone.image_columns_for(input_ids, head_mask) is not None:
            raise NotImplementedError(
                "CompiledForceVjp does not cover the periodic dense image_sum columns (dense_periodic='image_sum'): "
                "run those batches without the split"
            )
        # compiled regions for TRAINING steps only: the train batch has a fixed pack count and a handful of 64-slot list widths, so
        # the static-shape regions specialise a few times and then hit; validation packs dynamically and would recompile per shape
        use_compile = route.compile and model.training
        if use_compile:
            _refuse_stochastic_decoder(
                model
            )  # an adapter with dropout may have been added after the route was applied
        heads = list(model.heads.values())
        head_only = len(heads) == 1 and heads[0].__class__.__name__ == "GradientStackedHeadGroup"
        split = self._build(
            backbone,
            input_ids,
            attn_mask,
            use_compile=use_compile,
            head_mask=head_mask,
            head=head_only,
        )
        return {
            "node_reps": split.hidden,
            "displacement": displacement,
            "orig_cell": orig_cell,
            "force_vjp": _Closer(self, split),
        }

    def _head_in_region(self, use_compile: bool) -> bool:
        mode = self.route.head_in_region
        if mode == "never":
            return False
        return use_compile or mode == "always"

    def _build(
        self, backbone, ids, attn_mask, *, use_compile: bool, head_mask, head: bool
    ) -> BackboneSplit:
        route = self.route
        graph_settings = self.cuda_graph
        graph = use_compile and graph_settings is not None
        graph_other = graph and graph_settings.force
        names = primal_names(ids)
        tile_csr = backbone.dense_tile_csr(ids, head_mask)
        const = _constants(ids, tile_csr)
        det_ids = _pos_detached(ids)

        # the embedding primal is a SECOND embedding forward over pos-detached ``ids`` rather than a plain ``detach()``: the embedding
        # owns parameterised submodules, and detaching its output would sever the ENERGY leg to every one of them
        live = (backbone.embed_tokens(ids), *(_primal_value(ids, name) for name in names[1:]))
        det = (
            backbone.embed_tokens(det_ids),
            *(_primal_value(ids, name).detach() for name in names[1:]),
        )
        graph = graph and live[0].is_cuda

        if self._head_in_region(use_compile) and head:
            region = (
                _compiled_head_region(route, names, False)
                if use_compile
                else _head_region_impl(names)
            )
            region_graph = _compiled_head_region(route, names, True) if graph else None
            autocast = (torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
            outputs: dict = {}
            if use_compile:
                _log_region("head in the region", route.head_region_memory_budget)

            def head_region(group, batch, create_graph: bool):
                hb = HeadBatch.of(batch)
                run = region
                if region_graph is not None and self._graph_ok(
                    names, backbone, group, hb, autocast, attn_mask, head_mask, const, det
                ):
                    # a new training step: the previous step's graph outputs are dead, so the trees REPLAY instead of recording a
                    # new branch per batch (constant recordings with it, a set per batch and a growing pool without)
                    guard.mark_step()
                    run = region_graph
                    guard.log_state()
                with _memory_scope(route.head_region_memory_budget):
                    energy_stack, hidden, cots = run(
                        backbone, group, hb, create_graph, autocast, attn_mask, head_mask, const, *det
                    )  # fmt: skip
                outputs["hidden"] = hidden
                return energy_stack, cots

            return BackboneSplit(
                hidden=None,
                primals=live,
                names=names,
                apply=None,
                head_region=head_region,
                outputs=outputs,
            )
        if use_compile:
            _log_region("head eager (fwd + vjp regions)", route.forward_memory_budget)
            regions = _compiled_regions(route, names, graph_other)
            with _memory_scope(route.forward_memory_budget):
                hidden = regions["fwd"](backbone, attn_mask, head_mask, const, *det)

            def apply(cotangent: torch.Tensor, create_graph: bool):
                return regions["vjp"](
                    backbone, cotangent, create_graph, attn_mask, head_mask, const, *det
                )
        else:
            # eager: one forward, and vjp_fn is called directly (no recompute): the same math as the compiled path, which makes an
            # eager split the parity reference for the compiled one
            def body(*primals):
                return _decoder_forward(
                    backbone, attn_mask, names, primals, head_mask=head_mask, const=const
                )

            hidden, vjp_fn = torch.func.vjp(body, *det)

            def apply(cotangent: torch.Tensor, create_graph: bool):
                return vjp_fn(cotangent, create_graph, create_graph)

        return BackboneSplit(hidden=hidden, primals=live, names=names, apply=apply)

    def _graph_ok(
        self, names, backbone, group, hb, autocast, attn_mask, head_mask, const, det
    ) -> bool:
        """Whether THIS step's head region runs under the graph: the memory decision (first call) and the shape guard."""
        settings = self.cuda_graph

        def prewarm():
            _eager_prewarm(names, backbone, group, hb, autocast, attn_mask, head_mask, const, det)

        if not guard.decide(settings, prewarm, "the force vjp head region"):
            return False
        return guard.admit_shape(settings, _shape_signature(const, det), prewarm)


@functools.lru_cache(maxsize=8)
def _log_region(kind: str, budget: float) -> None:
    """Once per (region kind, budget): which split the step runs (the A/B record in the job log)."""
    _LOG.info("force vjp: %s, activation memory budget %s", kind, budget)


def _owned_energies_only(head, energy_stack, batch, slot_of_sample, owned):
    """Zero the energy of every slot that does not own the sample (``(K, S)``), as the eager slot-routed head returns it. A compiled
    region traces the head dense (the per-slot row slicing reads host counts, so ``_routed_slot_per_atom`` declines inside a Dynamo
    trace) and would otherwise report a prediction for every slot. Only where the eager head routes (train mode, a routed stack on a
    supported device): evaluation is dense in eager too and keeps every level of theory. The energies stay differentiable (``where``
    passes the owned entries' gradient); forces and stress are already routed by the owner."""
    if head._routed_slot_per_atom(batch, energy_stack) is None:
        return energy_stack
    slots = torch.arange(energy_stack.shape[0], device=energy_stack.device).unsqueeze(1)  # (K, 1)
    keep = (slots == slot_of_sample.unsqueeze(0)) & owned.unsqueeze(0)  # (K, S)
    return torch.where(keep, energy_stack, torch.zeros_like(energy_stack))


class _Closer:
    """The head-side half of the split, carried in ``emb["force_vjp"]``: turns the region's cotangents into the stacked forces."""

    def __init__(self, owner: _Split, split: BackboneSplit):
        self.owner = owner
        self.split = split

    @property
    def outputs(self) -> dict:
        return self.split.outputs

    def stacked(self, head, emb, batch, create_graph: bool):
        """The gradient head's ``(energy_stack, forces, stress)`` via the split (the head's ``_stacked_forward_grad`` calls this in
        place of its monolithic ``autograd.grad``)."""
        from nvalchemi_models.models.chi._heads.stacked import StackedPredictions

        split = self.split
        pos = batch.pos
        displacement = emb.get("displacement")
        out_dtype = head.head.output_dtype
        if split.head_region is not None:
            # the head's energy runs INSIDE the vjp region: one decoder forward and one backward for both legs
            energy_stack, cots = split.head_region(head, batch, create_graph)
            slot_of_sample, owned, _ = head._route_energy(energy_stack, batch)
            energy_stack = _owned_energies_only(head, energy_stack, batch, slot_of_sample, owned)
            forces_stack, stress_stack = self._close(
                head, cots, pos, displacement, batch, create_graph, out_dtype, slot_of_sample, owned
            )
            emb["node_reps"] = split.outputs[
                "hidden"
            ]  # the region's (detached) hidden states, read after the heads run
        else:
            if not split.hidden.requires_grad:
                # the energy leg would reach NO backbone parameter: every backbone grad would silently come out None while the
                # forces still looked fine (checked before ``energy_from_hidden``: re-attaching afterwards cannot repair it)
                raise RuntimeError(
                    "CompiledForceVjp: the decoder produced hidden states with no autograd history, so the energy loss cannot "
                    "train the backbone. Every backbone parameter has requires_grad=False; unfreeze the backbone or drop the split."
                )
            energy_stack, energy_phys = head.energy_from_hidden(split.hidden, batch)
            slot_of_sample, owned, routed_energy = head._route_energy(energy_phys, batch)
            energy_stack = _owned_energies_only(head, energy_stack, batch, slot_of_sample, owned)
            cotangent = torch.autograd.grad(
                routed_energy.sum(),
                split.hidden,
                create_graph=create_graph,
                retain_graph=create_graph,
            )[0]
            cots = split.apply(cotangent, create_graph)
            forces_stack, stress_stack = self._close(
                head, cots, pos, displacement, batch, create_graph, out_dtype, slot_of_sample, owned
            )
            if not create_graph:
                # eval / no_grad: nothing backwards again. An energy stack that still carries the split's decoder graph would pin
                # every activation of the batch for as long as the caller holds the predictions
                energy_stack = energy_stack.detach()
        return StackedPredictions(
            energy_stack=energy_stack,
            forces_stack=forces_stack,
            stress_stack=stress_stack,
            slot_specs=head.slot_specs,
        )

    def _close(
        self, head, cots, pos, displacement, batch, create_graph, pred_dtype, slot_of_sample, owned
    ):
        """The eager preprocess leg ``d(primal)/dpos``: the primals' cotangents -> the routed forces / stress, closed by ONE
        ``autograd.grad`` over every primal. FAILS CLOSED: ``torch.func.vjp`` materialises a ZERO cotangent for a primal the decoder
        genuinely does not use, so a ``None`` does not mean "structurally zero", it means the route was SEVERED, and substituting zeros
        would silently drop that route's contribution to the force."""
        split = self.split
        if isinstance(cots, torch.Tensor):
            cots = (cots,)
        severed = [name for name, cot in zip(split.names, cots, strict=True) if cot is None]
        if severed:
            raise RuntimeError(
                f"CompiledForceVjp: the decoder VJP returned no cotangent for {severed}. Those primals never reached the decoder "
                "output, so the chain rule is broken and the forces / stress would be silently wrong (see the primal-set note in "
                "force_vjp)."
            )
        grad_inputs = [pos, displacement] if head.has_stress else [pos]
        grad_names = ["pos", "displacement"] if head.has_stress else ["pos"]
        # a primal with no autograd history (e.g. the list distances, whose dependence the list kernels fold into the displacement
        # route; the cell without a strain leaf) has no route to pos / the strain: its term is identically zero and autograd would
        # refuse it as an output. The severed-route check above still covers every primal.
        live = [(p, c) for p, c in zip(split.primals, cots, strict=True) if p.requires_grad]
        grads = torch.autograd.grad(
            [p for p, _ in live],
            grad_inputs,
            grad_outputs=[c for _, c in live],
            create_graph=create_graph,
            retain_graph=create_graph,
            allow_unused=True,
        )
        unreached = [name for name, grad in zip(grad_names, grads, strict=True) if grad is None]
        if unreached:
            raise RuntimeError(
                f"CompiledForceVjp: no primal is connected to {unreached}, so the eager preprocess leg d(primal)/d(pos) is severed: "
                "forces (and stress) would come out structurally zero with no other symptom. Check that data_preprocess still routes "
                "pos (and the strain leaf) into every field of DECODER_PRIMAL_FIELDS."
            )
        return head._scatter_routed_grads(grads, slot_of_sample, owned, batch, pred_dtype)
