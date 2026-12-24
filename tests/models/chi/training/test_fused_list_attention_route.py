# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``FusedListAttention``: a training step on the list-attention and displacement-moments kernels against the same model on the torch
reference.

A random-weight small model (the v3 list layer: two cutoff groups, 128 Gaussians in the embedding, a 128-wide head) at the smallest padded
size (one pack of 128 rows), in both precision classes (default: bf16 operands; high precision: ``bf16w`` linears and the ``six_term``
line), on a gradient head (forces and the loss' gradients need the double backward) and a direct head, at the head counts of the shipped
students ((H, HL) = (8, 4)) and the teacher ((24, 12)). Nothing is read from the environment.

* parity: the loss, the forces and every parameter's gradient of the kernel route (``FusedListAttention(mode="kernel")`` + ``DoubleBackward``)
  against the same weights on the torch reference, relative L2, bounds ``TOL``;
* launch counts: the list-attention and moments forward, backward and (gradient head) double-backward kernels each fire, and no torch
  reference runs (list attention, moments, list-attention double backward); the same counters read > 0 without the route, so a counter
  that never moves cannot pass;
* the typed refusal: ``mode="kernel"`` raises ``FusedListAttentionRefused`` where the kernels are not served (a CPU model, a call outside
  the moments' covered shape, ``kernel_impl`` switched to the reference after ``apply``); ``auto`` reports the reference instead;
* the embedding's pre-hook: applying the route twice leaves one hook, and an unrouted model has none and runs bit-identically twice.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import sys

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
from nvalchemi_models.models.chi._backends.cute.training.double_backward import DoubleBackward
from nvalchemi_models.models.chi._backends.cute.training.fused_list_attention import (
    FusedListAttention,
    FusedListAttentionRefused,
)
from nvalchemi_models.models.chi._kernels import _operations
from nvalchemi_models.models.chi._training.routes import prepare_for_training
from tests.models.chi.conftest import (
    make_synthetic_packed_batch,
    make_tiny_atomistics,
    make_tiny_gradient_heads,
    make_tiny_stacked_heads,
    set_seed,
)
from tests.models.chi.model.api.test_list_fused_attention import _randomize, _v3_cfg

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SHAPES = {"H8_HL4": (8, [4, 4]), "H24_HL12": (24, [12, 12])}
CLASSES = {
    "default": {"linear_gemm_impl": "torch", "precision": "bf16"},
    "high_precision": {"linear_gemm_impl": "bf16w", "precision": "six_term"},
}
# relative L2 of the kernel route against the torch reference (loss: relative error). GB300, both head counts: default class loss <= 8e-4, forces <= 2e-3,
# worst parameter 3.9e-3; high precision loss <= 2.3e-6, forces <= 7.2e-6, worst parameter 2.6e-4. The bf16 line carries its operand rounding
TOL = {"default": 2e-2, "high_precision": 2e-3}
FLOOR_FRACTION = {"default": 1e-2, "high_precision": 1e-6}
FWD_OPS = {
    "default": "list_attention_forward",
    "high_precision": "list_attention_forward_high_precision",
}
BWD_OPS = {
    "default": "list_attention_backward",
    "high_precision": "list_attention_backward_high_precision",
}
DBL_OPS = {
    "default": "list_attention_double_backward",
    "high_precision": "list_attention_double_backward_high_precision",
}
DM_FWD, DM_BWD, DM_DBL = (
    "displacement_moments_forward",
    "displacement_moments_backward",
    "displacement_moments_double_backward",
)


def _model(
    shape: str, cls: str, head: str, *, device: str = "cuda", rbf: int = 128, crystal: bool = False
):
    heads_n, groups = SHAPES[shape]
    set_seed(0)
    cfg = _v3_cfg(
        num_attention_heads=heads_n,
        head_group_sizes=groups,
        head_cutoff_caps=[6.0, 12.0],
        head_group_cutoff_init=[5.0, 11.0],
        disp_rbf_count=rbf,
        embed_cutoff_caps=[
            6.0,
            12.0,
        ],  # the embedding's two cutoff groups: the moments kernels' shape (128 Gaussians each)
        embed_group_rbf_radius_scale=0.8,
        hidden_size=128,
        linear_gemm_impl=CLASSES[cls]["linear_gemm_impl"],
    )
    if crystal:  # production masks the wide dense group off for periodic samples
        cfg["head_group_datasets"] = {"test_ds": [0]}
    if head == "gradient":
        cfg["direct_forces"] = False
        heads = make_tiny_gradient_heads()
    else:
        heads = make_tiny_stacked_heads()
    model = make_tiny_atomistics(heads=heads, **cfg).to(device)
    _randomize(model)
    from nvalchemi_models.models.chi._layers.attention.state import set_model_kernel_precision

    set_model_kernel_precision(model, CLASSES[cls]["precision"])
    return model


def _batch(device: str = "cuda", *, pbc: bool = False):
    """One pack of 128 rows (the smallest padded size the kernels serve), three systems."""
    return make_synthetic_packed_batch(
        (24, 30, 18), max_atoms_per_pack=128, fixed_num_packs=1, pbc=pbc, device=device
    )


def _step(model, batch):
    """Loss on forces and energy (a gradient head differentiates its force leg twice), its gradients and the forces."""
    model.zero_grad(set_to_none=True)
    out = model(batch)
    real = batch.atom_mask.bool()
    forces = out["forces"]["forces"]
    loss = forces[real].square().sum() + out["energy"]["energy"].square().sum()
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss), forces[real].detach().clone(), grads


def _rel(a: torch.Tensor, b: torch.Tensor, floor: float) -> float:
    return float((a.double() - b.double()).norm() / max(float(b.double().norm()), floor, 1e-30))


class _Census:
    """Counts the ``run`` calls of every kernel the loader hands out (by op name) and the torch-reference entries the route replaces.
    Patch BEFORE the model is prepared: a route resolves its kernels in ``apply``."""

    REFS = (
        ("nvalchemi_models.models.chi._network", "fused_list_attention_reference", "list_attention_reference"),
        ("nvalchemi_models.models.chi._backends.cute.attention.list_attention", "_dbl_bwd_reference", "list_attention_double_backward_reference"),
    )  # fmt: skip

    def __init__(self):
        self.kernels = collections.Counter()
        self.refs = collections.Counter()

    @contextlib.contextmanager
    def patch(self):
        census = self
        orig_kernel = _operations.kernel
        undo: list[tuple[object, str, object]] = []

        class _Proxy:
            def __init__(self, op, k):
                self._op, self._k = op, k

            def run(self, *a, **kw):
                census.kernels[self._op] += 1
                return self._k.run(*a, **kw)

            def __getattr__(self, n):
                return getattr(self._k, n)

        def kernel(op, device=None):
            return _Proxy(str(op), orig_kernel(op, device))

        def swap(mod, name, new):
            undo.append((mod, name, getattr(mod, name)))
            setattr(mod, name, new)

        for m in list(sys.modules.values()):
            if (
                getattr(m, "__name__", "").startswith("nvalchemi_models")
                and getattr(m, "kernel", None) is orig_kernel
            ):
                swap(m, "kernel", kernel)
        for modname, fname, label in self.REFS:
            f = getattr(sys.modules[modname], fname)

            def wrapped(*a, _f=f, _label=label, **k):
                census.refs[_label] += 1
                return _f(*a, **k)

            for m in list(sys.modules.values()):
                if (
                    getattr(m, "__name__", "").startswith("nvalchemi_models")
                    and getattr(m, fname, None) is f
                ):
                    swap(m, fname, wrapped)
        from nvalchemi_models.models.chi._geometry.disp_basis import DispBasisEmbedding

        orig_ref = DispBasisEmbedding._reference_moments

        def ref_moments(self_, *a, **k):
            census.refs["moments_reference"] += 1
            return orig_ref(self_, *a, **k)

        swap(DispBasisEmbedding, "_reference_moments", ref_moments)
        try:
            yield self
        finally:
            for mod, name, old in reversed(undo):
                setattr(mod, name, old)


def _routes(mode: str = "kernel"):
    return [FusedListAttention(mode=mode), DoubleBackward(mode=mode)]


# ------------------------------------------------------------------------------------------------- parity
@needs_gpu
@pytest.mark.parametrize("pbc", [False, True], ids=["molecule", "crystal"])
@pytest.mark.parametrize("head", ["gradient", "direct"])
@pytest.mark.parametrize("cls", list(CLASSES))
@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_kernel_route_matches_the_torch_reference_step(shape, cls, head, pbc):
    ref_model = _model(shape, cls, head, crystal=pbc)
    kernel_model = copy.deepcopy(ref_model)
    batch = _batch(pbc=pbc)
    lines = prepare_for_training(kernel_model, _routes("kernel"))
    assert lines[0].startswith("fused list attention: kernel"), lines[0]
    prepare_for_training(ref_model, [])
    loss_ref, f_ref, g_ref = _step(ref_model, batch)
    loss_k, f_k, g_k = _step(kernel_model, batch)
    assert loss_ref > 0 and torch.isfinite(torch.tensor(loss_k))
    assert set(g_k) == set(g_ref) and g_ref
    gmax = max(float(g.double().norm()) for g in g_ref.values())
    # a gradient far below the largest one (a scalar cutoff) is judged against that scale, not its own: the bf16 line's operand rounding is
    # a fixed fraction of the step's gradient scale (FLOOR_FRACTION)
    floor = FLOOR_FRACTION[cls] * gmax
    rels = {n: _rel(g_k[n], g_ref[n], floor) for n in g_ref}
    worst = max(rels, key=rels.get)
    f_rel = _rel(f_k, f_ref, 1e-12)
    l_rel = abs(loss_k - loss_ref) / loss_ref
    sm = "".join(map(str, torch.cuda.get_device_capability()))
    print(
        f"ROUTE_PARITY sm_{sm} {shape} {cls} {head} {'crystal' if pbc else 'molecule'} loss={l_rel:.2e} forces={f_rel:.2e} "
        f"grad_max={rels[worst]:.2e} ({worst}, |g|/gmax={float(g_ref[worst].double().norm()) / gmax:.1e}) grad_median={sorted(rels.values())[len(rels) // 2]:.2e} n_params={len(rels)}",
        flush=True,
    )
    tol = TOL[cls]
    assert l_rel < tol, f"loss {l_rel:.3e}"
    assert f_rel < tol, f"forces {f_rel:.3e}"
    bad = {n: r for n, r in rels.items() if r > tol}
    assert not bad, (
        f"{len(bad)} of {len(rels)} parameter gradients over {tol:g}: {dict(sorted(bad.items(), key=lambda kv: -kv[1])[:5])}"
    )


# ------------------------------------------------------------------------------------------------- launch counts
@needs_gpu
@pytest.mark.parametrize("head", ["gradient", "direct"])
@pytest.mark.parametrize("cls", list(CLASSES))
@pytest.mark.parametrize("shape", list(SHAPES))
def test_the_kernels_fire_and_no_torch_reference_runs(shape, cls, head):
    with _Census().patch() as census:
        model = _model(shape, cls, head)
        prepare_for_training(model, _routes("kernel"))
        _step(model, _batch())
    kernels, refs = dict(census.kernels), dict(census.refs)
    print(f"ROUTE_COUNTS {shape} {cls} {head} kernels={kernels} refs={refs}", flush=True)
    must = [FWD_OPS[cls], BWD_OPS[cls], DM_FWD, DM_BWD]
    if head == "gradient":
        must += [DBL_OPS[cls], DM_DBL]
    for op in must:
        assert kernels.get(op, 0) > 0, f"{op} did not launch: {kernels}"
    if head == "direct":
        assert kernels.get(DBL_OPS[cls], 0) == 0 and kernels.get(DM_DBL, 0) == 0, kernels
    assert not refs, f"a torch reference ran under mode='kernel': {refs}"
    assert FusedListAttention.moments_fallbacks(model) == {}


@needs_gpu
def test_the_reference_counters_move_without_the_route():
    """The control of the count test: the same step with no route reads the torch references."""
    with _Census().patch() as census:
        model = _model("H8_HL4", "default", "gradient")
        prepare_for_training(model, [])
        _step(model, _batch())
    assert census.refs["list_attention_reference"] > 0, dict(census.refs)
    assert census.refs["moments_reference"] > 0, dict(census.refs)
    assert not census.kernels.get(FWD_OPS["default"]) and not census.kernels.get(DM_FWD), dict(
        census.kernels
    )


# ------------------------------------------------------------------------------------------------- refusal and fallback
def test_kernel_mode_refuses_a_cpu_model_and_auto_reports_it():
    model = _model("H8_HL4", "default", "gradient", device="cpu")
    with pytest.raises(FusedListAttentionRefused, match="cpu"):
        FusedListAttention(mode="kernel").apply(model)
    line = FusedListAttention(mode="auto").apply(model)
    assert "torch reference" in line and "cpu" in line, line
    assert all(getattr(m, "list_attention_fn", None) is None for m in model.modules()), (
        "a refused route changed the model"
    )
    assert isinstance(FusedListAttentionRefused("x"), ValueError)
    with pytest.raises(ValueError, match="mode"):
        FusedListAttention(mode="always")


@needs_gpu
def test_kernel_mode_refuses_the_moments_outside_the_covered_shape_and_auto_falls_back():
    """8 Gaussians in the embedding, not the 128 the moments kernels are built for: ``kernel`` raises at the first forward (the
    list attention itself stays served), ``auto`` runs that one op on the torch reference and the rest on the kernels."""
    model = _model("H8_HL4", "default", "gradient", rbf=8)
    prepare_for_training(model, [FusedListAttention(mode="kernel")])
    with pytest.raises(FusedListAttentionRefused, match="Gaussians"):
        model(_batch())
    with _Census().patch() as census:
        auto = _model("H8_HL4", "default", "gradient", rbf=8)
        line = prepare_for_training(auto, [FusedListAttention(mode="auto")])[0]
        auto(_batch())
    assert "torch reference" in line, line
    fallbacks = FusedListAttention.moments_fallbacks(auto)
    assert fallbacks and all("Gaussians" in why and n > 0 for why, n in fallbacks.items()), (
        fallbacks
    )
    assert census.kernels.get(FWD_OPS["default"], 0) > 0, dict(census.kernels)
    assert census.refs["moments_reference"] > 0 and not census.kernels.get(DM_FWD), dict(
        census.refs
    )


@needs_gpu
def test_a_call_after_the_kernels_stop_being_served_raises_in_kernel_mode_only():
    model = _model("H8_HL4", "default", "direct")
    prepare_for_training(model, [FusedListAttention(mode="kernel")])
    batch = _batch()
    before = lfa._REFERENCE
    lfa._REFERENCE = (
        True  # the process switch the reference mode flips (restored by the conftest, and here)
    )
    try:
        with pytest.raises(FusedListAttentionRefused, match="not served"):
            model(batch)
    finally:
        lfa._REFERENCE = before


# ------------------------------------------------------------------------------------------------- the embedding hook
def _hooked(model):
    return [
        m
        for m in model.modules()
        if getattr(m, "disp_basis", None) is not None and "_image_list_columns_hook" in m.__dict__
    ]


@needs_gpu
def test_applying_the_route_twice_leaves_one_embedding_hook_and_an_unrouted_model_none():
    model = _model("H8_HL4", "default", "direct")
    assert _hooked(model) == [] and all(
        not m._forward_pre_hooks
        for m in model.modules()
        if getattr(m, "disp_basis", None) is not None
    )
    route = FusedListAttention(mode="kernel")
    route.apply(model)
    (emb,) = _hooked(model)
    after_first = len(emb._forward_pre_hooks)
    route.apply(model)
    FusedListAttention(mode="auto").apply(model)
    assert len(emb._forward_pre_hooks) == after_first == 1
    # the hook feeds the moments: a forward still launches them, once per call
    with _Census().patch() as census:
        fresh = _model("H8_HL4", "default", "direct")
        r = FusedListAttention(mode="kernel")
        r.apply(fresh)
        r.apply(fresh)
        fresh(_batch())
    assert census.kernels.get(DM_FWD, 0) > 0, dict(census.kernels)


@needs_gpu
def test_an_unrouted_model_is_unchanged_and_deterministic():
    """No route: no ``list_attention_fn`` / ``moments_fn`` is set and no hook is registered, and two steps of the same weights agree to
    float noise (the torch reference's scatter adds are not bitwise)."""
    model = _model("H8_HL4", "default", "gradient")
    prepare_for_training(model, [])
    assert all(getattr(m, "list_attention_fn", None) is None for m in model.modules())
    assert all(
        getattr(getattr(m, "disp_basis", None), "moments_fn", None) is None for m in model.modules()
    )
    batch = _batch()
    a = _step(model, batch)
    b = _step(model, batch)
    assert abs(a[0] - b[0]) < 1e-5 * abs(a[0]) and _rel(a[1], b[1], 1e-12) < 1e-5


@needs_gpu
def test_auto_counts_no_fallback_on_a_covered_step():
    """``auto`` on the covered shape: every moments call runs on the kernels, so the fallback counter stays empty (and resets at each apply)."""
    model = _model("H8_HL4", "default", "gradient")
    prepare_for_training(model, [FusedListAttention(mode="auto"), DoubleBackward(mode="auto")])
    _step(model, _batch())
    assert FusedListAttention.moments_fallbacks(model) == {}
