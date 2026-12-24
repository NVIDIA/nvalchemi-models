# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The periodic dense release step (``release.periodic_dense``: the TILES route) on CPU: its construction, route resolution, size / head / mask
refusals and their typed codes, the session's refusal handling and the tiles' size arithmetic; the tiles kernels themselves run on the GPU legs
(``test_periodic_tiles_route.py``, ``test_periodic_tiles_capture.py``). The CPU physics identities (supercell, finite-difference forces and
triclinic stress) run on canonical execution on CPU (``tests/models/chi/model/layers/test_dense_periodic_image_sum_cpu.py``)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import nvalchemi_models.models.chi._backends.cute.planning as R
from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as pd
from nvalchemi_models.models.chi._layers.attention.list_attention import set_operand_rounding
from tests.models.chi._arch import arch_skip_reason
from tests.models.chi.backends.cute.planning.test_pipeline import DSPEC, SPEC, _pipe, _weights


@pytest.fixture(autouse=True)
def _exact(monkeypatch):
    # the toy pipelines carry m = -6 (not a shipped model's -23): these tests are about the image sum, not the band-weight precondition
    # (the always-on refusal has its own test, test_dense_fwd_delta_refusal.py::test_band_weight_bound_and_refusal)
    monkeypatch.setattr(pd, "_check_band_weight", lambda envelopes: None)
    # the CPU pipelines (arch None) are refused by the step since the table route left (canonical execution serves CPU); the construction / refusal logic
    # under test here runs no tiles kernel, so the arch gate is opened for it (a call that reached a kernel would fail loudly on CPU)
    monkeypatch.setattr(pd, "periodic_dense_arch_ok", lambda arch: True)
    set_operand_rounding(
        False
    )  # fp32 operands: the identities are about the image sum, not the bf16 rounding
    yield
    set_operand_rounding(True)


def _pipeline(spec):
    _, w = _weights(spec)
    emb = dict(w.embedding)
    gm = emb["dataset_embed_group_mask"].clone()
    gm[..., 1:] = (
        0  # the wide embedding group off (its periodic route is the list shortcut, covered on the GPU gate)
    )
    emb["dataset_embed_group_mask"] = gm
    return _pipe(spec, R.PipelineWeights(emb, w.layers, w.head))


def _system(n=60, seed=0, triclinic=False):
    """A ~10.6 A cell: every lattice vector longer than twice the list envelope's 5 A (the list heads' PAIR form groups a column atom's images
    inside the list window, so a cell with two images of one atom inside it is not supercell-invariant by construction), shorter than the
    9 A dense cutoff's reach (several image shells of copies)."""
    g = torch.Generator().manual_seed(seed)
    cell = torch.tensor([[10.6, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 10.4]])
    if triclinic:
        cell = cell + torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.8, -0.9, 0.0]])
    frac = torch.rand(n, 3, generator=g)
    z = torch.randint(1, 8, (n,), generator=g)
    return frac @ cell, cell, z


def _ds():
    return torch.zeros(1, dtype=torch.int64)


PBC = torch.ones(3, dtype=torch.bool)
_ARCH_OK = pd.periodic_dense_arch_ok


def test_the_dense_off_list_call_presents_one_tile_table_shape():
    """The list half of the periodic attention (the reach call with the dense group off) gets ONE persistent empty tile table whatever the
    caller's CSR: the eager step passes its dense CSR (e.g. 64 columns wide), the captured body its own (P, 1) stub. The reach entry picks its
    gate schedule from ``tile_cols``' width (``list_fwd_general._varhead_entry``: width <= 4 = the list-only schedule), so a width that followed the
    caller ran the same list-only call on two schedules."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _Ops:
        g: dict

    attn = object.__new__(pd.PeriodicTileAttn)
    attn._zero_rowptr = {}
    i32 = torch.int32
    eager = _Ops(
        {
            "tile_rowptr": torch.arange(9, dtype=i32)[None],
            "tile_cols": torch.arange(64, dtype=i32)[None],
            "nbr_col": torch.zeros(1),
        }
    )
    captured = _Ops(
        {
            "tile_rowptr": torch.zeros(1, 9, dtype=i32),
            "tile_cols": torch.full((1, 1), -1, dtype=i32),
            "nbr_col": torch.zeros(1),
        }
    )
    ge, gc = attn._list_ops(eager).g, attn._list_ops(captured).g
    for g in (ge, gc):
        assert (
            g["tile_rowptr"].shape == (1, 9) and not g["tile_rowptr"].any()
        )  # no column tile listed
        assert g["tile_cols"].shape == (1, 1) and bool(
            (g["tile_cols"] == -1).all()
        )  # width 1 <= 4: the list-only schedule
    assert (
        ge["tile_cols"] is gc["tile_cols"] and ge["tile_rowptr"] is gc["tile_rowptr"]
    )  # one persistent table each (graph-safe)
    assert ge["nbr_col"] is eager.g["nbr_col"]  # the list geometry passes through
    assert eager.g["tile_cols"].shape == (1, 64)  # the caller's CSR is not touched


def test_a_tiles_call_past_its_range_is_refused_typed_asked_or_auto(monkeypatch):
    """A tiles-route call past the validated range (rows > the cap, dense heads > 12) raises the typed
    ``periodic_tiles_size`` / ``periodic_tiles_heads`` at preparation, the ASKED and the AUTO tiles route alike."""
    pipe = _pipeline(SPEC)
    pos, cell, z = _system(n=200, seed=7)  # 256 padded rows
    monkeypatch.setattr(pd, "tiles_max_rows", lambda *a, **k: 128)
    for reason in (None, "tiles (asked)", "tiles (auto: high_precision gradient head)"):
        st = pd.PeriodicDenseStep(pipe, slots=128, route="tiles", reason=reason)
        with pytest.raises(R.BundleUnsupported) as ei:
            st.prepare(pos, cell, PBC, z, _ds())
        assert ei.value.code == "periodic_tiles_size" and "128 rows" in str(ei.value), reason
    with pytest.raises(R.BundleUnsupported) as ei:
        pd.check_tiles_size(1024, 16)
    assert ei.value.code == "periodic_tiles_heads"


@pytest.mark.parametrize(
    "cc,precision,head_kind,cap",
    [
        (
            (10, 3),
            "high_precision",
            "gradient",
            65536,
        ),  # Blackwell high-precision gradient (64k rows)
        ((10, 3), "default", "gradient", 32768),  # Blackwell default-class gradient
        ((10, 3), "high_precision", "direct", 65536),  # Blackwell direct heads (forward only)
        ((10, 3), "default", "direct", 65536),
        ((9, 0), "high_precision", "gradient", 32768),  # H100
        ((9, 0), "default", "direct", 32768),
        (
            (8, 0),
            "high_precision",
            "gradient",
            16384,
        ),  # A100 high-precision: the fp32 tiles backward's bound
        ((8, 0), "default", "gradient", 32768),
    ],
)
def test_every_size_class_past_the_tiles_cap_is_refused_typed(
    monkeypatch, cc, precision, head_kind, cap
):
    """One padded-row tile past each arch / class / head kind's tiles cap refuses typed (``periodic_tiles_size``), the cap itself is served."""
    monkeypatch.setattr(pd.torch.cuda, "get_device_capability", lambda *a, **k: cc)
    dev = torch.device("cuda:0")
    pd.check_tiles_size(cap, 12, dev, precision, head_kind)
    with pytest.raises(R.BundleUnsupported) as ei:
        pd.check_tiles_size(cap + 128, 12, dev, precision, head_kind)
    assert ei.value.code == "periodic_tiles_size" and str(cap + 128) in str(ei.value)


def _pipeline_cls(spec, prec):
    _, w = _weights(spec)
    emb = dict(w.embedding)
    gm = emb["dataset_embed_group_mask"].clone()
    gm[..., 1:] = 0
    emb["dataset_embed_group_mask"] = gm
    return _pipe(spec, R.PipelineWeights(emb, w.layers, w.head), prec=prec)


class _RuntimeStandIn(SimpleNamespace):
    """The attributes ``OptimizedRuntime.predict_periodic_dense`` / ``pd_session`` read (no model: the switch scope is a no-op)."""

    def __init__(self, pipe, route):
        from nvalchemi_models.models.chi._backends.cute import runtime as rtm

        o = SimpleNamespace(
            periodic_route=route,
            slots=128,
            cuda_graph=False,
            compile=None,
            capture_on_call=2,
            max_cached_buckets=3,
        )
        super().__init__(
            model=None,
            pipeline=pipe,
            options=o,
            spec=pipe.spec,
            gradient=pipe.spec.head_kind == "gradient",
        )
        self.pd_session = lambda pd_=None: rtm.OptimizedRuntime.pd_session(self, pd_)
        self._PD_INPUTS, self._host_fp = (
            rtm.OptimizedRuntime._PD_INPUTS,
            rtm.OptimizedRuntime._host_fp,
        )
        # the entry's per-structure helpers (stack 3: sid cache, input contract, session key), as bound methods
        for name in ("_pd_sid", "_pd_check_inputs", "_pd_session_key"):
            setattr(self, name, getattr(rtm.OptimizedRuntime, name).__get__(self))


def _runtime_refusal(pipe, route, n):
    """One periodic system of ``n`` atoms through ``OptimizedRuntime.predict_periodic_dense`` and the runtime's typed wrapper: the
    ``PeriodicDenseRouteRefused`` a user gets."""
    from nvalchemi_models.models.chi._backends.cute import runtime as rtm

    pos, cell, z = _system(n=n, seed=5)
    batch = SimpleNamespace(
        pos=pos[None], cell=cell[None], pbc=PBC[None], atomic_numbers=z[None], dataset_id=_ds(), atom_mask=torch.ones(1, n, dtype=torch.bool),
        charge=None, spin=None,
    )  # fmt: skip
    with pytest.raises(rtm._Refused) as ei:
        rtm.OptimizedRuntime.predict_periodic_dense(_RuntimeStandIn(pipe, route), batch)
    return rtm._periodic_dense_refusal(ei.value)


# every size class past the tiles cap, at scaled caps (TILES_MAX_ROWS 256, the sm100 high_precision / direct cap 512, the sm80 high_precision cap 128: the same class
# logic as the shipped 32,768 / 65,536 / 16,384), one padded-row tile past its cap: (capability, spec, precision class, atoms)
_PAST_TILES_CAP = [
    ("sm100_hp_gradient", (10, 3), "grad", "high_precision", 512 + 100),
    ("sm100_gradient", (10, 3), "grad", "default", 256 + 100),
    ("sm100_direct", (10, 3), "direct", "high_precision", 512 + 100),
    ("sm90_gradient", (9, 0), "grad", "default", 256 + 100),
    ("sm80_hp_gradient", (8, 0), "grad", "high_precision", 128 + 100),
]


@pytest.mark.parametrize(
    "tag,cc,kind,prec,n",
    _PAST_TILES_CAP,
    ids=[
        c[0].replace("_ec_", "_high_precision_").replace("_sp_", "_default_")
        for c in _PAST_TILES_CAP
    ],
)
@pytest.mark.parametrize("route", ["tiles", "auto"])
def test_a_cell_past_the_tiles_cap_is_refused_typed_by_the_step_and_the_runtime(
    monkeypatch, tag, cc, kind, prec, n, route
):
    """each size class past the tiles cap through ``PeriodicDenseStep.prepare`` AND the runtime entry (the session of the asked or
    auto route): ``periodic_tiles_size`` before any tiles work, the user's error the typed ``PeriodicDenseRouteRefused``. The CPU pipeline's
    device is swapped for a CUDA device of capability ``cc`` at the size check only (the tiles kernels do not run)."""
    from nvalchemi_models.models.chi._backends.cute.planning import route_report as rrm

    monkeypatch.setattr(pd, "TILES_MAX_ROWS", 256)
    monkeypatch.setattr(pd, "TILES_HIGH_PRECISION_SM100_MAX_ROWS", 512)
    monkeypatch.setattr(pd, "HA_SM80_HIGH_PRECISION_TILES_MAX_ROWS", 128)
    monkeypatch.setattr(pd.torch.cuda, "get_device_capability", lambda *a, **k: cc)
    real = pd.check_tiles_size
    seen = []

    def on_cc(rows, dh=pd.TILES_DENSE_HEADS, device=None, precision=None, head_kind=None):
        seen.append((rows, precision, head_kind))
        return real(rows, dh, torch.device("cuda:0"), precision, head_kind)

    monkeypatch.setattr(pd, "check_tiles_size", on_cc)
    monkeypatch.setattr(
        pd, "tiles_available", lambda *a, **k: None
    )  # the tiles route resolves (CPU: no bundle)
    pipe = _pipeline_cls(SPEC if kind == "grad" else DSPEC, prec)
    pos, cell, z = _system(n=n, seed=5)
    st = pd.PeriodicDenseStep(pipe, slots=128, route="tiles")
    with pytest.raises(R.BundleUnsupported) as ei:
        st.prepare(pos, cell, PBC, z, _ds())
    rows = -(-n // 128) * 128
    assert ei.value.code == "periodic_tiles_size" and str(rows) in str(ei.value), tag
    assert seen[-1] == (rows, prec, pipe.spec.head_kind)
    exc = _runtime_refusal(pipe, route, n)
    assert isinstance(exc, rrm.PeriodicDenseRouteRefused) and exc.code == "periodic_tiles_size", (
        tag,
        route,
        str(exc),
    )


def test_without_the_tiles_is_refused_typed_by_the_runtime():
    """with the tiles bundles absent (here: CPU) ``auto`` has no route on any arch: the session build's
    ``periodic_route_tiles_unavailable`` reaches the user as the typed ``PeriodicDenseRouteRefused`` like every call refusal."""
    from nvalchemi_models.models.chi._backends.cute.planning import route_report as rrm

    exc = _runtime_refusal(_pipeline(SPEC), "auto", 40)
    assert (
        isinstance(exc, rrm.PeriodicDenseRouteRefused)
        and exc.code == pd.PERIODIC_ROUTE_TILES_UNAVAILABLE
    )


def test_an_unknown_route_raises_at_the_runtime_entry():
    """An unknown ``periodic_route`` is a config error, raised by the runtime's session build, never a refusal served elsewhere."""
    from nvalchemi_models.models.chi._backends.cute import runtime as rtm

    pos, cell, z = _system(n=40, seed=5)
    batch = SimpleNamespace(
        pos=pos[None], cell=cell[None], pbc=PBC[None], atomic_numbers=z[None], dataset_id=_ds(), atom_mask=torch.ones(1, 40, dtype=torch.bool),
        charge=None, spin=None,
    )  # fmt: skip
    with pytest.raises(ValueError, match="periodic_route must be one of"):
        rtm.OptimizedRuntime.predict_periodic_dense(
            _RuntimeStandIn(_pipeline(SPEC), "bogus"), batch
        )


def test_the_release_arch_gate():
    """The periodic dense release route runs on the gated archs only (sm100 = 10.3 and 10.0, sm_90, sm_80: the tiles bundles); CPU / the torch reference (arch None)
    is refused (canonical execution serves it)."""
    gate = _ARCH_OK  # the real gate (the autouse fixture opens it for the construction tests)
    assert gate((10, 3)) and gate((10, 0)) and gate((9, 0)) and gate((8, 0))
    for arch in (None, (12, 0), (8, 6), (8, 9)):
        assert not gate(arch), arch


# ---- the runtime's periodic dense SESSION (OptimizedOptions.periodic_route; the per-structure captured step)
def test_periodic_route_auto_selection_and_override(monkeypatch):
    """``auto`` / ``None`` / ``tiles``: the TILES route (gradient and direct heads, both classes) where the tiles bundles load; where they do not, a
    typed refusal at plan time (``periodic_route_tiles_unavailable``, naming why); anything else raises; the session builds its step on the resolved route."""
    monkeypatch.setattr(pd, "tiles_available", lambda *a, **k: None)
    _, w = _weights(SPEC)
    emb = dict(w.embedding)
    gm = emb["dataset_embed_group_mask"].clone()
    gm[..., 1:] = 0
    emb["dataset_embed_group_mask"] = gm
    default = _pipe(SPEC, R.PipelineWeights(emb, w.layers, w.head), prec="default")
    assert pd.resolve_periodic_route("auto", _pipeline(SPEC)) == (
        "tiles",
        "tiles (auto: high_precision gradient head)",
    )
    assert pd.resolve_periodic_route(None, _pipeline(SPEC)) == (
        "tiles",
        "tiles (auto: high_precision gradient head)",
    )
    assert pd.resolve_periodic_route("auto", _pipeline(DSPEC)) == (
        "tiles",
        "tiles (auto: high_precision direct head)",
    )
    assert pd.resolve_periodic_route("tiles", default) == (
        "tiles",
        "tiles (tiles: default gradient head)",
    )
    sess = pd.PeriodicDenseSession(_pipeline(SPEC), route="auto", slots=128)
    assert sess.route == "tiles" and not sess.graph  # a CPU pipeline never captures
    assert sess._make_step().route == "tiles"
    monkeypatch.setattr(
        pd, "tiles_available", lambda *a, **k: "tiles: no CUDA device"
    )  # CPU / a device without the bundles
    high_precision_grad = _pipeline(SPEC)
    for asked in ("auto", None, "tiles"):
        with pytest.raises(R.BundleUnsupported) as ei:
            pd.resolve_periodic_route(asked, high_precision_grad)
        assert ei.value.code == pd.PERIODIC_ROUTE_TILES_UNAVAILABLE and "no CUDA device" in str(
            ei.value
        ), asked
    with pytest.raises(ValueError, match="periodic_route"):
        pd.resolve_periodic_route("table", high_precision_grad)


def test_fused_embedding_long_range_from_list_refusal_is_typed_on_a_native_pipeline_and_kept_by_the_reference(
    monkeypatch,
):
    """The wide group in the fused FUSED_EMBEDDING rows: a plan-time refusal (ValueError) on a NATIVE CUDA pipeline is the typed
    ``BundleUnsupported(code="fused_embedding_long_range_from_list")`` with the ValueError as the cause, in every mode (the long_range_via_list shortcut is a torch path; it
    was a RuntimeError under STRICT only, else served). A reference pipeline (arch None) keeps the shortcut, logged and named in ``fused_embedding_long_range_route``;
    an admitted plan swaps the options."""
    from types import SimpleNamespace

    import nvalchemi_models.models.chi._backends.cute.embedding.stage as E

    pipe = _pipeline(SPEC)
    step = pd.PeriodicDenseStep(pipe, slots=128, route="tiles")
    step._pd_rows = 128
    base = {"fused_embedding": False, "long_range_via_list": True}
    boom = ValueError("wide-from-list is Blackwell only")

    def refuse(*a, **k):
        raise boom

    monkeypatch.setattr(E, "embedding_fwd_plan", refuse)
    native = pd.PeriodicDenseStep(pipe, slots=128, route="tiles")
    native._pd_rows = 128
    native.pipe = SimpleNamespace(
        spec=pipe.spec, precision=pipe.precision, arch=(10, 3), device="cuda"
    )
    native.__dict__.pop("_e2wl", None)
    with pytest.raises(R.BundleUnsupported) as ei:
        native._fused_embedding_long_range_from_list(base)
    assert (
        ei.value.code
        == pd.FUSED_EMBEDDING_LONG_RANGE_FROM_LIST
        == "fused_embedding_long_range_from_list"
        and ei.value.__cause__ is boom
    )
    assert (
        step._fused_embedding_long_range_from_list(base) is None
    )  # the reference pipeline (arch None): the shortcut is its reference
    assert step.fused_embedding_long_range_route.startswith("long_range_from_list refused")
    ok = pd.PeriodicDenseStep(pipe, slots=128, route="tiles")
    ok._pd_rows = 128
    monkeypatch.setattr(E, "embedding_fwd_plan", lambda *a, **k: None)
    monkeypatch.setattr(E, "embedding_bwd_plan", lambda *a, **k: None)
    alt = ok._fused_embedding_long_range_from_list(base)
    assert (
        alt == {"fused_embedding": True, "fused_embedding_long_range_from_list": True}
        and ok.fused_embedding_long_range_route == "long_range_from_list engaged"
    )


def test_periodic_dense_route_refuses_another_taper_width(monkeypatch):
    """The periodic dense kernels are built for the 0.5 A taper: a process at another runtime width is refused at step construction (the
    route never serves it)."""
    pipe = _pipeline(SPEC)
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.4)
    with pytest.raises(pd.BundleUnsupported, match="taper width"):
        pd.PeriodicDenseStep(pipe, slots=128, route="tiles")
    monkeypatch.setattr("nvalchemi_models.models.chi._layers.attention.cutoff._DELTA", 0.5)
    pd.PeriodicDenseStep(pipe, slots=128, route="tiles")


def test_runtime_wraps_a_route_refusal_typed():
    """``OptimizedRuntime.predict``: the periodic dense route's refusal is the typed
    ``PeriodicDenseRouteRefused`` (still a ``RuntimeError``) with the route's code and its exception as the cause, recorded as a refusal;
    a refusal without a code (arch not gated, several systems) carries ``periodic_dense_refused``."""
    from nvalchemi_models.models.chi._backends.cute import runtime as rtm
    from nvalchemi_models.models.chi._backends.cute.planning import route_report as rrm

    cause = R.contracts.MemoryBudgetExceeded(
        "save=full: 41.08 GiB of saved state + workspace exceed the budget 39.64 GiB"
    )
    try:
        raise rtm._Refused(str(cause), cause.code) from cause
    except rtm._Refused as refused:
        exc = rtm._periodic_dense_refusal(refused)
    assert isinstance(exc, rrm.PeriodicDenseRouteRefused) and isinstance(exc, RuntimeError)
    assert (
        exc.code == "memory_budget" and exc.__cause__ is cause and "exceed the budget" in str(exc)
    )
    assert (
        rrm.REFUSALS[-1]["code"] == "memory_budget"
        and rrm.REFUSALS[-1]["type"] == "PeriodicDenseRouteRefused"
    )
    plain = rtm._periodic_dense_refusal(
        rtm._Refused(
            "periodic dense release route: one periodic system per call (got 2 packs, 2 samples)"
        )
    )
    assert (
        isinstance(plain, rrm.PeriodicDenseRouteRefused) and plain.code == "periodic_dense_refused"
    )


def test_tiles_size_refusal_is_typed(monkeypatch):
    """The tiles route refuses above the v3 bundles' validated range with a typed error, never a kernel fault."""
    pd.check_tiles_size(pd.TILES_MAX_ROWS)
    with pytest.raises(R.contracts.BundleUnsupported) as exc:
        pd.check_tiles_size(pd.TILES_MAX_ROWS + 128)
    assert exc.value.code == "periodic_tiles_size"
    assert str(pd.TILES_MAX_ROWS) in str(exc.value)


def test_tiles_alloc_refuses_past_the_int32_tile_indexing():
    """The kept-tile capacity is bounded by the kernels' int32 slot * 4096 tile offsets: a larger table is refused at allocation (typed), before any launch."""
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    t = pt.alloc_tables(128, 16, 4096, "meta")
    assert t.lb.shape[1] == 16
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

    with pytest.raises(BundleUnsupported, match="int32 tile indexing") as exc:
        pt.alloc_tables(32768, pt.INT32_TILES + 1, 4096, "meta")
    assert exc.value.code == "periodic_tiles_capacity"


def test_tiles_steady_caps_clamp_to_the_int32_tile_indexing():
    """The held tile capacity never passes INT32_TILES: at 49,152 rows (~347k kept tiles) the bucket of 1.15 x the count is 524,288 =
    INT32_TILES + 1, which alloc_tables refuses; the clamp keeps the call on the tiles while the count itself fits."""
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as pdm
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    n = 49152
    full_t = (n // pt.RT) * (n // pt.CT)
    cap_t, cap_e = pdm._steady_tile_caps(347_861, 10_000_000, full_t, n)
    assert cap_t == pt.INT32_TILES and cap_t >= 347_861
    pt.alloc_tables(n, cap_t, 4096, "meta")  # allocates (no int32 refusal)
    assert (
        pdm._steady_tile_caps(203_169, 1, 992 * 248, 31744)[0] == 246_016
    )  # <= 32,768 rows: unchanged, min(dense bound 246,016, bucket 262,144)
    assert (
        pdm._steady_tile_caps(100_000, 1, 992 * 248, 31744)[0] == 131_072
    )  # the bucket below the dense bound
    assert (
        pdm._steady_tile_caps(100, 1, 64, 2048)[0] == 64
    )  # the dense bound still wins below the bucket
    assert cap_e >= 24 * n + 1024


def test_tiles_steady_caps_follow_a_patched_int32_bound(monkeypatch):
    """With INT32_TILES patched low, the held capacity clamps to it (the call fits) and a table past it is refused typed (periodic_tiles_capacity)."""
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import route as pdm
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

    monkeypatch.setattr(pt, "INT32_TILES", 700)
    cap_t = pdm._steady_tile_caps(600, 1, 784, 1792)[0]  # bucket(698) = 768 > 700 >= 600 kept
    assert cap_t == 700
    pt.alloc_tables(1792, cap_t, 4096, "meta")
    with pytest.raises(BundleUnsupported) as exc:
        pt.alloc_tables(1792, 701, 4096, "meta")
    assert exc.value.code == "periodic_tiles_capacity"


def test_tiles_sm100_high_precision_range_and_list_check(monkeypatch):
    """sm100 high-precision tiles serve 65,536 rows (the fp32 backward's 512-tile row lists); the default class and sm90 / sm80 keep 32,768.
    One row tile past each limit refuses typed at plan time. Past 32,768 rows the built tables' longest kept list must fit the forward's LMAX
    (``check_tile_lists``, typed ``periodic_tiles_list_overflow``); below it N / 32 bounds the list by construction (no check)."""
    import torch

    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    cap = {"c": (10, 3)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: cap["c"])
    dev = "cuda:0"
    assert pd.tiles_max_rows("high_precision", dev) == pt.bwd_max_rows(dev) == 65536
    pd.check_tiles_size(65536, 12, dev, "high_precision")
    with pytest.raises(R.contracts.BundleUnsupported) as exc:
        pd.check_tiles_size(65536 + 128, 12, dev, "high_precision")
    assert exc.value.code == "periodic_tiles_size" and "65536" in str(exc.value)
    with pytest.raises(R.contracts.BundleUnsupported) as exc:
        pd.check_tiles_size(32768 + 128, 12, dev, "default")
    assert exc.value.code == "periodic_tiles_size"
    pd.check_tiles_size(
        65536, 12, dev, None, "direct"
    )  # direct heads (forward only): 65,536 on sm100, either class
    with pytest.raises(R.contracts.BundleUnsupported):
        pd.check_tiles_size(65536 + 128, 12, dev, None, "direct")
    assert pd.tiles_available(65536 + 128, 12, dev, "direct", "default") is not None
    for c in ((9, 0), (8, 0)):
        cap["c"] = c
        assert pt.bwd_max_rows(dev) == 32768 and pd.tiles_max_rows("high_precision", dev) == 32768
        with pytest.raises(R.contracts.BundleUnsupported):
            pd.check_tiles_size(32768 + 128, 12, dev, "high_precision")
    lmax = pt.FWD_LMAX
    pd.check_tile_lists(32 * lmax, 10 * lmax)  # within 32 LMAX rows: bounded by N / 32, not checked
    pd.check_tile_lists(32 * lmax + 128, lmax)
    with pytest.raises(R.contracts.BundleUnsupported) as exc:
        pd.check_tile_lists(32 * lmax + 128, lmax + 1)
    assert exc.value.code == "periodic_tiles_list_overflow"


def test_tiles_bwd_refuses_above_its_list_capacity():
    """The fused backwards' row-tile lists: off sm100 (here the meta device) the high-precision one holds 256 row tiles, and the default-class
    bf16 one 256 on every arch: one row tile more is refused before any launch (the old 128-tile arrays were written past at 20,480 rows)."""
    import torch

    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    assert pt.bwd_max_rows("meta") == pt.BWD_MAX_ROWS == 32768
    n = pt.BWD_MAX_ROWS + 128
    q = torch.empty(1, 1, 12, n, 128, device="meta")
    with pytest.raises(ValueError, match="list capacity"):
        pt.bwd(q, q, q, q, q, q, None, None, 1.0, 0.5, q, q, q, q, q, q)
    with pytest.raises(
        ValueError, match="list capacity"
    ):  # the default-class bf16 backward: the same capacity, refused in the wrapper
        pt.bwd_bf16(q, q, q, q, q, q, None, None, 1.0, 0.5, q, q, q, q, q, q)


class _Permissive:
    """A stand-in for the CuTe DSL modules (``cutlass``, ``cutlass.cute``, ``cuda.bindings.driver``) so a bundle's host module imports on CPU:
    every attribute is itself, a call returns its first argument (decorators stay identity)."""

    def __getattr__(self, name):
        return self

    def __call__(self, *a, **k):
        return a[0] if a else self


def _load_bwd_bf16(monkeypatch, name):
    import importlib.util
    import sys

    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    kdir = pt._BUNDLES
    for m in (
        "cutlass",
        "cutlass.cute",
        "cutlass.cute.runtime",
        "cuda",
        "cuda.bindings",
        "cuda.bindings.driver",
    ):
        monkeypatch.setitem(sys.modules, m, _Permissive())
    path = kdir / name / "periodic_dense_attention_backward" / "entry.py"
    spec = importlib.util.spec_from_file_location(f"_t_{name}", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tiles_bwd_bf16_dispatch_picks_the_two_installed_kernels(monkeypatch):
    """The installed default-class backward's dispatcher (the caller converted the views: ``default_views.prepare``): periodic_bwd_small_n for N <= 512 and
    periodic_bwd_large_n above; more rows than the column-side lists hold is a ValueError, never an assert. The sm90 entry fixes 12 heads above
    its large-N bound (``FIXED_HEADS_ABOVE``)."""
    import sys
    import types

    import torch

    ran = []
    for name in (
        "periodic_bwd_small_n",
        "periodic_bwd_large_n",
    ):  # stand-ins: the dispatch logic only (the real modules import the CuTe DSL)
        monkeypatch.setitem(
            sys.modules, name, types.SimpleNamespace(run=lambda *a, _n=name: ran.append(_n))
        )
    mod = _load_bwd_bf16(monkeypatch, "sm100")
    assert mod.TAKES_VIEWS and getattr(mod, "FIXED_HEADS_ABOVE", None) is None
    for n, want in ((512, "periodic_bwd_small_n"), (640, "periodic_bwd_large_n")):
        t = torch.empty(1, 1, 4, n, 128, device="meta")
        mod.run(t, *([None] * 24), t, t, t, None, None, None)
        assert ran[-1] == want
    with pytest.raises(ValueError, match="list capacity"):
        big = torch.empty(1, 1, 12, 32768 + 128, 128, device="meta")
        mod.run(big, *([None] * 24), big, big, big, None, None, None)
    monkeypatch.setitem(
        sys.modules,
        "periodic_bwd_small_n",
        types.SimpleNamespace(run=lambda *a: None, setup=lambda ctx: {"state": None}),
    )
    sm90 = _load_bwd_bf16(monkeypatch, "sm90")
    assert sm90.TAKES_VIEWS and sm90.FIXED_HEADS_ABOVE == sm90.LARGE_ROWS == 4096


def test_views_runs_the_native_head_counts_and_refuses_other_shapes():
    """``default_views.kernel_heads``: the kernels run the model's own dense head count (4 / 8 / 12, no padding), any other count padded to 12;
    ``prepare`` refuses what the kernels cannot take (NL x P > 1, more than 12 heads, DH != 128, a non-contiguous dh axis, non-fp32 o / lse)
    with a ValueError before any launch."""
    import torch

    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as default

    assert [default.kernel_heads(h) for h in (4, 8, 12, 6, 2)] == [4, 8, 12, 12, 12]

    def views(nl=1, p=1, hd=4, n=256, dh=128, odt=torch.float32):
        q = torch.empty(nl, p, hd, n, dh, device="meta")
        o = torch.empty(nl, p, n, hd, dh, dtype=odt, device="meta")
        lse = torch.empty(nl, p, hd, n, dtype=odt, device="meta")
        return q, q, q, o, lse, o, q, q, q

    for bad in (views(p=2), views(hd=16), views(dh=64), views(odt=torch.bfloat16)):
        with pytest.raises(ValueError, match="periodic_dense_attention_backward"):
            default.prepare(*bad)
    strided = torch.empty(1, 1, 4, 256, 256, device="meta")[..., ::2]
    with pytest.raises(ValueError, match="dh axis"):
        default.prepare(strided, *views()[1:])


def test_tiles_heads_refusal_is_typed():
    """The 12-head bundles serve 12 dense heads and fewer (the students' 4 / 8, by zero head padding: ``PeriodicTileAttn._pad``); more than 12 is
    refused at plan time with a typed refusal."""
    for hd in (4, 8, 12):
        pd.check_tiles_size(1024, hd)
    with pytest.raises(R.contracts.BundleUnsupported) as exc:
        pd.check_tiles_size(1024, 16)
    assert exc.value.code == "periodic_tiles_heads"


def test_tables_bwd_bundle_matches_the_torch_reference():
    """``periodic_tiles.tables_bwd`` (the ``periodic_tiles_build_bwd`` bundle, Blackwell) vs ``periodic_tiles_reference.tables_bwd`` (torch fp32) on a small random system with random
    table cotangents: dpos / dcell agree to fp32 accumulation noise."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA only")
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt
    from tests.models.chi.kernels._oracles import periodic_tiles as ptr

    if pt.load("tbwd") is None:
        pytest.skip(
            arch_skip_reason(
                "sm10x",
                reason=f"no tables backward bundle on this device: {pt.backend_error('tbwd')}",
            )
        )
    dev = torch.device("cuda")
    n = 256
    pos0, cell0, _ = _system(n=n, seed=7)
    pos, cellm = pos0.to(dev), cell0.to(dev)
    sid = torch.zeros(1, n, dtype=torch.int32, device=dev)
    amask = torch.ones(1, n, dtype=torch.int32, device=dev)
    cell = cellm.reshape(1, 1, 3, 3).expand(1, n, 3, 3).contiguous()
    inv = torch.linalg.inv(cellm).reshape(1, 1, 3, 3).expand(1, n, 3, 3).contiguous()
    pbc = torch.ones(1, n, 3, device=dev)
    prm = torch.tensor([9.0, 8.0, 3.0, -23.0], device=dev)
    full_t = (n // 128) * (n // 32)
    tab = pt.alloc_tables(n, full_t, 400_000, dev)
    pt.build(pos.reshape(1, n, 3), cell, inv, pbc, amask, sid, prm, 0.5, tab)
    g = torch.Generator(device=dev).manual_seed(3)
    dlb = torch.randn(1, tab.cap_t, pt.RT, pt.CT, device=dev, generator=g) * 1e-2
    dent_t = torch.randn(1, tab.cap_e, device=dev, generator=g) * 1e-2
    dent_b = torch.randn(1, tab.cap_e, device=dev, generator=g) * 1e-2
    nnz, n_ent = (int(x) for x in tab.counts[0, :2].tolist())
    dlb[:, nnz:] = 0
    dent_t[:, n_ent:] = 0
    dent_b[:, n_ent:] = 0
    kp, kc = pt.tables_bwd(
        pos.reshape(1, n, 3), cell, inv, pbc, amask, sid, prm, 0.5, tab, dlb, dent_t, dent_b
    )
    rp, rc = ptr.tables_bwd(
        pos.reshape(1, n, 3),
        cell,
        inv,
        pbc,
        amask,
        sid,
        prm,
        0.5,
        tab.rowptr,
        tab.cols,
        tab.off,
        tab.pair,
        tab.counts,
        dlb,
        dent_t,
        dent_b,
    )
    scale = float(rp.abs().max())
    assert float((kp - rp).abs().max()) < 2e-4 * scale + 1e-6
    assert float((kc - rc).abs().max()) < 2e-4 * float(rc.abs().max()) + 1e-6
    # the bundle ACCUMULATES into a caller's dpos (the release step's buffer): accumulator + the plain cotangent, bitwise
    acc = torch.randn(1, n, 3, device=dev, generator=g)
    ap = acc.clone()
    ap2, ac = pt.tables_bwd(
        pos.reshape(1, n, 3),
        cell,
        inv,
        pbc,
        amask,
        sid,
        prm,
        0.5,
        tab,
        dlb,
        dent_t,
        dent_b,
        dpos=ap,
    )
    assert ap2.data_ptr() == ap.data_ptr()
    assert torch.equal(ap, acc + kp)
    assert torch.equal(ac, kc)
    with pytest.raises(ValueError, match="dpos must be fp32 contiguous"):
        pt.tables_bwd(
            pos.reshape(1, n, 3),
            cell,
            inv,
            pbc,
            amask,
            sid,
            prm,
            0.5,
            tab,
            dlb,
            dent_t,
            dent_b,
            dpos=acc[:, :-1],
        )


def _long_range_pipeline(spec, long_range_cutoff):
    """A pipeline whose wide embedding group is live and whose clamped cutoff is ``long_range_cutoff`` (above the 6.0 A list cutoff for a shipped small student's 6.244)."""
    _, w = _weights(spec)
    emb = dict(w.embedding)
    gm = emb["dataset_embed_group_mask"].clone()
    gm[..., 1:] = 1
    emb["dataset_embed_group_mask"] = gm
    ep = emb["env_params"].clone()
    ep[1, 0] = long_range_cutoff
    emb["env_params"] = ep
    return _pipe(spec, R.PipelineWeights(emb, w.layers, w.head))


def test_long_range_group_above_the_list_cutoff_widens_the_list_only_when_needed():
    inside = _long_range_pipeline(SPEC, 5.0)
    assert pd.pd_list_cutoff(inside) == float(inside.layers[0].list_cutoff) == 6.0
    over = _long_range_pipeline(SPEC, 6.244)
    assert float(over.layers[0].list_cutoff) == 6.0  # the list-attention heads keep their cutoff
    assert pd.pd_list_cutoff(over) == pytest.approx(6.244 + pd.LONG_RANGE_LIST_MARGIN)
    assert pd.PeriodicDenseStep(over, slots=128, route="tiles")._long_range_shortcut(PBC)


def test_pipeline_workspace_budget_reaches_the_layer_plans_of_the_periodic_step():
    """``OptimizedPipeline(workspace_budget_mb=)`` is the budget of the periodic dense step's layer sessions too (``ExternalGeometryStep``): a
    1 MiB budget refuses its gradient step by the layer plan's own check; the default (None: half the device memory) is unchanged."""
    from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import ExternalGeometryStep

    plain = _pipeline(SPEC)
    assert ExternalGeometryStep(plain, slots=128).bundle.workspace_budget_mb is None
    plain.workspace_budget_mb = 1
    assert ExternalGeometryStep(plain, slots=128).bundle.workspace_budget_mb == 1
    tight = _pipeline(SPEC)
    tight.workspace_budget_mb = 1
    step = pd.PeriodicDenseStep(tight, slots=128, route="tiles")
    assert (
        step.bundle.workspace_budget_mb == 1
    )  # (the refusal at the layer plan; the periodic step's run is GPU-only)
    assert (
        pd.PeriodicDenseStep(_pipeline(SPEC), slots=128, route="tiles").bundle.workspace_budget_mb
        is None
    )


def test_step_teardown_is_silent(monkeypatch):
    """``ExternalGeometryStep.__del__`` at interpreter teardown: no module-level name, no exception, no message."""
    import subprocess
    import sys
    from pathlib import Path

    from nvalchemi_models.models.chi._backends.cute.periodic_dense import (
        step as periodic_dense_step,
    )
    from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import ExternalGeometryStep

    step = ExternalGeometryStep(_pipeline(SPEC), slots=128)
    monkeypatch.setattr(periodic_dense_step, "torch", None)
    step.__del__()  # the teardown state: must not raise
    monkeypatch.setattr(step, "close", lambda: (_ for _ in ()).throw(RuntimeError("closing")))
    step.__del__()  # a failing close at teardown is swallowed
    root = Path(__file__).resolve().parents[5]
    code = (
        f"import sys; sys.path[:0] = [{str(root)!r}, {str(root / 'src')!r}]\n"
        "from tests.models.chi.kernels.periodic_dense.test_periodic_dense_release import SPEC, _pipeline\n"
        "from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import ExternalGeometryStep\n"
        "STEP = ExternalGeometryStep(_pipeline(SPEC), slots=128)\n"
    )
    res = subprocess.run(  # noqa: S603  fixed argv, no untrusted input
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600, check=False
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert "Exception ignored" not in res.stderr and "suppress" not in res.stderr, res.stderr[
        -2000:
    ]


def test_the_tiles_route_refuses_a_dense_mask_that_is_not_unit():
    """The tiles forward writes its output without a head-mask product (the mask is unit on every served call: one dense head group, every dataset's
    dense heads all live or all dead). A model whose dataset row mixes live and dead dense heads is refused typed at construction."""
    pipe = _pipeline(SPEC)
    hl = pipe.spec.group_heads[0]
    emb = pipe.embedding_w
    assert pd.PeriodicDenseStep(pipe, slots=128, route="tiles").dense_mask_unit  # unit: constructs
    hm = emb["dataset_head_mask"].clone()
    hm[0, hl] = 0.0  # one dense head of dataset 0 dead, the others live
    hm[0, hl + 1] = 1.0
    emb["dataset_head_mask"] = hm
    with pytest.raises(R.BundleUnsupported) as ei:
        pd.PeriodicDenseStep(pipe, slots=128, route="tiles")
    assert ei.value.code == pd.PERIODIC_TILES_MASK_NOT_UNIT
