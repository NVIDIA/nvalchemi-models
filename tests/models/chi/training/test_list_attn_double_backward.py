# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The list attention's double-backward KERNEL side: the registration hook of ``_backends/cute/training/double_backward.py``, the
stand-in kernels it launches (``list_attention_double_backward``), its modes and the double backward against the double autograd of
the torch reference."""

from __future__ import annotations

import ast

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
from nvalchemi_models.models.chi._backends.cute.training import double_backward as db
from nvalchemi_models.models.chi._kernels import _layout
from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod
from tests.models.chi._kernel_fixtures import BWD, DBL, FWD
from tests.models.chi._kernel_fixtures import RefKernels as _RefKernels
from tests.models.chi._list_attn_inputs import reference as _reference
from tests.models.chi._list_attn_inputs import system_inputs as _system_inputs
from tests.models.chi.training._ops import skip_unless_ops

INPUTS20 = [
    "q", "k", "v", "nbr_disp", "nbr_dist", "nbr_col", "gq", "gk", "pos", "amask", "sid", "params", "head_mask", "scale",
    "list_cutoff", "dv_cubic_scale", "want_geom", "want_params", "tile_rowptr", "tile_cols",
]  # fmt: skip
DD = ["dd_q", "dd_k", "dd_v", "dd_gq", "dd_gk", "dd_params", "dd_nbr_disp", "dd_pos"]
G2 = [
    "g2_q",
    "g2_k",
    "g2_v",
    "g2_gq",
    "g2_gk",
    "g2_params",
    "g2_nbr_disp",
    "g2_pos",
    "g2_go",
    "g2_dD",
]
WRT = (
    "q",
    "k",
    "v",
    "nbr_disp",
    "gq",
    "gk",
    "pos",
    "params",
)  # the first-order gradients the force loss reads


def _params_of(path, fname: str) -> list[str]:
    """Positional parameter names of ``fname`` in a bundle file (read from the source: importing needs the DSL)."""
    tree = ast.parse(path.read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fname)
    names = [a.arg for a in fn.args.args]
    if (
        not names and fn.args.vararg is not None
    ):  # the bf16 backward's entry is ``run(*args)`` (33 plain / 35 accumulating): the named contract is ``_run_acc``'s
        acc = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_run_acc"
        )
        names = [a.arg for a in acc.args.args if a.arg not in ("d_nbr_disp_acc", "dpos_acc")]
    return names


# ------------------------------------------------------------------------------------------------- registry, contract
@skip_unless_ops("list_attention_backward", "list_attention_double_backward")
def test_double_backward_contract_is_the_backward_plus_second_cotangents():
    """The caller's contract is the 43-argument double backward (the backward's 20 inputs, ``row0``, ``o32 / lse / go / dD``,
    the eight ``dd_*`` and ten ``g2_*``): the entry shim hands it to the kernel's production-order host function
    ``_run_one`` unchanged (any ``row0 / NR / N``). The launch chain starts with a non-PDL launch."""
    bwd_dir = _layout.op_dir("list_attention_backward", "sm100")
    dbl_dir = _layout.op_dir("list_attention_double_backward", "sm100")
    if not (bwd_dir / "kernel.py").is_file() or not (dbl_dir / "kernel.py").is_file():
        pytest.skip("the sm100 sources of the two ops are not in this package")
    bwd = _params_of(bwd_dir / "kernel.py", "run")
    path = dbl_dir / "kernel.py"
    dbl = _params_of(path, "_run_one")
    assert bwd[:20] == dbl[:20] == INPUTS20
    assert bwd[20] == dbl[20] == "row0"
    assert bwd[21:25] == dbl[21:25] == ["o32", "lse", "go", "dD"]
    assert dbl[25:33] == DD and dbl[33:] == G2
    entry = (dbl_dir / "entry.py").read_text()  # the flat Blackwell entry in front of kernel.py
    assert "import kernel as _k" in entry
    assert "len(args) != 43" in entry and "_k._run_one(*args)" in entry
    src = path.read_text()
    assert src.count("use_pdl=False") == 1  # the first launch of the call is non-PDL
    assert src.count("use_pdl=True") >= 3
    assert "def run(" in src and "gen_code" in src


def test_selector():
    """``enable`` takes the three modes and registers both precision lines; ``disable`` removes them; ``off`` is not a mode."""
    for mode in db.DOUBLE_BACKWARD_MODES:
        db.enable(mode)
        assert (
            lfa._DOUBLE_BACKWARD["bf16"] is not None
            and lfa._DOUBLE_BACKWARD["six_term"] is not None
        )
    db.disable()
    assert lfa._DOUBLE_BACKWARD == {"bf16": None, "six_term": None}
    for bad in ("fast", "off"):
        with pytest.raises(ValueError):
            db.enable(bad)
    assert lfa._DOUBLE_BACKWARD == {"bf16": None, "six_term": None}


# ------------------------------------------------------------------------------------------------- recorded calls
P, H, HL, DH, C = 2, 4, 2, 8, 6


class _Recorder:
    """``kernel(name, dev)`` stand-in: records ``(name, args)`` and writes reproducible random values into the call's
    outputs (the last 4 / 8 / 10 arguments of the forward / backward / double-backward ops)."""

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []

    def __call__(self, name, device=None):
        rec = self
        n_out = {FWD: 4, BWD: 8, DBL: 10}[name]

        class _K:
            def run(self, *args):
                rec.calls.append((name, args))
                g = torch.Generator().manual_seed(100 + len(rec.calls))
                for t in args[-n_out:]:
                    t.copy_(torch.randn(t.shape, generator=g, dtype=torch.float64).to(t.dtype))

        return _K()

    def args(self, name):
        (got,) = (a for n, a in self.calls if n == name)
        return got


@pytest.fixture
def recorder(monkeypatch):
    """The recording stand-in behind the first-order calls (``lfa``) and the double-backward launches (``db``), registered in ``kernel`` mode."""
    rec = _Recorder()
    monkeypatch.setattr(lfa, "kernel", rec)
    monkeypatch.setattr(db, "kernel", rec)
    db.enable("kernel")
    yield rec
    db.disable()


def _inputs(row0: int, nr: int, n: int, act=torch.bfloat16) -> dict:
    """The function's inputs: ``act`` leaves for q / k / v / gq / gk (bf16 = already the kernels' operands, so
    their saved tensors are the leaves), fp32 geometry; dead slots (dist >= 12), the self image (dist 0) and padding
    atoms so the masks of the second cotangents are exercised."""
    g = torch.Generator().manual_seed(0)

    def r(*s, dt=torch.float32, grad=True):
        return torch.randn(*s, generator=g).to(dt).requires_grad_(grad)

    tr, t = -(-nr // 128), -(-n // 128)
    dist = torch.rand(P, nr, C, generator=g) * 14.0
    dist[:, :, 0] = 0.0
    amask = torch.ones(P, n, dtype=torch.int32)
    amask[:, -5:] = 0
    return {
        "q": r(P, H, nr, DH, dt=act),
        "k": r(P, H, n, DH, dt=act),
        "v": r(P, H, n, DH, dt=act),
        "nbr_disp": r(P, nr, C, 3),
        "nbr_dist": dist,
        "nbr_col": torch.zeros(P, nr, C, dtype=torch.int32),
        "gq": r(P, nr, HL, 64, dt=act),
        "gk": r(P, n, HL, 64, dt=act),
        "pos": r(P, n, 3),
        "amask": amask,
        "sid": torch.where(amask > 0, 0, -1).to(torch.int32),
        "params": r(2, 4),
        "head_mask": torch.ones(P, nr, H),
        "scale": DH**-0.5,
        "list_cutoff": 6.0,
        "dv_cubic_scale": 0.25,
        "tile_rowptr": torch.zeros(P, tr + 1, dtype=torch.int32),
        "tile_cols": torch.full((P, tr * t), -1, dtype=torch.int32),
        "row0": row0,
    }


def _first_and_second(fn, x: dict, seed: int = 1):
    """``(w1, w2, firsts, cots)``: the forward, the first-order gradients of ``<o32, w1> + <D, w2>`` w.r.t. :data:`WRT`
    with ``create_graph``, then
    ``sum <first, cot>`` backward -- the force loss' shape."""
    o32, D, _ = fn(x)
    g = torch.Generator().manual_seed(seed)
    w1 = torch.randn(o32.shape, generator=g, dtype=o32.dtype).requires_grad_(True)
    w2 = torch.randn(D.shape, generator=g, dtype=D.dtype).requires_grad_(True)
    wrt = [x[n] for n in WRT]
    firsts = torch.autograd.grad((o32, D), wrt, (w1, w2), create_graph=True, allow_unused=True)
    firsts = [
        torch.zeros_like(t) if f is None else f for f, t in zip(firsts, wrt, strict=True)
    ]  # pos of a crystal
    cots = [torch.randn(f.shape, generator=g, dtype=torch.float64).to(f.dtype) for f in firsts]
    sum((f * c).sum() for f, c in zip(firsts, cots, strict=True)).backward()
    return w1, w2, firsts, cots


def _apply(x):
    return lfa._ListFusedAttentionR7.apply(*x.values())


@pytest.mark.parametrize("geom", [(0, 128, 128), (0, 256, 256)])
def test_double_backward_argument_list(recorder, geom):
    """The exact double-backward call on square rows, and every input's second-order gradient = the bundle's output."""
    x = _inputs(*geom)
    w1, w2, firsts, cots = _first_and_second(_apply, x)
    assert [c[0] for c in recorder.calls] == [FWD, BWD, DBL]
    fa, ba, da = recorder.args(FWD), recorder.args(BWD), recorder.args(DBL)
    nr, n = geom[1], geom[2]
    assert len(da) == 43
    assert da[20] == geom[0]  # row0
    # the 20 inputs: the call's tensors themselves (the saved operands), the same scalars / flags
    for i in range(20):
        if torch.is_tensor(ba[i]):
            assert da[i] is ba[i] or da[i].data_ptr() == ba[i].data_ptr(), INPUTS20[i]
        else:
            assert da[i] == ba[i] and type(da[i]) is type(ba[i]), INPUTS20[i]
    assert da[16] == 1 and da[17] == 1  # want_geom / want_params as the first-order call had them
    assert tuple(da[19].shape) == (P, (nr // 128) * (n // 128))  # the forward's TR * T width, saved
    # o32 / lse = the forward's outputs; go / dD = the first-order call's (bf16 go, fp32 dD)
    assert da[21].data_ptr() == fa[23].data_ptr() and da[22].data_ptr() == fa[25].data_ptr()
    assert da[23].data_ptr() == ba[23].data_ptr() and da[23].dtype == torch.bfloat16
    assert da[24].data_ptr() == ba[24].data_ptr() and da[24].dtype == torch.float32
    assert torch.equal(da[23].float(), w1.detach().to(torch.bfloat16).float())
    # the eight second cotangents: fp32 contiguous in the first-order outputs' shapes
    dd = dict(zip(DD, da[25:33], strict=True))
    shapes = {
        "dd_q": (P, H, nr, DH), "dd_k": (P, H, n, DH), "dd_v": (P, H, n, DH), "dd_gq": (P, nr, HL, 64),
        "dd_gk": (P, n, HL, 64), "dd_params": (P, 2, 3), "dd_nbr_disp": (P, nr, C, 3), "dd_pos": (P, n, 3),
    }  # fmt: skip
    for name, t in dd.items():
        assert t.dtype == torch.float32 and t.is_contiguous() and tuple(t.shape) == shapes[name], (
            name
        )
    cot = dict(zip(WRT, cots, strict=True))
    for name, key in (
        ("dd_q", "q"),
        ("dd_k", "k"),
        ("dd_v", "v"),
        ("dd_gq", "gq"),
        ("dd_gk", "gk"),
    ):
        assert torch.equal(dd[name], cot[key].float()), name
    # per-pack dparams cotangent = the (2, 4) gparams cotangent's first three columns on every pack
    assert torch.equal(dd["dd_params"], cot["params"][:, :3].expand(P, 2, 3))
    live = ((x["nbr_dist"] > 0) & (x["nbr_dist"] < 12.0)).unsqueeze(-1)
    assert torch.equal(dd["dd_nbr_disp"], torch.where(live, cot["nbr_disp"], 0.0))
    assert (
        float(dd["dd_nbr_disp"][~live.expand_as(dd["dd_nbr_disp"])].abs().max()) == 0.0
    )  # dead + self slots
    assert torch.equal(dd["dd_pos"], cot["pos"] * (x["amask"] > 0).unsqueeze(-1))
    g2 = dict(zip(G2, da[33:], strict=True))
    for name, t in g2.items():
        assert t.dtype == torch.float32 and t.is_contiguous(), name
    assert tuple(g2["g2_go"].shape) == (P, nr, H, DH) and tuple(g2["g2_dD"].shape) == (
        P,
        nr,
        HL,
        24,
    )
    # second-order gradients: the bundle's outputs (bf16 operands rounded where autograd hands them over; the rest fp32)
    for name, key in (
        ("g2_q", "q"),
        ("g2_k", "k"),
        ("g2_v", "v"),
        ("g2_gq", "gq"),
        ("g2_gk", "gk"),
    ):
        assert torch.equal(x[key].grad, g2[name].to(torch.bfloat16)), name
    assert torch.equal(x["nbr_disp"].grad, g2["g2_nbr_disp"])
    assert torch.equal(x["pos"].grad, g2["g2_pos"])
    assert torch.equal(x["params"].grad, torch.nn.functional.pad(g2["g2_params"].sum(0), (0, 1)))
    assert torch.equal(w1.grad, g2["g2_go"]) and torch.equal(w2.grad, g2["g2_dD"])
    assert all(f.requires_grad for f in firsts)


@pytest.mark.parametrize("hl", (4, 8, 12, 16))
def test_double_backward_through_the_public_entry(hl, recorder, monkeypatch):
    """``fused_list_attention`` hands the bf16 SHADOWS in: fp32 q / gq reach their second-order gradients through the
    caller's casts while their first-order gradients stay the bundle's outputs (dgq fp32, not rounded)."""
    from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom

    monkeypatch.setattr(lfa, "_REFERENCE", False)
    n = 128
    h, dh = 2 * hl, lfa.LIST_ATTN_HEAD_DIM  # H = 2 HL: variable head count
    g = torch.Generator().manual_seed(3)
    pos = torch.randn(1, n, 3, generator=g).requires_grad_(True)
    lat = LatticeGeom(
        pos=pos, cell=torch.eye(3).expand(1, n, 3, 3), inv=torch.eye(3).expand(1, n, 3, 3), pbc=torch.zeros(1, n, 3),
        amask=torch.ones(1, n, dtype=torch.int32), sid=torch.zeros(1, n, dtype=torch.int32),
    )  # fmt: skip
    q = torch.randn(1, h, n, dh, generator=g).requires_grad_(
        True
    )  # fp32, as the model's QK-norm may hand it over
    gq = torch.randn(1, n, hl, 64, generator=g).requires_grad_(True)  # fp32 rad_q output
    disp = torch.randn(1, n, 8, 3, generator=g).requires_grad_(True)
    dist = torch.full((1, n, 8), 3.0)
    o32, D, _ = lfa.fused_list_attention(
        q, torch.randn(1, h, n, dh), torch.randn(1, h, n, dh), disp, dist, torch.zeros(1, n, 8, dtype=torch.int32),
        gq, torch.randn(1, n, hl, 64), lat, torch.randn(2, 4), None, dh**-0.5, list_cutoff=6.0, dv_cubic_scale=0.25,
        tile_csr=(torch.zeros(1, 2, dtype=torch.int32), torch.full((1, 1), -1, dtype=torch.int32)),
    )  # fmt: skip
    w = torch.randn(o32.shape, generator=g)
    dq, dgq, dpos = torch.autograd.grad(o32, [q, gq, pos], w, create_graph=True)
    ba = recorder.args(BWD)
    assert (
        torch.equal(dq, ba[25].float()) and torch.equal(dgq, ba[28]) and dgq.dtype == torch.float32
    )
    assert torch.equal(dpos, ba[32])
    (dq.sum() + dgq.sum() + dpos.sum()).backward()
    da = recorder.args(DBL)
    assert torch.equal(q.grad, da[33].to(torch.bfloat16).float())  # g2_q through the shadow's cast
    assert torch.equal(
        gq.grad, da[36].to(torch.bfloat16).float()
    )  # g2_gq (bf16 operand), via the shadow
    assert torch.equal(pos.grad, da[40])
    assert disp.grad is not None and tuple(disp.grad.shape) == (
        1,
        n,
        8,
        3,
    )  # the padded list's slice


def test_rectangular_rows_reach_the_bundle_with_row0(recorder):
    """Graph-parallel rows (row0 > 0 / NR < N): the bundle serves them (``row0`` handed over, row outputs with NR rows, column
    partials with N columns)."""
    x = _inputs(128, 128, 512)
    _first_and_second(_apply, x)
    assert [c[0] for c in recorder.calls] == [FWD, BWD, DBL]
    da = recorder.args(DBL)
    assert da[20] == 128
    g2 = dict(zip(G2, da[33:], strict=True))
    assert tuple(g2["g2_q"].shape) == (P, H, 128, DH) and tuple(g2["g2_k"].shape) == (P, H, 512, DH)
    assert tuple(g2["g2_go"].shape) == (P, 128, H, DH) and tuple(g2["g2_gk"].shape)[1] == 512
    assert x["q"].grad is not None and torch.isfinite(x["q"].grad.float()).all()


def test_without_a_registered_kernel_the_reference_runs(fp64_kernels):
    """Nothing registered = the torch reference: the double backward runs on the first-order stand-ins only."""
    db.disable()
    assert lfa._DOUBLE_BACKWARD == {"bf16": None, "six_term": None}
    x = _system_inputs("molecule", seed=1)
    fp64_kernels.calls.clear()
    _first_and_second(_apply, x)
    assert fp64_kernels.calls == [FWD, BWD]
    assert x["q"].grad is not None and torch.isfinite(x["q"].grad.float()).all()


def test_auto_on_cpu_falls_back_to_the_reference(recorder, monkeypatch):
    db.enable("auto")
    monkeypatch.setattr(db, "_WARNED", set())
    with pytest.warns(UserWarning, match="device cpu"):
        _first_and_second(_apply, _inputs(0, 128, 128))
    assert [c[0] for c in recorder.calls] == [FWD, BWD]


# ------------------------------------------------------------------------------------------- reference-math stand-ins
@pytest.fixture
def fp64_kernels(monkeypatch):
    """The wrapper at fp64 (operands and buffers) with the reference-math stand-ins; no bf16 operand rounding."""
    kern = _RefKernels()
    monkeypatch.setattr(lfa, "kernel", kern)
    monkeypatch.setattr(db, "kernel", kern)
    monkeypatch.setattr(lfa, "_BF16_LINE_ACT", torch.float64)
    monkeypatch.setattr(lfa, "_BF16_LINE_F32", torch.float64)
    monkeypatch.setattr(ref_mod, "_ROUND_BF16", False)
    db.enable("kernel")
    yield kern
    db.disable()


def _close(a, b, rtol=1e-9):
    scale = max(float(b.abs().max()), 1e-30)
    return float((a - b).abs().max()) <= rtol * scale


@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_double_backward_matches_double_autograd_of_the_reference(fp64_kernels, mode):
    x = _system_inputs(mode)
    w1, w2, firsts, cots = _first_and_second(_apply, x)
    assert fp64_kernels.calls == [FWD, BWD, DBL]
    got = {n: x[n].grad.clone() for n in WRT} | {"go": w1.grad.clone(), "dD": w2.grad.clone()}
    f_got = [f.detach() for f in firsts]
    for n in WRT:
        x[n].grad = None
    w1r, w2r, firsts_r, _ = _first_and_second(_reference, x)
    want = {n: torch.zeros_like(x[n]) if x[n].grad is None else x[n].grad for n in WRT}
    want |= {"go": w1r.grad, "dD": w2r.grad}
    for name, a, b in zip(WRT, f_got, firsts_r, strict=True):
        assert _close(a, b.detach()), ("first", mode, name, float((a - b).abs().max()))
    for name in want:
        assert float(want[name].abs().max()) > 0 or (mode, name) == ("crystal", "pos"), (
            mode,
            name,
        )  # dense heads off
        assert _close(got[name], want[name]), (
            "second",
            mode,
            name,
            float((got[name] - want[name]).abs().max()),
        )


def test_wrapper_reference_mode_matches(fp64_kernels):
    """Mode ``reference`` (the A/B anchor): the wrapper's own HVP, no double-backward launch, same gradients."""
    x = _system_inputs("molecule", seed=1)
    _first_and_second(_apply, x)
    got = {n: x[n].grad.clone() for n in WRT}
    for n in WRT:
        x[n].grad = None
    db.enable("reference")
    fp64_kernels.calls.clear()
    _first_and_second(_apply, x)
    assert fp64_kernels.calls == [FWD, BWD]
    for n in WRT:
        assert _close(x[n].grad, got[n]), n


def test_gradgradcheck_tiny_pack(fp64_kernels):
    """``torch.autograd.gradgradcheck`` of the function (stand-in kernels): the analytic double backward (the double-backward
    plumbing) against finite differences of the first backward (the backward plumbing), on a tiny molecule pack. The
    image-list displacements are perturbed on the LIVE non-self slots only: the self image's direction is detached by
    design (its displacement is exactly 0 in the model; a finite step there moves ``u = -disp / 1e-6`` by O(1)); the
    envelope parameters on ``[cutoff, alpha, beta]`` (``m`` is a constant of the contract: no gradient by design)."""
    # beta 3 on both groups: the envelope is C2 at its cutoff, so finite differences of the backward are smooth
    x = _system_inputs(
        "molecule", seed=2, h=2, hl=1, dh=8, n_pad=16, cap=16, packs=[[10]], beta=3.0
    )
    for name in WRT:
        x[name] = x[name].detach()
    idx = ((x["nbr_dist"] > 0) & (x["nbr_dist"] < 12.0)).nonzero(as_tuple=True)
    keys = ("q", "gq", "disp_live", "pos", "par3")
    src = {"disp_live": x["nbr_disp"][idx], "par3": x["params"][:, :3]} | {
        n: x[n] for n in ("q", "gq", "pos")
    }
    leaves = [src[n].clone().requires_grad_(True) for n in keys]

    def fn(q, gq, disp_live, pos, par3):
        y = dict(x, q=q, gq=gq, pos=pos, params=torch.cat([par3, x["params"][:, 3:]], dim=1))
        y["nbr_disp"] = x["nbr_disp"].index_put(idx, disp_live)
        o32, D, _ = _apply(y)
        return o32, D

    assert torch.autograd.gradgradcheck(fn, leaves, eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True)
