# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The displacement moments' double-backward KERNEL side: the registration hook of ``_backends/cute/training/double_backward.py``
(``enable`` / ``disable``), the stand-in kernels it launches (``displacement_moments_double_backward``), its modes, the kernel contract
and the double backward against the double autograd of the torch reference."""

from __future__ import annotations

import ast

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.embedding import displacement_moments as dm
from nvalchemi_models.models.chi._backends.cute.training import double_backward as db
from nvalchemi_models.models.chi._kernels import _layout
from nvalchemi_models.models.chi._kernels import _operations as ck
from tests.models.chi.backends.cute.embedding.test_dm_dbl_bwd import (
    BWD,
    FWD,
    WRT,
    C,
    M,
    N,
    P,
    _apply,
    _close,
    _dm_system,
    _first_and_second,
    _grads,
    _inputs,
    _Recorder,
    _RefDmKernels,
    _reference,
)
from tests.models.chi.training._ops import skip_unless_ops

DBL = "displacement_moments_double_backward"
COMMON = [
    "nbr_disp", "nbr_dist", "nbr_col", "pos", "amask", "sid", "centers", "width", "eparams", "group_mask",
    "list_cutoff", "want_geom", "want_params", "tile_rowptr", "tile_cols",
]  # fmt: skip
DD = ["dd_eparams", "dd_nbr_disp", "dd_pos"]
G2 = ["g2_nbr_disp", "g2_pos", "g2_eparams", "g2_gocc", "g2_gmom"]


def _params_of(path, fname: str) -> list[str]:
    """Positional parameter names of ``fname`` in a kernel file (read from the source: importing needs the DSL)."""
    tree = ast.parse(path.read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fname)
    return [a.arg for a in fn.args.args]


@pytest.fixture(autouse=True)
def _no_registration_left():
    """Every test starts and ends with no double-backward kernel registered (registration is process-wide)."""
    db.disable()
    yield
    db.disable()


# ------------------------------------------------------------------------------------------------- registry, contract
@skip_unless_ops(FWD, BWD, DBL)
def test_double_backward_contract_is_the_backward_plus_second_cotangents():
    """The forward, backward and double-backward kernels share the 15 common inputs; the double backward = the backward's inputs and
    first cotangents + the cotangents of the backward's three outputs -> five second-order outputs. It computes every output whatever
    the flags (the wrapper zeroes the cotangents of flagged-off outputs); no inline PTX / MLIR; the first launch (``dm_prep``) is
    stream-ordered and only ``dm_main`` is PDL (it waits on ``griddepcontrol_wait`` before reading)."""
    fwd_dir, bwd_dir, dbl_dir = (_layout.op_dir(op, "common") for op in (FWD, BWD, DBL))
    fwd = _params_of(fwd_dir / "chi_dispatch.py", "run")
    bwd = _params_of(bwd_dir / "dispatch.py", "run")
    dbl = _params_of(dbl_dir / "dispatch.py", "run")
    assert fwd[:15] == bwd[:15] == dbl[:15] == COMMON
    assert (
        fwd[15:]
        == [
            "occ",
            "moment",
            "gbox",
        ]
    )  # gbox: the box pre-pass workspace the CALLER passes (run() never allocates); optional below 1024 columns
    assert bwd[15:] == ["gocc", "gmom", "deparams", "d_nbr_disp", "dpos"]
    assert dbl[15:17] == ["gocc", "gmom"] and dbl[17:20] == DD and dbl[20:] == G2
    src = (dbl_dir / "dispatch.py").read_text()
    assert "computes every output regardless" in src
    for bad in ("inline_asm", "_mlir", "nvvm"):
        assert bad not in src, bad
    assert (
        src.count("use_pdl=not NO_PDL") == 1
    )  # dm_main is PDL on sm_90+ (NO_PDL = cc < 9: the sm_80 build)
    prep = src[src.index("def dm_prep(") : src.index("def dm_main(")]
    assert "use_pdl" not in prep
    main_kernel = src[src.index("def dm_main_kernel(") :]
    assert "_gdc_wait()" in main_kernel  # the PDL wait, compiled out on sm_80 (NO_PDL)
    assert "griddepcontrol_wait" in src[src.index("def _gdc_wait(") : src.index("def _gdc_launch(")]
    assert "_contract_check_dm_dbl_bwd(" in src  # the host contract checks run first
    # an `except Exception: pass` hid the sm_80 NVVM failure of the 16-byte-store variant, which
    # sm_80 never selects; it is now built only where it can run, `if not NO_BULK`)
    assert "except Exception" not in src
    assert "if not NO_BULK:" in src


def test_selector():
    assert dm._DM_DOUBLE_BACKWARD is None  # nothing registered = the torch reference
    assert dm._dm_dbl_impl(torch.device("cpu")) == "reference"
    for mode in ("kernel", "reference", "auto"):
        db.enable(mode)
        assert dm._DM_DOUBLE_BACKWARD is not None
    db.enable("kernel")
    assert dm._dm_dbl_impl(torch.device("cpu")) == "kernel"
    db.enable("reference")
    assert dm._dm_dbl_impl(torch.device("cpu")) == "reference"
    for bad in ("fast", "off"):
        with pytest.raises(ValueError):
            db.enable(bad)
    db.disable()
    assert dm._DM_DOUBLE_BACKWARD is None


# ------------------------------------------------------------------------------------------------- recorded calls
class _DblRecorder(_Recorder):
    """The first-order recorder plus the double-backward kernel (its last 5 arguments are the outputs)."""

    N_OUT = {**_Recorder.N_OUT, DBL: 5}


@pytest.fixture
def recorder(monkeypatch):
    rec = _DblRecorder()
    monkeypatch.setattr(ck, "kernel", rec)
    monkeypatch.setattr(db, "kernel", rec)
    db.enable("kernel")
    yield rec
    db.disable()


@pytest.mark.parametrize("capacity", [C, C + 8])
def test_double_backward_argument_list(recorder, capacity):
    """The exact double-backward kernel call, and every input's second-order gradient = the kernel's output; ``capacity > C`` = a narrow list
    (``model.list_slots``) padded per kernel call: the list gradient reaches it through the recorded pad."""
    x = _inputs()
    w_mom, w_occ, firsts, cots = _first_and_second(lambda y: _apply(y, capacity), x)
    assert recorder.names() == [FWD, BWD, DBL]
    fa, ba, da = recorder.args(FWD), recorder.args(BWD), recorder.args(DBL)
    assert (len(fa), len(ba), len(da)) == (17, 20, 25)
    # the 15 common inputs and gocc / gmom: exactly the tensors / scalars the backward call read
    for i, name in enumerate([*COMMON, "gocc", "gmom"]):
        if torch.is_tensor(ba[i]):
            assert da[i].data_ptr() == ba[i].data_ptr() and da[i].shape == ba[i].shape, name
        else:
            assert da[i] == ba[i] and type(da[i]) is type(ba[i]), name
    assert da[11] == 1 and da[12] == 1  # want_geom / want_params as the first-order call had them
    assert tuple(da[1].shape) == (P, N, capacity) and torch.equal(
        fa[1], da[1]
    )  # the kernels' slot count
    if capacity > C:
        assert float(da[1][:, :, C:].min()) == 12.0 and float(da[0][:, :, C:].abs().max()) == 0.0
    assert torch.equal(da[15], w_occ.detach()) and torch.equal(da[16], w_mom.detach())
    # the second cotangents: fp32 contiguous in the first-order outputs' shapes, exact zeros where those are identically 0
    dd = dict(zip(DD, da[17:20], strict=True))
    shapes = {"dd_eparams": (P, 2, 3), "dd_nbr_disp": (P, N, capacity, 3), "dd_pos": (P, N, 3)}
    for name, t in dd.items():
        assert t.dtype == torch.float32 and t.is_contiguous() and tuple(t.shape) == shapes[name], (
            name
        )
    cot = dict(zip(WRT, cots, strict=True))
    assert torch.equal(
        dd["dd_eparams"], cot["eparams"].expand(P, 2, 3)
    )  # the pack sum's cotangent on every pack
    live = ((x["nbr_dist"] > 0) & (x["nbr_dist"] < 12.0)).unsqueeze(-1)
    assert torch.equal(dd["dd_nbr_disp"][:, :, :C], torch.where(live, cot["nbr_disp"], 0.0))
    assert (
        float(dd["dd_nbr_disp"][:, :, :C][~live.expand(P, N, C, 3)].abs().max()) == 0.0
    )  # dead + self slots
    if capacity > C:
        assert float(dd["dd_nbr_disp"][:, :, C:].abs().max()) == 0.0  # the pad
    assert torch.equal(dd["dd_pos"], torch.where(x["amask"].unsqueeze(-1) > 0, cot["pos"], 0.0))
    g2 = dict(zip(G2, da[20:], strict=True))
    shapes = {"g2_nbr_disp": (P, N, capacity, 3), "g2_pos": (P, N, 3), "g2_eparams": (P, 2, 3), "g2_gocc": (P, N, 2, M),
              "g2_gmom": (P, N, 2, M, 3)}  # fmt: skip
    for name, t in g2.items():
        assert t.dtype == torch.float32 and t.is_contiguous() and tuple(t.shape) == shapes[name], (
            name
        )
    # first order = the backward kernel's outputs (narrow slice / pack sum); second order = the double-backward outputs
    bo = dict(zip(("deparams", "d_nbr_disp", "dpos"), ba[17:], strict=True))
    assert torch.equal(firsts[0], bo["d_nbr_disp"][:, :, :C]) and torch.equal(firsts[1], bo["dpos"])
    assert torch.equal(firsts[2], bo["deparams"].sum(0))
    assert torch.equal(x["nbr_disp"].grad, g2["g2_nbr_disp"][:, :, :C])
    assert torch.equal(x["pos"].grad, g2["g2_pos"])
    assert torch.equal(x["eparams"].grad, g2["g2_eparams"].sum(0))
    assert torch.equal(w_occ.grad, g2["g2_gocc"]) and torch.equal(w_mom.grad, g2["g2_gmom"])
    assert all(f.requires_grad for f in firsts)


@pytest.mark.parametrize("which", ["no_params", "no_geom"])
def test_flagged_off_outputs_get_zero_cotangents(recorder, which):
    """The double backward is the VJP of the backward with BOTH flags on: an output a flag switched off (written as constant zeros) gets an
    all-zero second cotangent, so its terms vanish; the flags reach the double backward as the backward had them."""
    x = _inputs(geom=which != "no_geom", params=which != "no_params")
    _first_and_second(lambda y: _apply(y, C), x)
    da = recorder.args(DBL)
    dd = dict(zip(DD, da[17:20], strict=True))
    if which == "no_params":
        assert (da[11], da[12]) == (1, 0) and float(dd["dd_eparams"].abs().max()) == 0.0
        assert float(dd["dd_nbr_disp"].abs().max()) > 0 and x["eparams"].grad is None
    else:
        assert (da[11], da[12]) == (0, 1) and float(dd["dd_eparams"].abs().max()) > 0
        assert (
            float(dd["dd_nbr_disp"].abs().max()) == 0.0 and float(dd["dd_pos"].abs().max()) == 0.0
        )
        assert x["nbr_disp"].grad is None and x["pos"].grad is None


def test_auto_on_cpu_falls_back_to_the_reference(recorder, monkeypatch):
    db.enable("auto")
    monkeypatch.setattr(db, "_WARNED", set())
    x = _inputs()
    with pytest.warns(UserWarning, match="device cpu"):
        _first_and_second(lambda y: _apply(y, C), x)
    assert recorder.names() == [FWD, BWD]
    assert all(torch.isfinite(x[n].grad).all() for n in WRT)


# ------------------------------------------------------------------------------------------- reference-math stand-ins
class _RefDmDblKernels(_RefDmKernels):
    """The moments stand-ins plus the double-backward kernel (double autograd of the pack contract; flags ignored, as the kernel)."""

    def _table(self) -> dict:
        return {**super()._table(), DBL: self._dbl}

    @classmethod
    def _dbl(cls, *a):
        x15, (gocc, gmom), (dd_ep, dd_nd, dd_pos), g2 = a[:15], a[15:17], a[17:20], a[20:25]
        for b in range(int(x15[1].shape[0])):
            with torch.enable_grad():
                ep, nd, ps = cls._leaves(x15, b)
                go = gocc[b].detach().clone().requires_grad_(True)
                gm = gmom[b].detach().clone().requires_grad_(True)
                occ, mom = cls._pack(x15, b, nd, ps, ep)
                f = torch.autograd.grad(
                    (occ * go).sum() + (mom * gm).sum(), [ep, nd, ps], create_graph=True
                )
                l2 = (f[0] * dd_ep[b]).sum() + (f[1] * dd_nd[b]).sum() + (f[2] * dd_pos[b]).sum()
                out = torch.autograd.grad(l2, [nd, ps, ep, go, gm], allow_unused=True)
            for dst, src, like in zip(g2, out, (nd, ps, ep, go, gm), strict=True):
                dst[b] = torch.zeros_like(like) if src is None else src


@pytest.fixture
def fp64_kernels(monkeypatch):
    """The wrapper at fp64 (buffers and operands) with the reference-math stand-ins, the double-backward kernel registered."""
    kern = _RefDmDblKernels(ck.kernel)
    monkeypatch.setattr(ck, "kernel", kern)
    monkeypatch.setattr(db, "kernel", kern)
    monkeypatch.setattr(dm, "_DM_F32", torch.float64)
    db.enable("kernel")
    yield kern
    db.disable()


@pytest.mark.parametrize("mode", ["crystal", "molecule"])
@pytest.mark.parametrize("narrow", [False, True])
def test_double_backward_matches_double_autograd_of_the_reference(fp64_kernels, mode, narrow):
    x = _dm_system(mode)
    cap = int(x["nbr_dist"].shape[2]) + (32 if narrow else 0)
    w_mom, w_occ, firsts, _ = _first_and_second(lambda y: _apply(y, cap), x)
    assert fp64_kernels.calls == [FWD, BWD, DBL]
    got, f_got = _grads(x, w_mom, w_occ), [f.detach() for f in firsts]
    for n in WRT:
        x[n].grad = None
    w_mom_r, w_occ_r, firsts_r, _ = _first_and_second(_reference, x)
    want = _grads(x, w_mom_r, w_occ_r)
    for name, a, b in zip(WRT, f_got, firsts_r, strict=True):
        assert _close(a, b.detach()), ("first", mode, name, float((a - b).abs().max()))
    for name in want:
        assert float(want[name].abs().max()) > 0 or (mode, name) == ("crystal", "pos"), (
            mode,
            name,
        )  # group 1 off
        assert _close(got[name], want[name]), (
            "second",
            mode,
            name,
            float((got[name] - want[name]).abs().max()),
        )


def test_reference_mode_takes_no_kernel_call(fp64_kernels):
    """``db.enable("reference")`` (the A/B anchor): the wrapper's own HVP, no double-backward kernel call, the same gradients as
    the kernel."""
    x = _dm_system("molecule", seed=1)
    _first_and_second(lambda y: _apply(y, 96), x)
    assert fp64_kernels.calls == [FWD, BWD, DBL]
    got = {n: x[n].grad.clone() for n in WRT}
    for n in WRT:
        x[n].grad = None
    db.enable("reference")
    fp64_kernels.calls.clear()
    _first_and_second(lambda y: _apply(y, 96), x)
    assert fp64_kernels.calls == [FWD, BWD]
    for n in WRT:
        assert _close(x[n].grad, got[n]), n


def test_gradgradcheck_tiny_pack(fp64_kernels):
    """``torch.autograd.gradgradcheck`` of the function (stand-in kernels): the analytic double backward (the double-backward
    plumbing) against finite differences of the first backward (the backward plumbing), on a tiny molecule pack. The list
    displacements are perturbed on the LIVE non-self slots only (the self image is a constant by design)."""
    x = _dm_system("molecule", seed=2, n_pad=16, cap=16, packs=[[10]])
    for name in WRT:
        x[name] = x[name].detach()
    idx = ((x["nbr_dist"] > 0) & (x["nbr_dist"] < 12.0)).nonzero(as_tuple=True)
    leaves = [t.clone().requires_grad_(True) for t in (x["nbr_disp"][idx], x["pos"], x["eparams"])]

    def fn(disp_live, pos, eparams):
        y = dict(x, pos=pos, eparams=eparams, nbr_disp=x["nbr_disp"].index_put(idx, disp_live))
        return _apply(y, 16)

    assert torch.autograd.gradgradcheck(fn, leaves, eps=1e-6, atol=1e-5, rtol=1e-4, fast_mode=True)
