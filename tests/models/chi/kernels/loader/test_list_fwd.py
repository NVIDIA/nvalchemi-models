# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bf16 list-attention forward."""

from __future__ import annotations

import re

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom
from nvalchemi_models.models.chi._kernels import _layout as bundle_layout
from nvalchemi_models.models.chi._kernels import _operations as ck
from nvalchemi_models.models.chi._layers.attention import gate_clamp as gc
from tests.models.chi._src_text import code_only, contains, count

FWD = "list_attention_forward"
BWD = "list_attention_backward"


# ------------------------------------------------------------------------------------------------- the slot capacity
def test_reach_slot_capacity_rule():
    assert [lfa.reach_slots_for_width(w) for w in (1, 6, 32, 33, 160, 1000, 1024, 1056, 8191, 8192)] == [
        32, 32, 32, 64, 160, 1024, 1024, 1056, 8192, 8192,
    ]  # fmt: skip
    for w in range(1, 8193, 97):
        c = lfa.reach_slots_for_width(w)
        assert c % 32 == 0 and 32 <= c <= 8192 and c >= w and c - w < 32
    with pytest.raises(ValueError, match="8192"):
        lfa.reach_slots_for_width(8193)
    # the contract's auto rule from a measured live count: max live x 1.15, ceil 32, [32, 8192]
    assert lfa.reach_slots_for_live(0) == 32
    assert lfa.reach_slots_for_live(100) == 128  # 115 -> 128
    assert lfa.reach_slots_for_live(139) == 160  # 159.85 -> 160
    assert lfa.reach_slots_for_live(1480) == 1728  # 1702 -> 1728
    assert lfa.reach_slots_for_live(7500) == 8192  # 8625 -> capped
    assert lfa.reach_slots_for_live(8192) == 8192
    with pytest.raises(ValueError):
        lfa.reach_slots_for_live(8193)


# ------------------------------------------------------------------------------------------------- the bundle
def _kdir(name: str):
    return ck.BUNDLES / "sm100" / name  # the Blackwell sources


def test_bundle_is_registered():
    spec = ck.CUTE_SPECS[FWD]
    assert (spec.subdir, spec.entry, spec.strided) == (FWD, "entry.py", True)
    assert (
        bundle_layout.entry_row(spec.directory) == "entry.py::run"
    )  # the flat Blackwell kernel.py is picked by the arch entry off sm_90
    assert lfa.LIST_ATTN_FWD_BUNDLE == FWD
    assert {"kernel.py", "list_fwd_general.py", "mid_n_long_list.py"} <= {
        p.name for p in _kdir(FWD).glob("*.py")
    }


def test_reach_soft_clamp_sites():
    assert FWD in gc.GATE_BUNDLES
    assert gc.bundle_supports_soft(FWD) is True
    text = (_kdir(FWD) / "list_fwd_general.py").read_text()
    soft_line = "RAD_CLAMP_SOFT_KNEE = 9.0"
    assert (
        count(text, soft_line) == 1
        and contains(text, "_GC_A = 9.0")
        and contains(text, "_GC_W = 1.0")
    )
    # both gate sites saturate with the soft knee (compared as code: layout / comments ignored)
    assert count(text, "sgate = gate_soft(acc[hp])") == 2
    assert "RAD_CLAMP_SOFT_KNEE is not None" not in text
    rest = code_only(text).replace(code_only("GATE_CLAMP = 10.0"), "")
    assert not re.findall(r"(?<![A-Z_])GATE_CLAMP\b", rest)  # no other clamp site
    assert (_kdir(FWD).parent.parent / "common" / FWD / "README.md").read_text().count(
        "## Soft radial-gate clamp"
    ) == 1
    shipped = [
        n for n in gc.GATE_BUNDLES if any(d.is_dir() for d in gc._BUNDLES.glob(f"*/{n}"))
    ]  # the capability reads the shipped gate bundles
    assert gc.soft_gate_clamp_supported() == (
        bool(shipped) and all(gc.bundle_supports_soft(n) for n in shipped)
    )


# ------------------------------------------------------------------------------------------------- the wrapper
H, HL, DH, NB = 24, 12, 128, 64


class _Recorder:
    """``lfa.kernel(name, dev)`` stand-in: records ``(name, args)``, fills the last ``n_out`` arguments (the outputs)."""

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []

    def __call__(self, name, device=None):
        rec = self
        n_out = 8 if name == BWD else 4

        class _K:
            def run(self, *args):
                rec.calls.append((name, args))
                for t in args[-n_out:]:
                    t.zero_()

        return _K()


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(lfa, "kernel", rec)
    monkeypatch.setattr(lfa, "_REFERENCE", False)
    monkeypatch.setattr(lfa, "_PRECISION", "bf16")
    monkeypatch.setattr(ck, "_KERNEL_IMPL", "auto")
    return rec


def _call(c: int, grad: bool, p: int = 2, n: int = 128, **kw):
    g = torch.Generator().manual_seed(0)

    def r(*s, dt=torch.float32):
        return torch.randn(*s, generator=g).to(dt).requires_grad_(grad)

    amask = torch.ones(p, n, dtype=torch.int32)
    lat = LatticeGeom(
        pos=r(p, n, 3),
        cell=torch.eye(3).expand(p, n, 3, 3),
        inv=torch.eye(3).expand(p, n, 3, 3),
        pbc=torch.ones(p, n, 3),
        amask=amask,
        sid=torch.zeros(p, n, dtype=torch.int32),
    )
    dist = torch.full((p, n, c), 12.0)
    dist[:, :, : min(c, 5)] = torch.rand(p, n, min(c, 5), generator=g) * 6.0
    tr = -(-n // 128)
    o, d, lse = lfa.fused_list_attention(
        r(p, H, n, DH, dt=torch.bfloat16), r(p, H, n, DH, dt=torch.bfloat16), r(p, H, n, DH, dt=torch.bfloat16),
        r(p, n, c, 3), dist, torch.zeros(p, n, c, dtype=torch.int64),
        r(p, n, HL, NB, dt=torch.bfloat16), r(p, n, HL, NB, dt=torch.bfloat16), lat, r(2, 4), None, DH**-0.5,
        list_cutoff=6.0, dv_cubic_scale=0.25,
        tile_csr=(torch.zeros(p, tr + 1, dtype=torch.int32), torch.full((p, tr * tr), -1, dtype=torch.int32)),
        **kw,
    )  # fmt: skip
    return o, d, lse


@pytest.mark.parametrize("c", [6, 32, 160, 1024])
def test_wrapper_inference_takes_its_own_capacity(recorder, c):
    with torch.no_grad():
        _call(c, grad=False)
    ((name, args),) = recorder.calls
    assert name == FWD and len(args) == 26
    want = lfa.reach_slots_for_width(c)
    assert tuple(args[3].shape) == (2, 128, want, 3) and tuple(args[4].shape) == tuple(
        args[5].shape
    ) == (2, 128, want)
    assert args[3].dtype == args[4].dtype == torch.float32 and args[5].dtype == torch.int32
    assert bool((args[4][..., c:] == lfa.LIST_ATTN_FAR).all())  # the pad is dead slots
    gen_code = args[21]  # before the four outputs, as the contract's install delta says
    assert (
        gen_code.dtype == torch.int32
        and tuple(gen_code.shape) == (1, 1)
        and int(gen_code.abs().sum()) == 0
    )
    assert tuple(args[22].shape) == (2, 128, H, DH) and args[22].dtype == torch.bfloat16  # o


def test_wrapper_long_range_list(recorder):
    """A > 1024-slot list runs the one forward at its own capacity (inference)."""
    with torch.no_grad():
        _call(1056, grad=False, p=1)
    ((name, args),) = recorder.calls
    assert name == FWD and tuple(args[4].shape) == (1, 128, 1056)


def test_wrapper_training_shares_the_c_long_range_list_with_the_backward(recorder):
    """A call with a backward hands the forward the SAME C-wide list the backward takes (the training layout), not a second
    own-capacity copy."""
    o, d, _ = _call(6, grad=True)
    (o.sum() + d.sum()).backward()
    (fname, fargs), (bname, bargs) = recorder.calls
    assert (fname, bname) == (FWD, BWD)
    assert tuple(fargs[4].shape) == tuple(bargs[4].shape) == (2, 128, 1024)
    assert tuple(fargs[3].shape) == tuple(bargs[3].shape) == (2, 128, 1024, 3)


def test_wrapper_backward_runs_the_one_bundle_past_1024_slots(recorder):
    """The ONE bf16 backward (``list_attn_bwd_bf16``) takes a > 1024-slot call; it takes the list at its
    own capacity (the forward's list, no 1024 copy)."""
    o, d, _ = _call(1056, grad=True, p=1)
    (o.sum() + d.sum()).backward()
    (fname, fargs), (bname, bargs) = recorder.calls
    assert (fname, bname) == (FWD, BWD)
    assert tuple(fargs[4].shape) == tuple(bargs[4].shape) == (1, 128, 1056)


def test_list_bwd_limits():
    """The plan-time / launch-time refusals of the one backward."""
    lfa.check_list_bwd_limits(131072, 1024)
    lfa.check_list_bwd_limits(1_000_000, 2048)
    lfa.check_list_bwd_limits(lfa.LIST_ATTN_BWD_REACH_MAX_COLS, 128)
    with pytest.raises(NotImplementedError, match="key-side columns"):
        lfa.check_list_bwd_limits(lfa.LIST_ATTN_BWD_REACH_MAX_COLS + 1, 2048)
    with pytest.raises(ValueError, match="no backward takes more than 8192"):
        lfa.check_list_bwd_limits(100, 8224)


def test_columns_past_the_reach_window_raise(recorder):
    """dense-live forward calls are capped at 6,291,456 and a call with a backward is refused past the reach backward's validated count
    (:func:`list_cols_limit`) before any kernel runs; the helper's default is still the 2^22 window."""
    assert lfa.LIST_ATTN_REACH_MAX_COLS == 2**22
    lfa.check_list_columns(2**22)
    with pytest.raises(NotImplementedError, match="past the 4194304"):
        lfa.check_list_columns(2**22 + 1)
    n = lfa.LIST_ATTN_BWD_REACH_MAX_COLS + 128
    lat = LatticeGeom(
        pos=torch.zeros(1, 1, 3), cell=torch.zeros(1, 1, 3, 3), inv=torch.zeros(1, 1, 3, 3), pbc=torch.zeros(1, 1, 3),
        amask=torch.zeros(1, n, dtype=torch.int32), sid=torch.zeros(1, 1, dtype=torch.int32),
    )  # fmt: skip
    z = torch.zeros
    # a call with a backward past the validated count refuses
    q = z(1, H, 128, DH, dtype=torch.bfloat16).requires_grad_(True)
    with pytest.raises(NotImplementedError, match="key-side columns"):
        lfa.fused_list_attention(
            q, z(1, H, 128, DH, dtype=torch.bfloat16), z(1, H, 128, DH, dtype=torch.bfloat16), z(1, 128, 4, 3), z(1, 128, 4),
            z(1, 128, 4, dtype=torch.int64), z(1, 128, HL, NB, dtype=torch.bfloat16), z(1, 128, HL, NB, dtype=torch.bfloat16), lat,
            z(2, 4), None, 1.0, list_cutoff=6.0, dv_cubic_scale=0.25,
            tile_csr=(z(1, 2, dtype=torch.int32), z(1, 1, dtype=torch.int32)),
        )  # fmt: skip
    assert recorder.calls == []


def test_cols_limit_one_source_for_every_call():
    """One column bound per call (:func:`list_cols_limit`). Dense heads live (or unknown): the 1.5 x 2^22 cap on both reach
    forwards. List-only (``dense``
    False or inside :func:`dense_heads_off`): no forward limit (crystals ran exact at 15.4M default / 11M high_precision columns). A call with a
    backward: also the backward's validated count, the smaller applies (the call runs the forward too)."""
    cap, bb, bx = (
        lfa.LIST_ATTN_FWD_REACH_DENSE_MAX_COLS,
        lfa.LIST_ATTN_BWD_REACH_MAX_COLS,
        lfa.LIST_ATTN_BWD_SIX_TERM_MAX_COLS,
    )
    assert cap == 6_291_456 == 3 * 2**21 and bb == 16_777_184 and bx == 8_388_608
    for prec in ("bf16", "six_term"):
        assert (
            lfa.list_cols_limit(prec, False) == lfa.list_cols_limit(prec, False, dense=True) == cap
        )
        assert lfa.list_cols_limit(prec, False, dense=False) is None
    assert lfa.list_cols_limit("bf16", True) == min(cap, bb) and lfa.list_cols_limit(
        "six_term", True
    ) == min(cap, bx)
    assert (
        lfa.list_cols_limit("bf16", True, dense=False) == bb
        and lfa.list_cols_limit("six_term", True, dense=False) == bx
    )
    with lfa.dense_heads_off():
        assert (
            lfa.list_cols_limit("bf16", False) is None
            and lfa.list_cols_limit("six_term", True) == bx
        )
        with lfa.dense_heads_off():
            assert lfa.list_cols_limit("bf16", False) is None
        assert lfa.list_cols_limit("bf16", False, dense=True) == cap  # an explicit flag wins
    assert lfa.list_cols_limit("bf16", False) == cap  # the declaration ends with the block
    with pytest.raises(RuntimeError, match="boom"), lfa.dense_heads_off():
        raise RuntimeError("boom")
    assert lfa._DENSE_OFF_DEPTH == 0
    assert lfa.list_cols_guard_applies("bf16", False)
    lfa.check_list_columns(cap, limit=cap)
    # the ~6.9M-column dense-live droplet call that faulted now refuses before any kernel
    with pytest.raises(NotImplementedError, match="past the 6291456"):
        lfa.check_list_columns(6_900_000, limit=lfa.list_cols_limit("bf16", False))


def _call_past_window(z, lat):
    return lfa.fused_list_attention(
        z(1, H, 128, DH, dtype=torch.bfloat16), z(1, H, 128, DH, dtype=torch.bfloat16),
        z(1, H, 128, DH, dtype=torch.bfloat16), z(1, 128, 4, 3), z(1, 128, 4), z(1, 128, 4, dtype=torch.int64),
        z(1, 128, HL, NB, dtype=torch.bfloat16), z(1, 128, HL, NB, dtype=torch.bfloat16), lat, z(2, 4), None, 1.0,
        list_cutoff=6.0, dv_cubic_scale=0.25, tile_csr=(z(1, 2, dtype=torch.int32), z(1, 1, dtype=torch.int32)),
    )  # fmt: skip
