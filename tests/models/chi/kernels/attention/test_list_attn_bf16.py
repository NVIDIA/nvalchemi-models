# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The path's kernels, one per direction: -- square or rectangular, any column count."""

from __future__ import annotations

import ast

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom
from nvalchemi_models.models.chi._kernels import _operations as ck

FWD, BWD = "list_attention_forward", "list_attention_backward"
FWD_NARGS = 26  # 20 inputs + row0 + gen_code (never read) + o / o32 / D / lse
BWD_NARGS = 33  # 20 inputs + row0 + o32 / lse / go / dD + 8 outputs
BWD_TAIL = [
    "o32",
    "lse",
    "go",
    "dD",
    "dq",
    "dk",
    "dv",
    "dgq",
    "dgk",
    "dparams",
    "d_nbr_disp",
    "dpos",
]


def _run_params(spec) -> list[str]:
    """Positional parameter names of the bundle entry's ``run`` (read from the source: importing needs the DSL)."""
    path = (
        (spec.directory.parent.parent / "sm100" / spec.subdir) / "kernel.py"
        if spec.path.name == "entry.py"
        else spec.path
    )  # arch-entry bundles: the Blackwell module carries the signature
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    names = [a.arg for a in fn.args.args]
    if (
        not names and fn.args.vararg is not None
    ):  # the bf16 backward's entry is ``run(*args)`` (33 plain / 35 accumulating): the named contract is ``_run_acc``'s
        acc = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_acc")
        names = [a.arg for a in acc.args.args if a.arg not in ("d_nbr_disp_acc", "dpos_acc")]
    return names


# ------------------------------------------------------------------------------------------------------- registry
def test_bf16_backward_signature_is_the_forward_contract_plus_its_backward_inputs():
    fwd = _run_params(ck.CUTE_SPECS[FWD])
    assert len(fwd) == FWD_NARGS and fwd[20] == "row0" and fwd[21] == "gen_code" and fwd[22] == "o"
    assert _run_params(ck.CUTE_SPECS[BWD]) == fwd[:21] + BWD_TAIL


# ------------------------------------------------------------------------------------------------ recorded calls
P, H, HL, DH, C = 1, 4, 2, 8, 4
# (row0, NR, N): square calls, rectangular calls under 2017 columns, at and above it
GEOMS = [
    (0, 256, 256),
    (0, 2048, 2048),
    (0, 128, 512),
    (128, 128, 512),
    (384, 128, 2016),
    (0, 128, 2048),
]


class _Recorder:
    """``lfa.kernel(name, dev)`` stand-in: records ``(name, args)`` and writes zeros into the call's outputs."""

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []

    def __call__(self, name, device=None):
        rec = self

        class _K:
            def run(self, *args):
                rec.calls.append((name, args))
                for t in args[-(8 if "bwd" in name else 4) :]:
                    t.zero_()

        return _K()


def _inputs(row0: int, nr: int, n: int) -> dict:
    g = torch.Generator().manual_seed(0)

    def r(*s, grad=True):
        return torch.randn(*s, generator=g).requires_grad_(grad)

    tr, t = -(-nr // 128), -(-n // 128)
    return {
        "q": r(P, H, nr, DH),
        "k": r(P, H, n, DH),
        "v": r(P, H, n, DH),
        "nbr_disp": r(P, nr, C, 3),
        "nbr_dist": r(P, nr, C, grad=False).abs(),
        "nbr_col": torch.zeros(P, nr, C, dtype=torch.int32),
        "gq": r(P, nr, HL, 64),
        "gk": r(P, n, HL, 64),
        "pos": r(P, n, 3),
        "amask": torch.ones(P, n, dtype=torch.int32),
        "sid": torch.zeros(P, n, dtype=torch.int32),
        "params": r(2, 4),
        "head_mask": torch.ones(P, nr, H),
        "scale": DH**-0.5,
        "list_cutoff": 6.0,
        "dv_cubic_scale": 0.25,
        "tile_rowptr": torch.zeros(P, tr + 1, dtype=torch.int32),
        "tile_cols": torch.full((P, max(1, tr * t // 2)), -1, dtype=torch.int32),  # a compact width
        "row0": row0,
    }


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(lfa, "kernel", rec)
    return rec


@pytest.mark.parametrize("geom", GEOMS)
def test_every_call_runs_the_bf16_forward_and_the_bf16_backward(recorder, geom):
    row0, nr, n = geom
    x = _inputs(row0, nr, n)
    o32, D, _lse = lfa._ListFusedAttentionR7.apply(*x.values())
    (o32 * torch.randn_like(o32)).sum().add((D * torch.randn_like(D)).sum()).backward()
    assert [c[0] for c in recorder.calls] == [FWD, BWD]
    (_, fa), (_, ba) = recorder.calls
    tr, t = -(-nr // 128), -(-n // 128)
    # forward: the one bf16 forward (gen_code before the outputs), tile_cols re-laid to the width TR * T
    assert (
        len(fa) == FWD_NARGS
        and fa[20] == row0
        and isinstance(fa[20], int)
        and fa[16] == 0
        and fa[17] == 0
    )
    assert fa[22].dtype == torch.bfloat16 and tuple(fa[22].shape) == (P, nr, H, DH)
    assert tuple(fa[19].shape) == (P, tr * t) and fa[19].dtype == torch.int32
    # backward: the bwd_full argument list, the forward's tile CSR / o32 / lse, every output at the call's rows
    assert len(ba) == BWD_NARGS and ba[20] == row0
    assert torch.equal(ba[18], fa[18]) and torch.equal(ba[19], fa[19])
    assert (
        ba[21].data_ptr() == fa[23].data_ptr() and ba[22].data_ptr() == fa[25].data_ptr()
    )  # o32, lse
    assert ba[16] == 1 and ba[17] == 1  # want_geom (nbr_disp / pos need grads), want_params
    assert ba[23].dtype == torch.bfloat16 and tuple(ba[23].shape) == (P, nr, H, DH)  # go
    dq, dk, dgq, dgk, dparams, d_nbr_disp, dpos = (
        ba[25],
        ba[26],
        ba[28],
        ba[29],
        ba[30],
        ba[31],
        ba[32],
    )
    assert tuple(dq.shape) == (P, H, nr, DH) and tuple(dk.shape) == (P, H, n, DH)
    assert tuple(dgq.shape) == (P, nr, HL, 64) and tuple(dgk.shape) == (P, n, HL, 64)
    assert (
        tuple(dparams.shape) == (P, 2, 3)
        and tuple(d_nbr_disp.shape) == (P, nr, C, 3)
        and tuple(dpos.shape) == (P, n, 3)
    )
    for name in ("q", "k", "v", "nbr_disp", "gq", "gk", "pos", "params"):
        assert x[name].grad is not None and x[name].grad.shape == x[name].shape, name


def test_want_flags_follow_the_needed_gradients(recorder):
    x = _inputs(128, 128, 512)
    for name in ("nbr_disp", "pos", "params"):
        x[name] = x[name].detach()
    o32, _D, _lse = lfa._ListFusedAttentionR7.apply(*x.values())
    (o32 * torch.randn_like(o32)).sum().backward()
    (_, ba) = recorder.calls[1]
    assert recorder.calls[1][0] == BWD and ba[16] == 0 and ba[17] == 0


@pytest.mark.parametrize("hl", (4, 8, 12, 16))
def test_fused_list_attention_entry(hl, recorder, monkeypatch):
    """The public entry on the path: rectangular rows of a 256-atom system (2 of them per 128-row rank)."""
    monkeypatch.setattr(lfa, "_REFERENCE", False)
    nr, n, row0 = 128, 256, 128
    h, dh = 2 * hl, lfa.LIST_ATTN_HEAD_DIM  # H = 2 HL: variable head count
    lat = LatticeGeom(
        pos=torch.randn(1, n, 3),
        cell=torch.eye(3).expand(1, n, 3, 3),
        inv=torch.eye(3).expand(1, n, 3, 3),
        pbc=torch.zeros(1, n, 3),
        amask=torch.ones(1, n, dtype=torch.int32),
        sid=torch.zeros(1, n, dtype=torch.int32),
    )
    q = torch.randn(1, h, nr, dh, requires_grad=True)
    o32, D, lse = lfa.fused_list_attention(
        q,
        torch.randn(1, h, n, dh),
        torch.randn(1, h, n, dh),
        torch.zeros(1, nr, 8, 3),
        torch.full((1, nr, 8), 12.0),
        torch.zeros(1, nr, 8, dtype=torch.int32),
        torch.randn(1, nr, hl, 64),
        torch.randn(1, n, hl, 64),
        lat,
        torch.randn(2, 4),
        None,
        dh**-0.5,
        list_cutoff=6.0,
        dv_cubic_scale=0.25,
        tile_csr=(torch.zeros(1, 2, dtype=torch.int32), torch.full((1, 1), -1, dtype=torch.int32)),
        row0=row0,
    )
    assert (
        tuple(o32.shape) == (1, nr, h, dh)
        and tuple(D.shape) == (1, nr, hl, 24)
        and tuple(lse.shape) == (1, h, nr)
    )
    (o32 * torch.randn_like(o32)).sum().backward()
    assert [c[0] for c in recorder.calls] == [FWD, BWD]
    (_, fa), (_, ba) = recorder.calls
    assert len(fa) == FWD_NARGS and fa[20] == row0
    assert fa[19].tolist() == [[-1, -1]]  # TR * T = 1 * 2, the compact CSR padded with -1
    assert tuple(fa[3].shape) == (
        1,
        nr,
        lfa.LIST_ATTN_SLOTS,
        3,
    )  # the list padded to the kernels' capacity
    assert len(ba) == BWD_NARGS and ba[20] == row0 and q.grad is not None
