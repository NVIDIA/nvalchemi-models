# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The six_term list-attention pair on the path (``model.kernel_precision=six_term``): the registry and the exact argument lists the autograd function hands each bundle -- fp32 operands, the forward's never-read ``gen_code``, an fp32 cotangent and fp32 ``dq / dk / dv`` -- against a RECORDING kernel (no DSL; runs on CPU)."""

from __future__ import annotations

import ast

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
from nvalchemi_models.models.chi._kernels import _layout as bundle_layout
from nvalchemi_models.models.chi._kernels import _operations as ck

FWD, BWD = "list_attention_forward_high_precision", "list_attention_backward_high_precision"
P, H, HL, DH, C = 1, 4, 2, 8, 4


_BW_MODULE = {
    "list_attention_forward_high_precision": "entry.py",
    "list_attention_backward_high_precision": "kernel.py",
}


def _run_params(spec) -> list[str]:
    path = (
        (spec.directory.parent.parent / "sm100" / spec.subdir)
        / _BW_MODULE.get(spec.subdir, "kernel.py")
        if spec.path.name == "entry.py"
        else spec.path
    )  # arch-entry bundles: the Blackwell module behind the per-arch entry carries the signature
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    names = [a.arg for a in fn.args.args]
    if (
        not names and fn.args.vararg is not None
    ):  # the bf16 backward's entry is ``run(*args)`` (33 plain / 35 accumulating): the named contract is ``_run_acc``'s
        acc = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_acc")
        names = [a.arg for a in acc.args.args if a.arg not in ("d_nbr_disp_acc", "dpos_acc")]
    return names


def test_six_term_pair_is_registered_as_strided_cute_only_specs():
    for name, sub, entry in ((FWD, "list_attention_forward_high_precision", "entry.py"),
                             (BWD, "list_attention_backward_high_precision", "kernel.py")):  # fmt: skip
        spec = ck.CUTE_SPECS[name]
        # the sm_90 port: the spec entry is the per-arch entry (kernel/arch_entry.py), the Blackwell module stays beside it, unchanged
        assert (spec.subdir, spec.entry) == (sub, "entry.py")
        assert (
            spec.strided
            and spec.path.is_file()
            and ((spec.directory.parent.parent / "sm100" / spec.subdir) / entry).is_file()
        )
        assert bundle_layout.entry_row(spec.directory) == "entry.py::run"
        assert (spec.kernel_dir / "README.md").is_file()
        for f in [
            *spec.directory.glob("*.py"),
            *(spec.directory.parent.parent / "sm100" / spec.subdir).glob("*.py"),
        ]:
            assert "SPDX-License-Identifier: Apache-2.0" in f.read_text()[:2048], f
    assert (lfa.LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE, lfa.LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE) == (
        FWD,
        BWD,
    )


def test_six_term_signatures_are_the_bf16_backward_contract_plus_gen_code():
    fwd = _run_params(ck.CUTE_SPECS[FWD])
    bf16 = _run_params(ck.CUTE_SPECS["list_attention_forward"])
    want = (
        bf16[:22] + bf16[23:]
    )  # the six_term reach forward has no bf16 ``o`` (the bf16 forward: ..., row0, gen_code, o, o32, D, lse)
    assert fwd[: len(want)] == want and fwd[len(want) :] in (
        [],
        ["stage", "state"],
    )  # + the optional plan hooks
    #  the fused periodic
    # dense mode's table arguments left with the Blackwell table route
    assert _run_params(ck.CUTE_SPECS[BWD]) == _run_params(
        ck.CUTE_SPECS["list_attention_backward"]
    ) + [
        "d_nbr_disp_acc",
        "dpos_acc",
    ]


class _Recorder:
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


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(lfa, "kernel", rec)
    return rec


def _inputs(row0: int, nr: int, n: int, dtype=torch.float32) -> dict:
    g = torch.Generator().manual_seed(0)

    def r(*s, grad=True, dt=torch.float32):
        return torch.randn(*s, generator=g).to(dt).requires_grad_(grad)

    # q / k / v in the HF layout (proj.view(P, N, H, D).transpose(1, 2)):

    def rh(p, m, h, d, dt=torch.float32):
        return torch.randn(p, m, h, d, generator=g).transpose(1, 2).to(dt).requires_grad_(True)

    tr, t = -(-nr // 128), -(-n // 128)
    return {
        "q": rh(P, nr, H, DH, dt=dtype), "k": rh(P, n, H, DH, dt=dtype), "v": rh(P, n, H, DH, dt=dtype),
        "nbr_disp": r(P, nr, C, 3), "nbr_dist": r(P, nr, C, grad=False).abs(),
        "nbr_col": torch.zeros(P, nr, C, dtype=torch.int32),
        "gq": r(P, nr, HL, 64, dt=dtype), "gk": r(P, n, HL, 64, dt=dtype), "pos": r(P, n, 3),
        "amask": torch.ones(P, n, dtype=torch.int32), "sid": torch.zeros(P, n, dtype=torch.int32),
        "params": r(2, 4), "head_mask": torch.ones(P, nr, H), "scale": DH**-0.5, "list_cutoff": 6.0,
        "dv_cubic_scale": 0.25, "tile_rowptr": torch.zeros(P, tr + 1, dtype=torch.int32),
        "tile_cols": torch.full((P, max(1, tr * t // 2)), -1, dtype=torch.int32), "row0": row0,
    }  # fmt: skip


@pytest.mark.parametrize(("geom", "dtype"), [((0, 256, 256), torch.float32), ((128, 128, 512), torch.float32),
                                            ((0, 128, 128), torch.bfloat16)])  # fmt: skip
def test_six_term_calls_take_fp32_operands_and_return_fp32_gradients(recorder, geom, dtype):
    row0, nr, n = geom
    x = _inputs(row0, nr, n, dtype)
    o32, D, _lse = lfa._ListFusedAttentionR9.apply(*x.values())
    (o32 * torch.randn_like(o32)).sum().add((D * torch.randn_like(D)).sum()).backward()
    assert [c[0] for c in recorder.calls] == [FWD, BWD]
    (_, fa), (_, ba) = recorder.calls
    assert (
        len(fa) == 25 and fa[20] == row0 and fa[16] == 0 and fa[17] == 0
    )  # 21 inputs, gen_code, o32 / D / lse (no bf16 ``o``)
    assert fa[21].dtype == torch.int32  # gen_code
    for i in (0, 1, 2, 6, 7):  # q / k / v / gq / gk: fp32 (a bf16 operand is widened exactly)
        assert fa[i].dtype == torch.float32
    assert torch.equal(fa[0], x["q"].detach().float())
    assert fa[22].dtype == torch.float32 and tuple(fa[22].shape) == (P, nr, H, DH)  # o32
    assert len(ba) == 33 and ba[20] == row0 and ba[16] == 1 and ba[17] == 1
    assert (
        ba[21].data_ptr() == fa[22].data_ptr() and ba[22].data_ptr() == fa[24].data_ptr()
    )  # o32, lse
    assert ba[23].dtype == torch.float32 and tuple(ba[23].shape) == (P, nr, H, DH)  # go: fp32
    for i in (25, 26, 27):  # dq / dk / dv: fp32
        assert ba[i].dtype == torch.float32
    for name in ("q", "k", "v", "nbr_disp", "gq", "gk", "pos", "params"):
        assert x[name].grad is not None and x[name].grad.shape == x[name].shape, name


@pytest.mark.parametrize("hl", (4, 8, 12, 16))
def test_bf16_path_routes_to_the_six_term_pair_when_selected(hl, recorder, monkeypatch):
    from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom

    monkeypatch.setattr(lfa, "_REFERENCE", False)
    nr, n = 128, 256
    h, dh = 2 * hl, lfa.LIST_ATTN_HEAD_DIM  # H = 2 HL: variable head count
    lat = LatticeGeom(pos=torch.randn(1, n, 3), cell=torch.eye(3).expand(1, n, 3, 3),
                      inv=torch.eye(3).expand(1, n, 3, 3), pbc=torch.zeros(1, n, 3),
                      amask=torch.ones(1, n, dtype=torch.int32), sid=torch.zeros(1, n, dtype=torch.int32))  # fmt: skip
    args = (torch.randn(1, h, nr, dh), torch.randn(1, h, n, dh), torch.randn(1, h, n, dh), torch.zeros(1, nr, 8, 3),
            torch.full((1, nr, 8), 12.0), torch.zeros(1, nr, 8, dtype=torch.int32), torch.randn(1, nr, hl, 64),
            torch.randn(1, n, hl, 64), lat, torch.randn(2, 4), None, dh**-0.5)  # fmt: skip
    kw = {"list_cutoff": 6.0, "dv_cubic_scale": 0.25, "row0": 0,
          "tile_csr": (torch.zeros(1, 2, dtype=torch.int32), torch.full((1, 1), -1, dtype=torch.int32))}  # fmt: skip
    for precision, want in (
        ("bf16", "list_attention_forward"),
        ("six_term", lfa.LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE),
    ):
        monkeypatch.setattr(lfa, "_PRECISION", precision)
        recorder.calls.clear()
        lfa.fused_list_attention(*args, **kw)
        assert [c[0] for c in recorder.calls] == [want]


def test_keyside_dtype_follows_r9(monkeypatch):
    """The call's line picks the key side's dtype; an explicit setting wins."""
    from nvalchemi_models.models.chi._layers.attention import state as las

    monkeypatch.setattr(las, "_KEYSIDE_DTYPE", None)
    assert las.keyside_dtype("bf16") == torch.bfloat16
    assert las.keyside_dtype("six_term") == torch.float32
    las.set_keyside_dtype(torch.bfloat16)
    assert las.keyside_dtype("six_term") == torch.bfloat16


def _wrapper_call(c: int, grad: bool, n: int = 128, leaves: list | None = None):
    from nvalchemi_models.models.chi._geometry.lattice_geom import LatticeGeom

    g = torch.Generator().manual_seed(0)

    def r(*s, dt=torch.float32):
        return torch.randn(*s, generator=g).to(dt).requires_grad_(grad)

    # q / k / v in the HF layout (proj.view(P, N, H, D).transpose(1, 2)):

    def rh(p, m, h, d):
        return torch.randn(p, m, h, d, generator=g).transpose(1, 2).requires_grad_(grad)

    lat = LatticeGeom(
        pos=r(1, n, 3), cell=torch.eye(3).expand(1, n, 3, 3), inv=torch.eye(3).expand(1, n, 3, 3),
        pbc=torch.ones(1, n, 3), amask=torch.ones(1, n, dtype=torch.int32), sid=torch.zeros(1, n, dtype=torch.int32),
    )  # fmt: skip
    dist = torch.full((1, n, c), 12.0)
    dist[:, :, :5] = torch.rand(1, n, 5, generator=g) * 6.0
    tr = -(-n // 128)
    q, k, v = rh(1, n, 24, 128), rh(1, n, 24, 128), rh(1, n, 24, 128)
    if leaves is not None:
        leaves += [q, k, v]
    return lfa.fused_list_attention(
        q, k, v, r(1, n, c, 3), dist, torch.zeros(1, n, c, dtype=torch.int64),
        r(1, n, 12, 64), r(1, n, 12, 64), lat, r(2, 4), None, 128**-0.5, list_cutoff=6.0, dv_cubic_scale=0.25,
        tile_csr=(torch.zeros(1, tr + 1, dtype=torch.int32), torch.full((1, tr * tr), -1, dtype=torch.int32)),
    )  # fmt: skip


# --------------------------------------------------------------------------------- the six_term reach DISPATCHER
def test_both_lines_refuse_a_list_no_forward_takes():
    with pytest.raises(ValueError, match="8192"):
        lfa.reach_slots_for_width(9000)


def test_six_term_reach_pair_list_capacity(recorder, monkeypatch):
    """The reach pair is the six_term line's only pair. A call WITH a backward (training) takes the list at the kernel capacity
    ``C`` (the six_term double backward needs the C-wide layout); a forward-only call and a list wider than ``C`` take their own
    width (rounded up to 32)."""
    monkeypatch.setattr(lfa, "_PRECISION", "six_term")
    monkeypatch.setattr(lfa, "_REFERENCE", False)
    reach = [lfa.LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE, lfa.LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE]
    o32, D, _lse = _wrapper_call(96, grad=True)  # training: the C-wide (1024) list
    (o32.sum() + D.sum()).backward()
    assert [c[0] for c in recorder.calls] == reach
    for _, args in recorder.calls:
        assert tuple(args[4].shape)[-1] == lfa.LIST_ATTN_SLOTS
    recorder.calls.clear()
    o32, D, _lse = _wrapper_call(1056, grad=True)  # wider than C: its own capacity
    (o32.sum() + D.sum()).backward()
    assert [c[0] for c in recorder.calls] == reach
    for _, args in recorder.calls:
        assert tuple(args[4].shape)[-1] == 1056
    recorder.calls.clear()
    with torch.no_grad():
        _wrapper_call(96, grad=False)  # forward-only: its own width (96 is a multiple of 32)
    assert [c[0] for c in recorder.calls] == reach[:1]
    assert tuple(recorder.calls[0][1][4].shape)[-1] == 96


def test_list_auto_for_route_builds_the_reach_calls_at_live_width():
    """An unset ``list_slots`` goes ``auto`` exactly where the six_term dispatcher picks the reach pair (rows above the workspace
    bound): the reach backward's workspace scales with the list width."""
    import types

    from nvalchemi_models.models.chi._layers.attention import capacity as lc
    from nvalchemi_models.models.chi._layers.attention.state import (
        LIST_ATTN_FIXED_WIDTH_MAX_ROWS as r,
    )

    unset = types.SimpleNamespace(list_slots=None, kernel_precision="six_term")
    assert not lc.list_auto_for_route(unset, r)  # at the bound: the speed default)
    assert lc.list_auto_for_route(unset, r + 1)  # above it: the reach pair, live width
    assert not lc.list_auto_for_route(
        types.SimpleNamespace(list_slots=512, kernel_precision="six_term"), 10 * r
    )  # explicit: never overridden
    assert not lc.list_auto_for_route(
        types.SimpleNamespace(list_slots="auto", kernel_precision="six_term"), 10 * r
    )  # already auto: nothing to add
    # the bf16 line routes by columns / slots, not rows
    assert not lc.list_auto_for_route(
        types.SimpleNamespace(list_slots=None, kernel_precision="bf16"), 10 * r
    )
