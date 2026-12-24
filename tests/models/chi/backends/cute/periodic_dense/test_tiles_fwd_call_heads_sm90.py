# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The H100 default-class tiles forward at the real dense head count (``tiles.fwd_call_heads``, ``sm90/periodic_dense_attention_forward/call_heads.py``)
against the 12-head fp32 forward it replaces in that class (``tiles.fwd``: the bf16 values upcast exactly, the students zero-padded to 12
heads), on liquid-density periodic boxes, the shipped dense head counts 4 (small / mid), 8 (large) and 12 (teacher). The sm80 twin is
``test_tiles_fwd_call_heads_sm80.py`` (same harness, same bars).

Rows 384 / 1024 / 2048 / 2560 / 5120 reach the different column-split schedules on 132 SMs: 384 even 3-6-way key splits, 1024 / 12 the uneven
2-way split, 2048 / 12 the hybrid (10 whole row tiles + 2-way suffix), 2560 / 4 the long uneven split, 2560 / 8 an even 4-way split, 5120 the
group-major band records (every head count). The 30 A envelope everywhere, the short 3.88 A one at 1024 and 5120 rows.

q / k / v are bf16 views of a packed ``[q | gq | k | v | gk]`` buffer as the release layer lays them out (``HT = 2 HD`` heads, the dense heads
the last ``HD``); the outputs are the dense-head slices of sentinel-filled consumer buffers. Per case:

* o32 / lse within the bars (relative RMS / relative max, scale = the reference's RMS / max; the 12-head fp32 forward is
  accurate to the high-precision class, so it stands in for the oracle);
* ``o`` is ``o32`` rounded to bf16 bit for bit; padding rows exactly 0; finite; the list heads of every consumer buffer keep the sentinel;
* deterministic (two calls bitwise), and a CUDA-graph replay equals the eager call bitwise (one case per head count and row count of the
  30 A envelope)."""

from __future__ import annotations

import pytest
import torch


def _cc() -> int:
    return torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0


pytestmark = pytest.mark.skipif(
    _cc() != 9, reason="the sm90 arm of the default-class call-heads forward"
)

DH, DELTA, SENT = 128, 0.5, 7.0
ENV_LONG = (30.0, 6.61, 6.17, -23.0)  # the dense group's 30 A envelope
ENV_SHORT = (3.88, 6.61, 6.17, -23.0)
# (padded rows, atoms, cubic edge in A at ~0.1 atoms / A^3, envelope)
CASES = [
    (384, 300, 14.4, ENV_LONG),
    (1024, 1000, 21.5, ENV_LONG),
    (2048, 2000, 27.1, ENV_LONG),
    (2560, 2500, 29.2, ENV_LONG),
    (5120, 5000, 36.8, ENV_LONG),
    (1024, 1000, 21.5, ENV_SHORT),
    (5120, 5000, 36.8, ENV_SHORT),
]
TOL = {"o32": (6.75e-3, 1.47e-2), "lse": (1e-4, 1e-4)}  # (relative rms, relative max)


def _tables(pt, n, n_at, edge, prm, dev):
    g = torch.Generator().manual_seed(10 + n)
    cell = torch.diag(torch.tensor([edge, edge, edge]))
    pos = torch.rand(n_at, 3, generator=g) @ cell
    pos = torch.cat([pos, pos[-1:].expand(n - n_at, 3)]).to(dev)[None]
    cellp = cell.to(dev).expand(1, n, 3, 3).contiguous()
    inv = torch.linalg.inv(cell).to(dev).expand(1, n, 3, 3).contiguous()
    pbc = torch.ones(1, n, 3, device=dev)
    sid = torch.cat(
        [torch.zeros(n_at, dtype=torch.int32), torch.full((n - n_at,), -1, dtype=torch.int32)]
    ).to(dev)[None]
    amask = (sid >= 0).to(torch.int32)
    full_t = (n // 128) * (n // 32)
    t0 = pt.alloc_tables(n, full_t, 20_000, dev)
    # the true counts (no flag: an overflowed build keeps them)
    pt.build(pos, cellp, inv, pbc, amask, sid, prm, DELTA, t0)
    cnt = t0.counts[0].cpu()
    cap = (min(full_t, int(1.15 * int(cnt[0])) + 8), int(1.25 * int(cnt[1])) + 4096)
    tab = pt.alloc_tables(n, cap[0], cap[1], dev)
    pt.build(pos, cellp, inv, pbc, amask, sid, prm, DELTA, tab)
    assert tab.counts[0].cpu().tolist()[2] == 0, "table overflow"
    return tab, amask, sid


def _consumer(n, hd0, dev, seed):
    """The release layer's packed bf16 ``[q | gq | k | v | gk]`` rows (HT = 2 hd0 heads, the dense heads last) and the dense-head views."""
    ht, hl = 2 * hd0, hd0
    qd, gw = ht * DH, hl * 64
    g = torch.Generator(device=dev).manual_seed(seed)
    qkv = torch.randn(n, 3 * qd + 2 * gw, generator=g, device=dev).to(torch.bfloat16)

    def view(off):
        return qkv[:, off : off + qd].view(1, n, ht, DH).transpose(1, 2)[:, hl:].unsqueeze(0)

    q, k, v = view(0), view(qd + gw), view(2 * qd + gw)
    with torch.no_grad():
        q.mul_(3.0)  # logits beyond the cap knee (|scale q.k| > 8) on a share of the pairs
    return qkv, q, k, v


def _outs(n, hd0, dev):
    ht = 2 * hd0
    o32 = torch.full((1, n, ht, DH), SENT, device=dev)
    o = torch.full((1, n, ht, DH), SENT, device=dev, dtype=torch.bfloat16)
    lse = torch.full((1, ht, n), SENT, device=dev)
    return o32, o, lse


def _views(o32, o, lse, hl):
    return o32[:, :, hl:].unsqueeze(0), o[:, :, hl:].unsqueeze(0), lse[:, hl:].unsqueeze(0)


def _rel(got, ref):
    d = (got.double() - ref.double()).flatten()
    r = ref.double().flatten()
    s_rms = float(r.square().mean().sqrt()) or 1.0
    s_max = float(r.abs().max()) or 1.0
    return float(d.square().mean().sqrt()) / s_rms, float(d.abs().max()) / s_max


@pytest.mark.parametrize("hd0", [4, 8, 12])
@pytest.mark.parametrize(("n", "n_at", "edge", "env"), CASES)
def test_call_heads_vs_12_head_fp32(n, n_at, edge, env, hd0):
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    dev = torch.device("cuda")
    for which in ("build", "fwd", "forward_call_heads"):
        if pt.load(which) is None:
            pytest.skip(f"{which} bundle does not load here: {pt.backend_error(which)}")
    prm = torch.tensor(env, device=dev)
    tab, amask, sid = _tables(pt, n, n_at, edge, prm, dev)
    scale = DH**-0.5
    _, q, k, v = _consumer(n, hd0, dev, 1000 * n + hd0)
    for x in (q, k, v):  # padding rows of the operands are 0 (the release's contract)
        x[..., n_at:, :] = 0

    # reference: the 12-head fp32 forward (exact upcast of the bf16 values, zero head padding to 12)
    params = prm.reshape(1, 1, 4).expand(1, 2, 4).contiguous()
    st_ref = pt.fwd_setup(n, tab.cap_t, tab.cap_e, dev, hd=12, params=params.cpu())
    q12, k12, v12 = (torch.zeros(1, 1, 12, n, DH, device=dev) for _ in range(3))
    for dst, src in ((q12, q), (k12, k), (v12, v)):
        dst[:, :, :hd0] = src.float()
    o_ref = torch.empty(1, 1, n, 12, DH, device=dev)
    l_ref = torch.empty(1, 1, 12, n, device=dev)
    pt.fwd(q12, k12, v12, params, tab, scale, DELTA, st_ref, o_ref, l_ref, amask, sid)

    st = pt.fwd_call_heads_setup(n, tab.cap_t, tab.cap_e, dev, hd=hd0)
    runs = []
    for _ in range(2):
        o32, o, lse = _outs(n, hd0, dev)
        pt.fwd_call_heads(q, k, v, tab, scale, st, *_views(o32, o, lse, hd0), amask, sid)
        runs.append((o32, o, lse))
    torch.cuda.synchronize()
    o32, o, lse = runs[0]
    hl = hd0
    got_o, got_l = o32[0, :, hl:], lse[0, hl:]
    assert torch.isfinite(got_o).all() and torch.isfinite(got_l).all()
    errs = {"o32": _rel(got_o, o_ref[0, 0, :, :hd0]), "lse": _rel(got_l, l_ref[0, 0, :hd0])}
    print(
        f"CALLHEADS90 N={n} atoms={n_at} c1={env[0]} hd={hd0} "
        + " ".join(f"{k_}: rms {e[0]:.3e} max {e[1]:.3e}" for k_, e in errs.items())
    )
    for name, (rms, mx) in errs.items():
        assert rms <= TOL[name][0] and mx <= TOL[name][1], (name, rms, mx, TOL[name])
    assert torch.equal(o[0, :, hl:], got_o.to(torch.bfloat16)), "o is not o32 rounded to bf16"
    assert (
        (got_o[n_at:] == 0).all() and (o[0, n_at:, hl:] == 0).all() and (got_l[:, n_at:] == 0).all()
    ), "padding rows not 0"
    assert (
        (o32[:, :, :hl] == SENT).all()
        and (o[:, :, :hl] == SENT).all()
        and (lse[:, :hl] == SENT).all()
    ), "a list head was written"
    for a, b in zip(runs[0], runs[1], strict=True):
        assert torch.equal(a, b), "two calls differ"

    if (
        env == ENV_LONG
    ):  # a CUDA-graph replay (the release captures the layer stack) equals the eager call bitwise
        g_out = _outs(n, hd0, dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            pt.fwd_call_heads(q, k, v, tab, scale, st, *_views(*g_out, hd0), amask, sid)
        for t in g_out:
            t.fill_(SENT)
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(runs[0], g_out, strict=True):
            assert torch.equal(a, b), "the graph replay differs from the eager call"
        del graph
