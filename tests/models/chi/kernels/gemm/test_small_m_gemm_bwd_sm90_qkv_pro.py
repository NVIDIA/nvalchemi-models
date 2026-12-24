# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned BITWISE outputs of the Hopper default-backward qkv prologue (``small_m_gemm_bwd/kernel/sm90``, ``run_p5_bf16`` -> ``QkvPro``; GPU, sm_90)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

DH = 128
NB = 64  # radial-gate basis per list head: gw = HL x NB
MODELS = {
    "teacher": (2048, 24, 12),
    "large": (1280, 16, 8),
    "mid": (1024, 8, 4),
    "small": (768, 8, 4),
}
MS = (16, 64, 128, 256, 1024, 4096)
EPS = 1e-6
PINS = Path(__file__).resolve().parent / "data" / "small_m_gemm_bwd_sm90_qkv_pro_pins.json"
BRANCHES = ("q", "gq", "k", "v", "gk")


def _seeds(m: int) -> range:
    return range(100 if m <= 256 else 10)


def _cols(hq: int, gw: int) -> dict[str, tuple[int, int]]:
    q, g = hq * DH, gw
    return {
        "q": (0, q),
        "gq": (q, q + g),
        "k": (q + g, 2 * q + g),
        "v": (2 * q + g, 3 * q + g),
        "gk": (3 * q + g, 3 * q + 2 * g),
    }


def _inputs(hq: int, gw: int, m: int, seed: int, dev):
    gen = torch.Generator().manual_seed(seed * 1000003 + m * 101 + hq * 7 + gw)
    r = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    live = m - m // 4  # the last quarter of the pack: padding rows (sid < 0), zero in every input
    t = {
        "dq": r(hq, m, DH),
        "dk": r(hq, m, DH),
        "dv": r(hq, m, DH),
        "dgq": r(m, gw),
        "dgk": r(m, gw),
        "qk": 2.0 * r(m, 2 * hq * DH),
    }
    for k in ("dq", "dk", "dv"):
        t[k][:, live:] = 0
        t[k] = t[k].to(torch.bfloat16)
    for k in ("dgq", "dgk", "qk"):
        t[k][live:] = 0
    t["g_q"], t["g_k"] = 1.0 + 0.1 * r(DH), 1.0 + 0.1 * r(DH)
    return {k: v.to(dev).contiguous() for k, v in t.items()}


def _reference(t, hq: int, gw: int) -> torch.Tensor:
    def norm(x, d, g):
        wg = d.float() * g
        inv = torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)
        return inv * (wg - x * (inv * inv * (wg * x).mean(-1, keepdim=True)))

    m = t["qk"].shape[0]
    qx = t["qk"][:, : hq * DH].view(m, hq, DH).transpose(0, 1)
    kx = t["qk"][:, hq * DH :].view(m, hq, DH).transpose(0, 1)
    parts = [norm(qx, t["dq"], t["g_q"]).transpose(0, 1).reshape(m, -1), t["dgq"],
             norm(kx, t["dk"], t["g_k"]).transpose(0, 1).reshape(m, -1), t["dv"].float().transpose(0, 1).reshape(m, -1), t["dgk"]]  # fmt: skip
    return torch.cat(parts, 1).to(torch.bfloat16)


def _load():
    from nvalchemi_models.models.chi._backends.cute.gemm import kernels

    return kernels.load_bwd_sm90()


def digests(pro=None, check_reference: bool = True) -> dict:
    """{"<model>/<hq mode>/<M>/<branch>": sha256 over every seed's output columns of the branch, "<model>/<hq mode>/0": the empty pack's verdict}."""
    pro = pro or _load()
    dev = torch.device("cuda")
    out, worst = {}, {}
    for name, (_d, h, hl) in MODELS.items():
        gw = hl * NB
        for mode, hq in (("full", h), ("dead", hl)):
            cols = _cols(hq, gw)
            try:
                t = _inputs(hq, gw, 16, 0, dev)
                p = torch.empty((0, 3 * hq * DH + 2 * gw), dtype=torch.bfloat16, device=dev)
                pro.run_p5_bf16(
                    *(
                        t[k][:, :0] if t[k].dim() == 3 else t[k][:0]
                        for k in ("dq", "dk", "dv", "dgq", "dgk", "qk")
                    ),
                    t["g_q"],
                    t["g_k"],
                    hq,
                    EPS,
                    p,
                )
                out[f"{name}/{mode}/0"] = "ran"
            except ValueError as e:
                out[f"{name}/{mode}/0"] = f"ValueError: {str(e).split(' outside')[0]}"
            for m in MS:
                hs = {b: hashlib.sha256() for b in BRANCHES}
                for s in _seeds(m):
                    t = _inputs(hq, gw, m, s, dev)
                    p = torch.full(
                        (m, 3 * hq * DH + 2 * gw), float("nan"), dtype=torch.bfloat16, device=dev
                    )
                    pro.run_p5_bf16(
                        t["dq"],
                        t["dk"],
                        t["dv"],
                        t["dgq"],
                        t["dgk"],
                        t["qk"],
                        t["g_q"],
                        t["g_k"],
                        hq,
                        EPS,
                        p,
                    )
                    torch.cuda.synchronize()
                    ref = _reference(t, hq, gw) if check_reference else None
                    for b, (c0, c1) in cols.items():
                        blk = p[:, c0:c1].contiguous()
                        hs[b].update(blk.view(torch.int16).cpu().numpy().tobytes())
                        if ref is not None:
                            assert torch.isfinite(blk).all(), (
                                f"{name}/{mode}/{m}/{b} seed {s}: unwritten or non-finite output"
                            )
                            rb = ref[:, c0:c1]
                            if b in ("gq", "v", "gk"):
                                assert torch.equal(blk, rb), (
                                    f"{name}/{mode}/{m}/{b} seed {s}: pass-through not exact"
                                )
                            else:
                                # in bf16 ulps of the reference value (2^-7 relative), with an absolute floor of 1e-3 of the block's rms for values near 0
                                rf = rb.float()
                                scale = (
                                    torch.finfo(torch.bfloat16).eps * rf.abs()
                                    + 1e-3 * rf.pow(2).mean().sqrt()
                                    + 1e-30
                                )
                                ulp = float(((blk.float() - rf).abs() / scale).max())
                                worst[b] = max(worst.get(b, 0.0), ulp)
                                assert ulp <= 2.0, (
                                    f"{name}/{mode}/{m}/{b} seed {s}: {ulp:.2f} bf16 ulp from the fp32 reference"
                                )
                for b in BRANCHES:
                    out[f"{name}/{mode}/{m}/{b}"] = hs[b].hexdigest()[:32]
    out["_worst_ulp"] = worst
    return out


def _dsl_version() -> str:
    import importlib.metadata as md

    return md.version("nvidia-cutlass-dsl")


def _skip_reason():
    if not torch.cuda.is_available():
        return "needs CUDA"
    if torch.cuda.get_device_capability() != (9, 0):
        return "the sm90 QkvPro prologue (an H100)"
    try:
        import cutlass  # noqa: F401
    except ImportError:
        return "needs the CuTe DSL"
    return None


@pytest.mark.skipif(_skip_reason() is not None, reason=str(_skip_reason()))
def test_qkv_pro_outputs_pinned_bitwise():
    pins = json.loads(PINS.read_text())
    ver = _dsl_version()
    if ver not in pins:
        pytest.fail(
            f"no pins for cutlass-dsl {ver} (pinned: {sorted(pins)}); regenerate with --dump after a bitwise check against the previous pins' tree"
        )
    got = digests()
    want = pins[ver]
    bad = [k for k in want if not k.startswith("_") and got.get(k) != want[k]]
    assert not bad, (
        f"{len(bad)} of {len(want)} pinned (model, mode, M, branch) outputs changed on cutlass-dsl {ver}: {bad[:10]}"
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--dump":
        d = digests()
        d["_dsl"] = _dsl_version()
        d["_torch"] = torch.__version__
        d["_device"] = torch.cuda.get_device_name()
        Path(sys.argv[2]).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
        print("QKVPRO_DUMP", sys.argv[2], len(d), "worst ulp", d["_worst_ulp"])
    else:
        raise SystemExit(f"usage: {sys.argv[0]} --dump OUT.json")
