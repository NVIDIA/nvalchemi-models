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

"""Soft radial-gate clamp: list-attention kernel vs torch reference (B300 / GB300, H100, A100)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(
    os.environ.get("CHI_PROBE_REPO") or Path(__file__).resolve().parents[6]
)  # the tree whose chi runs (tests/cute_kernels -> root)
sys.path[:0] = [
    str(REPO / "src"),
    str(REPO),
]  # the probe reuses tests.cute_kernels.test_list_attn_dbl_bwd helpers (pytest is a test dependency)

H, HL, DH, CAP_SLOTS, NPAD = 24, 12, 128, 1024, 128
WRT = ("q", "k", "v", "gq", "gk", "nbr_disp", "pos", "params")


def _case(name: str, line: str, target_max: float = 16.0) -> dict:
    from tests.models.chi._list_attn_inputs import system_inputs as _system_inputs

    system = "crystal" if name == "crystal" else "molecule"
    x = _system_inputs(system, seed={"molecule": 0, "crystal": 1, "rawsid": 2}[name], h=H, hl=HL, dh=DH, n_pad=NPAD,
                       cap=CAP_SLOTS, packs=[[40], [30, 34]] if system == "molecule" else [[48], [40]])  # fmt: skip
    if name == "rawsid":  # pack 1: ids (1, 0) along the pack instead of (0, 1)
        s = x["sid"][1]
        x["sid"][1] = torch.where(s == 0, 1, torch.where(s == 1, 0, s))
    # gate scale: largest |s| ~ target_max (s is bilinear in gq / gk)
    s_max = _max_gate(x)
    f = (target_max / max(s_max, 1e-6)) ** 0.5
    with torch.no_grad():
        x["gq"] = (x["gq"].detach() * f).requires_grad_(True)
        x["gk"] = (x["gk"].detach() * f).requires_grad_(True)
    return _to_device(x, line)


def _gate_logits(x: dict) -> list[tuple[int, int, torch.Tensor]]:
    """``(pack, first row, s)`` per reference row chunk, ``s (R, C', HL)`` the pre-saturation gate logits with the
    out-of-window slots (padding, the self image, beyond the list group's cutoff) zeroed."""
    from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod

    seen = []
    orig = ref_mod._gate_sat

    def spy(s):
        seen.append(s.detach())
        return orig(s)

    ref_mod._gate_sat = spy
    try:
        with torch.no_grad():
            ref_mod.rect_list_attention_reference(*_ref_args(x), delta=0.5)
    finally:
        ref_mod._gate_sat = orig
    out, k = [], 0
    cut = float(x["params"].detach()[0, 0])
    for b in range(x["q"].shape[0]):
        for a in range(0, x["q"].shape[2], ref_mod._ROW_CHUNK):
            s = seen[k]
            k += 1
            d = x["nbr_dist"][b, a : a + s.shape[0], : s.shape[1]].to(s.device)
            live = (d > 0) & (d < cut)
            out.append((b, a, torch.where(live.unsqueeze(-1), s, torch.zeros_like(s))))
    assert k == len(seen)
    return out


def _max_gate(x: dict, counts: bool = False):
    a = torch.cat([s.abs().flatten() for _, _, s in _gate_logits(x)])
    if not counts:
        return float(a.max())
    a = a[a > 0]
    return {"live_pair_logits": int(a.numel()), "above_knee": int((a > 9).sum()), "above_cap": int((a > 10).sum()),
            "max": float(a.max())}  # fmt: skip


def _ref_args(x: dict) -> list:
    a = list(x.values())
    a[11] = torch.cat(
        [a[11][:, :3], a[11][:, 3:].detach()], dim=1
    )  # m is a constant in the kernel contract
    return a


def _to_device(x: dict, line: str) -> dict:
    dev = torch.device("cuda")
    act = torch.bfloat16 if line == "bf16" else torch.float32
    out = {}
    for k, v in x.items():
        if not torch.is_tensor(v):
            out[k] = v
            continue
        if k in ("q", "k", "v", "gq", "gk"):
            out[k] = v.detach().to(dev, act).requires_grad_(True)
        elif k in ("nbr_disp", "pos", "params"):
            out[k] = v.detach().to(dev, torch.float32).requires_grad_(True)
        elif v.is_floating_point():
            out[k] = v.to(dev, torch.float32)
        else:
            out[k] = v.to(dev, torch.int32)
    out["nbr_disp"], out["nbr_dist"], out["nbr_col"] = _pad(out)
    return out


def _pad(x):
    from nvalchemi_models.models.chi._backends.cute.attention.list_attention import (
        pad_list_to_capacity,
    )

    d, dist, col = pad_list_to_capacity(
        x["nbr_disp"].detach(), x["nbr_dist"], x["nbr_col"], dtype=torch.float32
    )
    return d.contiguous().requires_grad_(True), dist.contiguous(), col.to(torch.int32).contiguous()


def _kernel_fn(line: str):
    from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa

    fn = lfa._ListFusedAttentionR9 if line == "six_term" else lfa._ListFusedAttentionR7
    return lambda x: fn.apply(*x.values())


def _first_and_second(fn, x: dict, dbl: bool, seed: int = 1):
    o32, D, lse = fn(x)
    g = torch.Generator(device="cpu").manual_seed(seed)
    w1 = torch.randn(o32.shape, generator=g).to(o32)
    w2 = torch.randn(D.shape, generator=g).to(D)
    wrt = [x[n] for n in WRT]
    firsts = torch.autograd.grad((o32, D), wrt, (w1, w2), create_graph=dbl, allow_unused=True)
    firsts = [torch.zeros_like(t) if f is None else f for f, t in zip(firsts, wrt, strict=True)]
    firsts[-1] = firsts[-1][:, :3]
    out = {"o32": o32.detach(), "D": D.detach(), "lse": lse.detach()}
    out |= {f"d_{n}": f.detach().float() for n, f in zip(WRT, firsts, strict=True)}
    if dbl:
        cots = [torch.randn(f.shape, generator=g).to(f) for f in firsts]
        seconds = torch.autograd.grad(
            sum((f * c).sum() for f, c in zip(firsts, cots, strict=True)), wrt, allow_unused=True
        )
        out |= {f"g2_{n}": (torch.zeros_like(t) if s is None else s).detach().float()
                for n, s, t in zip(WRT, seconds, wrt, strict=True)}  # fmt: skip
    return out


def _err(a: torch.Tensor, b: torch.Tensor) -> float:
    b = b.float()
    return float((a.float() - b).abs().max()) / max(float(b.abs().max()), 1e-30)


def _continuity(x: dict, line: str, steps: int) -> dict:
    """g(alpha) along one row's gate projection scale (see the module docstring)."""
    fn = _kernel_fn(line)
    gq0 = x["gq"].detach().float()
    s0 = _gate_logits(x)[0][2]  # pack 0's first row chunk: (R, C, HL), live slots only
    flat = int(
        s0.reshape(-1).argmax()
    )  # the largest POSITIVE logit: a heavy image, so its clamp shows in o
    i, h = flat // (s0.shape[1] * s0.shape[2]), flat % s0.shape[2]
    smax = float(s0.reshape(-1)[flat])
    a_lo, a_hi = 7.0 / smax, 12.0 / smax
    g = torch.Generator(device="cpu").manual_seed(3)
    w = None
    vals = []
    for t in range(steps):
        alpha = a_lo + (a_hi - a_lo) * t / (steps - 1)
        y = dict(x)
        gq = gq0.clone()
        gq[0, i] = gq0[0, i] * alpha
        y["gq"] = gq.to(x["gq"].dtype).requires_grad_(True)
        o32, _, _ = fn(y)
        if w is None:
            w = torch.randn(o32.shape[-1], generator=g).to(o32)
        (dgq,) = torch.autograd.grad((o32[0, i, h] * w).sum(), [y["gq"]])
        vals.append(float((dgq[0, i].float() * gq0[0, i]).sum()))
    # g = d <o[i, h], w> / d alpha; its second difference spikes where the clamp's derivative jumps (a C0 clamp at s = 10)
    d2 = torch.tensor(vals, dtype=torch.float64).diff().diff().abs()
    return {"row": i, "head": h, "max_logit": smax, "alpha": [a_lo, a_hi], "g": vals,
            "jump": float(d2.max() / d2.median().clamp_min(1e-30))}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--line", choices=("bf16", "six_term"), default="bf16")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cases", default="molecule,crystal,rawsid")
    ap.add_argument("--no-dbl", action="store_true")
    ap.add_argument("--continuity-steps", type=int, default=81)
    ap.add_argument(
        "--inputs",
        type=Path,
        help="reuse another run's <case>_inputs.pt",
    )
    ap.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("DIR_A", "DIR_B"),
        help="bitwise diff of two runs' .pt",
    )
    args = ap.parse_args()
    if args.compare:
        return _compare(*args.compare)

    from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
    from nvalchemi_models.models.chi._backends.cute.training import double_backward as db
    from nvalchemi_models.models.chi._layers.attention import gate_clamp
    from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod

    supported = gate_clamp.soft_gate_clamp_supported()
    lfa.set_kernel_precision(args.line)
    db.enable("kernel")
    ref_mod.set_operand_rounding(args.line == "bf16")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=True)
    dbl = args.line == "bf16" and not args.no_dbl
    report = {"line": args.line, "soft_supported": supported, "cases": {}}

    def reference(y):
        return ref_mod.rect_list_attention_reference(*_ref_args(y), delta=0.5)

    for name in [c for c in args.cases.split(",") if c]:
        x = (
            _load_inputs(args.inputs / f"{name}_inputs.pt")
            if args.inputs
            else _case(name, args.line)
        )
        torch.save(
            {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in x.items()},
            args.out / f"{name}_inputs.pt",
        )
        counts = _max_gate({k: (v.detach().cpu().double() if torch.is_tensor(v) and v.is_floating_point() else
                                    (v.cpu() if torch.is_tensor(v) else v)) for k, v in x.items()}, counts=True)  # fmt: skip
        ker = _first_and_second(_kernel_fn(args.line), x, dbl)
        ref = _first_and_second(reference, x, dbl)
        torch.save({k: v.cpu() for k, v in ker.items()}, args.out / f"{name}.pt")
        errs = {k: _err(ker[k], ref[k]) for k in ker}
        rec = {"gate": counts, "err": errs}
        if args.continuity_steps and name == "molecule":
            rec["continuity"] = _continuity(x, args.line, args.continuity_steps)
        report["cases"][name] = rec
        worst = max(errs.items(), key=lambda kv: kv[1])
        jump = rec.get("continuity", {}).get("jump")
        print(f"SOFTCLAMP {args.line} {name}: gate {counts} worst err {worst[0]} {worst[1]:.3e}"
              + (f" continuity jump {jump:.1f}" if jump is not None else ""), flush=True)  # fmt: skip
    db.disable()
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    return 0


def _load_inputs(path: Path) -> dict:
    x = torch.load(path)
    out = {}
    for k, v in x.items():
        if torch.is_tensor(v):
            v = v.cuda()
            if k in WRT:
                v = v.requires_grad_(True)
        out[k] = v
    return out


def _compare(a: Path, b: Path) -> int:
    bad = 0
    for pa in sorted(p for p in a.glob("*.pt") if not p.stem.endswith("_inputs")):
        pb = b / pa.name
        ta, tb = torch.load(pa), torch.load(pb)
        for k in ta:
            same = torch.equal(ta[k], tb[k])
            bad += not same
            if not same:
                print(f"BITWISE DIFF {pa.stem} {k}: max {float((ta[k] - tb[k]).abs().max()):.3e}")
    print(f"BITWISE {'PASS' if bad == 0 else 'FAIL'}: {a} vs {b} ({bad} differing tensors)")
    return int(bad != 0)


if __name__ == "__main__":
    raise SystemExit(main())
