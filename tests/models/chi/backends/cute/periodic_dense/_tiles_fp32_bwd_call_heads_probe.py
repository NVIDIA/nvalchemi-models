# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Subprocess body of ``test_tiles_fp32_bwd_call_heads.py``: a random-weight student (small: 4 dense heads, large: 8) on periodic boxes
through the high-precision release tiles route. The release passes the student's real-head views to the fp32 backward on A100 / sm100
(``bwd_takes_call_heads``); the first ``tiles.bwd`` call of each size is replayed from a snapshot of its inputs at the model's own head count
(twice) and zero-padded to 12 heads. Prints ``PROBE <json>``.

    python -m tests.models.chi.backends.cute.periodic_dense._tiles_fp32_bwd_call_heads_probe 300,1000,2000 [small|large]
"""

from __future__ import annotations

import inspect
import json
import sys

import torch

OUTS = ("dq", "dk", "dv", "dlb", "dent_t", "dent_b")
HEAD_AXIS = {
    "q": 2,
    "k": 2,
    "v": 2,
    "o": 3,
    "lse": 2,
    "do": 3,
    "dq": 2,
    "dk": 2,
    "dv": 2,
}  # (1, P, H, N, DH) / (1, P, N, H, DH) / (1, P, H, N)
DIMS = {  # hidden, mlp, layers, heads (dense heads = heads - heads // 2)
    "small": (768, 3072, 6, 8),
    "large": (1280, 5120, 12, 16),
}


def _pad12(x, ax):
    sh = list(x.shape)
    sh[ax] = 12
    z = torch.zeros(sh, dtype=x.dtype, device=x.device)
    z.narrow(ax, 0, int(x.shape[ax])).copy_(x)
    return z


def _batch(n, seed, dev):
    """One periodic box of ``n`` atoms packed for the release runtime (the dense head group live)."""
    from nvalchemi_models.models.chi._serving.granule import pack_rows
    from tests.models.chi._systems import builder_args, make_system, pack_systems

    args = builder_args(
        n_atoms=n, mode="crystal", structure="lattice", seed=seed, elements="1,6,7,8",
        n_padded=pack_rows(n), dataset_name="test_ds", dataset_id=0,
    )  # fmt: skip
    return pack_systems(make_system(args, dev), args.n_padded, dataset_name="test_ds").to(dev)


def main() -> int:
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as TL
    from nvalchemi_models.models.chi._serving.granule import pack_rows
    from tests.models.chi import _v3_builders as vb

    sizes = [int(x) for x in sys.argv[1].split(",")]
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    if TL.load("bwd") is None:
        print("PROBE " + json.dumps({"skip": TL.backend_error("bwd")}), flush=True)
        return 0
    real = TL.bwd
    names = list(inspect.signature(real).parameters)
    st = {"checked": False, "rows": []}
    recs = []

    def call(snap, pad):
        a = dict(snap)
        hd0 = int(a["q"].shape[2])
        # fresh outputs, never read before the kernel writes them (the padded ones at the 12-head shape)
        for k in OUTS:
            sh = list(a[k].shape)
            if pad and k in HEAD_AXIS:
                sh[HEAD_AXIS[k]] = 12
            a[k] = torch.full(sh, float("nan"), dtype=a[k].dtype, device=a[k].device)
        if pad:
            for k, ax in HEAD_AXIS.items():
                if k not in OUTS:
                    a[k] = _pad12(a[k], ax)
        real(**a)
        torch.cuda.synchronize()
        out = {k: a[k] for k in OUTS}
        if pad:
            out["pad_zero"] = all(
                bool((a[k].narrow(2, hd0, 12 - hd0) == 0).all()) for k in ("dq", "dk", "dv")
            )
            for k in ("dq", "dk", "dv"):
                out[k] = a[k].narrow(2, 0, hd0)
        return out

    def spy(*args, **kw):
        kw = {**dict(zip(names, args, strict=False)), **kw}
        st["rows"].append(int(kw["q"].shape[3]))
        if not st["checked"] and not torch.cuda.is_current_stream_capturing():
            st["checked"] = True
            torch.cuda.synchronize()
            # the inputs only: the outputs are not yet written at entry (cloning them reads uninitialised memory)
            snap = {
                k: (torch.empty_like(v) if k in OUTS else v.detach().clone())
                if torch.is_tensor(v)
                else v
                for k, v in kw.items()
            }
            direct, direct2, pad = call(snap, False), call(snap, False), call(snap, True)
            rec = {
                "N": int(kw["q"].shape[3]),
                "hd0": int(kw["q"].shape[2]),
                "views": not kw["q"].is_contiguous(),
                "outs": {},
            }
            rec["finite"] = all(
                bool(torch.isfinite(direct[k]).all()) and bool(torch.isfinite(pad[k]).all())
                for k in OUTS
            )
            rec["call_heads_bitwise"] = all(torch.equal(direct[k], direct2[k]) for k in OUTS)
            rec["pad_zero"] = pad["pad_zero"]
            for k in OUTS:
                x, p = direct[k].double(), pad[k].double()
                d = float((x - p).abs().max())
                rec["outs"][k] = {
                    "d": d,
                    "rms_rel": float(
                        (x - p).pow(2).mean().sqrt() / p.pow(2).mean().sqrt().clamp_min(1e-30)
                    ),
                    "rel": d / max(float(p.abs().max()), 1e-30),
                    "equal": bool(torch.equal(direct[k], pad[k])),
                }
            recs.append(rec)
        return real(**kw)

    TL.bwd = spy
    hid, mlp, layers, heads = DIMS[sys.argv[2] if len(sys.argv) > 2 else "small"]
    args = vb.builder_args(
        hidden=hid, intermediate=mlp, layers=layers, num_heads=heads, n_atoms=max(sizes), grad_force=True,
        mode="crystal", dense_heads="on", n_padded=pack_rows(max(sizes)),
    )  # fmt: skip
    args.init_params = True  # random weights, correctness only (the tests' opt-in)
    torch.manual_seed(0)
    model = vb.build_shipped_model(args).to(dev).eval()
    model.requires_grad_(False)
    rt = load_release(
        model=model, high_precision=True, device=dev, cuda_graph=False,
        dense_periodic="image_sum", periodic_route="tiles",
    )  # fmt: skip
    err = None
    path = None
    try:
        for i, n in enumerate(sizes):
            st["checked"] = False
            res = rt.predict(_batch(n, i, dev))
            torch.cuda.synchronize()
            path = res.path
            recs[-1]["n_atoms"] = n
            recs[-1]["forces_finite"] = bool(torch.isfinite(res.forces).all())
    except Exception as exc:  # noqa: BLE001 -- reported
        err = f"{type(exc).__name__}: {exc}"[:2000]
    print(
        "PROBE "
        + json.dumps({"path": path, "rows": sorted(set(st["rows"])), "calls": recs, "error": err}),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
