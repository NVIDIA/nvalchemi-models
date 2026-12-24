# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Subprocess body of ``test_tiles_fwd_call_heads.py``: a random-weight model (small: 4 dense heads, large: 8, h12: 12) on periodic boxes
through the release tiles route in one precision class (``high_precision`` / ``default``). On sm100 the release calls the forward at the model's
own dense head count (``fwd_takes_call_heads``); the first ``tiles.fwd`` call of each size is replayed (its inputs are not written between the
replays: same stream, synchronous) into fresh NaN outputs:

* at the real head count twice, and once through a CUDA graph (captured after the eager calls, replayed twice);
* zero-padded to 12 heads (q / k / v copied into a zeroed 12-head buffer, ``o`` / ``lse`` the real-head slice) with the 12-head state at the
  real-head call's live-tile slice count (``NSPLIT`` setup axis: the same per-head arithmetic) and at its own default slice count.

Prints ``PROBE <json>``.

    python -m tests.models.chi.backends.cute.periodic_dense._tiles_fwd_call_heads_probe 100,1000,2000,4000 small high_precision
"""

from __future__ import annotations

import inspect
import json
import sys

import torch

DIMS = {  # hidden, mlp, layers, heads (dense heads = heads - heads // 2)
    "small": (768, 3072, 6, 8),
    "large": (1280, 5120, 12, 16),
    "h12": (768, 3072, 2, 24),
}


def _fresh(t):
    """A NaN tensor with ``t``'s shape AND strides (the kernel writes through the caller's strides)."""
    span = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True))
    return torch.full((span,), float("nan"), dtype=t.dtype, device=t.device).as_strided(
        t.shape, t.stride()
    )


def _pad12(x):
    z = torch.zeros((*x.shape[:2], 12, *x.shape[3:]), dtype=x.dtype, device=x.device)
    z[:, :, : x.shape[2]].copy_(x)
    return z


def _cmp(x, p):
    x, p = x.double(), p.double()
    d = float((x - p).abs().max())
    return {
        "d": d,
        "rel": d / max(float(p.abs().max()), 1e-30),
        "rms_rel": float((x - p).pow(2).mean().sqrt() / p.pow(2).mean().sqrt().clamp_min(1e-30)),
    }


def _batch(rt, n, seed, dev):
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
    dims = sys.argv[2] if len(sys.argv) > 2 else "small"
    cls = sys.argv[3] if len(sys.argv) > 3 else "high_precision"
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    if TL.load("fwd") is None:
        print("PROBE " + json.dumps({"skip": TL.backend_error("fwd")}), flush=True)
        return 0
    mod = TL.load("fwd")
    real = TL.fwd
    names = list(inspect.signature(real).parameters)
    st = {"checked": False, "rows": []}
    recs = []

    def setup12(n, tab, nsplit):
        ctx = {
            "axes": {"NL": 1, "P": 1, "N": n, "CAPT": tab.cap_t, "CAPE": tab.cap_e, "HD": 12, "LAY": 2},
            "device": str(dev), "inputs": {}, "input_values": {}, "outputs": {}, "setup_inputs": {},
        }  # fmt: skip
        if nsplit is not None:
            ctx["axes"]["NSPLIT"] = nsplit
        return mod.setup(ctx)["state"]

    def call(a, o, lse, **over):
        a = {**a, "o": o, "lse": lse, **over}
        real(**a)
        torch.cuda.synchronize()
        return o.clone(), lse.clone()

    def spy(*args, **kw):
        kw = {**dict(zip(names, args, strict=False)), **kw}
        q = kw["q"]
        st["rows"].append(int(q.shape[3]))
        if not st["checked"] and not torch.cuda.is_current_stream_capturing():
            st["checked"] = True
            torch.cuda.synchronize()
            n, hd0 = int(q.shape[3]), int(kw["o"].shape[3])
            ns = (
                kw["state"]["ws"]["nsplit"]
                if isinstance(kw["state"], dict) and "ws" in kw["state"]
                else None
            )
            rec = {
                "N": n, "hd_fwd": int(q.shape[2]), "hd0": hd0, "q_contig": bool(q.is_contiguous()),
                "q_dtype": str(q.dtype), "nsplit": ns, "outs": {},
            }  # fmt: skip
            o, lse = kw["o"], kw["lse"]
            direct = call(kw, _fresh(o), _fresh(lse))
            direct2 = call(kw, _fresh(o), _fresh(lse))
            # CUDA graph of the call (compiled and set up by the eager calls above: nothing allocates inside the capture)
            go, gl = _fresh(o), _fresh(lse)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                real(**{**kw, "o": go, "lse": gl})
            g.replay()
            torch.cuda.synchronize()
            gr1 = (go.clone(), gl.clone())
            go.fill_(float("nan"))
            gl.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            gr2 = (go.clone(), gl.clone())
            del g
            q12, k12, v12 = (_pad12(kw[x]) for x in ("q", "k", "v"))
            pad_m = call(
                kw, _fresh(o), _fresh(lse), q=q12, k=k12, v=v12, state=setup12(n, kw["tab"], ns)
            )
            st12 = setup12(n, kw["tab"], None)
            rec["nsplit_pad"] = (
                st12["ws"]["nsplit"] if isinstance(st12, dict) and "ws" in st12 else None
            )
            pad_d = call(kw, _fresh(o), _fresh(lse), q=q12, k=k12, v=v12, state=st12)
            rec["finite"] = all(bool(torch.isfinite(x).all()) for x in (*direct, *pad_m, *pad_d))
            rec["call_heads_bitwise"] = all(
                torch.equal(x, y) for x, y in zip(direct, direct2, strict=True)
            )
            rec["graph_bitwise"] = all(
                torch.equal(x, y) for x, y in zip(direct, gr1, strict=True)
            ) and all(torch.equal(x, y) for x, y in zip(direct, gr2, strict=True))
            for nm, i in (("o", 0), ("lse", 1)):
                rec["outs"][nm] = {
                    "pad_same_nsplit_equal": bool(torch.equal(direct[i], pad_m[i])),
                    "pad_default_equal": bool(torch.equal(direct[i], pad_d[i])),
                    **_cmp(direct[i], pad_d[i]),
                }
            recs.append(rec)
        return real(**kw)

    TL.fwd = spy
    hid, mlp, layers, heads = DIMS[dims]
    args = vb.builder_args(
        hidden=hid, intermediate=mlp, layers=layers, num_heads=heads, n_atoms=max(sizes), grad_force=True,
        mode="crystal", dense_heads="on", n_padded=pack_rows(max(sizes)),
    )  # fmt: skip
    args.init_params = True  # random weights, correctness only (the tests' opt-in)
    torch.manual_seed(0)
    model = vb.build_shipped_model(args).to(dev).eval()
    model.requires_grad_(False)
    rt = load_release(
        model=model, high_precision=cls == "high_precision", device=dev, cuda_graph=False,
        dense_periodic="image_sum", periodic_route="tiles",
    )  # fmt: skip
    err = None
    path = None
    try:
        for i, n in enumerate(sizes):
            st["checked"] = False
            res = rt.predict(_batch(rt, n, i, dev))
            torch.cuda.synchronize()
            path = res.path
            recs[-1]["n_atoms"] = n
            recs[-1]["energy_finite"] = bool(torch.isfinite(res.energy).all())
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
