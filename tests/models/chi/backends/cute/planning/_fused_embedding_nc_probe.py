# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Subprocess body of ``test_fused_embedding_nc_zeroed_gpu.py``: molecules of the given atom counts in order through ONE release runtime (a gradient student, default-class), ``calls`` calls each; prints one ``NCP {json}`` line: per size the sha256 of the last call's energy / forces bytes, the forces themselves, the sha256 of the FUSED_EMBEDDING forward's outputs (x0 / xn0 / node_pre / h_pre / p2_pre: read nc's padding rows) at the size's last eager (non-capturing) call, and the keys of kernel's ``_NC0`` (the hybrid plans' zeroed-once nc buffers) after the sweep."""

from __future__ import annotations

import hashlib
import json
import math
import sys

import numpy as np
import torch


def _potential(path, dev):
    """The network of the native checkpoint at ``path`` (``ChiModel.from_checkpoint``): the model ``load_release`` serves."""
    from nvalchemi_models.models.chi import ChiModel

    return ChiModel.from_checkpoint(str(path), device=dev).potential


def _molecule(n: int, a: float = 1.6, seed: int = 0):
    k = math.ceil(n ** (1 / 3))
    g = np.random.default_rng(seed)
    ix = np.stack(np.meshgrid(*(np.arange(k),) * 3, indexing="ij"), -1).reshape(-1, 3)[:n]
    pos = (ix + 0.5) * a + 0.15 * a * (g.random((n, 3)) - 0.5)
    return g.choice((1, 6, 7, 8), size=n), pos


def main() -> None:
    export, ds, graph, calls, sizes = (
        sys.argv[1],
        int(sys.argv[2]),
        sys.argv[3] == "1",
        int(sys.argv[4]),
        [int(x) for x in sys.argv[5:]],
    )
    from nvalchemi_models.models.chi._backends.cute import load_release
    from nvalchemi_models.models.chi._backends.cute.embedding import fused as FUSED_EMBEDDING
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import bundle_module_dicts
    from nvalchemi_models.models.chi._serving.granule import pack_rows
    from tests.models.chi._batches import system_data
    from tests.models.chi._systems import pack_systems

    dev = torch.device("cuda")
    rt = load_release(_potential(export, dev), False, dev, cuda_graph=graph)
    mod = FUSED_EMBEDDING.bundle_module(FUSED_EMBEDDING.FWD_BUNDLE)
    run0, e2out = mod.run, {}

    def run(
        *a, **kw
    ):  # the FUSED_EMBEDDING forward's outputs after an eager call: bitwise across processes (the forward is deterministic)
        r = run0(*a, **kw)
        if not torch.cuda.is_current_stream_capturing():
            args = dict(zip(FUSED_EMBEDDING.FUSED_EMBEDDING_FWD_ARGS, a, strict=False))
            torch.cuda.synchronize()
            for k in ("x0", "xn0_default", "xn0_hp", "node_pre", "h_pre", "p2_pre"):
                t = args.get(k)
                if torch.is_tensor(t):
                    e2out[k] = hashlib.sha256(
                        t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                    ).hexdigest()
        return r

    mod.run = run
    names = sorted(set(rt.model.config.dataset_list))
    rec = {}
    for n in sizes:
        e2out.clear()
        z, pos = _molecule(n)
        data = system_data(
            positions=torch.tensor(pos, dtype=torch.float32, device=dev), atomic_numbers=torch.tensor(z, device=dev),
            cell=torch.eye(3, device=dev).reshape(1, 3, 3) * 100.0, pbc=torch.zeros(1, 3, dtype=torch.bool, device=dev),
            charge=torch.zeros(1, 1, device=dev), spin=torch.ones(1, 1, device=dev), energy=torch.zeros(1, 1, device=dev),
            forces=torch.zeros(n, 3, device=dev),
            dataset_id=torch.full((1, 1), ds, dtype=torch.long, device=dev),
        )  # fmt: skip
        b = pack_systems(
            data, pack_rows(n), dataset_name=names[ds]
        )  # the release row granule (64, or 128 k)
        for _ in range(calls):
            out = rt.predict(b, structure_key=n)
            torch.cuda.synchronize()
        e = (out["energy"] if isinstance(out, dict) else out.energy).detach().double().cpu().numpy()
        f = (
            (out["forces"] if isinstance(out, dict) else out.forces)
            .detach()
            .double()
            .cpu()
            .numpy()
            .reshape(-1, 3)[:n]
        )
        rec[str(n)] = {
            "E": hashlib.sha256(e.tobytes()).hexdigest(),
            "F": hashlib.sha256(np.ascontiguousarray(f).tobytes()).hexdigest(),
            "finite": bool(np.isfinite(e).all() and np.isfinite(f).all()),
            "fused_embedding": dict(e2out),
            "Fv": f.reshape(
                -1
            ).tolist(),  # the forces themselves (the test measures run-to-run noise: F is not bitwise across processes)
        }
    nc0 = []
    for d in bundle_module_dicts():
        if str(d.get("__file__", "")).endswith("kernel.py") and isinstance(d.get("_NC0"), dict):
            nc0 += [[k[1], k[2]] for k in d["_NC0"]]
    print(
        "NCP " + json.dumps({"sizes": rec, "nc0_m_tb": nc0, "gpu": torch.cuda.get_device_name()}),
        flush=True,
    )


if __name__ == "__main__":
    main()
