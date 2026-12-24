# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sm100 tiles forward at the model's own dense head count: ``periodic_presplit.py`` compiles HD in (4, 8, 12) and the release calls it
with the real heads (``fwd_takes_call_heads``) instead of zero-padding to 12. Random-weight models (small: 4 dense heads, large: 8, h12: 12)
on periodic boxes, both precision classes (high precision: the consumer's q / k / v views; default: the bf16-rounded hd0-head buffer), the
first forward call of each size replayed:

* the release passed hd0 forward heads (no 12-head operand buffer: views in the high-precision class);
* deterministic: two eager calls and two replays of a CUDA graph of the call bitwise equal;
* o / lse bitwise equal to the 12-head call at the SAME live-tile slice count (``NSPLIT``): each (layer, pack, head, row tile, slice)
  CTA reads only its head's q row and its head's K / V split images (unit -> (lp, h, block), the attention CTA's ``ibase`` / ``qrow``), so the
  per-head arithmetic and order are the 12-head call's, the pad heads (q = k = v = 0) store nothing (``h < hd0``), and the combine merges each
  (head, row) from its own partials;
* vs the 12-head call at ITS default slice count: bitwise where both pick the same ``_nsplit``, else within 2e-5 relative rms and 1e-4 of
  max |x| (fewer heads -> fewer CTAs -> more slices per row tile: the split partials of O and the row sum are an fp32 reassociation; a
  head-index error is O(1)).

Rows (128-padded) 128 / 1024 / 2048 / 4096: the one sm100 engine (presplit) with its two entry-prefetch variants (``ent_pf, ent_b`` =
(1, 1) at N = 2048, else (8, 4)) and both epilogues (nsplit 1: in-kernel; nsplit > 1: the combine kernel; at 148 SMs ``_nsplit`` gives
128: 2 / 2 / 2, 1024: 4 / 2 / 1, 2048: 2 / 1 / 2, 4096: 1 / 1 / 1 for 4 / 8 / 12 heads)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[6]
ATOMS = (100, 1000, 2000, 4000)  # -> 128 / 1024 / 2048 / 4096 padded rows


def _cc() -> int:
    return torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0


@pytest.mark.skipif(
    _cc() != 10,
    reason="the tiles forward runs the real head count on sm100 only (the sm90 / sm80 forwards run 12)",
)
@pytest.mark.parametrize("cls", ["high_precision", "default"])
@pytest.mark.parametrize(("dims", "hd0"), [("small", 4), ("large", 8), ("h12", 12)])
def test_tiles_fwd_call_heads(dims, hd0, cls):
    p = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "tests.models.chi.backends.cute.periodic_dense._tiles_fwd_call_heads_probe",
            ",".join(map(str, ATOMS)),
            dims,
            cls,
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("PROBE ")]
    assert lines, f"rc={p.returncode}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    rec = json.loads(lines[-1][6:])
    if "skip" in rec:
        pytest.skip(f"tiles fwd bundle did not load: {rec['skip']}")
    assert rec["error"] is None, rec
    assert rec["path"] == "periodic_dense", rec
    by_n = {c["N"]: c for c in rec["calls"]}
    assert set(by_n) == {128, 1024, 2048, 4096}, rec
    bad = []
    for n, c in sorted(by_n.items()):
        assert c["hd_fwd"] == c["hd0"] == hd0, (
            c
        )  # the release called the forward at the real head count
        # high precision: the consumer's views; default: the bf16-rounded hd0-head buffer
        assert c["q_contig"] == (cls == "default"), c
        assert (
            c["finite"] and c["energy_finite"] and c["call_heads_bitwise"] and c["graph_bitwise"]
        ), c
        for nm, o in c["outs"].items():
            print(
                f"HEADS {dims} {cls} N={n} nsplit={c['nsplit']}/{c['nsplit_pad']} {nm} same_ns={o['pad_same_nsplit_equal']} "
                f"default={o['pad_default_equal']} d={o['d']:.3e} rms_rel={o['rms_rel']:.3e}"
            )
            ok = o["pad_same_nsplit_equal"] and (
                o["pad_default_equal"]
                if c["nsplit"] == c["nsplit_pad"]
                else (o["rms_rel"] <= 2e-5 and o["rel"] <= 1e-4)
            )
            if not ok:
                bad.append((n, nm, c["nsplit"], c["nsplit_pad"], o))
    assert not bad, bad
