# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The high-precision tiles backward at the student's own dense head count on A100 and sm100: the release passes the real-head views to the
fp32 backward instead of zero-padding to 12 (``bwd_takes_call_heads``). A random-weight student (small: 4 dense heads, large: 8) on periodic
boxes, first call of each size replayed at the real head count (twice) vs zero-padded to 12.

A100 (``sm80/periodic_dense_attention_backward_high_precision``, HD from ``q.shape``), 384 / 1024 / 2048 rows:

* dq and the head-summed table cotangents (dlb / dent_t / dent_b) bitwise (per-row dQ kernel; fixed-order head sum);
* dk / dv within 2e-5 relative rms and 1e-4 of the largest |dk| / |dv| per element (A100 measured: rms 2.0e-6, max 5.2e-6 at 1024 rows; a
  head-index error is O(1)): the persistent column kernel slices the global live-chunk order over (pack, head, col tile, chunk) equally per
  CTA and sums a unit cut by a slice boundary as two fp32 partials; 12 heads move the boundaries (an fp32 reassociation, not a head index).

sm100 (``sm100/periodic_dense_attention_backward_high_precision``, HD a compile-time constant of each engine), 128 rows (small-N engine), 384 /
1024 (large-N engine, two head parts per score unit) and 2048 (large-N engine, one part):

* dq / dk / dv and dent_t / dent_b bitwise at every size: per-head kernels (zero pad heads never touch the real heads' P / dX workspaces)
  and the entry cotangents summed in head order from 0 (a pad head adds +0);
* dlb bitwise at 128 (small-N engine: head order from 0) and 2048 (large-N engine, one part: all heads in order in one CTA); at 384 / 1024
  the large-N engine sums two head parts (HD / 2 heads each) in part order while the 12-head call splits 6 + 6: an fp32 reassociation of a
  <= 8-term sum, held to the dk / dv bound above (a head-index error is O(1)).

Both: deterministic (two calls bitwise) and the padded call's pad-head gradients exactly 0."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[6]
SIZES = {  # compute capability major -> padded rows: atoms
    8: {384: 300, 1024: 1000, 2048: 2000},
    10: {128: 100, 384: 300, 1024: 1000, 2048: 2000},
}
LARGE_N_ONE_PART = 2048  # periodic_bwd_six_term_large_n run(): one head part at N >= 2048, else two
SMALL_N_MAX = 128  # dispatch.py: N <= 128 runs the small-N engine


def _cc() -> int:
    return torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0


def _bitwise(cc: int, n: int, name: str) -> bool:
    """Whether output ``name`` at ``n`` rows must equal the 12-head call bitwise (else the reassociation bound)."""
    if cc == 8:
        return name not in ("dk", "dv")
    if name != "dlb":
        return True
    return n <= SMALL_N_MAX or n >= LARGE_N_ONE_PART


@pytest.mark.skipif(
    _cc() not in SIZES,
    reason="the fp32 backward runs the real head count on sm80 / sm100 only (the sm90 backward hard-codes 12)",
)
@pytest.mark.parametrize(("dims", "hd0"), [("small", 4), ("large", 8)])
def test_a_student_runs_call_heads_fp32(dims, hd0):
    cc = _cc()
    sizes = SIZES[cc]
    p = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "tests.models.chi.backends.cute.periodic_dense._tiles_fp32_bwd_call_heads_probe",
            ",".join(str(a) for a in sizes.values()),
            dims,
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
        pytest.skip(f"fp32 tiles bwd bundle did not load: {rec['skip']}")
    assert rec["error"] is None, rec
    assert rec["path"] == "periodic_dense", rec
    by_n = {c["N"]: c for c in rec["calls"]}
    assert set(by_n) == set(sizes), rec
    bad = []
    for n, c in sorted(by_n.items()):
        assert c["hd0"] == hd0 and c["views"], (
            c
        )  # the release passed the real-head views (no 12-head buffers)
        assert c["finite"] and c["forces_finite"] and c["call_heads_bitwise"] and c["pad_zero"], c
        for nm, o in c["outs"].items():
            print(
                f"HEADS cc={cc} N={n} {nm} d={o['d']:.3e} rel={o['rel']:.3e} rms_rel={o['rms_rel']:.3e} equal={o['equal']}"
            )
            # fp32 partial-sum reassociation (A100 dk / dv: rms <= 2.0e-6, max <= 5.2e-6 of max |x|); a head-index error is O(1)
            ok = o["equal"] if _bitwise(cc, n, nm) else (o["rms_rel"] <= 2e-5 and o["rel"] <= 1e-4)
            if not ok:
                bad.append((n, nm, o))
    assert not bad, bad
