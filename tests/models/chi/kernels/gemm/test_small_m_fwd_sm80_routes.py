# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``small_m_gemm_fwd/kernel/sm80``: the shipped models' calls route without a refusal, and shapes outside the shipped routes raise the typed ``BundleUnsupported``."""

import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest

PROBE = Path(__file__).resolve().parent / "sm80_small_m_route_probe.py"
# (D, F, live heads, dmom width k2) of the shipped models: the small, mid and large students and the teacher
MODELS = {
    "small": (768, 3072, 8, 96),
    "mid": (1024, 4096, 8, 96),
    "large": (1280, 5120, 16, 192),
    "teacher": (2048, 8192, 24, 288),
}
GATE_W = {768: 512, 1024: 512, 1280: 1024, 2048: 1536}
MS = (16, 64, 128, 192, 384, 512, 1024, 1536, 2624, 4096, 8192, 32768, 131072)


def _probe(nsm, cases, tmp_path):
    f = tmp_path / f"cases_{nsm}.json"
    f.write_text(json.dumps(cases))
    out = subprocess.run(  # noqa: S603  test runs a fixed argv
        [sys.executable, "-I", str(PROBE), str(nsm), str(f)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    rows = [json.loads(line) for line in out.stdout.splitlines()]
    assert len(rows) == len(cases), out.stderr[-2000:]
    return rows


def _shipped_cases():
    cases = []
    for (d, f, hq, k2), m in itertools.product(MODELS.values(), MS):
        for live in (True, False):
            h = hq if live else hq // 2
            n = 3 * h * 128 + GATE_W[d]
            for scatter, save, pro in itertools.product((False, True), (False, True), (0, 2)):
                if not (scatter and h > 16):
                    cases.append(["qkv", m, d, n, h, scatter, save, pro])
            cases.append(["odv", m, h * 128, d, k2])
        for save, pro in itertools.product((False, True), (0, 2)):
            cases.append(["gu", m, d, 2 * f, save, pro])
        cases.append(["down", m, f, d])
    return cases


@pytest.mark.parametrize("nsm", [108, 56])
def test_shipped_calls_route_without_refusal(nsm, tmp_path):
    cases = _shipped_cases()
    for case, r in zip(cases, _probe(nsm, cases, tmp_path)):
        assert "hosts" in r and r["hosts"], (case, r)


def test_routes_outside_the_shipped_shapes_refuse_typed(tmp_path):
    # negative controls:
    cases = [
        ["odv", 384, 512, 128, 96],
        ["odv", 768, 2048, 128, 192],
    ]  # N <= 512: the whole-tail prefetch kernel
    rows = _probe(108, cases, tmp_path)
    assert rows == [{"refused": "small_m_fwd_sm80_odv_narrow_n"}] * 2, rows
    # N <= 512 at M >= 384 (no shipped cell) refuses typed
    rows = _probe(108, [["odv", 896, 512, 512, 96]], tmp_path)
    assert rows == [{"refused": "small_m_fwd_sm80_odv_narrow_n"}], rows
    # the mid down rows at 56 SMs: n = 1024 takes the n <= 768 rows of down_dispatch._route, M > 1536 with n % 256 == 0 -> down_large_m
    # (no refusal)
    rows = _probe(56, [["down", 2320, 4096, 1024], ["down", 3664, 4096, 1024]], tmp_path)
    assert all(r.get("hosts") and "down_large_m.LargeGemm" in r["hosts"] for r in rows), rows


def test_three_term_bwd_strided_outputs_refuse_typed(tmp_path):
    # small_m_gemm_three_term_bwd/kernel/sm80 main._gemm: contiguous outputs keep their routes; a split-K GEMM into a row-strided
    # output and an unaligned strided output refuse typed
    shapes = ((64, 3072, 768), (16, 8192, 2048), (128, 16384, 2048), (256, 4096, 1024))
    cases = [["bwd_gemm", m, kr, n0, pad] for m, kr, n0 in shapes for pad in (0, 32, 8)]
    f = tmp_path / "bwd.json"
    f.write_text(json.dumps(cases))
    out = subprocess.run(  # noqa: S603  test runs a fixed argv
        [sys.executable, "-I", str(PROBE), "108", str(f), "layer_gemm_backward_high_precision"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    rows = [json.loads(line) for line in out.stdout.splitlines()]
    for (_, m, kr, n0, pad), r in zip(cases, rows):
        if pad == 0:
            assert r.get("hosts") and "entry._X3Gemm" in r["hosts"], (m, kr, n0, r)
        elif pad == 8 or (m, kr, n0) == (
            128,
            16384,
            2048,
        ):  # unaligned rows / the stream-K shape: no direct-row route
            assert r == {"refused": "small_m_three_term_bwd_sm80_strided_copy"}, (m, kr, n0, pad, r)
        else:
            assert r == {"refused": "small_m_three_term_bwd_sm80_strided_splitk"}, (
                m,
                kr,
                n0,
                pad,
                r,
            )
