# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guard of the sm90 three_term forward ring depth: the TMA ring is EVEN whenever the two consumer warpgroups interleave k blocks (kmode)."""

from __future__ import annotations

import ast
import types
from pathlib import Path

import pytest

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT
from nvalchemi_models.models.chi._kernels._loading import import_bundle

BUNDLE = KERNELS_ROOT / "sm90/layer_gemm_forward_high_precision"
# every statement that assigns ``self.stages`` in the sm90 forward modules (kmode ring depths are even; the rest are the non-interleaved 4-stage ring or a constructor argument)
ALLOWED = {
    "self.stages = _ring_stages(kmode, splits, tn)",
    "self.stages = min(6, (200 - rbuf_kb) // 32) // 2 * 2 if kmode else 4",
    "self.stages = min(6, (222 - rbuf_kb) // stage_kb) // 2 * 2",
    "self.stages = min(6, (200 - rbuf_kb) // stage_kb) // 2 * 2 if kmode else 4",
    "self.stages = 6 if kmode else 4",
    "self.stages = stages",
}  # fmt: skip


def stage_violations(root: Path = BUNDLE) -> list[str]:
    bad = []
    for f in sorted(root.glob("*.py")):
        bad.extend(
            f"{f.name}: {ast.unparse(n)[:120]}"
            for n in ast.walk(ast.parse(f.read_text()))
            if (
                isinstance(n, ast.Assign)
                and any(ast.unparse(t) == "self.stages" for t in n.targets)
                and ast.unparse(n) not in ALLOWED
            )
        )
    return bad


def test_every_kmode_ring_depth_is_even():
    assert stage_violations() == [], (
        "an odd or unknown ring depth for an interleaved-consumption kernel"
    )


def test_static_rule_catches_an_odd_depth(tmp_path):
    (tmp_path / "m.py").write_text(
        "class K:\n    def __init__(self, kmode, rbuf_kb):\n        self.stages = min(6, (200 - rbuf_kb) // 32) if kmode else 4\n"
    )
    assert len(stage_violations(tmp_path)) == 1


@pytest.fixture(scope="module")
def planner():
    pytest.importorskip("cutlass")
    torch = pytest.importorskip("torch")
    if (
        not torch.cuda.is_available()
    ):  # the module reads the SM count of the current device at import
        props = types.SimpleNamespace(multi_processor_count=132)
        orig = (torch.cuda.get_device_properties, torch.cuda.current_device)
        torch.cuda.get_device_properties, torch.cuda.current_device = (
            (lambda *_: props),
            (lambda: 0),
        )
    try:
        mod = import_bundle(
            BUNDLE
        )  # the product's loader (entry.py, siblings isolated); an import error FAILS the test
    finally:
        if not torch.cuda.is_available():
            torch.cuda.get_device_properties, torch.cuda.current_device = orig
    return mod


@pytest.mark.parametrize("splits", range(1, 9))
@pytest.mark.parametrize("tn", (64, 128))
def test_ring_stages_is_even_and_fits(planner, splits, tn):
    s = planner._ring_stages(True, splits, tn)
    nqi = (4 + splits - 1) // splits if splits > 1 else 0
    rbuf_kb = splits * nqi * (tn // 2) * 32 * 4 // 1024 if splits > 1 else 0
    assert s >= 2 and s % 2 == 0, (splits, tn, s)
    assert s * 32 + rbuf_kb <= 200, (splits, tn, s, rbuf_kb)
    assert planner._ring_stages(False, splits, tn) == 4


# (hidden, intermediate) of the four release models (small / mid / large / teacher)
MODEL_DIMS = {
    "small": (768, 1536),
    "mid": (1024, 2048),
    "large": (1280, 2560),
    "teacher": (2048, 4096),
}
ROWS = (1, 32, 64, 128, 192, 256, 512, 1024, 2048)


@pytest.mark.parametrize("model", sorted(MODEL_DIMS))
def test_every_planned_shape_has_an_even_fitting_ring(planner, model):
    d, i = MODEL_DIMS[model]
    ks = {d, 2 * d, 4 * d, 8 * d, i, 2 * i, 4 * i}
    ns = {d, 2 * d, 3 * d, 4 * d, i, 2 * i, 3 * i, 4 * i}
    epis = sorted(
        v for n, v in vars(planner).items() if n.startswith("EPI_") and isinstance(v, int)
    )
    shapes = [
        (64, 4096, 1024),
        (64, 3072, 2048),
        (128, 3072, 768),
        (256, 1024, 768),
    ]  # the hand-tuned shapes of the planner and the teacher down projection
    shapes += [
        (m, k, n)
        for m in ROWS
        for k in sorted(ks)
        for n in sorted(ns)
        if k % 64 == 0 and n % 128 == 0
    ]
    n_split = 0
    for e in epis:
        for m, k, n in shapes:
            for k2 in (None, 96, 288):
                _nk1, _nk2, kmode, tn, _bn, _tiles, _kper, splits = planner._plan(e, m, k, n, k2)
                assert splits <= planner.MAX_SPLITS
                if kmode:
                    s = planner._ring_stages(kmode, splits, tn)
                    assert s % 2 == 0 and s >= 2, (e, m, k, n, k2, splits, tn, s)
                n_split += splits > 1
    assert n_split > 0, "the planner never plans a split-K cluster: the sweep checks nothing"
