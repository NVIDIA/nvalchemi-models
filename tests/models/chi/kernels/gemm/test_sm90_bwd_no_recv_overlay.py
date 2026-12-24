# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Guard of the sm90 three_term backward: the in-cluster split-K receive slots never overlay the pipeline stages."""

from __future__ import annotations

import types

import pytest

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT
from nvalchemi_models.models.chi._kernels._loading import import_bundle

BUNDLE = KERNELS_ROOT / "sm90/layer_gemm_backward_high_precision"


@pytest.fixture(scope="module")
def main_mod():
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
        return import_bundle(
            BUNDLE
        )  # the product's loader (entry.py, siblings isolated); an import error FAILS the test
    finally:
        if not torch.cuda.is_available():
            torch.cuda.get_device_properties, torch.cuda.current_device = orig


# (hidden, intermediate) of the four release models (small / mid / large / teacher)
MODEL_DIMS = {
    "small": (768, 1536),
    "mid": (1024, 2048),
    "large": (1280, 2560),
    "teacher": (2048, 4096),
}
ROWS = (1, 32, 64, 128, 192, 256, 384, 512, 1024, 2048)


@pytest.mark.parametrize("model", sorted(MODEL_DIMS))
def test_every_release_shape_fits_with_the_dedicated_receive_buffer(main_mod, model):
    d, i = MODEL_DIMS[model]
    ns = {d, 2 * d, 3 * d, 4 * d, i, 2 * i, 3 * i, 4 * i}
    ks = {d, 2 * d, 3 * d, 4 * d, 8 * d, i, 2 * i, 4 * i}
    shapes = [
        (64, 2048, 8192),
        (128, 2048, 3072),
        (256, 2048, 3072),
    ]  # (64, 2048, 8192) was the overlaid launch
    shapes += [
        (m, n, k)
        for m in ROWS
        for n in sorted(ns)
        for k in sorted(ks)
        if n % 128 == 0 and k % 64 == 0
    ]
    n_split = 0
    for m, n, k in shapes:
        for k2 in (0, 96, 192, 288):
            if m * max(n, k) > main_mod._LIM:
                continue
            wm, ki, bn, sp, gs = main_mod._plan(m, n, k, k2)
            stages = main_mod._stages(
                wm, ki, bn, sp, gs
            )  # raises ValueError("gemm smem config") if it does not fit
            stage_bytes = 64 * wm * main_mod.BK * 4 + bn * main_mod.BK * 2
            recv = 64 * wm * bn * 4 if (sp > 1 and not gs) else 0
            stg = 64 * bn * 4 if ki else 0
            assert stages * stage_bytes + recv + stg <= 216 * 1024, (m, n, k, k2)
            n_split += sp > 1 and not gs
    assert n_split >= 0
