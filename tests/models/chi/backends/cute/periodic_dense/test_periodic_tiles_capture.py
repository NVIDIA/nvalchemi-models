# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tiles route's captured step (``CapturedTableStep``, the zero-torch native body) gives the eager step's answer."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.models.chi.backends.cute.periodic_dense.test_periodic_tiles_route import EXPORT


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("cls", ["high_precision", "default"])
def test_tiles_capture_replays_match_eager(cls):
    if not EXPORT.is_file():
        pytest.skip(f"no v3 export at {EXPORT} (set CHI_TEST_V3_EXPORT)")
    from nvalchemi_models.models.chi._backends.cute.periodic_dense import tiles as pt

    if pt.load("tbwd") is None or pt.load("fwd") is None or pt.load("bwd") is None:
        pytest.skip(
            f"a v3 bundle did not load: {[pt.backend_error(w) for w in ('build', 'fwd', 'bwd', 'tbwd')]}"
        )
    repo = Path(__file__).resolve().parents[6]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo / "src"), str(repo), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    p = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "tests.models.chi.backends.cute.periodic_dense._tiles_capture_probe", cls],
        cwd=repo, env=env, capture_output=True, text=True, timeout=1800,
    )  # fmt: skip
    print(p.stdout[-4000:])
    assert p.returncode == 0 and "PROBE ok" in p.stdout, (
        f"rc={p.returncode}\n{p.stdout[-4000:]}\n{p.stderr[-3000:]}"
    )
