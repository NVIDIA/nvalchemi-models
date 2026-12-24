# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The kernel bundles' module-level workspaces stay bounded across atom counts with a captured graph held, and are given back at reset."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.models.chi.backends.cute.periodic_dense.test_periodic_tiles_route import EXPORT

SIDES = (
    6,
    8,
    10,
    12,
    9,
    7,
)  # 216 .. 1,728 atoms, up and back down


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("graph", [True, False], ids=["graph", "eager"])
@pytest.mark.parametrize("cls", ["high_precision", "default"])
def test_bundle_workspaces_bounded_and_released(cls, graph):
    if not EXPORT.is_file():
        pytest.skip(f"no v3 export at {EXPORT} (set CHI_TEST_V3_EXPORT)")
    repo = Path(__file__).resolve().parents[6]
    # every arch: tiles where it is the asked route (Blackwell),
    # the release's own pick elsewhere
    route = "tiles" if torch.cuda.get_device_capability()[0] == 10 else "auto"
    env = dict(os.environ, CHI_PROBE_ROUTE=route)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo / "src"), str(repo), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    p = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "tests.models.chi.backends.cute.periodic_dense._bundle_ws_probe", cls, "1" if graph else "0", *map(str, SIDES)],
        cwd=repo, env=env, capture_output=True, text=True, timeout=1800,
    )  # fmt: skip
    assert p.returncode == 0 and "PROBE ok" in p.stdout, (
        f"rc={p.returncode}\n{p.stdout[-4000:]}\n{p.stderr[-3000:]}"
    )
