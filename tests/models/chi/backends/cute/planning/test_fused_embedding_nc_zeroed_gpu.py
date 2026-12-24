# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""kernel (sm100) hybrid plans: embedding_node_linear's A-tile padding rows [m, tb) of ``nc`` are never written by a call, so each (m, tb) shape takes its own nc, zeroed ONCE at allocation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.models.chi._arch import requires_arch

REPO = Path(__file__).resolve().parents[6]
# CHI_TEST_V3_EXPORT: a native gradient checkpoint FILE (``ChiModel.from_checkpoint``); unset: the tests skip.
EXPORT = Path(
    os.path.expandvars(
        os.environ.get("CHI_TEST_V3_EXPORT") or "/nonexistent/CHI_TEST_V3_EXPORT-unset"
    )
)
DS = 22  # the OMol slot (molecules) of the native checkpoint's sorted dataset list
BIG, SMALL = (
    300,
    64,
)  # 300: off the nc_zero path (shared row arena); 64: m 64 / tb 128, the release's nc_zero shape
FRESH_REPEATS = 6
SM100 = requires_arch(
    "sm100",
    reason="kernel is the sm100 FUSED_EMBEDDING forward",
    available=torch.cuda.is_available(),
)


def _run(graph: bool, calls: int, *sizes: int) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "src"), str(REPO), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    p = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "tests.models.chi.backends.cute.planning._fused_embedding_nc_probe", str(EXPORT), str(DS), "1" if graph else "0", str(calls),
         *map(str, sizes)],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=1200,
    )  # fmt: skip
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("NCP ")]
    assert p.returncode == 0 and lines, f"rc={p.returncode}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    return json.loads(lines[-1][4:])


@SM100
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
def test_nc_zero_shape_after_a_larger_call(graph):
    """FUSED_EMBEDDING forward outputs + energy bitwise a fresh process (the unit test; forces: the GPU leg's floor check below)."""
    if not EXPORT.is_file():
        pytest.skip(f"no native checkpoint at {EXPORT} (set CHI_TEST_V3_EXPORT)")
    seq = _run(
        graph, 3 if graph else 1, BIG, SMALL
    )  # graph: the big structure is captured (2nd call) and replayed first
    fresh = _run(graph, 1, SMALL)
    assert [SMALL, 128] in seq["nc0_m_tb"], (
        f"{SMALL} atoms did not take the nc_zero path (nc0 keys {seq['nc0_m_tb']})"
    )
    a, b = seq["sizes"][str(SMALL)], fresh["sizes"][str(SMALL)]
    assert a["finite"] and b["finite"]
    # the forward is deterministic and is where nc is read: the FUSED_EMBEDDING forward's own outputs (reading the padding rows) and the energy bitwise
    assert a["fused_embedding"] and a["fused_embedding"] == b["fused_embedding"], (
        a["fused_embedding"],
        b["fused_embedding"],
    )
    assert a["E"] == b["E"]


@SM100
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph"])
def test_nc_zero_forces_within_the_fresh_noise(graph):
    """The GPU leg's force floor check: the backward is not repeatable on equal inputs, so the forces after the big
    call are held to 2 x the pooled max of |F_i - F_j| over FRESH_REPEATS fresh processes of the same tree. Molecules: no stress."""
    if os.environ.get("CHI_NC_F_FLOOR") != "1":
        pytest.skip(
            "the force floor check runs in the GPU leg (CHI_NC_F_FLOOR=1): 1 + FRESH_REPEATS processes"
        )
    if not EXPORT.is_file():
        pytest.skip(f"no native checkpoint at {EXPORT} (set CHI_TEST_V3_EXPORT)")
    k = str(SMALL)
    seq = np.asarray(_run(graph, 3 if graph else 1, BIG, SMALL)["sizes"][k]["Fv"])
    fresh = [np.asarray(_run(graph, 1, SMALL)["sizes"][k]["Fv"]) for _ in range(FRESH_REPEATS)]
    noise = max(float(np.abs(x - y).max()) for i, x in enumerate(fresh) for y in fresh[i + 1 :])
    d_seq = max(float(np.abs(seq - x).max()) for x in fresh)
    print(
        f"NCF graph={graph} dF_seq_vs_fresh={d_seq:.3e} dF_fresh_pooled_max={noise:.3e} repeats={FRESH_REPEATS}"
    )
    assert d_seq <= 2 * noise if noise > 0 else d_seq == 0, (d_seq, noise)
