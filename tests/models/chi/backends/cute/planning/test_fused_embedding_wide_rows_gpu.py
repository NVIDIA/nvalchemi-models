# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The FUSED_EMBEDDING backward (default and wide-from-list) at one pack, 1024 < M <= 2048 rows (release padding sends 1,153-1,280-atom boxes to M = 1280)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[6]
# CHI_TEST_V3_EXPORT (a native gradient checkpoint FILE, ``ChiModel.from_checkpoint``) only: no site default, the
# tests ship. Unset: no file and the tests skip.
MODEL = Path(
    os.path.expandvars(
        os.environ.get("CHI_TEST_V3_EXPORT") or "/nonexistent/CHI_TEST_V3_EXPORT-unset"
    )
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (8, 9, 10),
    reason="FUSED_EMBEDDING backward bundle: Blackwell (sm_100 family), Hopper (sm_90) or Ampere (sm_80)",
)
@pytest.mark.skipif(
    not MODEL.is_file(),
    reason=f"no native checkpoint at {MODEL} (set CHI_TEST_V3_EXPORT)",
)
@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("sizes", ["1153,1280", "1408,2048"])
def test_bwd_one_pack_mid_rows_matches_the_oracle(sizes, plain):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "src"), str(REPO), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    cmd = [
        sys.executable,
        "-m",
        "tests.models.chi.backends.cute.planning._fused_embedding_wide_parity_probe",
        str(MODEL),
        sizes,
    ]
    cmd += ["--plain"] if plain else []
    r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)  # noqa: S603  fixed argv, no untrusted input
    recs = [json.loads(ln[6:]) for ln in r.stdout.splitlines() if ln.startswith("PROBE ")]
    assert len(recs) == len(sizes.split(",")), (r.returncode, r.stdout[-4000:], r.stderr[-4000:])
    for rec in recs:
        print("E2WIDE_BWD", json.dumps(rec))
        assert rec["pass"], rec
    assert r.returncode == 0, (r.stdout[-4000:], r.stderr[-4000:])
