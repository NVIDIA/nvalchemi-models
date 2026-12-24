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

"""Soft radial-gate clamp on the list-attention kernels, first and second derivatives (the registered double-backward kernels): kernel vs torch reference (B300 / GB300, H100, A100)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.training.double_backward import (
    LIST_ATTENTION_DOUBLE_BACKWARD,
)

PROBE = (
    Path(__file__).resolve().parents[1] / "backends" / "cute" / "attention" / "_soft_clamp_probe.py"
)  # shipped with the tests


def _ok(line: str) -> bool:
    # every served arch: the bf16 and six_term list bundles ship kernel/sm100, sm90 and sm80 sources (all soft-capable)
    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) not in (
        (10, 3),
        (10, 0),
        (9, 0),
        (8, 0),
    ):
        return False
    from nvalchemi_models.models.chi._backends.cute.attention import list_attention as lfa
    from nvalchemi_models.models.chi._kernels._operations import cute_usable, kernel_usable
    from nvalchemi_models.models.chi._layers.attention import gate_clamp

    names = (
        (lfa.LIST_ATTN_FWD_SIX_TERM_REACH_BUNDLE, lfa.LIST_ATTN_BWD_SIX_TERM_REACH_BUNDLE)
        if line == "six_term"
        else ("list_attention_forward", lfa.LIST_ATTN_BWD_BUNDLE, LIST_ATTENTION_DOUBLE_BACKWARD)
    )
    return (
        cute_usable()
        and all(kernel_usable(n, torch.device("cuda")) for n in names)
        and all(gate_clamp.bundle_supports_soft(n) for n in names)
    )


def _run(line: str, out: Path) -> dict:
    r = subprocess.run(  # noqa: S603  fixed argv, no untrusted input
        [sys.executable, str(PROBE), "--line", line, "--out", str(out)],
        capture_output=True, text=True, timeout=3600, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return json.loads((out / "report.json").read_text())


FLOOR = {
    "bf16": 2e-2,
    "six_term": 1e-4,
}  # max |kernel - ref| / max |ref|: the lines' operand-precision floors


@pytest.mark.parametrize("line", ["bf16", "six_term"])
def test_kernel_matches_reference_under_the_soft_clamp(line, tmp_path):
    if not _ok(line):
        pytest.skip(
            f"needs the {line} list-attention CuTe bundles (soft-capable) on a B300 / GB300, H100 or A100"
        )
    # the soft errors are held against the lines' operand-precision floors
    soft = _run(line, tmp_path / "soft")
    for case, rec in soft["cases"].items():
        assert (
            rec["gate"]["above_cap"] > 0 and rec["gate"]["above_knee"] > rec["gate"]["above_cap"]
        ), (
            case,
            rec["gate"],
        )
        for k, e in rec["err"].items():
            assert e <= FLOOR[line], (line, case, k, e)
