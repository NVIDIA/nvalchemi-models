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
"""A ``linear_gemm_impl: bf16w`` model's canonical call runs its decoder linears on the emulate arithmetic (exact bf16 products, fp32
accumulation) on CPU and on CUDA alike: the emulate GEMM runs, no module of the kernel packages is imported, and on CUDA the profiler
sees no CuTe kernel. Each device runs in a fresh process, so no earlier test's imports matter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("nvalchemi_models.registry")  # the HOST package (see test_native_model)

_KERNEL_PACKAGES = (
    "nvalchemi_models.models.chi._kernels",
    "nvalchemi_models.models.chi._backends",
)
_CUTE_PREFIX = "kernel_cutlass_"  # the CuTe DSL kernels' names in the profiler's CUDA kernel list


def _inputs(device: str) -> dict[str, torch.Tensor]:
    """Six water molecules in one non-periodic system."""
    g = torch.Generator().manual_seed(0)
    centres = torch.rand(6, 3, generator=g) * 6.0
    offsets = torch.tensor([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    pos = (centres[:, None, :] + offsets[None]).reshape(-1, 3)
    n = pos.shape[0]
    out = {
        "atomic_numbers": torch.tensor([8, 1, 1] * 6, dtype=torch.int32),
        "positions": pos.float(),
        "batch_idx": torch.zeros(n, dtype=torch.int32),
        "batch_ptr": torch.tensor([0, n], dtype=torch.int32),
        "cell": torch.zeros(1, 3, 3),
        "pbc": torch.zeros(1, 3, dtype=torch.bool),
        "charge": torch.zeros(1, dtype=torch.int32),
        "spin": torch.zeros(1, dtype=torch.int32),
    }
    return {k: v.to(device) for k, v in out.items()}


def _scenario(device: str) -> dict:
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi._layers.linear import layer_linear as bl
    from nvalchemi_models.models.chi.checkpoint import ChiServing
    from tests._support.families.chi import _config

    calls: list[str] = []
    emulate = bl._emulate_mm

    def spy(a, wb_t, terms):
        calls.append(a.device.type)
        return emulate(a, wb_t, terms)

    bl._emulate_mm = spy
    torch.manual_seed(0)
    model = ChiModel(
        _config(),
        serving=ChiServing(high_precision=True, linear_gemm_impl="bf16w"),
        device=device,
    ).eval()
    inputs = _inputs(device)
    out = model(inputs)
    wrapped = sum(1 for m in model.modules() if isinstance(m, bl.Bf16wLayerLinear))
    cute: list[str] = []
    if device == "cuda":
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            model(inputs)
            torch.cuda.synchronize()
        cute = sorted(
            {
                e.name
                for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
                and e.name.startswith(_CUTE_PREFIX)
            }
        )
    return {
        "emulate_devices": sorted(set(calls)),
        "emulate_calls": len(calls),
        "bf16w_linears": wrapped,
        "finite": bool(torch.isfinite(out["energy"]).all() and torch.isfinite(out["forces"]).all()),
        "kernel_modules": sorted(m for m in sys.modules if m.startswith(_KERNEL_PACKAGES)),
        "cute": cute,
    }


def _scenario_main(device: str) -> None:
    print("SCENARIO " + json.dumps(_scenario(device)), flush=True)  # noqa: T201


def _run(device: str) -> dict:
    code = "import sys; from tests.models.chi.model.layers.test_bf16w_canonical_emulate import _scenario_main; _scenario_main(sys.argv[1])"
    run = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, device],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parents[5],
    )
    assert run.returncode == 0, run.stderr[-3000:]
    line = next(x for x in run.stdout.splitlines() if x.startswith("SCENARIO "))
    return json.loads(line[len("SCENARIO ") :])


def _check(device: str, got: dict) -> None:
    assert got["bf16w_linears"] > 0, (
        "the model built no bf16w decoder linear: the check would be vacuous"
    )
    assert got["emulate_calls"] > 0 and got["emulate_devices"] == [device], got
    assert got["finite"], got
    assert got["kernel_modules"] == [], (
        f"the canonical call imported kernel modules {got['kernel_modules']}"
    )
    assert got["cute"] == [], f"the canonical call launched CuTe kernels {got['cute']}"


def test_canonical_bf16w_linears_run_the_emulate_arithmetic_on_cpu():
    _check("cpu", _run("cpu"))


def test_canonical_bf16w_linears_run_the_emulate_arithmetic_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    _check("cuda", _run("cuda"))
