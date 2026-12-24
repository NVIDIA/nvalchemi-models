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
"""The canonical call is plain torch on CUDA too: no CuTe bundle launches during a canonical call (the profiler sees no CuTe kernel), where the
optimized execution of the same model does launch some (the control, so the check is not vacuous), also when it was built before the
canonical model and prepared after it."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("nvalchemi_models.registry")  # the HOST package (see test_native_model)
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)

_CUTE_PREFIX = "kernel_cutlass_"  # the CuTe DSL kernels' names in the profiler's CUDA kernel list (torch / cuBLAS kernels never start so)


def _cute_names(fn) -> list[str]:
    """Run ``fn`` under the torch profiler and return the distinct CuTe kernel names it launched."""
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sorted(
        {
            e.name
            for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA and e.name.startswith(_CUTE_PREFIX)
        }
    )


def _release_model(gradient: bool):
    """A random-weight model at the shipped embedding dims and a release width (the optimized execution serves it), on CUDA."""
    from nvalchemi_models.models.chi._settings import ChiSettings
    from nvalchemi_models.models.chi.checkpoint import ChiServing
    from nvalchemi_models.models.chi.model import ChiModel
    from tests.models.chi._systems import builder_args
    from tests.models.chi._v3_builders import SHIPPED_EMBED_DIMS, base_cfg, heads_spec, v3_cfg

    args = builder_args(
        n_atoms=72,
        mode="molecule",
        grad_force=gradient,
        hidden=768,
        intermediate=3072,
        layers=2,
        num_heads=8,
    )
    cfg = {
        **base_cfg(),
        **v3_cfg(args),
        **SHIPPED_EMBED_DIMS,
        "direct_forces": not gradient,
        "heads": heads_spec(gradient),
    }
    torch.manual_seed(0)
    return ChiModel(
        ChiSettings(**cfg).construction, serving=ChiServing(high_precision=True), device="cuda"
    ).eval()


def _scenario(gradient: bool) -> dict[str, dict]:
    """Run in a FRESH process (``_scenario_main``), so no earlier test's loaded kernel modules or process switches matter. Steps: the optimized
    execution of a lone model (the control), the canonical call R, the optimized execution of a model K built before R and prepared after it,
    then R, K, R again. Each step reports the profiler's CuTe kernel names."""
    from nvalchemi_models.execution import prepare_execution
    from tests.models.chi.backends.cute.runtime.test_release_two_models_gpu import _water_cluster

    alone = prepare_execution(_release_model(gradient), mode="optimized")
    k_model = _release_model(gradient)  # built before the canonical model
    ref = _release_model(gradient)
    inputs = _water_cluster()
    out: dict[str, dict] = {}

    def step(name: str, fn) -> None:
        fn()  # warm: module loads / plans / first-call work stay out of the measured call
        out[name] = {"cute": _cute_names(fn)}

    step("control", lambda: alone(inputs))
    step("R1", lambda: ref(inputs))
    kern = prepare_execution(
        k_model, mode="optimized"
    )  # prepared AFTER the canonical model was built
    step("K1", lambda: kern(inputs))
    step("R2", lambda: ref(inputs))
    step("K2", lambda: kern(inputs))
    step("R3", lambda: ref(inputs))
    return out


def _scenario_main(gradient: str) -> None:
    import json

    print("SCENARIO " + json.dumps(_scenario(gradient == "1")), flush=True)  # noqa: T201


@pytest.mark.parametrize("gradient", [False, True])
def test_canonical_call_launches_no_cute_kernel_and_an_optimized_execution_keeps_its_kernels(
    gradient,
):
    """A fresh process (the result cannot depend on what an earlier test loaded): the canonical call launches no CuTe kernel (profiler
    ``kernel_cutlass_*`` names), the optimized execution of a lone model does launch them (a control that sees nothing is a failure, not a
    skip), and the optimized execution of a model built before the canonical one and prepared after it still launches them."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    from nvalchemi_models.models.chi._kernels._registry import supports_capability

    if not supports_capability(torch.cuda.get_device_capability()):
        pytest.skip("no native Chi backend for this GPU")
    code = "import sys; from tests.models.chi.kernels.loader.test_reference_plain_torch import _scenario_main; _scenario_main(sys.argv[1])"
    run = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, "1" if gradient else "0"],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parents[5],
    )
    assert run.returncode == 0, run.stderr[-3000:]
    line = next(x for x in run.stdout.splitlines() if x.startswith("SCENARIO "))
    steps = json.loads(line[len("SCENARIO ") :])
    assert steps["control"]["cute"], (
        "the optimized control launched no CuTe kernel: the detector sees nothing, so no claim can be made"
    )
    for name in ("R1", "R2", "R3"):
        assert steps[name]["cute"] == [], (
            f"{name}: the canonical call launched CuTe kernels {steps[name]['cute']}"
        )
    for name in ("K1", "K2"):
        assert steps[name]["cute"], f"{name}: the optimized execution launched no CuTe kernel"
