# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact shared capability declarations for FastF32 families."""

import subprocess
import sys

import pytest

from nvalchemi_models._kernels.fastf32 import registry
from nvalchemi_models._kernels.fastf32._backend_contract import GemmBackendSpec
from nvalchemi_models._kernels.fastf32.linear import _registry as linear
from nvalchemi_models._kernels.fastf32.linear._backend_contract import BackendSpec


def test_shared_linear_backends_use_named_exact_capabilities():
    assert getattr(registry, "SM80", None) == (8, 0)
    assert getattr(registry, "SM90", None) == (9, 0)
    assert registry.SM120 == (12, 0)
    assert linear.supported_capabilities() == (registry.SM80, registry.SM90)
    assert linear.get_backend_for_capability(registry.SM80).name == "sm80"
    assert linear.get_backend_for_capability(registry.SM90).name == "sm90"
    with pytest.raises(RuntimeError, match="no native backend for sm_86"):
        linear.get_backend_for_capability((8, 6))


@pytest.mark.parametrize("fp16x3_first", [False, True])
def test_kernel_families_can_load_in_either_order(fp16x3_first):
    script = """
import sys
from nvalchemi_models._kernels.fastf32.registry import SM80, SM90
from nvalchemi_models._kernels.fastf32.linear._registry import get_backend_for_capability

assert get_backend_for_capability(SM80).name == "sm80"
assert get_backend_for_capability(SM90).name == "sm90"

from nvalchemi_models._kernels.fastf32.fp16x3 import FP16x3Linear
from nvalchemi_models._kernels.fastf32.fp16x3.linear import FP16x3Linear as LegacyLinear
from nvalchemi_models._kernels.fastf32.linear import FP16x3Linear as LinearExport
from nvalchemi_models._kernels.fastf32.linear.fp16x3 import FP16x3Linear as Implementation
assert FP16x3Linear.__name__ == "FP16x3Linear"
assert FP16x3Linear is LegacyLinear is LinearExport is Implementation
assert FP16x3Linear.__module__ == "nvalchemi_models._kernels.fastf32.linear.fp16x3"

prefix = "nvalchemi_models._kernels.fastf32."
for module in ("sm80.grouped_gemm", "sm90.grouped_gemm",
               "common.mma_fp16x3", "sm90.wgmma_fp16x3"):
    assert prefix + module not in sys.modules
"""
    if fp16x3_first:
        script = "from nvalchemi_models._kernels.fastf32.fp16x3 import FP16x3Linear\n" + script
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603 - trusted test script


@pytest.mark.parametrize("capability", [registry.SM80, registry.SM90, registry.SM120])
def test_gemm_declarations_use_the_shared_architecture_mapping(capability):
    from nvalchemi_models._kernels.fastf32.fp16x3 import _backends

    spec = registry.load_backend_spec(
        capability, registry.BACKEND_MODULES, GemmBackendSpec, export="FP16X3_GEMM"
    )
    assert spec is _backends.BACKENDS[capability]
    assert spec.capability == capability
    if capability != registry.SM120:
        grouped = registry.load_backend_spec(
            capability, registry.BACKEND_MODULES, BackendSpec, export="GROUPED_GEMM"
        )
        assert grouped is linear.get_backend_for_capability(capability)


def test_sm120_does_not_advertise_grouped_gemm():
    assert not linear.supports_capability(registry.SM120)
    with pytest.raises(RuntimeError, match="no native backend for sm_120"):
        linear.get_backend_for_capability(registry.SM120)
    with pytest.raises(RuntimeError, match="does not export a valid GROUPED_GEMM spec"):
        registry.load_backend_spec(
            registry.SM120, registry.BACKEND_MODULES, BackendSpec, export="GROUPED_GEMM"
        )


def test_named_declaration_must_match_the_requested_type():
    with pytest.raises(RuntimeError, match="does not export a valid FP16X3_GEMM spec"):
        registry.load_backend_spec(
            registry.SM80, registry.BACKEND_MODULES, BackendSpec, export="FP16X3_GEMM"
        )
