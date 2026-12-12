# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only ownership checks for the complete UMA device-source port.

These checks establish source coverage, not GPU code generation or accuracy.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[4]
_PACKAGE = _ROOT / "nvalchemi_models" / "models" / "uma" / "_kernels"
_PRODUCTION_MODULES = (
    "common/__init__.py",
    "common/conv1_gate_adjoint.py",
    "common/edge_degree.py",
    "common/post_reduce_backward.py",
    "common/post_reduce_backward_tiled.py",
    "common/post_reduce_forward.py",
    "common/post_reduce_forward_tiled.py",
    "common/radial_wigner_math.py",
    "common/wigner_conv1_backward.py",
    "common/wigner_conv1_backward_warp_owned.py",
    "common/wigner_conv1_forward.py",
    "sm80/__init__.py",
    "sm80/conv1/__init__.py",
    "sm80/conv1/backward.py",
    "sm80/conv1/backward_grouped.py",
    "sm80/conv1/common.py",
    "sm80/conv1/forward.py",
    "sm80/conv1/scheduled_forward.py",
    "sm80/dual_radial_w1.py",
    "sm80/post_reduce_backward.py",
    "sm80/radial_wigner/__init__.py",
    "sm80/radial_wigner/_barriers.py",
    "sm80/radial_wigner/backward.py",
    "sm80/radial_wigner/forward.py",
    "sm80/radial_wigner/forward_common.py",
    "sm90/__init__.py",
    "sm90/conv1/__init__.py",
    "sm90/conv1/backward.py",
    "sm90/conv1/_dense_backward.py",
    "sm90/conv1/common.py",
    "sm90/conv1/forward.py",
    "sm90/dual_radial_w1.py",
    "sm90/post_reduce_backward.py",
    "sm90/post_reduce_backward_layout.py",
    "sm90/post_reduce_backward_node.py",
    "sm90/post_reduce_backward_persistent.py",
    "sm90/radial_wigner/__init__.py",
    "sm90/radial_wigner/_cache_policy.py",
    "sm90/radial_wigner/backward.py",
    "sm90/radial_wigner/forward.py",
    "sm90/radial_wigner/forward_small.py",
    "sm90/radial_wigner/split.py",
    "sm90/radial_wigner/runtime.py",
    "sm90/radial_wigner/partial_sums.py",
)


@pytest.mark.parametrize("relative_path", _PRODUCTION_MODULES)
def test_complete_production_device_sources_present(relative_path: str) -> None:
    path = _PACKAGE / relative_path
    assert path.is_file(), f"Missing production UMA device source: {relative_path}"
    source = path.read_text(encoding="utf-8")
    assert "SPDX-FileCopyrightText:" in source
    assert "SPDX-License-Identifier: Apache-2.0" in source
    ast.parse(source)


@pytest.mark.parametrize("relative_path", _PRODUCTION_MODULES)
def test_device_sources_keep_shared_numeric_engine_ownership(relative_path: str) -> None:
    path = _PACKAGE / relative_path
    assert path.is_file(), f"Missing production UMA device source: {relative_path}"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules = [node.module]
        else:
            modules = []
        assert not any(module.startswith("fairchem") for module in modules)
        if isinstance(node, ast.ClassDef):
            assert node.name not in {
                "_Sm80BF16x6GroupedGemm",
                "_Sm90BF16x6GroupedRsGemm",
            }, "Generic grouped GEMM must remain owned by the shared FastF32 engine"
        if isinstance(node, ast.FunctionDef):
            assert node.name not in {
                "split_bf16x3",
                "split_bf16x3_fragment",
                "_bf16x6_components",
                "_bf16x6_component_pair",
                "accumulate_bf16x6",
                "split_fp32_vector",
                "split_fp32_fragment",
                "split_fp32",
                "split_fp32_pair",
                "accumulate_bf16x6_tile",
                "make_bf16_tiled_mma",
            }, "Reuse shared decomposition and six-product helpers"


def test_unreferenced_legacy_sources_not_copied() -> None:
    assert not (_PACKAGE / "common/conv1_gate_forward_legacy.py").exists()
    assert not (_PACKAGE / "sm80/conv1_multilaunch_forward_legacy.py").exists()
    assert not (_PACKAGE / "sm90/conv2_direct_legacy.py").exists()
