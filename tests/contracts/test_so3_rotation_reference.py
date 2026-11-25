# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Direct FairChem 2.22 packaged-polynomial rotation and derivative oracle.

Set FAIRCHEM_UMA_REFERENCE_PYTHON to an isolated interpreter with
fairchem-core==2.22.0 and its supported torch==2.13.0 installed. The reference
uses ordinary package imports in a separate process; native runtime dependencies
and reference dependencies remain independent.
"""

from __future__ import annotations

import os
import subprocess

import pytest
import torch

from nvalchemi_models.nn._o3 import SO3WignerRotation

_REFERENCE = """
import importlib.metadata
import sys
import torch
from fairchem.core.models.uma.common.quaternion.wigner_d_hybrid import axis_angle_wigner_hybrid
from fairchem.core.models.uma.common.quaternion.wigner_d_custom_kernels import CustomKernelModule

assert importlib.metadata.version('fairchem-core') == '2.22.0'
assert torch.__version__.split('+')[0] == '2.13.0'
points = torch.load(sys.argv[1], weights_only=True)
kernels = CustomKernelModule()
result = {}
for lmax in range(5):
    def call(point):
        return torch.stack(axis_angle_wigner_hybrid(
            point[:3].unsqueeze(0), lmax, gamma=point[3:], custom_kernels=kernels
        ))[:, 0]
    result[lmax] = [
        (call(point), torch.func.jacfwd(call)(point), torch.func.jacfwd(torch.func.jacfwd(call))(point))
        for point in points
    ]
torch.save(result, sys.argv[2])
"""


def test_degrees_zero_through_four_match_exact_fairchem_polynomials(tmp_path) -> None:
    python = os.environ.get("FAIRCHEM_UMA_REFERENCE_PYTHON")
    if python is None:
        pytest.skip("set FAIRCHEM_UMA_REFERENCE_PYTHON to the pinned FairChem 2.22 environment")
    # Explicit nonzero rolls and directions in both charts and their interior;
    # all points stay away from sign-alignment and blend boundaries.
    points = torch.tensor(
        [[0.31, -0.46, 0.82, 0.37], [0.03, 0.97, -0.09, -0.61], [-0.04, -0.99, 0.07, 1.13]],
        dtype=torch.float64,
    )
    inputs = tmp_path / "inputs.pt"
    outputs = tmp_path / "reference.pt"
    torch.save(points, inputs)
    subprocess.run(  # noqa: S603 - explicitly selected isolated reference interpreter
        [python, "-c", _REFERENCE, str(inputs), str(outputs)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "PYTHONPATH": ""},
        check=True,
        capture_output=True,
        text=True,
    )
    reference = torch.load(outputs, weights_only=True)
    for lmax in range(5):
        rotation = SO3WignerRotation(lmax)

        def call(point):
            return torch.stack(rotation(point[:3].unsqueeze(0), point[3:]))[:, 0]

        for point, (value, jacobian, hessian) in zip(points, reference[lmax], strict=True):
            torch.testing.assert_close(call(point), value, rtol=2e-12, atol=2e-12)
            torch.testing.assert_close(
                torch.func.jacfwd(call)(point), jacobian, rtol=2e-11, atol=2e-11
            )
            torch.testing.assert_close(
                torch.func.jacfwd(torch.func.jacfwd(call))(point), hessian, rtol=2e-10, atol=2e-10
            )
