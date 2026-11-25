# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Import boundaries for upstream-facing capacity helpers."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_upstream_capacity_imports_and_loss_without_native_models() -> None:
    """Upstream capacity adapters and loss do not need native Models imports."""
    script = """
import importlib.abc
import sys

class RejectNativeImports(importlib.abc.MetaPathFinder):
    blocked = (
        "nvalchemi_models",
        "cuequivariance",
        "warp",
        "cutlass",
        "nvalchemi_toolkit_ops",
        "nvalchemiops",
    )

    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in self.blocked):
            raise ModuleNotFoundError("native runtime imports disabled for this test")
        return None

sys.meta_path.insert(0, RejectNativeImports())

import tools.capacity.run
import tools.capacity._child
import tools.capacity._aimnet2
import tools.capacity._sevennet
from tools.capacity._loss import training_loss
import torch

assert not any(
    name == blocked or name.startswith(blocked + ".")
    for blocked in RejectNativeImports.blocked
    for name in sys.modules
)

energy = torch.tensor([[2.0], [-4.0]], requires_grad=True)
forces = torch.tensor([1.0, -2.0], requires_grad=True)
stress = torch.tensor([2.0, -1.0], requires_grad=True)
loss = training_loss(energy, forces, stress, atom_count=2, mode="training")
assert torch.allclose(loss, torch.tensor(7.5))
loss.backward()
assert torch.allclose(energy.grad, torch.tensor([[0.5], [-1.0]]))
assert torch.allclose(forces.grad, torch.tensor([1.0, -2.0]))
assert torch.allclose(stress.grad, torch.tensor([2.0, -1.0]))
assert not any(
    name == blocked or name.startswith(blocked + ".")
    for blocked in RejectNativeImports.blocked
    for name in sys.modules
)
"""
    completed = subprocess.run(  # noqa: S603 -- fixed interpreter and checked-in script
        [sys.executable, "-c", script],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
