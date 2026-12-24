# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every training op declares every architecture its kernels are built for.

The training ops (double backwards, fused norms, fused SwiGLU) register their specs on import of ``_training_operations``. An op whose
bundle has no per-arch folder is a single-source kernel compiled for several architectures by constexpr switches: its architectures
come from the spec's ``extra_capabilities`` alone, and a missing entry shows up on that GPU as ``BundleArchUnsupported`` at the first
call (the displacement-moments double backward was declared for Hopper and Ampere only, and refused on every Blackwell part).

The check: every spec loads on every capability of ``SERVED`` (Blackwell sm_100 / sm_103, Hopper, Ampere), and an arch folder on disk
for an op is declared too. ``EXCLUDED`` names a (op, capability) a kernel does not serve, each with its reason; it is empty because
every training op runs on all four.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nvalchemi_models.models.chi._kernels import _layout, _operations
from nvalchemi_models.models.chi._kernels import _training_operations as training

SERVED = ((10, 0), (10, 3), (9, 0), (8, 0))
EXCLUDED: dict[tuple[str, tuple[int, int]], str] = {}


def _specs():
    return sorted(training.TRAINING_SPECS, key=lambda s: s.name)


@pytest.mark.parametrize("cap", SERVED, ids=lambda c: f"sm{c[0]}{c[1]}")
@pytest.mark.parametrize("spec", _specs(), ids=lambda s: s.name)
def test_training_op_declares_the_arch(spec, cap):
    if (spec.name, cap) in EXCLUDED:
        pytest.skip(EXCLUDED[(spec.name, cap)])
    why = _operations.bundle_arch_refusal(spec.subdir, cap=cap, extra=spec.extra_capabilities)
    assert why is None, why


@pytest.mark.parametrize("spec", _specs(), ids=lambda s: s.name)
def test_an_arch_folder_on_disk_is_declared(spec):
    root = Path(_operations._CUTE)
    for folder, caps in _layout.ARCH_CAPS.items():
        if (root / folder / spec.subdir).is_dir():
            for cap in caps:
                if cap not in SERVED or (spec.name, cap) in EXCLUDED:
                    continue  # sm_86 / sm_89 / sm_120 share a folder with a served part but are not declared by the ops
                why = _operations.bundle_arch_refusal(
                    spec.subdir, cap=cap, extra=spec.extra_capabilities
                )
                assert why is None, f"{spec.name} has a {folder}/ folder: {why}"
