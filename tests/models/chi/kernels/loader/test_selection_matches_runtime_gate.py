# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The selection table reports the refusals the runtime device gate gives: a bundle's row is ``None`` when any of its specs serves the
capability (each spec checks it with its own ``extra_capabilities``), and a refusal otherwise. The CPU test checks every capability of
the table against the specs; the CUDA test checks the live device against ``_check_device``."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._kernels import _operations as registry
from tests.models.chi.kernels.loader._selection import CAPABILITIES, selection_table

TABLE = selection_table()


def _serves(spec, cap) -> bool:
    return registry.bundle_arch_refusal(spec.subdir, cap=cap, extra=spec.extra_capabilities) is None


@pytest.mark.parametrize("cap", CAPABILITIES, ids=lambda c: f"sm{c[0]}{c[1]}")
def test_every_spec_bundle_row_follows_its_specs(cap):
    rows = TABLE[f"sm{cap[0]}{cap[1]}"]["bundle_refusal"]
    by_bundle: dict[str, list] = {}
    for spec in registry.CUTE_SPECS.values():
        by_bundle.setdefault(spec.subdir, []).append(spec)
    for bundle, specs in by_bundle.items():
        if bundle not in rows:
            continue  # a bundle this package does not ship
        served = any(_serves(s, cap) for s in specs)
        assert (rows[bundle] is None) == served, (bundle, cap, rows[bundle])


def test_the_displacement_moments_double_backward_row_says_blackwell_serves_it():
    """The spec declares both Blackwell capabilities: the table must not report 'no kernel' for them."""
    for key in ("sm100", "sm103"):
        assert TABLE[key]["bundle_refusal"]["displacement_moments_double_backward"] is None


@pytest.mark.cuda
def test_the_live_device_row_agrees_with_the_runtime_gate():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    cap = tuple(torch.cuda.get_device_capability())
    for name, spec in registry.CUTE_SPECS.items():
        try:
            registry._check_device(name, None)
            runtime_serves = True
        except Exception:  # noqa: BLE001  (BundleArchUnsupported or a missing-bundle error: not served)
            runtime_serves = False
        assert runtime_serves == _serves(spec, cap), (name, cap)
