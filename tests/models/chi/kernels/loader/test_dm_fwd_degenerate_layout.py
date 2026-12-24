# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dm_fwd: the compile-time fakes of ``run`` must accept an all-size-1 argument."""

from __future__ import annotations

import importlib.util
import sys

import pytest
import torch

from nvalchemi_models.models.chi._kernels import _operations as registry


def _kernel_module(monkeypatch):
    """Load ``dm_fwd_kernel.py`` the way the registry does: its siblings (``f32x2``) are imported by BARE name, so the bundle
    directory is on ``sys.path`` (``monkeypatch``, restored after the test) while the file executes; the sibling modules are dropped again."""
    pytest.importorskip("cutlass.cute")
    directory = registry.CUTE_SPECS["displacement_moments_forward"].directory
    before = set(sys.modules)
    monkeypatch.syspath_prepend(str(directory))  # restored by the fixture after the test
    try:
        spec = importlib.util.spec_from_file_location(
            "dm_fwd_kernel_under_test", directory / "dm_fwd_kernel.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for name in set(sys.modules) - before:
            if (getattr(sys.modules[name], "__file__", None) or "").startswith(str(directory)):
                del sys.modules[name]
    return mod


@pytest.mark.parametrize("shape", [(1, 1), (1,), (1, 1, 1), (1, 2), (2, 1), (3, 5)])
def test_fake_dyn_accepts_degenerate_layouts(shape, monkeypatch):
    mod = _kernel_module(monkeypatch)
    mod._fake_dyn(torch.zeros(shape, dtype=torch.int32))


def test_plain_deduction_fails_on_all_size_1(monkeypatch):
    """The failure this guards against (so a DSL change that fixes it makes the guard redundant, visibly)."""
    mod = _kernel_module(monkeypatch)
    from cutlass.cute.runtime import from_dlpack

    with pytest.raises(RuntimeError, match="leading dimension"):
        from_dlpack(
            torch.zeros((1, 1), dtype=torch.int32), enable_tvm_ffi=True
        ).mark_layout_dynamic()
    assert mod._fake_dyn is not None
