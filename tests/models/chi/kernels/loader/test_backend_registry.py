# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chi's exact-capability backend registry: the fixed map, presence-based support, one spec per backend (sm100 serves 10.0 and 10.3),
spec validation, and agreement with the kernel package's own capability tables (the bundles keep their per-arch folders; a spec names
them)."""

from __future__ import annotations

import importlib
import importlib.util

import pytest

from nvalchemi_models.models.chi._kernels import _registry
from nvalchemi_models.models.chi._kernels._backend_contract import BackendSpec

CAPS = {(8, 0): "sm80", (9, 0): "sm90", (10, 0): "sm100", (10, 3): "sm100"}
BLACKWELL = ((10, 0), (10, 3))


@pytest.fixture(autouse=True)
def _fresh_cache():
    _registry._load_backend.cache_clear()
    yield
    _registry._load_backend.cache_clear()


def test_map_is_the_four_capabilities_on_three_backends():
    assert {cap: mod.rsplit(".", 2)[-2] for cap, mod in _registry._BACKEND_MODULES.items()} == CAPS


def test_supported_capabilities_are_the_installed_ones_in_order():
    want = tuple(cap for cap in sorted(CAPS) if _registry.supports_capability(cap))
    assert _registry.supported_capabilities() == want


@pytest.mark.parametrize("cap", sorted(CAPS))
def test_each_capability_loads_its_backend_spec(cap):
    if not _registry.supports_capability(cap):
        pytest.skip(f"the {CAPS[cap]} backend is not installed in this package")
    spec = _registry.get_backend_for_capability(cap)
    assert isinstance(spec, BackendSpec) and cap in spec.capabilities and spec.name == CAPS[cap]
    assert spec is importlib.import_module(_registry._BACKEND_MODULES[cap]).BACKEND


def test_each_spec_lists_exactly_the_capabilities_mapped_to_its_module():
    for module in set(_registry._BACKEND_MODULES.values()):
        if not _registry._installed(module):
            continue
        spec = importlib.import_module(module).BACKEND
        mapped = {cap for cap, mod in _registry._BACKEND_MODULES.items() if mod == module}
        assert set(spec.capabilities) == mapped, module


def test_both_blackwell_capabilities_resolve_to_the_one_sm100_backend():
    if not all(_registry.supports_capability(cap) for cap in BLACKWELL):
        pytest.skip("the sm100 backend is not installed in this package")
    b200, b300 = (_registry.get_backend_for_capability(cap) for cap in BLACKWELL)
    assert b200 is b300
    assert b200.name == "sm100" and b200.arch_dir == "sm100" and b200.capabilities == BLACKWELL


@pytest.mark.parametrize("cap", [(7, 5), (8, 6), (8, 9), (12, 0)])
def test_unmapped_capability_is_unsupported(cap):
    assert not _registry.supports_capability(cap)
    with pytest.raises(RuntimeError, match=f"no native backend for sm_{cap[0]}{cap[1]}"):
        _registry.get_backend_for_capability(cap)


def test_absent_backend_module_is_unsupported(monkeypatch):
    """A package without an architecture's backend module (an install without that architecture's kernels) does not serve it."""
    monkeypatch.setattr(_registry, "_installed", lambda module: False)
    assert not any(_registry.supports_capability(cap) for cap in CAPS)
    with pytest.raises(RuntimeError, match="no native backend for sm_103"):
        _registry.get_backend_for_capability((10, 3))


def test_cpu_device_is_refused():
    import torch

    with pytest.raises(ValueError, match="CUDA"):
        _registry.get_backend(torch.device("cpu"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "capabilities": ((9, 0),), "arch_dir": "sm90"},
        {"name": "x", "capabilities": (), "arch_dir": "sm90"},
        {"name": "x", "capabilities": (9, 0), "arch_dir": "sm90"},
        {"name": "x", "capabilities": ((9,),), "arch_dir": "sm90"},
        {"name": "x", "capabilities": ((9, -1),), "arch_dir": "sm90"},
        {"name": "x", "capabilities": ((10, 0), (10, 0)), "arch_dir": "sm100"},
        {"name": "x", "capabilities": ((9, 0),), "arch_dir": "sm70"},
    ],
)
def test_spec_validation(kwargs):
    with pytest.raises(ValueError):
        BackendSpec(**kwargs)


def test_specs_agree_with_the_kernel_package_tables():
    """Each installed spec names the folder the bundle layout picks for its capability, a capability the kernel registry accepts,
    and an architecture the release table lists."""
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_table as rreg
    from nvalchemi_models.models.chi._kernels import _layout as bundle_layout
    from nvalchemi_models.models.chi._kernels import _operations as kreg

    accepted = set(kreg._ACCEPTED_CAPABILITIES) | set(kreg._HOPPER_AMPERE)
    for cap in CAPS:
        if not _registry.supports_capability(cap):
            continue
        spec = _registry.get_backend_for_capability(cap)
        assert spec.arch_dir == bundle_layout.ARCH_DIRS[cap[0]], cap
        assert cap in accepted, cap
        assert rreg.arch_listed(cap), cap
