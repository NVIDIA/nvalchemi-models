# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only capability contracts for the private cuEq setup boundary."""

from __future__ import annotations

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
from torch import nn

import nvalchemi_models.models.mace._backends.fastf32.activation as activation
import nvalchemi_models.models.mace._backends.fastf32.symmetric_contraction.adapter as adapter

_EXT = "cuequivariance_ops_torch._ext"
_GUARD = "cuequivariance_ops_torch._sm107_guard"


def _must_not_execute(*args: object) -> None:
    pytest.fail("capability preflight must not execute a native callable")


@pytest.fixture
def api_modules(monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, ModuleType]:
    package = ModuleType("cuequivariance_ops_torch")
    package.__path__ = []
    ext = ModuleType(_EXT)
    ext.uniform_1d = SimpleNamespace(run=_must_not_execute)
    guard = ModuleType(_GUARD)
    guard._require_rubin_build = _must_not_execute
    monkeypatch.setitem(sys.modules, "cuequivariance_ops_torch", package)
    monkeypatch.setitem(sys.modules, _EXT, ext)
    monkeypatch.setitem(sys.modules, _GUARD, guard)
    return ext, guard


def _model_and_spec() -> tuple[nn.Module, SimpleNamespace]:
    model = nn.Module()
    model.add_module("contraction", nn.Identity())
    return model, SimpleNamespace(symmetric_contraction_module_names=("contraction",))


_MISSING_APIS = (
    ("extension", _EXT),
    ("uniform_1d", "uniform_1d"),
    ("run", "uniform_1d.run"),
    ("noncallable_run", "uniform_1d.run"),
    ("guard_module", _GUARD),
    ("guard_helper", "_require_rubin_build"),
    ("noncallable_guard", "_require_rubin_build"),
)


def _remove_api(
    monkeypatch: pytest.MonkeyPatch,
    modules: tuple[ModuleType, ModuleType],
    missing: str,
) -> None:
    ext, guard = modules
    if missing == "extension":
        monkeypatch.setitem(sys.modules, _EXT, None)
    elif missing == "uniform_1d":
        monkeypatch.delattr(ext, "uniform_1d")
    elif missing == "run":
        monkeypatch.delattr(ext.uniform_1d, "run")
    elif missing == "noncallable_run":
        monkeypatch.setattr(ext.uniform_1d, "run", None)
    elif missing == "guard_module":
        monkeypatch.setitem(sys.modules, _GUARD, None)
    elif missing == "guard_helper":
        monkeypatch.delattr(guard, "_require_rubin_build")
    else:
        assert missing == "noncallable_guard"
        monkeypatch.setattr(guard, "_require_rubin_build", None)


@pytest.mark.parametrize(("missing", "reason"), _MISSING_APIS)
def test_preflight_reports_missing_api_without_model_mutation(
    monkeypatch: pytest.MonkeyPatch,
    api_modules: tuple[ModuleType, ModuleType],
    missing: str,
    reason: str,
) -> None:
    _remove_api(monkeypatch, api_modules, missing)
    model, spec = _model_and_spec()
    modules_before = dict(model.named_modules())

    unsupported = activation._symmetric_contraction_compatibility_reason(model, spec)

    assert unsupported is not None
    assert reason in unsupported
    assert "compatible cuequivariance-ops-torch" in unsupported
    assert dict(model.named_modules()) == modules_before
    assert not hasattr(model, adapter._INSTALL_INFO_ATTRIBUTE)


@pytest.mark.parametrize(("missing", "reason"), _MISSING_APIS)
def test_installer_rejects_missing_api_before_staging_targets(
    monkeypatch: pytest.MonkeyPatch,
    api_modules: tuple[ModuleType, ModuleType],
    missing: str,
    reason: str,
) -> None:
    _remove_api(monkeypatch, api_modules, missing)
    model, spec = _model_and_spec()
    modules_before = dict(model.named_modules())
    # Bypass only the unrelated CUDA/model qualification gate on this host.
    monkeypatch.setattr(adapter, "_validate_model", lambda *args, **kwargs: spec)

    with pytest.raises(adapter._UnsupportedSymmetricContractionConfiguration) as error:
        adapter.install_fastf32_symmetric_contractions(model)

    assert reason in str(error.value)
    assert "compatible cuequivariance-ops-torch" in str(error.value)
    assert dict(model.named_modules()) == modules_before
    assert not hasattr(model, adapter._INSTALL_INFO_ATTRIBUTE)


@pytest.mark.parametrize("target", ("run", "guard"))
def test_preflight_rejects_inspectably_incompatible_positional_signature(
    monkeypatch: pytest.MonkeyPatch,
    api_modules: tuple[ModuleType, ModuleType],
    target: str,
) -> None:
    ext, guard = api_modules
    if target == "run":
        monkeypatch.setattr(ext.uniform_1d, "run", lambda only_one: None)
        expected = "21 positional arguments"
    else:
        monkeypatch.setattr(guard, "_require_rubin_build", lambda: None)
        expected = "1 positional argument"
    model, spec = _model_and_spec()

    unsupported = activation._symmetric_contraction_compatibility_reason(model, spec)

    assert unsupported is not None
    assert expected in unsupported
    assert "compatible cuequivariance-ops-torch" in unsupported


def test_loader_accepts_compatible_signatures_without_executing_them(
    api_modules: tuple[ModuleType, ModuleType],
) -> None:
    ext, guard = adapter._load_uniform_1d_api()

    assert ext is api_modules[0]
    assert guard is api_modules[1]._require_rubin_build


@pytest.mark.parametrize("arity", (20, 21, 22))
def test_loader_binds_the_exact_native_call_arity_without_executing_it(
    monkeypatch: pytest.MonkeyPatch,
    api_modules: tuple[ModuleType, ModuleType],
    arity: int,
) -> None:
    class NativeCallable:
        __signature__ = inspect.Signature(
            inspect.Parameter(f"argument_{index}", inspect.Parameter.POSITIONAL_ONLY)
            for index in range(arity)
        )
        __call__ = staticmethod(_must_not_execute)

    monkeypatch.setattr(api_modules[0].uniform_1d, "run", NativeCallable())

    if arity == 21:
        ext, _guard = adapter._load_uniform_1d_api()
        assert ext is api_modules[0]
    else:
        with pytest.raises(
            adapter._UnsupportedSymmetricContractionConfiguration,
            match="21 positional arguments",
        ):
            adapter._load_uniform_1d_api()


def test_loader_rejects_a_new_required_keyword_only_argument(
    monkeypatch: pytest.MonkeyPatch,
    api_modules: tuple[ModuleType, ModuleType],
) -> None:
    def requires_keyword(*args: object, required: object) -> None:
        pytest.fail("signature preflight must not execute the callable")

    monkeypatch.setattr(api_modules[0].uniform_1d, "run", requires_keyword)

    with pytest.raises(
        adapter._UnsupportedSymmetricContractionConfiguration,
        match="21 positional arguments",
    ):
        adapter._load_uniform_1d_api()


class _UninspectableNativeCallable:
    @property
    def __signature__(self):
        raise ValueError("native signature metadata is unavailable")

    __call__ = staticmethod(_must_not_execute)


def test_loader_tolerates_uninspectable_extension_signature(
    monkeypatch: pytest.MonkeyPatch,
    api_modules: tuple[ModuleType, ModuleType],
) -> None:
    monkeypatch.setattr(api_modules[0].uniform_1d, "run", _UninspectableNativeCallable())

    ext, _guard = adapter._load_uniform_1d_api()

    assert ext is api_modules[0]


@pytest.mark.parametrize("error_type", (RuntimeError, AttributeError, TypeError, ValueError))
def test_loader_keeps_unexpected_import_failures_visible(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    import importlib

    def broken_import(name: str):
        raise error_type(f"unexpected initialization bug in {name}")

    monkeypatch.setattr(importlib, "import_module", broken_import)
    with pytest.raises(error_type, match="unexpected initialization bug"):
        adapter._load_uniform_1d_api()


@pytest.mark.parametrize("error_type", (ImportError, OSError))
def test_loader_reports_expected_import_or_native_library_failure(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    import importlib

    def unavailable_import(name: str):
        raise error_type(f"native dependency unavailable for {name}")

    monkeypatch.setattr(importlib, "import_module", unavailable_import)
    with pytest.raises(adapter._UnsupportedSymmetricContractionConfiguration) as error:
        adapter._load_uniform_1d_api()

    assert "compatible cuequivariance-ops-torch" in str(error.value)
    assert _EXT in str(error.value)
    assert isinstance(error.value.__cause__, error_type)
