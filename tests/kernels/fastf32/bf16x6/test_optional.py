# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Missing-runtime diagnostics must reference upstream-supported extras."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
import torch

from nvalchemi_models._kernels.fastf32 import runtime
from nvalchemi_models._kernels.fastf32.bf16x6 import _optional


def _assert_supported_install_advice(message: str) -> None:
    root = Path(__file__).resolve().parents[4]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    extras = metadata["project"]["optional-dependencies"]
    for extra in ("cu12", "cu13"):
        assert extra in extras
        assert f"nvalchemi-models[{extra}]" in message
    assert "nvalchemi-models[fastf32]" not in message


@pytest.mark.parametrize("missing", ("cutlass", "cuda.bindings.driver", "tvm_ffi"))
def test_optional_symbol_import_uses_supported_cuda_extra_advice(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    original = ModuleNotFoundError(f"No module named {missing!r}", name=missing)

    def missing_runtime(module_name: str) -> None:
        raise original

    monkeypatch.setattr(_optional, "import_module", missing_runtime)
    with pytest.raises(ModuleNotFoundError) as error:
        _optional.import_cute_symbol("cutlass.cute", "unused")
    _assert_supported_install_advice(str(error.value))
    assert error.value.__cause__ is original
    assert missing in str(error.value)


def test_runtime_import_failure_uses_supported_cuda_extra_advice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime, "_load_cute_runtime", lambda: ModuleNotFoundError("No module named 'cutlass'")
    )
    with pytest.raises(RuntimeError) as error:
        runtime.require_cute_runtime(torch.device("cuda"))
    _assert_supported_install_advice(str(error.value))
    assert "No module named 'cutlass'" in str(error.value)
