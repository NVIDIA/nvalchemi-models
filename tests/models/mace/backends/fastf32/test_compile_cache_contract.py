# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordinary MACE leaf compilers share the FastF32 cache and validation logic."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from nvalchemi_models._kernels.fastf32.runtime import validate_cuda_tensor

_MACE_KERNELS = "nvalchemi_models.models.mace._kernels"
_SOURCE_ROOT = Path(__file__).resolve().parents[5] / _MACE_KERNELS.replace(".", "/")
_ORDINARY_COMPILERS = (
    "reciprocal_pairs.pair_vjp._cute",
    "sm80.exact_k64",
    "sm80.hidden_radial_backward",
    "sm80.hidden_radial_forward",
    "sm80.indexed_skip",
    "sm90.exact_k64",
    "sm90.indexed_skip",
)


@pytest.mark.parametrize("module_name", _ORDINARY_COMPILERS)
def test_ordinary_compilers_share_the_cache_wrapper(module_name: str) -> None:
    source = (_SOURCE_ROOT / (module_name.replace(".", "/") + ".py")).read_text()
    tree = ast.parse(source)
    compiler = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_get_compiled"
    )
    assert [ast.unparse(decorator) for decorator in compiler.decorator_list] == [
        "cached_kernel(_CACHE, _LOCK)"
    ]
    assert not any(
        isinstance(node, ast.Name) and node.id in {"_CACHE", "_LOCK"}
        for statement in compiler.body
        for node in ast.walk(statement)
    )


@pytest.mark.parametrize("module_name", _ORDINARY_COMPILERS)
def test_ordinary_compilers_read_the_existing_cache_on_a_warm_hit(
    module_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module(f"{_MACE_KERNELS}.{module_name}")
    key = object()
    handle = object()
    before = len(module._CACHE)
    monkeypatch.setitem(module._CACHE, key, handle)
    assert module._get_compiled(key) is handle
    assert module._get_compiled.cache_info().currsize == before + 1


@pytest.mark.parametrize("architecture", ("sm80", "sm90"))
def test_indexed_skip_reuses_shared_cuda_tensor_validation(architecture: str) -> None:
    module = importlib.import_module(f"{_MACE_KERNELS}.{architecture}.indexed_skip")
    assert module._validate_tensor is validate_cuda_tensor
