# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Host semantic/source checks; these do not compile or execute CuTe code."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import torch

from nvalchemi_models._kernels.fastf32 import bf16x6
from nvalchemi_models._kernels.fastf32.bf16x6.packed_weights import split_fp32_tensor

_SOURCE = (
    Path(__file__).resolve().parents[4]
    / "nvalchemi_models/_kernels/fastf32/bf16x6/decomposition.py"
)


def _function(name: str) -> ast.FunctionDef:
    functions = {
        node.name: node
        for node in ast.parse(_SOURCE.read_text()).body
        if isinstance(node, ast.FunctionDef)
    }
    assert name in functions, f"missing shared fragment helper {name}"
    node = functions[name]
    assert [ast.unparse(decorator) for decorator in node.decorator_list] == ["cute.jit"]
    return node


def _host_function(name: str, **namespace):
    """Execute the arithmetic/traversal body with CPU stand-ins, not the DSL."""
    node = _function(name)
    node.decorator_list = []
    node.returns = None
    for argument in node.args.args:
        argument.annotation = None
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(_SOURCE), "exec"), namespace)  # noqa: S102 - trusted repository AST
    return namespace[name]


def test_vector_split_matches_host_three_plane_packing():
    split = _host_function(
        "split_fp32_vector",
        cutlass=SimpleNamespace(BFloat16=torch.bfloat16, Float32=torch.float32),
    )
    values = torch.tensor([0, 1, -1, 1.00391, -27.003, 1e-12, 2.34567e5], dtype=torch.float32)
    expected = split_fp32_tensor(values)
    actual = split(values)
    for plane, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(plane, reference, atol=0, rtol=0)


def test_fragment_split_uses_existing_packed_pair_and_keeps_coordinate_order():
    visited = []
    source = torch.arange(24, dtype=torch.float32).reshape(4, 6) / 13.0
    planes = [torch.empty_like(source, dtype=torch.bfloat16) for _ in range(3)]

    def pair(first, second):
        visited.append((float(first), float(second)))
        pieces = split_fp32_tensor(torch.stack((first, second)))
        return tuple(value for plane in pieces for value in plane)

    split = _host_function(
        "split_fp32_fragment",
        split_fp32_pair=pair,
        cutlass=SimpleNamespace(range_constexpr=range),
        cute=SimpleNamespace(
            size=lambda fragment: fragment.numel(),
            idx2crd=lambda index, shape: (index % shape[0], index // shape[0]),
        ),
    )
    split(source, *planes)
    assert len(visited) == source.numel() // 2
    expected_visit = source.T.flatten().reshape(-1, 2).tolist()
    assert visited == [tuple(row) for row in expected_visit]
    for plane, reference in zip(planes, split_fp32_tensor(source), strict=True):
        torch.testing.assert_close(plane, reference, atol=0, rtol=0)
    calls = [
        node for node in ast.walk(_function("split_fp32_fragment")) if isinstance(node, ast.Call)
    ]
    assert sum(ast.unparse(call.func) == "split_fp32_pair" for call in calls) == 1


def test_fragment_helpers_have_lazy_public_exports():
    assert {"split_fp32_vector", "split_fp32_fragment"} <= set(bf16x6.__all__)
