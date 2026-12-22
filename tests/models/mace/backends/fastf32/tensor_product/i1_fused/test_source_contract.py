# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-safe contracts for the production interaction-1 fused package."""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[7]
_PACKAGE = (
    _ROOT / "nvalchemi_models" / "models" / "mace" / "_kernels" / "tensor_product" / "i1_fused"
)
_FORWARD = _PACKAGE / "forward.py"


def _tree(name: str) -> ast.Module:
    return ast.parse((_PACKAGE / name).read_text(encoding="utf-8"))


def _function(name: str, function_name: str) -> ast.FunctionDef:
    return next(
        node
        for node in _tree(name).body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )


def _compile_key_fields(name: str) -> tuple[str, ...]:
    compile_key = next(
        node
        for node in _tree(name).body
        if isinstance(node, ast.ClassDef) and node.name == "_CompileKey"
    )
    return tuple(
        node.target.id
        for node in compile_key.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    )


def _symbolic_extents(name: str) -> tuple[str, ...]:
    return tuple(
        node.targets[0].id
        for node in ast.walk(_function(name, "_get_compiled"))
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "cute.sym_int32"
    )


def test_custom_op_names_are_production_names() -> None:
    observed: dict[str, str] = {}
    for node in _tree("custom_ops.py").body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and ast.unparse(decorator.func) == "torch.library.custom_op"
            ):
                observed[node.name] = ast.literal_eval(decorator.args[0])

    assert observed == {
        "i1_fused_pair_feature_forward": (
            "nvalchemi_models::mace_fastf32_i1_fused_pair_feature_forward"
        ),
    }
    assert not (_PACKAGE / "backward.py").exists()
    assert not (_PACKAGE / "autograd.py").exists()
    paths = sorted(_PACKAGE.glob("*.py"))
    assert {path.name for path in paths} >= {"__init__.py", "custom_ops.py", "forward.py"}
    assert not (_PACKAGE.parents[1] / "sm90" / "i1_fused.py").exists()
    combined = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    assert "nvalchemi_models_experimental" not in combined
    assert "experiments." not in combined
    assert "candidate" not in combined.lower()


def test_compile_keys_exclude_runtime_extents() -> None:
    expected_fields = ("device_index", "architecture", "descriptor", "layouts")
    assert _compile_key_fields("forward.py") == expected_fields
    assert _symbolic_extents("forward.py") == (
        "nodes",
        "edges",
        "pairs",
        "row_boundaries",
    )
    compile_key = ast.unparse(_function("forward.py", "_compile_key"))
    assert ".shape" not in compile_key
    assert ".numel" not in compile_key


def test_device_sources_remain_strict_fp32() -> None:
    source = _FORWARD.read_text(encoding="utf-8")
    assert "cutlass.Float32" in source
    assert "BFloat16" not in source
    assert "Float16" not in source
    assert "cute.gemm" not in source


def test_fake_kernels_preserve_exact_dynamic_shapes() -> None:
    custom_ops = "custom_ops.py"
    fake_forward = ast.unparse(_function(custom_ops, "_fake_i1_fused_pair_feature_forward"))
    assert "node_features.shape[0]" in fake_forward
    assert "forward_spec_for_layer(_LAYER).output_width" in fake_forward
