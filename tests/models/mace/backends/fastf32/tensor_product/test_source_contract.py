# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU and source contracts for the production MACE tensor-product boundary."""

from __future__ import annotations

import ast
from pathlib import Path

import torch

from nvalchemi_models.models.mace._kernels.tensor_product.grouping import (
    build_receiver_csr_scatter_add,
)

_ROOT = Path(__file__).resolve().parents[6]
_PACKAGE = _ROOT / "nvalchemi_models" / "models" / "mace" / "_kernels" / "tensor_product"


def _source(name: str) -> str:
    return (_PACKAGE / name).read_text(encoding="utf-8")


def _tree(name: str) -> ast.Module:
    return ast.parse(_source(name))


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
    get_compiled = _function(name, "_get_compiled")
    return tuple(
        node.targets[0].id
        for node in ast.walk(get_compiled)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "cute.sym_int32"
    )


def _fake_tensor_shapes(name: str) -> tuple[str, ...]:
    get_compiled = _function(name, "_get_compiled")
    return tuple(
        ast.unparse(node.args[1])
        for node in ast.walk(get_compiled)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "make_fake_tensor"
    )


def test_receiver_grouping_is_stable_and_keeps_empty_nodes() -> None:
    """Build exact live CSR rows without dropping an isolated atom."""
    receiver = torch.tensor((2, 0, 2, 1, 0), dtype=torch.int32)

    row_ptr, edge_ids = build_receiver_csr_scatter_add(receiver, node_count=4)

    torch.testing.assert_close(
        row_ptr,
        torch.tensor((0, 2, 3, 5, 5), dtype=torch.int32),
    )
    torch.testing.assert_close(
        edge_ids,
        torch.tensor((1, 4, 3, 0, 2), dtype=torch.int32),
    )


def test_receiver_grouping_stays_compiler_visible_and_has_no_host_sync() -> None:
    """Keep the per-call graph rebuild as ordinary GPU-schedulable PyTorch."""
    source = _source("grouping.py")

    assert "torch.scatter_add(" in source
    assert "torch.cumsum(" in source
    assert "torch.argsort(receiver, stable=True)" in source
    assert "torch.bincount" not in source
    assert ".item(" not in source
    assert ".cpu(" not in source
    assert "cuda.synchronize" not in source
    assert "@cache" not in source
    assert "@lru_cache" not in source


def test_custom_ops_have_only_the_two_production_names() -> None:
    """Do not expose campaign-era operators from the production package."""
    tree = _tree("custom_ops.py")
    observed: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and ast.unparse(decorator.func) == "torch.library.custom_op"
            ):
                observed[node.name] = ast.literal_eval(decorator.args[0])

    assert observed == {
        "fastf32_tensor_product_forward": ("nvalchemi_models::mace_fastf32_tensor_product_forward"),
        "fastf32_tensor_product_node_edge_vjp": (
            "nvalchemi_models::mace_fastf32_tensor_product_node_edge_vjp"
        ),
    }
    paths = sorted(_PACKAGE.glob("*.py"))
    assert {path.name for path in paths} >= {"custom_ops.py", "forward.py", "backward.py"}
    combined = "\n".join(path.read_text(encoding="utf-8") for path in paths)
    assert "experiments." not in combined
    assert "experimental_mace" not in combined
    assert "_experimental_fastf32" not in combined


def test_custom_ops_dispatch_by_descriptor_not_layer_ordinal() -> None:
    """Keep both Small interactions on one simple96 compiler identity."""
    tree = _tree("custom_ops.py")
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "fastf32_tensor_product_forward",
            "fastf32_tensor_product_node_edge_vjp",
        }
    }
    assert functions.keys() == {
        "fastf32_tensor_product_forward",
        "fastf32_tensor_product_node_edge_vjp",
    }
    for function in functions.values():
        arguments = tuple(argument.arg for argument in function.args.args)
        assert arguments[-2:] == ("descriptor", "channels")
        assert "layer" not in arguments

    for name in ("forward.py", "backward.py"):
        source = _source(name)
        assert "vjp_spec_for_layer" not in source
        assert "forward_spec_for_layer" not in source


def test_device_source_parameterizes_c96_without_architecture_forks() -> None:
    """One CuTe source owns SM80/SM90 and specializes only descriptor constants."""
    forward = _source("forward.py")
    backward = _source("backward.py")

    assert "block=[self.spec.threads, 1, 1]" in forward
    assert "* self.spec.channels + channel" in forward
    assert "len(self.spec.bands) == 1" in forward
    assert "block=[self.spec.threads, 1, 1]" in backward
    assert "cutlass.range(self.spec.channel_groups, unroll=1)" in backward
    assert "* self.spec.channels + channel" in backward
    assert "if capability ==" not in forward
    assert "if capability ==" not in backward


def test_forward_compile_key_excludes_dynamic_topology_extents() -> None:
    """Changing N/E/P must reuse one descriptor/layout/device artifact."""
    assert _compile_key_fields("forward.py") == (
        "device_index",
        "architecture",
        "descriptor",
        "layouts",
    )
    compile_key_source = ast.unparse(_function("forward.py", "_compile_key"))
    assert ".shape" not in compile_key_source
    assert ".numel" not in compile_key_source
    assert _symbolic_extents("forward.py") == (
        "nodes",
        "edges",
        "pairs",
        "row_boundaries",
    )
    assert _fake_tensor_shapes("forward.py") == (
        "(pairs, interaction_spec.weight_width)",
        "(nodes, interaction_spec.node_width)",
        "(pairs if pair_features else edges, interaction_spec.edge_width)",
        "(edges,)",
        "(edges,)",
        "(row_boundaries,)",
        "(edges,)",
        "(nodes, interaction_spec.output_width)",
    )


def test_backward_compile_key_excludes_dynamic_topology_extents() -> None:
    """The dNode+dSH artifact must also accept changed node, edge, and pair rows."""
    assert _compile_key_fields("backward.py") == (
        "device_index",
        "architecture",
        "descriptor",
        "layouts",
    )
    compile_key_source = ast.unparse(_function("backward.py", "_compile_key"))
    assert ".shape" not in compile_key_source
    assert ".numel" not in compile_key_source
    assert _symbolic_extents("backward.py") == (
        "dynamic_nodes",
        "dynamic_edges",
        "dynamic_pairs",
    )
    assert _fake_tensor_shapes("backward.py") == (
        "(dynamic_pairs, spec.weight_width)",
        "(dynamic_nodes, spec.node_width)",
        "(dynamic_edges, spec.edge_width)",
        "(dynamic_nodes, spec.output_width)",
        "(dynamic_edges,)",
        "(dynamic_edges,)",
        "(dynamic_edges,)",
        "(dynamic_nodes, spec.node_width)",
        "(dynamic_edges, spec.edge_width)",
    )
