# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[4]
_CORE = _ROOT / "nvalchemi_models" / "_kernels" / "fastf32"
_PACKAGE = _CORE / "bf16x6"


def _primitive_paths() -> list[Path]:
    return [
        *_PACKAGE.rglob("*.py"),
        _CORE / "sm80" / "__init__.py",
        _CORE / "sm80" / "mma.py",
        _CORE / "sm90" / "__init__.py",
        _CORE / "sm90" / "wgmma.py",
    ]


def _tree(relative_path: str) -> ast.Module:
    owner = _CORE if relative_path.startswith(("sm80/", "sm90/")) else _PACKAGE
    return ast.parse((owner / relative_path).read_text(encoding="utf-8"))


def _function(relative_path: str, name: str) -> ast.FunctionDef:
    functions = {
        node.name: node for node in _tree(relative_path).body if isinstance(node, ast.FunctionDef)
    }
    return functions[name]


def _name(node: ast.AST) -> str:
    return ast.unparse(node)


def test_shared_package_has_no_model_dependencies_and_isolates_torch_packing() -> None:
    torch_importers: set[str] = set()
    for path in _primitive_paths():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported = [node.module]
            else:
                continue
            assert not any(name.split(".", 1)[0] == "fairchem" for name in imported)
            assert not any(".models." in name for name in imported)
            if any(name.split(".", 1)[0] == "torch" for name in imported):
                torch_importers.add(path.relative_to(_CORE).as_posix())
    assert torch_importers == {"bf16x6/packed_weights.py"}


def test_all_public_ops_are_dsl_user_ops_and_never_kernels() -> None:
    expected = {
        ("decomposition.py", "split_fp32"),
        ("decomposition.py", "split_fp32_pair"),
        ("mma.py", "accumulate_bf16x6_tile"),
        ("mma.py", "accumulate_bf16x6_residual"),
        ("sm80/mma.py", "make_bf16_tiled_mma"),
        ("sm90/wgmma.py", "make_bf16_tiled_mma"),
    }
    for relative_path, function_name in expected:
        function = _function(relative_path, function_name)
        decorators = {_name(decorator) for decorator in function.decorator_list}
        assert decorators == {"cutlass.dsl_user_op"}

    for path in _primitive_paths():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                assert "cute.kernel" not in {_name(item) for item in node.decorator_list}


def test_pair_split_retains_three_packed_rne_conversions() -> None:
    function = _function("decomposition.py", "split_fp32_pair")
    conversions = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and _name(node.func) == "prims.convert"
    ]
    assert len(conversions) == 3
    for conversion in conversions:
        keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in conversion.keywords}
        assert keywords == {"rnd": "'rn'", "sat": "None", "loc": "loc", "ip": "ip"}


def test_scalar_split_retains_exact_three_piece_chain() -> None:
    function = _function("decomposition.py", "split_fp32")
    casts = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "to"
    ]
    assert len(casts) == 5
    for cast in casts:
        assert {keyword.arg: _name(keyword.value) for keyword in cast.keywords} == {
            "loc": "loc",
            "ip": "ip",
        }
    returns = [node for node in function.body if isinstance(node, ast.Return)]
    assert len(returns) == 1
    assert _name(returns[0].value) == "(big, small, tiny)"


@pytest.mark.parametrize(
    "function_name,product_count",
    (("accumulate_bf16x6_tile", 6), ("accumulate_bf16x6_residual", 5)),
)
def test_accumulation_uses_exact_smallest_first_product_order(
    function_name: str,
    product_count: int,
) -> None:
    function = _function("mma.py", function_name)
    gemms = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and _name(node.func) == "cute.gemm"
    ]
    assert [(_name(call.args[2]), _name(call.args[3])) for call in gemms] == [
        ("a_tiny", "b_big"),
        ("a_small", "b_small"),
        ("a_big", "b_tiny"),
        ("a_small", "b_big"),
        ("a_big", "b_small"),
        ("a_big", "b_big"),
    ][:product_count]
    for call in gemms:
        assert [_name(argument) for argument in call.args] == [
            "tiled_mma",
            "accumulator",
            _name(call.args[2]),
            _name(call.args[3]),
            "accumulator",
        ]
        assert {keyword.arg: _name(keyword.value) for keyword in call.keywords} == {
            "loc": "loc",
            "ip": "ip",
        }


def test_architecture_mma_constructors_retain_production_shapes() -> None:
    sm80 = _function("sm80/mma.py", "make_bf16_tiled_mma")
    sm80_source = ast.unparse(sm80)
    assert "MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))" in sm80_source
    assert "cute.make_layout((2, 2, 1))" in sm80_source
    assert "permutation_mnk=(32, 32, 16)" in sm80_source

    sm90 = _function("sm90/wgmma.py", "make_bf16_tiled_mma")
    sm90_source = ast.unparse(sm90)
    assert "(64, tile_n, 16)" in sm90_source
    assert "warpgroup_mma.OperandSource.RMEM" in sm90_source
    assert "cute.nvgpu.OperandMajorMode.K" in sm90_source
    assert "(tile_m // 64, 1, 1)" in sm90_source


def test_architecture_namespaces_reexport_shared_accumulation() -> None:
    expected = {
        "sm80/__init__.py": "nvalchemi_models._kernels.fastf32.sm80.mma",
        "sm90/__init__.py": "nvalchemi_models._kernels.fastf32.sm90.wgmma",
    }
    for relative_path, constructor_module in expected.items():
        tree = _tree(relative_path)
        export_assignment = next(
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "_EXPORT_MODULES"
                for target in node.targets
            )
        )
        assert isinstance(export_assignment, ast.Assign)
        exports = ast.literal_eval(export_assignment.value)
        public = {
            "accumulate_bf16x6_tile": "nvalchemi_models._kernels.fastf32.bf16x6.mma",
            "make_bf16_tiled_mma": constructor_module,
        }
        if relative_path.startswith("sm80/"):
            public["make_bf16_smem_layout_b"] = "nvalchemi_models._kernels.fastf32.sm80._layouts"
        assert exports == public


def test_public_signatures_keep_location_metadata_keyword_only() -> None:
    expected_positional = {
        ("decomposition.py", "split_fp32"): ["value"],
        ("decomposition.py", "split_fp32_pair"): ["value0", "value1"],
        ("mma.py", "accumulate_bf16x6_tile"): [
            "tiled_mma",
            "accumulator",
            "a_big",
            "a_small",
            "a_tiny",
            "b_big",
            "b_small",
            "b_tiny",
        ],
        ("mma.py", "accumulate_bf16x6_residual"): [
            "tiled_mma",
            "accumulator",
            "a_big",
            "a_small",
            "a_tiny",
            "b_big",
            "b_small",
            "b_tiny",
        ],
        ("sm80/mma.py", "make_bf16_tiled_mma"): [],
        ("sm90/wgmma.py", "make_bf16_tiled_mma"): ["tile_m", "tile_n"],
    }
    for (relative_path, function_name), positional in expected_positional.items():
        arguments = _function(relative_path, function_name).args
        assert [argument.arg for argument in arguments.args] == positional
        assert [argument.arg for argument in arguments.kwonlyargs] == ["loc", "ip"]
        assert all(
            isinstance(default, ast.Constant) and default.value is None
            for default in arguments.kw_defaults
        )


def test_complete_linear_kernels_expand_the_shared_bf16x6_ops() -> None:
    for architecture in ("sm80", "sm90"):
        path = _CORE / architecture / "grouped_gemm.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = [_name(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]

        assert calls.count("make_bf16_tiled_mma") == 1
        assert calls.count("split_fp32_pair") == 1
        if architecture == "sm80":
            # MR32 keeps the leading HMMA separate from five correction products.
            assert calls.count("accumulate_bf16x6_residual") == 1
            assert calls.count("cute.gemm") == 1
            assert "accumulate_bf16x6_tile" not in calls
        else:
            assert calls.count("accumulate_bf16x6_tile") == 1
            fp16_gemms = [
                node
                for branch in ast.walk(tree)
                if isinstance(branch, ast.If)
                and ast.unparse(branch.test) == "cutlass.const_expr(self.fp16x3)"
                for statement in branch.body
                for node in ast.walk(statement)
                if isinstance(node, ast.Call) and _name(node.func) == "cute.gemm"
            ]
            assert len(fp16_gemms) == calls.count("cute.gemm") == 3


def test_grouped_linear_compile_keys_specialize_the_static_path_width() -> None:
    for architecture in ("sm80", "sm90"):
        path = _CORE / architecture / "grouped_gemm.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        compile_key = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "_CompileKey"
        )
        fields = {
            node.target.id
            for node in compile_key.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        assert "path_width" in fields

        functions = {
            node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        }
        get_compiled = ast.unparse(functions["_get_compiled"])
        run_direction = ast.unparse(functions["run_direction"])
        assert "key.path_width" in get_compiled
        assert "path_width=path_width" in run_direction
        assert "path_width must be 96 or 128" in run_direction

    sm80 = (_CORE / "sm80" / "grouped_gemm.py").read_text(encoding="utf-8")
    assert "_NARROW_C_LAYOUT_ATOM = (32, 32)" in sm80
    assert "if self.path_width == _DEFAULT_PATH_WIDTH" in sm80
    assert "(8, self.path_width)" in sm80
    assert "sC = self.shared_storage_c(storage).c.get_tensor(c_layout)" in sm80
    assert "tCsC_mma[fragment_coord] = accumulators[fragment_coord]" in sm80
    assert "thread_n_vectors = math.gcd(_THREADS, n_vectors)" in sm80
    assert "(_THREADS // thread_n_vectors, thread_n_vectors)" in sm80


def test_single_route_kernels_keep_row_descriptors_out_of_the_launch_abi() -> None:
    for architecture in ("sm80", "sm90"):
        path = _CORE / architecture / "grouped_gemm.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = {
            node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        }

        dense_arguments = [item.arg for item in functions["kernel_dense"].args.args]
        routed_arguments = [item.arg for item in functions["kernel_routed"].args.args]
        assert "mRowTiles" not in dense_arguments
        assert "mRowTiles" in routed_arguments

        get_compiled = functions["_get_compiled"]
        compiled_source = ast.unparse(get_compiled)
        assert "compile_kernel(cute.compile, operation.run_dense" in compiled_source
        assert "if key.uses_row_descriptors" in compiled_source or (
            "if uses_row_descriptors" in compiled_source
        )


def test_complete_linear_kernels_keep_pipeline_control_outside_shared_op() -> None:
    sm90 = (_CORE / "sm90" / "grouped_gemm.py").read_text(encoding="utf-8")
    assert "cute.nvgpu.warpgroup.fence()" in sm90
    assert "cute.nvgpu.warpgroup.commit_group()" in sm90
    assert "cute.nvgpu.warpgroup.wait_group(0)" in sm90
    assert "mainloop_pipeline.consumer_wait(" in sm90
    assert "mainloop_pipeline.consumer_release(" in sm90

    sm80 = (_CORE / "sm80" / "grouped_gemm.py").read_text(encoding="utf-8")
    assert "cute.arch.cp_async_commit_group()" in sm80
    assert "cute.arch.cp_async_wait_group(0)" in sm80
