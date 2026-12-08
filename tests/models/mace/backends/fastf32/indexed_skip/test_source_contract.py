# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source contracts for MACE CuTe setup and the indexed BF16x6 kernels."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[6]
_KERNELS = _ROOT / "nvalchemi_models" / "models" / "mace" / "_kernels"
_PACKAGE = _KERNELS / "indexed_skip"
_SM80_KERNEL = _KERNELS / "sm80" / "indexed_skip.py"
_SM90_KERNEL = _KERNELS / "sm90" / "indexed_skip.py"
_SM80_LAYOUTS = {
    "exact_k64": ("self.tile_n", "_BLOCK_K", "_STAGES"),
    "hidden_radial_backward": ("_TILE_N", "_BLOCK_K", "_STAGES"),
    "hidden_radial_forward": ("_TILE_N", "_BLOCK_K", "_STAGES"),
    "indexed_skip": ("self.path_width", "self.block_k", "_STAGES"),
}
_SM90_ALLOCATOR_KERNELS = (
    "exact_k64",
    "full_radial_backward",
    "full_radial_forward",
    "indexed_skip",
)


def _tree(name: str) -> ast.Module:
    return ast.parse((_PACKAGE / name).read_text(encoding="utf-8"))


def _source(name: str) -> str:
    return (_PACKAGE / name).read_text(encoding="utf-8")


def _sm90_source() -> str:
    return _SM90_KERNEL.read_text(encoding="utf-8")


def _sm90_tree() -> ast.Module:
    return ast.parse(_sm90_source())


def _sm80_source() -> str:
    return _SM80_KERNEL.read_text(encoding="utf-8")


def _call_names(name: str) -> list[str]:
    return [ast.unparse(node.func) for node in ast.walk(_tree(name)) if isinstance(node, ast.Call)]


@pytest.mark.parametrize(
    ("arch", "name"),
    [("sm80", name) for name in _SM80_LAYOUTS]
    + [("sm90", name) for name in _SM90_ALLOCATOR_KERNELS],
)
def test_cute_allocator_and_layout_use_supported_namespaces(arch: str, name: str) -> None:
    source = (_KERNELS / arch / f"{name}.py").read_text(encoding="utf-8")
    assert "from cutlass.memory import SmemAllocator" in source
    assert "allocator = SmemAllocator()" in source
    assert "cutlass_utils.SmemAllocator" not in source
    if arch == "sm90":
        assert "from cutlass.tensor_utils import LayoutEnum" in source
        assert "cutlass_utils.LayoutEnum" not in source


def test_all_mace_cute_compile_sites_use_cold_compile_logging() -> None:
    logged_sites = 0
    for path in _KERNELS.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            call = ast.unparse(node.func)
            assert call != "cute.compile", f"{path.name}: missing cold compile logging"
            if call == "compile_kernel":
                assert ast.unparse(node.args[0]) == "cute.compile"
                logged_sites += 1
    assert logged_sites == 13


def test_mace_uses_the_shared_fastf32_validation_interfaces() -> None:
    misses = []
    for root in (_KERNELS, _KERNELS.parent / "_backends" / "fastf32"):
        for path in root.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ClassDef) and node.name == "_TensorGuard":
                    misses.append(f"{path.relative_to(_KERNELS.parent)}: local tensor guard")
                if isinstance(node, ast.FunctionDef) and node.name == "_check_guard_versions":
                    misses.append(f"{path.relative_to(_KERNELS.parent)}: local guard check")
                if not isinstance(node, ast.ImportFrom):
                    continue
                if node.module == "nvalchemi_models._kernels.fastf32.linear._validation":
                    misses.append(f"{path.relative_to(_KERNELS.parent)}: legacy validation import")
                if any(
                    alias.name in {"_ParameterBinding", "_current_cuda_stream_handle"}
                    for alias in node.names
                ) and (node.module or "").startswith("nvalchemi_models._kernels.fastf32."):
                    misses.append(f"{path.relative_to(_KERNELS.parent)}: legacy runtime import")
    assert not misses, "\n".join(misses)


@pytest.mark.parametrize(("name", "layout_args"), _SM80_LAYOUTS.items())
def test_sm80_kernels_share_the_attributed_weight_layout(
    name: str, layout_args: tuple[str, ...]
) -> None:
    tree = ast.parse((_KERNELS / "sm80" / f"{name}.py").read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "nvalchemi_models._kernels.fastf32.sm80"
        and any(alias.name == "make_bf16_smem_layout_b" for alias in node.names)
        for node in ast.walk(tree)
    )
    layout = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_make_smem_layout_b"
    )
    assert len(layout.body) == 1
    result = layout.body[0]
    assert isinstance(result, ast.Return) and isinstance(result.value, ast.Call)
    assert ast.unparse(result.value.func) == "make_bf16_smem_layout_b"
    assert tuple(ast.unparse(arg) for arg in result.value.args) == layout_args


def test_production_sources_have_no_experiment_dependency() -> None:
    """Keep production imports and operator names independent of campaign code."""
    paths = sorted(_PACKAGE.glob("*.py"))
    assert {path.name for path in paths} >= {"custom_ops.py", "dispatch.py", "plan.py"}
    combined = "\n".join(_source(path.name) for path in paths)
    assert "experiments." not in combined
    assert "mace_fastf32_under18" not in combined
    assert "_experimental_fastf32" not in combined
    assert "nvalchemi_models::_mace_fastf32_indexed_skip" in combined
    assert "nvalchemi_models::_mace_fastf32_indexed_skip_dx" in combined


def test_kernel_retains_qualified_tile_and_pipeline_schedule() -> None:
    """Guard the constants and Hopper pipeline operations that affect SASS."""
    source = _sm90_source()
    assert "_TILE_M = 64" in source
    assert "_DEFAULT_PATH_WIDTH = 128" in source
    assert "_SUPPORTED_PATH_WIDTHS = frozenset({96, _DEFAULT_PATH_WIDTH})" in source
    assert "_STAGES = 1" in source
    assert "_THREADS = 128" in source
    assert "_SUPPORTED_BLOCK_K = frozenset({32, 64})" in source
    assert "pipeline.PipelineTmaAsync.create(" in source
    assert "cute.nvgpu.warpgroup.fence()" in source
    assert "cute.nvgpu.warpgroup.commit_group()" in source
    assert "cute.nvgpu.warpgroup.wait_group(0)" in source


def test_kernel_composes_the_shared_bf16x6_device_operations() -> None:
    """Retain one split and one six-product accumulation expansion in the mainloop."""
    calls = [
        ast.unparse(node.func) for node in ast.walk(_sm90_tree()) if isinstance(node, ast.Call)
    ]
    assert calls.count("make_bf16_tiled_mma") == 1
    assert calls.count("split_fp32_pair") == 1
    assert calls.count("accumulate_bf16x6_tile") == 1


def test_compile_key_excludes_dynamic_row_and_task_counts() -> None:
    """Keep row/task counts dynamic within the full-tile or tail specialization."""
    compile_key = next(
        node
        for node in _sm90_tree().body
        if isinstance(node, ast.ClassDef) and node.name == "_CompileKey"
    )
    fields = [
        node.target.id
        for node in compile_key.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    ]
    assert fields == [
        "device_index",
        "architecture",
        "all_tiles_full",
        "block_k",
        "group_count",
        "path_width",
        "input_width",
        "output_width",
        "layouts",
    ]


def test_sm80_narrow_epilogue_keeps_the_width128_path_exact() -> None:
    """Retain the qualified N128 copy while safely tiling and storing N96."""
    source = _sm80_source()
    assert "_NARROW_C_LAYOUT_ATOM = (32, 32)" in source
    assert "math.gcd(_THREADS, n_vectors)" in source
    assert "self.path_width == _DEFAULT_PATH_WIDTH" in source
    assert "cute.autovec_copy(accumulators, tCsC_mma)" in source
    assert "tCsC_mma[fragment_coord] = accumulators[fragment_coord]" in source


def test_forward_and_dx_each_dispatch_one_direction_kernel() -> None:
    """Keep the one-launch forward and one-launch dX custom-op contract."""
    tree = _tree("custom_ops.py")
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name in ("fastf32_indexed_linear", "fastf32_indexed_linear_dx"):
        imports = [node for node in ast.walk(functions[name]) if isinstance(node, ast.ImportFrom)]
        calls = [
            ast.unparse(node.func)
            for node in ast.walk(functions[name])
            if isinstance(node, ast.Call)
        ]
        assert any(
            node.module == "nvalchemi_models.models.mace._kernels.indexed_skip.dispatch"
            and [alias.name for alias in node.names] == ["run_direction"]
            for node in imports
        )
        assert calls.count("run_direction") == 1


@pytest.mark.parametrize(
    ("capability", "architecture"), [((8, 0), "sm80"), ((9, 0), "sm90"), ((8, 6), None)]
)
def test_dispatchers_keep_architecture_imports_lazy_and_exact(
    monkeypatch, capability, architecture
) -> None:
    """Inspect chosen descriptors without importing device code on the host."""
    from types import SimpleNamespace

    import torch

    from nvalchemi_models._kernels.fastf32 import registry
    from nvalchemi_models.models.mace._kernels.indexed_skip import dispatch as indexed
    from nvalchemi_models.models.mace._kernels.radial.exact_k64 import dispatch as radial

    imports: list[str] = []
    original = registry.importlib.import_module
    runner = object()
    fake_kernel = SimpleNamespace(run_direction=runner)

    def import_module(name, *args, **kwargs):
        if name.startswith("nvalchemi_models.models.mace._kernels.sm"):
            imports.append(name)
            if name.endswith((".indexed_skip", ".exact_k64")):
                return fake_kernel
        return original(name, *args, **kwargs)

    monkeypatch.setattr(registry.importlib, "import_module", import_module)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: capability)
    device = torch.device("cuda", 99)
    try:
        if architecture is None:
            assert not indexed.supports_device(device)
            for dispatch in (indexed._direction_runner, radial._module_for_device):
                with pytest.raises(RuntimeError, match="found sm_86"):
                    dispatch(device)
            assert imports == []
            return
        assert indexed.supports_device(device)
        assert indexed.backend_for_device(device).endswith(architecture)
        assert radial.backend_for_device(device).endswith(architecture)
        prefix = f"nvalchemi_models.models.mace._kernels.{architecture}"
        assert all(name == f"{prefix}.backend" for name in imports)
        imports.clear()

        assert indexed._direction_runner(device) is runner
        assert radial._module_for_device(device) is fake_kernel
        assert indexed._direction_runner(device) is runner
        assert radial._module_for_device(device) is fake_kernel
        assert imports == [f"{prefix}.indexed_skip", f"{prefix}.exact_k64"]
    finally:
        indexed._direction_runner.cache_clear()
        radial._module_for_device.cache_clear()


def test_gpu_dynamic_row_test_imports_existing_architecture_modules() -> None:
    """Resolve the GPU test's f-string targets without importing CUDA or CuTe."""
    from nvalchemi_models.models.mace._kernels._registry import get_backend_for_capability

    tree = ast.parse(Path(__file__).with_name("test_gpu.py").read_text(encoding="utf-8"))
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "importlib.import_module"
    ]
    assert len(imports) == 1
    template = imports[0].args[0]
    assert isinstance(template, ast.JoinedStr)
    for major, minor in ((8, 0), (9, 0)):
        values = {"major": major, "minor": minor}
        module = "".join(
            part.value if isinstance(part, ast.Constant) else str(values[part.value.id])
            for part in template.values
        )
        target = _ROOT.joinpath(*module.split(".")).with_suffix(".py")
        assert target.is_file(), f"GPU qualification imports missing module: {module}"
        assert module == get_backend_for_capability((major, minor)).indexed_skip_module
