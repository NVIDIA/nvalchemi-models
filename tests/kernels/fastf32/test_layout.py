# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ownership and lazy-import contracts for the shared FastF32 core."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "nvalchemi_models/_kernels/fastf32"


FASTF32_MODULES = frozenset(
    {
        "nvalchemi_models._kernels.fastf32",
        "nvalchemi_models._kernels.fastf32.bf16x6",
        "nvalchemi_models._kernels.fastf32.bf16x6.decomposition",
        "nvalchemi_models._kernels.fastf32.bf16x6.mma",
        "nvalchemi_models._kernels.fastf32.bf16x6.packed_weights",
        "nvalchemi_models._kernels.fastf32.linear",
        "nvalchemi_models._kernels.fastf32.linear.custom_ops",
        "nvalchemi_models._kernels.fastf32.linear.module",
        "nvalchemi_models._kernels.fastf32.linear.plan",
        "nvalchemi_models._kernels.fastf32.linear.route_schedule",
        "nvalchemi_models._kernels.fastf32.registry",
        "nvalchemi_models._kernels.fastf32.runtime",
        "nvalchemi_models._kernels.fastf32.sm80",
        "nvalchemi_models._kernels.fastf32.sm80.backend",
        "nvalchemi_models._kernels.fastf32.sm80.grouped_gemm",
        "nvalchemi_models._kernels.fastf32.sm80.mma",
        "nvalchemi_models._kernels.fastf32.sm90",
        "nvalchemi_models._kernels.fastf32.sm90.backend",
        "nvalchemi_models._kernels.fastf32.sm90.grouped_gemm",
        "nvalchemi_models._kernels.fastf32.sm90.wgmma",
        "nvalchemi_models._kernels.fastf32.validation",
    }
)

# Only these device-function bodies require CuTe at import time. The matching
# facades are import-safe, but resolving their lazy attributes would import CuTe.
FASTF32_CUTE_BODY_MODULES = frozenset(
    {
        "nvalchemi_models._kernels.fastf32.bf16x6.decomposition",
        "nvalchemi_models._kernels.fastf32.bf16x6.mma",
        "nvalchemi_models._kernels.fastf32.sm80._layouts",
        "nvalchemi_models._kernels.fastf32.sm80.mma",
        "nvalchemi_models._kernels.fastf32.sm90.wgmma",
    }
)
FASTF32_LAZY_CUTE_FACADES = frozenset(
    {
        "nvalchemi_models._kernels.fastf32.bf16x6",
        "nvalchemi_models._kernels.fastf32.sm80",
        "nvalchemi_models._kernels.fastf32.sm90",
    }
)


def test_one_architecture_directory_per_shared_kernel_owner() -> None:
    assert CORE.is_dir(), "the shared FastF32 package must exist"
    for architecture in ("sm80", "sm90"):
        paths = sorted(path.relative_to(CORE).as_posix() for path in CORE.rglob(architecture))
        assert paths == [architecture]
        assert (CORE / architecture / "grouped_gemm.py").is_file()
        assert (CORE / architecture / "backend.py").is_file()


def test_shared_core_has_no_model_or_legacy_namespace_dependencies() -> None:
    assert CORE.is_dir(), "the shared FastF32 package must exist"
    for path in CORE.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                assert not name.startswith("fairchem"), (path, name)
                assert not name.startswith("nvalchemi_models.models"), (path, name)
                assert ".bf16x6.sm" not in name, (path, name)
                assert ".linear.sm" not in name, (path, name)


def test_private_fastf32_namespaces_add_no_torch_or_cute_imports() -> None:
    assert (CORE / "__init__.py").is_file(), "the internal facade must exist"
    subprocess.run(  # noqa: S603 - trusted static import-isolation test script
        [
            sys.executable,
            "-c",
            "\n".join(
                (
                    "import sys",
                    "import nvalchemi_models",
                    "baseline_modules = set(sys.modules)",
                    "import nvalchemi_models._kernels.fastf32",
                    "import nvalchemi_models._kernels.fastf32.bf16x6",
                    "import nvalchemi_models._kernels.fastf32.sm80",
                    "import nvalchemi_models._kernels.fastf32.sm90",
                    "assert not any(n == 'torch' or n.startswith('torch.') "
                    "for n in set(sys.modules) - baseline_modules)",
                    "assert 'cutlass' not in sys.modules",
                )
            ),
        ],
        check=True,
        cwd=ROOT,
    )


def _fastf32_static_exports(name: str) -> tuple[str, ...]:
    """Check device/packing exports without evaluating CuTe decorators."""
    assert name in FASTF32_CUTE_BODY_MODULES | {
        "nvalchemi_models._kernels.fastf32.bf16x6.packed_weights"
    }, name
    root = ROOT / "nvalchemi_models"
    source = root.joinpath(*name.split(".")[1:]).with_suffix(".py")
    tree = ast.parse(source.read_text())
    declarations = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets)
    ]
    assert len(declarations) == 1, name
    assert isinstance(declarations[0], ast.Tuple), name
    exports = ast.literal_eval(declarations[0])
    assert all(isinstance(export, str) for export in exports), name
    definitions = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    assert set(exports) <= definitions, name
    return exports


@pytest.mark.parametrize("name", sorted(FASTF32_MODULES))
def test_private_fastf32_modules_have_explicit_resolvable_exports(name: str) -> None:
    if name in FASTF32_CUTE_BODY_MODULES:
        _fastf32_static_exports(name)
        return

    module = importlib.import_module(name)
    assert isinstance(getattr(module, "__all__", None), tuple), name
    if name in FASTF32_LAZY_CUTE_FACADES:
        assert callable(module.__getattr__), name
        assert tuple(module._EXPORT_MODULES) == module.__all__, name
        assert all(export in dir(module) for export in module.__all__), name
        for export, target in module._EXPORT_MODULES.items():
            assert export in _fastf32_static_exports(target), (name, export, target)
    else:
        assert all(hasattr(module, export) for export in module.__all__), name


def test_fastf32_facades_do_not_export_raw_launch_tables() -> None:
    """Keep raw descriptors behind the prepared-plan interface."""
    root = ROOT / "nvalchemi_models"
    raw_parameters = {"row_tiles", "forward_work", "backward_work"}
    for name in sorted(FASTF32_MODULES):
        path = root.joinpath(*name.split(".")[1:])
        source = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        tree = ast.parse(source.read_text())
        exports = (
            _fastf32_static_exports(name)
            if name in FASTF32_CUTE_BODY_MODULES
            else importlib.import_module(name).__all__
        )
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in exports:
                parameters = {
                    argument.arg
                    for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                }
                assert not parameters & raw_parameters, (name, node.name)


def test_fastf32_raw_custom_ops_preserve_private_dispatcher_symbols() -> None:
    module = importlib.import_module("nvalchemi_models._kernels.fastf32.linear.custom_ops")
    assert module.__all__ == ()
    assert module.fastf32_grouped_linear._name == "_fastf32_grouped_linear"
    assert module.fastf32_grouped_linear_dx._name == "_fastf32_grouped_linear_dx"
