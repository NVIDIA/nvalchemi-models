# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public package imports defer heavy runtime and unrelated architectures."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _run_isolated_import(source: str) -> None:
    subprocess.run(  # noqa: S603 -- fixed interpreter and test-controlled source, without a shell
        [sys.executable, "-c", source],
        cwd=_REPOSITORY_ROOT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": ""},
        check=True,
        capture_output=True,
        text=True,
    )


def test_bare_and_models_namespace_imports_do_not_load_torch_or_architectures() -> None:
    _run_isolated_import(
        """
import sys
import nvalchemi_models

def assert_no_heavy_imports():
    for package in ('torch', 'warp', 'cuequivariance', 'cuequivariance_torch'):
        assert not any(name == package or name.startswith(package + '.') for name in sys.modules)
    assert not any(name.startswith('nvalchemi_models.models.') for name in sys.modules)

assert_no_heavy_imports()
assert 'nvalchemi_models.registry' not in sys.modules
import nvalchemi_models.models
assert_no_heavy_imports()
"""
    )


@pytest.mark.parametrize("architecture", ("aimnet2", "mace", "sevennet", "uma"))
def test_architecture_import_does_not_initialize_sibling_architectures(architecture: str) -> None:
    siblings = {"aimnet2", "mace", "sevennet", "uma"} - {architecture}
    sibling_check = "\n".join(
        f"assert not any(name == 'nvalchemi_models.models.{sibling}' or "
        f"name.startswith('nvalchemi_models.models.{sibling}.') for name in sys.modules)"
        for sibling in sorted(siblings)
    )
    _run_isolated_import(
        f"""
import sys
import nvalchemi_models.models.{architecture}
{sibling_check}
"""
    )
