# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capacity benchmark commands expose a stable command-line surface."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from tools.capacity import run
from tools.capacity._protocol import BenchmarkRequest, Execution, Timing


@pytest.mark.parametrize(
    "command",
    (
        "tools.capacity.run",
        "tools.capacity.plot",
    ),
)
def test_capacity_command_help_is_available(command: str) -> None:
    # `command` is parameterized from the fixed module list; sys.executable is the test interpreter.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", command, "--help"], text=True, capture_output=True, check=False
    )

    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_capacity_runner_reexports_request_protocol_types() -> None:
    assert run.BenchmarkRequest is BenchmarkRequest
    assert run.Execution is Execution
    assert run.Timing is Timing
    assert run.MODES == ("EFS", "training")


def test_capacity_plot_help_is_available_without_matplotlib(tmp_path) -> None:
    blocker = tmp_path / "sitecustomize.py"
    blocker.write_text(
        "import importlib.abc\n"
        "import sys\n"
        "class BlockMatplotlib(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'matplotlib' or fullname.startswith('matplotlib.'):\n"
        "            raise ModuleNotFoundError('Matplotlib unavailable for this test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockMatplotlib())\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(tmp_path), env.get("PYTHONPATH", ""))))

    # Invoke the fixed plot module with the active test interpreter and structured argv.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "tools.capacity.plot", "--help"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
