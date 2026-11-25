# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Repository adapter for the installed bounded subprocess pump."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path


def run_with_bounded_stderr(
    arguments: Sequence[str],
    *,
    cwd: Path | None = None,
    forward_stdout_to_stderr: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a tool child with bounded stderr and optional machine-stdout capture.

    Parameters
    ----------
    arguments : Sequence[str]
        Argument vector passed directly to the child process without a shell.
    cwd : pathlib.Path or None, default=None
        Optional child working directory.
    forward_stdout_to_stderr : bool, default=False
        Forward child stdout to parent stderr instead of capturing machine output.

    Returns
    -------
    subprocess.CompletedProcess[str]
        Exit status, captured stdout when requested, and the final 4096 bytes of
        decoded stderr. Standard error is also forwarded live to the parent.

    Raises
    ------
    OSError
        If the child process cannot be started.
    RuntimeError
        If the child's output streams cannot be drained.
    """
    # The process launcher is shared by upstream-facing tools. Load Models only
    # when a caller actually launches a child, not while importing the launcher.
    from tools.converter._process import _run_bounded_process

    return _run_bounded_process(
        arguments,
        cwd=cwd,
        capture_stdout=not forward_stdout_to_stderr,
    )
