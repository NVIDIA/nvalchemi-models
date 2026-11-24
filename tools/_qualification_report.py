# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Shared atomic JSON report output for qualification command line tools."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def write_qualification_report(
    output: Path, report: dict[str, Any], *, allow_nan: bool = True
) -> str:
    """Atomically persist and print one serialized qualification report.

    Parameters
    ----------
    output : pathlib.Path
        Destination path selected by the command line.
    report : dict[str, Any]
        Fully assembled successful or failed report.
    allow_nan : bool, optional
        Whether Python's JSON encoder may emit nonstandard NaN values.

    Returns
    -------
    str
        The exact JSON text written to the destination and printed to stdout.
    """
    serialized = json.dumps(report, sort_keys=True, indent=2, allow_nan=allow_nan)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(serialized)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(serialized)
    return serialized
