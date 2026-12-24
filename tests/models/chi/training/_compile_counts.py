# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile counts of the training tests: the recompiles and graphs Dynamo made since the last reset.

``torch._dynamo.utils.counters["recompiles"]`` is never incremented by Dynamo (it stays empty whatever recompiles), so the recompiles are
counted from Dynamo's "recompiles" log records; ``counters["stats"]["unique_graphs"]`` counts the graphs.
"""

from __future__ import annotations

import logging

import torch


class _RecompileEvents(logging.Handler):
    """Counts the "Recompiling function" records of Dynamo's recompiles log."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if "Recompiling function" in record.getMessage():
            self.count += 1


_EVENTS = _RecompileEvents()


def reset_compile_counts() -> None:
    """Clear Dynamo's counters and start counting its recompile log records from zero."""
    torch._dynamo.utils.counters.clear()
    torch._logging.set_logs(recompiles=True)
    logger = logging.getLogger("torch._dynamo.guards.__recompiles")
    if _EVENTS not in logger.handlers:
        logger.addHandler(_EVENTS)
    _EVENTS.count = 0


def logged_recompiles() -> int:
    """The recompile log records since :func:`reset_compile_counts`."""
    return _EVENTS.count


def counter_recompiles() -> int:
    """What ``counters["recompiles"]`` holds (always zero: Dynamo does not increment it)."""
    return sum(torch._dynamo.utils.counters["recompiles"].values())


def compile_counts() -> tuple[int, int]:
    """``(recompiles, unique graphs)`` since :func:`reset_compile_counts`: the larger of the counter and the logged recompile events."""
    return max(counter_recompiles(), _EVENTS.count), torch._dynamo.utils.counters["stats"][
        "unique_graphs"
    ]
