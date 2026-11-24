# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared private result helpers for capacity failures and CUDA OOM handling."""

from __future__ import annotations

from typing import Any


class _CompileFailed(RuntimeError):
    """The selected compiled execution could not be constructed or evaluated."""


def compile_failure_result(error: BaseException) -> dict[str, Any]:
    """Build the shared JSON-compatible result fragment for compile failure.

    Parameters
    ----------
    error : BaseException
        Compilation or compiled-execution error whose message is recorded.

    Returns
    -------
    dict[str, Any]
        Result fields marking ``COMPILE_FAILED`` with the error and reason text
        and no validation outputs.
    """
    reason = str(error)
    return {
        "status": "COMPILE_FAILED",
        "validation_outputs": None,
        "error": reason,
        "reason": reason,
    }


def is_cuda_oom(error: BaseException) -> bool:
    """Recognize CUDA allocator failures exposed by Python or native extensions.

    Parameters
    ----------
    error : BaseException
        Error whose rendered message is checked for known CUDA out-of-memory
        indicators.

    Returns
    -------
    bool
        ``True`` when the message contains a recognized CUDA allocation failure
        marker; otherwise ``False``.
    """
    message = str(error).lower()
    return "out of memory" in message or "cudaerrormemoryallocation" in message


def failure_result(reason: str, *, status: str = "FAIL") -> dict[str, Any]:
    """Build a failed child outcome with empty validation and timing fields.

    Parameters
    ----------
    reason : str
        Human-readable failure description.
    status : str, optional
        Result status, defaulting to ``FAIL``.

    Returns
    -------
    dict[str, Any]
        Flat failure response carrying the supplied status, error, and reason.
    """
    return {"status": status, "validation_outputs": None, "error": reason, "reason": reason}


def skipped_after_oom_result() -> dict[str, Any]:
    """Build the response used when a smaller point exhausted CUDA memory.

    Returns
    -------
    dict[str, Any]
        ``SKIPPED_AFTER_OOM`` outcome with no validation or timing measurements.
    """
    return {
        "status": "SKIPPED_AFTER_OOM",
        "validation_outputs": None,
        "reason": "smaller point exhausted CUDA memory",
    }
