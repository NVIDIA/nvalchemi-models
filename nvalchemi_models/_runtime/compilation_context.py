# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private context for identifying derivative capture during FX tracing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

__all__ = ("capture_derivative_route", "record_derivative_route")


@dataclass
class _RouteCapture:
    """Hold the derivative-route bit for one context-local symbolic trace.

    Attributes
    ----------
    used : bool
        Whether a public energy-derivative recipe ran while the context was
        active.
    """

    used: bool = False


_CURRENT_CAPTURE: ContextVar[_RouteCapture | None] = ContextVar(
    "nvalchemi_models_derivative_capture", default=None
)


@contextmanager
def capture_derivative_route() -> Iterator[_RouteCapture]:
    """Record whether a trace invokes the public energy-derivative path."""
    capture = _RouteCapture()
    token = _CURRENT_CAPTURE.set(capture)
    try:
        yield capture
    finally:
        _CURRENT_CAPTURE.reset(token)


def record_derivative_route() -> None:
    """Mark the current trace when it requests energy derivatives."""
    capture = _CURRENT_CAPTURE.get()
    if capture is not None:
        capture.used = True
