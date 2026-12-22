# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private context for FX tracing of complete calculations."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

__all__ = (
    "capture_derivative_route",
    "record_derivative_route",
    "trace_module_is_validated",
    "use_validated_trace_modules",
)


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
_VALIDATED_TRACE_MODULES: ContextVar[frozenset[int]] = ContextVar(
    "nvalchemi_models_validated_trace_modules", default=frozenset()
)


@contextmanager
def use_validated_trace_modules(modules: frozenset[int]) -> Iterator[None]:
    """Record which trace copies have their prepared state checked outside FX.

    Parameters
    ----------
    modules : frozenset of int
        Object identities of trace copies whose prepared state is checked outside FX.

    Returns
    -------
    contextlib.AbstractContextManager
        Context manager yielding None. Restore the previous set of validated
        module identities on exit.
    """
    token = _VALIDATED_TRACE_MODULES.set(modules)
    try:
        yield
    finally:
        _VALIDATED_TRACE_MODULES.reset(token)


def trace_module_is_validated(module: object) -> bool:
    """Return whether this FX trace copy can omit its in-graph checks.

    Parameters
    ----------
    module : object
        FX trace copy whose validation status is queried.

    Returns
    -------
    bool
        Whether the active context marks this module as externally validated.
    """
    return id(module) in _VALIDATED_TRACE_MODULES.get()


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
