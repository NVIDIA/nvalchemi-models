# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-call route / fallback report of the release steps (the periodic dense step, ``periodic_dense_step.ExternalGeometryStep``).

No eager fallback on the kernel path: a torch route behind a CUDA kernel call RAISES (:func:`strict`); the torch references
run only in an explicit reference run (``kernel_impl=reference``, a CPU device, the ``allow_reference_stages`` opt-in, or training after
:func:`set_torch_fallback_allowed`). A silent fallback (a plan stage routed to its torch reference, the fused FUSED_EMBEDDING forward not taken on a
rectangular list, the column scatter on its torch pair when the kernel does not take the input) would let an A/B time a no-op without knowing.
This module is the one reporting path:

* a **by-design** route (an explicit table, :data:`BY_DESIGN`, one reason each) is recorded in ``RouteReport.by_design`` and never raises;
* an **unexpected** fallback (an in-contract input that missed its kernel) is recorded in ``RouteReport.fallback_reasons`` (count per reason),
  logged once per reason, and raises :class:`KernelFallback` unless the run is an explicit reference run (:func:`strict`);
* a **refusal** (an over-capacity or unsupported-architecture entry error raised by another producer) is recorded with :meth:`RouteReport.note_refusal`
  (no raise here: the producer raises its own error), so one ``summary`` lists all three.

The step holds one :class:`RouteReport` (``step.route_report``) and runs its calls inside ``with report.active:``, which lets the
process-global kernel wrappers (``list_col_gather``) report through :func:`note_fallback` without a handle. Outside an active report nothing is
recorded and nothing raises: the wrappers keep their behaviour for every other caller.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

log = logging.getLogger(__name__)

FORCE_STRICT = False  # tests: strict over the implicit lenient cases (training, a CPU device); patched, never set by a caller

# By-design routes: key -> why this is not a fallback. ONE place; a key outside this table is an unexpected fallback.
BY_DESIGN: dict[str, str] = {
    "embedding.fused_embedding_off.wide_shortcut": (
        "the wide group runs as list math (long_range_via_list): the fused FUSED_EMBEDDING forward takes the square group-1 geometry only"
    ),
    "embedding.fused_embedding.out_of_gated_range": (
        "the fused FUSED_EMBEDDING forward is gated to the shapes it was compiled and validated for (D, rows, slots, dense cutoff, G / NB / HD); a call outside "
        "that range runs the unfused native moments + readout (stages stay native), never an ungated kernel"
    ),
    "list_col_gather.col_scatter_add.kernel_impl_reference": (
        "kernel_impl=reference forces the torch pair of the column scatter-add"
    ),
    "list_col_gather.segsum.kernel_impl_reference": "kernel_impl=reference forces the torch segmented sum",
    "list_col_gather.segsum.fp64": (
        "an fp64 gradient (the fp64 anchor / reference model) is outside the segmented-sum kernel's dtype contract: the torch sum is the reference"
    ),
}


# plan.options["fused_embedding_miss"] codes (set where the miss is decided, embedding._pick_fused_embedding) that are by design; any other / missing code is UNEXPECTED
FUSED_EMBEDDING_MISS_BY_DESIGN = {
    "out_of_gated_range": "embedding.fused_embedding.out_of_gated_range"
}


class KernelFallback(RuntimeError):
    """Raised when an in-contract kernel call would fall back to a reference route outside an explicit reference run (:func:`strict`)."""


class Refusal(Exception):
    """Mixin base of every REFUSAL of a release step (an over-capacity, an unsupported GPU architecture ...): carries a machine-readable ``code``
    and the ``entry`` that refused. Subclass it next to the exception base the caller already catches, e.g. ``class WideCutoffRefused(Refusal,
    NotImplementedError)``, and call :func:`record_refusal` before raising; a refusal is not a fallback and never counts as one."""

    code: str = "refused"
    entry: str = ""

    def __init__(
        self, message: str = "", *, code: str | None = None, entry: str | None = None, **fields: Any
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if entry is not None:
            self.entry = entry
        self.fields = fields


class RuntimeRefused(Refusal, RuntimeError):
    """A REFUSAL raised by the inference runtime:
    ``code`` the refusing layer's stable code (a plan refusal's ``BundleUnsupported.code``: ``arena_capacity``, ``memory_budget``...; an
    envelope edge; a route's own code), the refusing exception the ``__cause__``. Still a ``RuntimeError`` (the type raised before), so
    ``except RuntimeError`` callers keep working; catch this class to read the code."""

    entry = "OptimizedRuntime.predict"


class ReleaseEnvelopeRefused(RuntimeRefused):
    """The release runtime refused a shape at an edge of the inference envelope (``rows_below_min`` / ``rows_above_max`` / ``slots_above_max``, the
    ``BundleUnsupported.code`` of the plan, kept as ``__cause__``). Raised by ``OptimizedRuntime.predict``, with a once-per-(code, model) warning
    and an entry in the route report's ``refusals``. ``limit`` (in ``fields``) is the envelope bound."""

    entry = "OptimizedRuntime.predict"


class DensePeriodicRefused(ReleaseEnvelopeRefused, ValueError):
    """A periodic sample whose dataset has the dense head group live, under ``dense_periodic: plain`` (code ``dense_periodic_plain``): the dense
    group is molecular-only (min-image), so neither the release path nor canonical execution serves it; the remedy is ``dense_periodic: image_sum`` (the
    periodic dense route). Raised in EVERY mode (no torch fallback exists). Also a ``ValueError``: the type ``check_dense_not_periodic`` raised
    before, so existing callers keep catching it."""

    code = "dense_periodic_plain"


class PeriodicDenseRouteRefused(RuntimeRefused):
    """The periodic dense release route refused ONE system (``OptimizedRuntime.predict``): ``code`` is the route's own refusal code (``memory_budget``: the plan's saved-state budget or a device
    out-of-memory inside the step, the message says which; ``periodic_slots``, ``periodic_tiles_size``, ...), ``periodic_dense_refused``
    when the refusal had none (arch not gated, several systems per call, no kernel package); the route's exception is the ``__cause__``.
    Still a ``RuntimeError`` (the type raised before)."""

    code = "periodic_dense_refused"
    entry = "OptimizedRuntime.predict (periodic dense)"


REFUSALS: list[
    dict
] = []  # process-wide refusal records (a refusal can be raised before any step / report exists)


def refusal_record(exc: BaseException) -> dict:
    """The record of a refusal: ``code``, ``entry``, ``message``, ``type`` and the extra ``fields`` (arch, bound, remedy ...)."""
    return {
        "code": getattr(exc, "code", type(exc).__name__),
        "entry": getattr(exc, "entry", ""),
        "type": type(exc).__name__,
        "message": str(exc),
        **dict(getattr(exc, "fields", {}) or {}),
    }


def record_refusal(exc: BaseException) -> None:
    """Record a refusal in the process-wide list and, if a step call is in progress, in its report. Call it right before raising; it never raises."""
    rec = refusal_record(exc)
    REFUSALS.append(rec)
    r = active_report()
    if r is not None:
        r.refusals.append(rec)
    log.warning("chi: refused (%s): %s", rec["code"], rec["message"])


# TRAINING: the trainers' entry points switch it on, so a training step on a
# GPU a kernel does not cover keeps its torch reference (warned once). Process-global; the test suite's conftest restores it.
_TORCH_FALLBACK_ALLOWED = False
# explicit reference contexts (:func:`reference_allowed`): the allow_reference_stages opt-in of the release runtime and the tests' oracles
_REFERENCE_OK: list[str] = []


def set_torch_fallback_allowed(on: bool) -> None:
    """The trainers' switch (``trainers/*`` entry points): a torch reference route behind a missed kernel is warned, not refused."""
    global _TORCH_FALLBACK_ALLOWED
    _TORCH_FALLBACK_ALLOWED = bool(on)


def torch_fallback_allowed() -> bool:
    return _TORCH_FALLBACK_ALLOWED


@contextlib.contextmanager
def reference_allowed(why: str):
    """An EXPLICIT reference context (an opt-in the caller asked for, e.g. ``OptimizedOptions.allow_reference_stages``): torch routes inside it are
    reported, not refused."""
    _REFERENCE_OK.append(why)
    try:
        yield
    finally:
        _REFERENCE_OK.pop()


def strict(device: Any = None) -> bool:
    """No eager fallback: a torch route behind a kernel call REFUSES unless this is an explicit reference run: ``kernel_impl=
    reference``, a non-CUDA ``device`` (or no CUDA device in the process), an active :func:`reference_allowed` context, or training
    (:func:`set_torch_fallback_allowed`). The two EXPLICIT reference runs (``kernel_impl=reference``, a :func:`reference_allowed` context) are
    never refused; :data:`FORCE_STRICT` (a test patch) forces strict over the implicit lenient cases (training, a CPU device)."""
    from nvalchemi_models.models.chi._kernels._operations import kernel_impl

    if _REFERENCE_OK or kernel_impl() == "reference":
        return False
    if FORCE_STRICT:
        return True
    if _TORCH_FALLBACK_ALLOWED:
        return False
    import torch

    if device is not None and torch.device(device).type != "cuda":
        return False
    return torch.cuda.is_available()


_ACTIVE: list[RouteReport] = []


def active_report() -> RouteReport | None:
    """The report of the step call in progress (innermost), or None."""
    return _ACTIVE[-1] if _ACTIVE else None


TORCH_ROUTES: dict[
    str, int
] = {}  # process-wide: "<stage>: <reason>" -> count of every torch route reported (a call outside any step has no report)
_TORCH_SAID: set[str] = set()


def report_torch_route(
    stage: str, reason: str, *, by_design: str | None = None, device: Any = None
) -> None:
    """THE reporting point of a stage / bundle that runs on its torch reference instead of its CuTe kernel.

    AUTO (the default): one WARNING per ``(stage, reason)`` per process naming the stage, the reason and that the result comes from the torch path
    (``by_design``: a :data:`BY_DESIGN` key whose text is quoted in the warning; it changes the wording, never whether the route is reported).
    Raises :class:`KernelFallback` unless the run is an explicit reference run (:func:`strict`, ``device`` the call's). Counted process-wide in :data:`TORCH_ROUTES` and, inside a step, in the
    active report (``fallback_reasons`` / ``by_design``)."""
    text = f"{stage}: {reason}"
    TORCH_ROUTES[text] = TORCH_ROUTES.get(text, 0) + 1
    if text not in _TORCH_SAID:
        _TORCH_SAID.add(text)
        why = BY_DESIGN.get(by_design, "") if by_design else ""
        log.warning(
            "chi: %s runs on the TORCH reference path (%s)%s: the result of this stage comes from torch, not the CuTe kernel "
            "(an explicit reference run; a kernel call refuses it)",
            stage, reason, f"; by design: {why}" if why else "",
        )  # fmt: skip
    r = active_report()
    if r is not None:
        if by_design is not None and by_design in BY_DESIGN:
            r.by_design[by_design] = r.by_design.get(by_design, 0) + 1
        else:
            r.fallback_reasons[text] = r.fallback_reasons.get(text, 0) + 1
        if (
            device is None
        ):  # inside a step: the step's device (a CPU / gloo step on a GPU host is a reference run)
            device = getattr(r, "device", None)
    if strict(device):
        raise KernelFallback(
            f"{text}: no torch fallback behind a kernel call (canonical execution runs the torch reference / "
            "kernel_impl='reference')"
        )


def note_plan_stages(stage: str, plan: Any, device: Any = None) -> None:
    """Report every stage of ``plan`` (a bundle ``Plan``) whose ``impl`` is ``reference`` through :func:`report_torch_route`; the stage's
    ``<stage>.<internal>.reference`` key in :data:`BY_DESIGN` (if any) only changes the wording."""
    for st in getattr(plan, "stages", ()) or ():
        if getattr(st, "impl", "native") != "reference":
            continue
        internal = getattr(
            getattr(st, "internal", None), "name", str(getattr(st, "internal", "?"))
        ).lower()
        key = f"{stage}.{internal}.reference"
        reason = getattr(st, "reason", None) or "torch reference route"
        report_torch_route(
            f"{stage}.{internal}",
            reason,
            by_design=key if key in BY_DESIGN else None,
            device=device,
        )


def note_fallback(stage: str, reason: str, device: Any = None) -> None:
    """Report an unexpected fallback: to the active report, else (outside a step) to the process-wide one; warns once, raises unless the run is an
    explicit reference run (:func:`strict`)."""
    r = active_report()
    if r is not None:
        r.note_fallback(stage, reason, device)
    else:
        report_torch_route(stage, reason, device=device)


_BY_DESIGN_SAID: set[str] = set()


def note_by_design(key: str) -> None:
    """Report a by-design route: to the active report, else (outside a step) one INFO line per key per process. Never raises (a by-design route is
    one the caller asked for or the contract excludes: kernel_impl=reference, an fp64 reference run)."""
    r = active_report()
    if r is not None:
        r.note_by_design(key)
    elif key not in _BY_DESIGN_SAID:
        _BY_DESIGN_SAID.add(key)
        log.info("chi: torch route by design (%s): %s", key, BY_DESIGN.get(key, ""))


class RouteReport:
    def __init__(self, name: str = "step", device: Any = None) -> None:
        self.name = name
        self.device = device  # the producer's device (strict() reads it when a call names none)
        self.fallback_reasons: dict[str, int] = {}
        self.by_design: dict[str, int] = {}
        self.refusals: list[dict] = []
        self._said: set[str] = set()

    @contextlib.contextmanager
    def active(self):
        """Make this report the target of the module-level :func:`note_fallback` / :func:`note_by_design` for the duration of a step call."""
        _ACTIVE.append(self)
        try:
            yield self
        finally:
            _ACTIVE.pop()

    def note_by_design(self, key: str) -> None:
        if key not in BY_DESIGN:
            raise KeyError(
                f"route_report.BY_DESIGN has no entry {key!r}: add it with its reason, or report it with note_fallback"
            )
        self.by_design[key] = self.by_design.get(key, 0) + 1

    def note_fallback(self, stage: str, reason: str, device: Any = None) -> None:
        text = f"{stage}: {reason}"
        n = self.fallback_reasons.get(text, 0)
        self.fallback_reasons[text] = n + 1
        if n == 0 and text not in self._said:
            self._said.add(text)
            log.warning("chi %s: kernel fallback (%s)", self.name, text)
        if strict(device if device is not None else self.device):
            raise KernelFallback(
                f"{text}: no torch fallback behind a kernel call (run the torch reference explicitly: kernel_impl='reference')"
            )

    def note_refusal(self, exc: BaseException) -> None:
        """Record a refusal raised by another producer (capacity, unsupported GPU): listed in :meth:`summary`, nothing raised here."""
        rec = refusal_record(exc)
        self.refusals.append(rec)
        REFUSALS.append(rec)

    def note_plan(self, stage: str, plan: Any, *, fused_embedding_requested: bool = False) -> None:
        """Report the stages of a built plan that are not on their native kernel, and a fused FUSED_EMBEDDING that was asked for but not chosen.

        ``plan.stages`` entries carry ``impl`` (``native`` | ``reference``), ``reason`` and ``internal`` (an enum); ``plan.options['impl']`` names the
        chosen rows (``fused_embedding`` present = the fused FUSED_EMBEDDING forward) and ``plan.notes`` carries ``fused_embedding: <why not>``. A stage whose key (``<stage>.<internal>``) is
        in :data:`BY_DESIGN` is by design.
        """
        for st in getattr(plan, "stages", ()) or ():
            if getattr(st, "impl", "native") == "native":
                continue
            internal = getattr(
                getattr(st, "internal", None), "name", str(getattr(st, "internal", "?"))
            ).lower()
            key = f"{stage}.{internal}.reference"
            if key in BY_DESIGN:
                self.note_by_design(key)
            else:
                self.note_fallback(
                    f"{stage}.{internal}", getattr(st, "reason", None) or "torch reference route"
                )
        if fused_embedding_requested:
            opts = getattr(plan, "options", None) or {}
            if "fused_embedding" not in (opts.get("impl") or {}):
                why = next(
                    (
                        n
                        for n in (getattr(plan, "notes", ()) or ())
                        if str(n).startswith("fused_embedding:")
                    ),
                    "fused_embedding: no reason recorded",
                )
                key = FUSED_EMBEDDING_MISS_BY_DESIGN.get(opts.get("fused_embedding_miss"))
                if key is not None:
                    self.note_by_design(key)
                else:
                    self.note_fallback(f"{stage}.fused_embedding", str(why))

    def summary(self) -> dict:
        """Everything the step reported: unexpected fallbacks, by-design routes, refusals, and the process-global kernel route counters."""
        routes: dict[str, Any] = {}
        from nvalchemi_models.models.chi._backends.cute.attention.list_column_gradient import (
            col_scatter_routes,
        )

        routes["col_scatter_add"] = col_scatter_routes()
        return {
            "fallbacks": dict(self.fallback_reasons),
            "by_design": {
                k: {"count": n, "why": BY_DESIGN.get(k, "")} for k, n in self.by_design.items()
            },
            "refusals": list(self.refusals),
            "refusals_process": list(REFUSALS),
            "routes": routes,
        }
