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

"""The kernel line's process-wide switches as ONE value: read, compare, log, set and restore.

The optimized load (``_backends.cute.loader.bind_own_switches``) writes the switches (``kernel_impl``, ``kernel_precision``, the attention
cutoff taper, ...) into module globals, so the LAST model loaded in a process decides how every earlier model's kernels run. The optimized load therefore binds
:func:`snapshot` to the model's config (:func:`bind`), and the runtime runs every predict under it (:func:`use`); :func:`guard` compares it
for a caller that wants an error instead (two models). Deliberate switching goes through :func:`use` (``switches.of(model)``),
the only sanctioned way.
"""

from __future__ import annotations

import contextlib
import logging
import weakref
from collections.abc import Callable, Iterator, Mapping
from typing import Any

_LOG = logging.getLogger(__name__)

# snapshot key -> ChiSettings field of the same name (the log lines read like the config); order = log order
KEYS = (
    "kernel_impl",
    "kernel_precision",
    "list_attn_capacity",
    "attn_cutoff_delta",
)
_CUTOFF = "attn_cutoff_delta"  # set only by a model that can reach the list-attention kernels

Snapshot = Mapping[str, Any]


class SwitchMismatch(RuntimeError):
    """The process-wide kernel switches differ from the ones a model was built with."""


def _core() -> dict[str, tuple[Callable[[], Any], Callable[[Any], None]]]:
    from nvalchemi_models.models.chi._backends.cute.attention import (
        list_attention as list_fused_attention,
    )
    from nvalchemi_models.models.chi._kernels import _operations as registry
    from nvalchemi_models.models.chi._layers.attention import cutoff as cutoff_mode

    lfa = list_fused_attention
    return {
        "kernel_impl": (registry.configured_kernel_impl, registry.set_kernel_impl),
        "kernel_precision": (lfa.kernel_precision, lfa.set_kernel_precision),
        "list_attn_capacity": (lfa.list_capacity, lfa.set_list_capacity),
        "attn_cutoff_delta": (
            lambda: float(cutoff_mode.attn_cutoff_delta()),
            cutoff_mode.set_attn_cutoff_delta,
        ),
    }


def _read() -> dict[str, Any]:
    prov = _core()
    return {k: prov[k][0]() for k in KEYS if k in prov}


def snapshot(*, cutoff: bool = True) -> dict[str, Any]:
    """The current value of every switch. ``cutoff=False`` leaves ``attn_cutoff_delta`` out (a torch-path model never reads the
    process taper width, so another model's value is not a mismatch for it)."""
    out = _read()
    if not cutoff:
        out.pop(_CUTOFF)
    return out


def diff(want: Snapshot, have: Snapshot | None = None) -> dict[str, tuple[Any, Any]]:
    """``{key: (wanted, current)}`` for every switch of ``want`` whose current value differs (``have`` default: :func:`snapshot`)."""
    have = _read() if have is None else have
    return {k: (v, have.get(k)) for k, v in want.items() if k in have and have[k] != v}


def describe(snap: Snapshot) -> str:
    """One line, ``key=value`` in :data:`KEYS` order."""
    return " ".join(f"{k}={snap[k]}" for k in KEYS if k in snap)


def check(want: Snapshot, *, who: str = "model") -> None:
    """Raise :class:`SwitchMismatch` naming the differing switches when the process no longer carries ``want``."""
    bad = diff(want)
    if bad:
        raise SwitchMismatch(
            f"the kernel switches changed since this {who} was built: "
            + ", ".join(f"{k} {a!r} -> {b!r}" for k, (a, b) in bad.items())
            + ". A model built later with other switches (the switches are process-wide, the last model built wins) would run this one "
            "under the wrong kernels. Build one such model per process, or wrap each model's calls in `with nvalchemi_models.models.chi._backends.cute.switches.of(model):`."
        )


def apply(snap: Snapshot) -> None:
    """Write ``snap``'s switches into the process."""
    prov = _core()
    for k in KEYS:
        if k in snap and k in prov:
            prov[k][1](snap[k])


@contextlib.contextmanager
def use(snap: Snapshot) -> Iterator[None]:
    """Run the body under ``snap`` and restore the previous switches afterwards (``switches.of(model)``)."""
    previous = snapshot(cutoff=_CUTOFF in snap)
    apply(snap)
    try:
        yield
    finally:
        apply(previous)


# The snapshot of a model is kept per CONFIG (the model's ``config``; the optimized load binds it): not an attribute, which
# would land in ``config.json``. Keyed by ``id`` (HF configs are unhashable) and dropped with the config.
_BOUND: dict[int, dict[str, Any]] = {}


def bind(cfg: Any, snap: Snapshot) -> None:
    """Record ``snap`` as the switches ``cfg``'s model was loaded with (``_backends.cute.loader.bind_own_switches``)."""
    key = id(cfg)
    if key not in _BOUND:
        weakref.finalize(cfg, _BOUND.pop, key, None)
    _BOUND[key] = {"snap": dict(snap), "logged": False}


def bound(cfg: Any) -> dict[str, Any] | None:
    """The snapshot bound to ``cfg`` (None for a config that never applied its switches)."""
    rec = _BOUND.get(id(cfg))
    return None if rec is None else rec["snap"]


def guard(cfg: Any) -> None:
    """The process still carries the switches ``cfg``'s model was bound with; logs
    them once at the first forward. A no-op for an unbound config."""
    rec = _BOUND.get(id(cfg))
    if rec is None:
        return
    check(rec["snap"])
    if not rec["logged"]:
        rec["logged"] = True
        log(rec["snap"], "first forward")


def _config_of(obj: Any) -> Any:
    return getattr(obj, "config", obj)


def of(model: Any) -> contextlib.AbstractContextManager:
    """Context manager: run the body under ``model``'s own kernel switches and restore the process's previous ones afterwards. The
    only sanctioned way to use two models built with different switches in one process."""
    snap = bound(_config_of(model))
    if snap is None:
        raise ValueError(
            "this model never bound its kernel switches (it was not loaded through _backends.cute.load_release)"
        )
    return use(snap)


def log(snap: Snapshot, where: str) -> None:
    """Log the switches once at INFO (a model build, a first step)."""
    _LOG.info("kernel switches (%s): %s", where, describe(snap))
