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

"""The attention cutoff contract of the v3 list attention: the SMOOTH cutoff (taper + logit cap), the only one. No route, config or bundle variant runs it."""

from __future__ import annotations

import math
from typing import Any

import torch

__all__ = [
    "CAP_KNEE",
    "CAP_LIMIT",
    "CAP_WIDTH",
    "CUTOFF_BUNDLES",
    "DEFAULT_DELTA",
    "HARD_MASK",
    "MODE",
    "SMOOTH_UNPORTED_BUNDLES",
    "attn_cutoff_delta",
    "attn_cutoff_mode",
    "check_logit_cap",
    "logit_cap",
    "logit_cap_grad",
    "logit_cap_grad2",
    "note_bundle_loaded",
    "set_attn_cutoff_delta",
    "taper",
    "taper_grad",
    "taper_grad2",
]

MODE = "smooth"
DEFAULT_DELTA = 0.5
# The process taper width the KERNELS run under (``model.attn_cutoff_delta``): set by the optimized load (``bind_own_switches``) and per
# call by the switch snapshot of the model being run (``switches.use``); the bundles read it through :func:`attn_cutoff_delta` on every call
# (a bundle whose kernels bake it at compile time keys its compiled modules on it).
_DELTA: float = DEFAULT_DELTA
CAP_KNEE = 8.0
CAP_WIDTH = 2.0
CAP_LIMIT = CAP_KNEE + CAP_WIDTH  # kappa = 10
HARD_MASK = -1.0e4  # the dense group's logit beyond c1 (part of the smooth contract)

# The bundles that form attention scores on chip; a new score-forming bundle joins this set in its install commit.
CUTOFF_BUNDLES = frozenset(
    {
        "list_attention_forward",
        "list_attention_backward",
        "list_attention_double_backward",
        "list_attention_forward_high_precision",
        "list_attention_backward_high_precision",
        "list_attention_double_backward_high_precision",
    }
)
# Of those, the ones whose kernels still evaluate the hard cutoff only (no ``ATTN_CUTOFF_SMOOTH``): they never load.
# Empty: every installed score-forming bundle is smooth-only; a future hard-only bundle is listed here until its smooth port.
SMOOTH_UNPORTED_BUNDLES: frozenset[str] = frozenset()


def _check_delta(delta: Any) -> float:
    d = float(delta)
    if not (d > 0.0 and math.isfinite(d)):
        raise ValueError(f"attn_cutoff_delta must be a finite value > 0, got {delta!r}")
    return d


def check_logit_cap(logit_cap: float) -> float:
    """``attn_logit_cap`` kappa: the kernels and the reference are compiled for kappa = 10; any other value raises."""
    if float(logit_cap) != CAP_LIMIT:
        raise ValueError(
            f"attn_logit_cap={logit_cap}: the kernels and the reference are built for kappa = {CAP_LIMIT} "
            f"(knee {CAP_KNEE}, width {CAP_WIDTH}); another cap needs a rebuild"
        )
    return CAP_LIMIT


def attn_cutoff_mode() -> str:
    """Always ``"smooth"``."""
    return MODE


def attn_cutoff_delta() -> float:
    """The current runtime taper width (default :data:`DEFAULT_DELTA`; :func:`set_attn_cutoff_delta`)."""
    return _check_delta(_DELTA)


def set_attn_cutoff_delta(delta: float, *, logit_cap: float | None = None) -> float:
    """Set the RUNTIME taper width (any time; the bundles read it on every call). Under CUDA-graph capture the value
    is baked into the captured params-tail fill: re-capture after changing it. ``logit_cap`` (``model.attn_logit_cap``),
    when given, is checked (:func:`check_logit_cap`)."""
    global _DELTA
    if logit_cap is not None:
        check_logit_cap(logit_cap)
    d = _check_delta(delta)
    _DELTA = d
    return d


def _module_modes(mod: Any) -> list[tuple[str, bool]]:
    mods = [mod, *getattr(mod, "_chi_bundle_siblings", {}).values()]
    return [
        (getattr(m, "__name__", "?"), bool(m.ATTN_CUTOFF_SMOOTH))
        for m in mods
        if hasattr(m, "ATTN_CUTOFF_SMOOTH")
    ]


def note_bundle_loaded(name: str, module: Any = None) -> None:
    """Loader hook (``registry._import_cute_module``; called BEFORE importing the bundle with ``module=None`` and after
    with the entry module): refuse a bundle without the smooth variant (:data:`SMOOTH_UNPORTED_BUNDLES`) and check every
    loaded file compiled ``ATTN_CUTOFF_SMOOTH``."""
    if name not in CUTOFF_BUNDLES:
        return
    if name in SMOOTH_UNPORTED_BUNDLES:
        raise RuntimeError(
            f"cutoff bundle {name!r} implements only the hard attention cutoff, which is not supported; "
            "it cannot load until its smooth port is installed"
        )
    if module is not None:
        bad = [n for n, smooth in _module_modes(module) if not smooth]
        if bad:
            raise RuntimeError(
                f"cutoff bundle {name!r}: files {bad} compiled without ATTN_CUTOFF_SMOOTH"
            )


# ----------------------------------------------------------------------------------------------------- torch side
def _taper_u(d: torch.Tensor, c, delta: float) -> torch.Tensor:
    return ((d - c) / float(delta) + 1.0).clamp(0.0, 1.0)


def taper(d: torch.Tensor, c, delta: float = DEFAULT_DELTA) -> torch.Tensor:
    """``t(d) = 1 - (3 u^2 - 2 u^3)``, ``u = clamp((d - (c - delta)) / delta, 0, 1)``: 1 inside ``c - delta``, 0 at /
    beyond ``c``. Exact autograd in ``d`` and ``c`` (C1: the clamp's zero derivative matches ``S'(0) = S'(1) = 0``)."""
    u = _taper_u(d, c, delta)
    return 1.0 - u * u * (3.0 - 2.0 * u)


def taper_grad(d: torch.Tensor, c, delta: float = DEFAULT_DELTA) -> torch.Tensor:
    """``t'(d) = -6 u (1 - u) / delta`` (``dt/dc = -t'``)."""
    u = _taper_u(d, c, delta)
    return -6.0 * u * (1.0 - u) / float(delta)


def taper_grad2(d: torch.Tensor, c, delta: float = DEFAULT_DELTA) -> torch.Tensor:
    """``t''(d) = -6 (1 - 2 u) / delta^2`` inside the ramp ``(c - delta, c)``, 0 outside (t is C1, not C2)."""
    u = _taper_u(d, c, delta)
    inside = (u > 0.0) & (u < 1.0)
    return torch.where(inside, -6.0 * (1.0 - 2.0 * u) / float(delta) ** 2, torch.zeros_like(u))


def logit_cap(x: torch.Tensor) -> torch.Tensor:
    """``x`` (bitwise) for ``|x| <= 8``, else ``sign(x) (8 + 2 tanh((|x| - 8) / 2))``."""
    a = x.abs()
    sat = torch.sign(x) * (CAP_KNEE + CAP_WIDTH * torch.tanh((a - CAP_KNEE) / CAP_WIDTH))
    return torch.where(a <= CAP_KNEE, x, sat)


def logit_cap_grad(x: torch.Tensor) -> torch.Tensor:
    """``cap'(x)``: 1 inside the knee, ``sech^2((|x| - 8) / 2)`` beyond."""
    th = torch.tanh((x.abs() - CAP_KNEE) / CAP_WIDTH)
    return torch.where(x.abs() <= CAP_KNEE, torch.ones_like(x), 1.0 - th * th)


def logit_cap_grad2(x: torch.Tensor) -> torch.Tensor:
    """``cap''(x)``: 0 inside the knee, ``-sign(x) sech^2(v) tanh(v)`` beyond (``v = (|x| - 8) / 2``; C2 at the knee)."""
    th = torch.tanh((x.abs() - CAP_KNEE) / CAP_WIDTH)
    return torch.where(
        x.abs() <= CAP_KNEE, torch.zeros_like(x), -torch.sign(x) * (1.0 - th * th) * th
    )
