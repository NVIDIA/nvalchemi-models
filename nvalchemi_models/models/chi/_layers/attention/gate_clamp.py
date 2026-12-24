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

"""The radial-gate logit saturation of the v3 list attention: the soft clamp (C1 knee).

The per-image radial gate ``s_L[h] = sat(gq_i. (gk_j * phi(L)))`` is saturated at the cap ``c = 10``:

    sat(s) = s |s| <= a derivative 1
           = sign(s) (a + (c - a) tanh((|s| - a) / (c - a))) |s| > a derivative sech^2((|s| - a) / (c - a))

with the knee ``a = 9``. ``sat`` is C1 (value and derivative continuous at the knee), stays in ``(-c, c)`` and is
bit-identical to the input below the knee. Its derivative is a function of the saturated VALUE ``y`` too:
``1 - ((|y| - a) / (c - a))^2`` for ``|y| > a``.

Kernel side: every bundle file that forms the gate logit on chip defines the module constant ``RAD_CLAMP_SOFT_KNEE`` (the knee
it is compiled with); :func:`note_bundle_loaded` (called by the loaders) checks every loaded file's constant against
:data:`KNEE`. The capability flag :data:`SOFT_GATE_CLAMP_SUPPORTED` is True when every shipped gate bundle's source defines it
(:func:`bundle_supports_soft`, a source scan).

Torch side: :func:`gate_saturate` / :func:`soft_saturate`, :func:`soft_saturate_grad` (the closed-form derivative, for tests
and the kernels' oracles). Torch-only.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch

__all__ = [
    "CAP",
    "GATE_BUNDLES",
    "KNEE",
    "SOFT_GATE_CLAMP_SUPPORTED",
    "bundle_supports_soft",
    "gate_saturate",
    "note_bundle_loaded",
    "soft_gate_clamp_supported",
    "soft_saturate",
    "soft_saturate_grad",
]

CAP = 10.0  # attn_radial_gate_clamp: the kernels' compile-time cap
KNEE = (
    CAP - 1.0
)  # the knee a = cap - 1 (the model's rule too, so kernels and model agree by construction)

# The bundles that form the gate logit on chip (stable names under ``_kernels/``). Every one must implement the soft clamp
# for :data:`SOFT_GATE_CLAMP_SUPPORTED` to be True; a new gate bundle joins this set in its install commit.
GATE_BUNDLES = frozenset(
    {
        "list_attention_forward",
        "list_attention_backward",
        "list_attention_double_backward",
        "list_attention_forward_high_precision",
        "list_attention_backward_high_precision",
        "list_attention_double_backward_high_precision",
    }
)


def _kernels_root() -> Path:
    """The ``_kernels`` package directory (found by spec, without importing it or ``_cute``: both import this module)."""
    import importlib.util

    try:
        spec = importlib.util.find_spec(__name__.split("._", 1)[0] + "._kernels")
    except ImportError:  # the kernel package cannot be imported here: absent
        spec = None
    if (
        spec is None or not spec.submodule_search_locations
    ):  # no kernel package: every probe reports "not supported"
        return Path(__file__).resolve().parent / "__no_kernels__"
    return Path(next(iter(spec.submodule_search_locations)))


_BUNDLES = (
    _kernels_root()
)  # the kernels root (<root>/<arch>/<op>/); no op there: every probe reports "not supported"
# a file that clamps the gate logit at the module-level cap constant (``CLAMP = 10.0`` / ``GATE_CLAMP = 10.0``)
_CLAMP_DEF = re.compile(r"^(?:GATE_)?CLAMP\s*=\s*10\.0\b", re.MULTILINE)
_SOFT_DEF = re.compile(r"^RAD_CLAMP_SOFT_KNEE\s*=", re.MULTILINE)


def bundle_supports_soft(name: str) -> bool:
    """Whether bundle ``name``'s source implements the soft clamp: every file under ``_kernels/<arch>/<op>/kernel/`` that defines
    the cap constant (``CLAMP`` / ``GATE_CLAMP = 10.0``) also defines ``RAD_CLAMP_SOFT_KNEE``. A bundle that forms no
    gate logit trivially supports it."""
    dirs = sorted(d for d in _BUNDLES.glob(f"*/{name}") if d.is_dir())
    if not dirs:
        return False
    for f in sorted(f for d in dirs for f in d.rglob("*.py")):  # every <arch|common>/<op>/*.py
        text = f.read_text()
        if _CLAMP_DEF.search(text) and not _SOFT_DEF.search(text):
            return False
    return True


def soft_gate_clamp_supported() -> bool:
    """The kernel-side capability: every SHIPPED gate bundle (:data:`GATE_BUNDLES` whose directory is in the package) implements
    the soft clamp, and at least one is shipped (``test_gate_clamp.py``). A listed bundle whose directory is absent does not count."""
    shipped = [n for n in GATE_BUNDLES if any(d.is_dir() for d in _BUNDLES.glob(f"*/{n}"))]
    return bool(shipped) and all(bundle_supports_soft(n) for n in shipped)


SOFT_GATE_CLAMP_SUPPORTED: bool = soft_gate_clamp_supported()


def _module_knee(mod: Any) -> list[tuple[str, Any]]:
    mods = [mod, *getattr(mod, "_chi_bundle_siblings", {}).values()]
    return [
        (getattr(m, "__name__", "?"), m.RAD_CLAMP_SOFT_KNEE)
        for m in mods
        if hasattr(m, "RAD_CLAMP_SOFT_KNEE")
    ]


def note_bundle_loaded(name: str, module: Any = None) -> None:
    """Loader hook (``registry._import_cute_module``): refuse a gate bundle whose source does not implement the soft clamp,
    and check that the loaded files' ``RAD_CLAMP_SOFT_KNEE`` equal :data:`KNEE`. Call it BEFORE importing the bundle
    (``module=None``) and again after (with the entry module, whose ``_chi_bundle_siblings`` are checked too)."""
    if name not in GATE_BUNDLES:
        return
    if not bundle_supports_soft(name):
        raise RuntimeError(
            f"gate bundle {name!r} does not implement the soft radial-gate clamp (no RAD_CLAMP_SOFT_KNEE)"
        )
    if module is not None:
        bad = [(n, k) for n, k in _module_knee(module) if k != KNEE]
        if bad:
            raise RuntimeError(
                f"gate bundle {name!r}: files compiled with RAD_CLAMP_SOFT_KNEE {bad}, expected {KNEE}"
            )


# ----------------------------------------------------------------------------------------------------- torch side
def soft_saturate(s: torch.Tensor, knee: float = KNEE, cap: float = CAP) -> torch.Tensor:
    """``sat(s)``: ``s`` itself (bitwise) for ``|s| <= knee``, else ``sign(s) (knee + (cap - knee) tanh((|s| - knee) /
    (cap - knee)))``. Differentiable by plain autograd (``torch.where`` masks the unselected branch; tanh is finite
    everywhere)."""
    if not 0.0 < knee < cap:
        raise ValueError(f"soft gate clamp needs 0 < knee < cap, got knee={knee}, cap={cap}")
    a = s.abs()
    w = cap - knee
    sat = torch.sign(s) * (knee + w * torch.tanh((a - knee) / w))
    return torch.where(a <= knee, s, sat)


def soft_saturate_grad(s: torch.Tensor, knee: float = KNEE, cap: float = CAP) -> torch.Tensor:
    """``d sat / ds``: 1 for ``|s| <= knee``, ``sech^2((|s| - knee) / (cap - knee))`` beyond."""
    w = cap - knee
    t = torch.tanh((s.abs() - knee) / w)
    return torch.where(s.abs() <= knee, torch.ones_like(s), 1.0 - t * t)


def gate_saturate(s: torch.Tensor, cap: float = CAP, knee: float = KNEE) -> torch.Tensor:
    """The gate saturation (:func:`soft_saturate`)."""
    return soft_saturate(s, knee, cap)
