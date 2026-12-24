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

"""The canonical runtime of a loaded ``ChiForAtomisticsBase``: :func:`load_reference` (the explicit reference run,
``release_bundles='reference'``) and the setup every runtime shares (options, the class rounding of the decoder weights, the precision
class's list-attention line). An optimized backend's loader builds on the same setup (``nvalchemi_models.models.chi._backends.cute.loader``)."""

from __future__ import annotations

import warnings
from typing import Any

import torch

from nvalchemi_models.models.chi._layers.attention.state import set_model_kernel_precision
from nvalchemi_models.models.chi._serving.runtime import OptimizedOptions, ServingRuntime
from nvalchemi_models.models.chi._serving.spec import precision_key

__all__ = ["KERNEL_PRECISION", "load_reference"]

# the list-attention line of each precision class
KERNEL_PRECISION = {False: "bf16", True: "six_term"}  # keyed by high_precision


def _resolve_options(
    high_precision: bool, options: OptimizedOptions | None, option_overrides: dict[str, Any]
) -> tuple[str, OptimizedOptions]:
    """The precision key and the run-time options of a load (``options`` with ``option_overrides`` set on it)."""
    cls = precision_key(high_precision)
    opts = options or OptimizedOptions()
    for k, v in option_overrides.items():
        if not hasattr(opts, k):
            raise TypeError(f"load_release: unknown option {k!r}")
        setattr(opts, k, v)
    opts.high_precision = cls == "high_precision"
    if opts.release_bundles not in ("auto", "reference"):
        raise ValueError(
            f"release_bundles must be 'auto' or 'reference', got {opts.release_bundles!r}"
        )
    return cls, opts


# The canonical_weights modes whose load warns when the decoder weights are not bf16 values. Under 'class' the rounding IS the defined
# semantics (every shipped checkpoint stores fp32 masters and is rounded at load): silent. Under 'stored' canonical execution computes a
# different function than optimized execution: one ClassWeightsWarning.
_WARNED_MODES = ("stored",)


def _prepare_model(model: Any, opts: OptimizedOptions) -> None:
    """The model side of a load: the class rounding of the decoder weights (``canonical_weights``) and the class's list-attention line."""
    if model is None:
        raise ValueError("load_release needs a loaded model")
    from nvalchemi_models.models.chi._serving.class_weights import (
        CANONICAL_WEIGHTS,
        ClassWeightsWarning,
        class_rounding_change,
        round_class_weights,
    )

    if opts.canonical_weights is not None and opts.canonical_weights not in CANONICAL_WEIGHTS:
        raise ValueError(
            f"canonical_weights must be one of {CANONICAL_WEIGHTS} or None, got {opts.canonical_weights!r}"
        )
    mode = (
        opts.canonical_weights or "class"
    )  # the default for ANY model: canonical and optimized execution compute one function
    changed, worst = class_rounding_change(model)
    if changed and mode in _WARNED_MODES:
        what = {
            "class": "this model's decoder weights were REPLACED IN PLACE by their class-rounded values (canonical_weights='class'); pass "
            "canonical_weights='stored' to keep them, at the cost of canonical execution computing a different function than optimized execution",
            "stored": "they are kept as stored (canonical_weights='stored'), so canonical and optimized execution compute different functions",
        }[mode]
        warnings.warn(
            f"{changed} decoder-linear weight tensors are not bf16 values (max relative rounding {worst:.2e}); optimized execution computes "
            f"with their bf16 rounding; {what}",
            ClassWeightsWarning,
            stacklevel=3,
        )
    if mode == "class":
        # canonical execution computes the function optimized execution's bf16 layer pack does (a no-op for bf16-representable weights)
        round_class_weights(model)
    # the explicit class decides the path-1 list-attention line (six_term for high_precision): the built model binds its own line per call, so
    # it is re-pointed here and a high_precision request never silently runs the export's bf16
    set_model_kernel_precision(model, KERNEL_PRECISION[bool(opts.high_precision)])


def load_reference(
    model: Any,
    high_precision: bool = False,
    device: str | torch.device = "cuda",
    *,
    options: OptimizedOptions | None = None,
    preset: str | None = None,
    **option_overrides: Any,
) -> ServingRuntime:
    """The canonical runtime of a loaded ``ChiForAtomisticsBase``: its ``predict`` serves canonical execution (the torch reference model), the explicit
    reference run ``release_bundles='reference'`` (the only value this loader takes; the default here).

    The arguments are those of ``nvalchemi_models.models.chi._backends.cute.load_release`` (``device`` is the model's own; ``preset``
    is recorded as ``loaded_preset``); ``option_overrides`` are :class:`OptimizedOptions` fields (``canonical_weights='class'`` rounds the
    decoder weights to the class's bf16 values in place, the function the kernel path computes).
    """
    del device  # the model's own device
    option_overrides.setdefault("release_bundles", "reference")
    cls, opts = _resolve_options(high_precision, options, option_overrides)
    if opts.release_bundles != "reference":
        raise ValueError(
            f"load_reference serves release_bundles='reference' only, got {opts.release_bundles!r}"
        )
    _prepare_model(model, opts)
    spec, facts = _facts_without_kernels(model)
    rt = ServingRuntime(
        model=model, spec=spec, facts=facts, pipeline=None, options=opts,
        unavailable_reason="release_bundles='reference' (canonical execution requested)",
    )  # fmt: skip
    rt.loaded_preset = preset
    return rt


def _facts_without_kernels(model):
    """``(spec-like, HeadFacts)`` when the kernel package cannot build a ``ModelSpec``: only the fields canonical execution reads."""
    from types import SimpleNamespace

    from nvalchemi_models.models.chi._serving import spec as S

    cfg = model.config
    name = S._head_group_name(model)
    hs = dict(cfg.heads[name])
    kind, slots = hs["kind"], list(hs["slots"])
    names = sorted(set(cfg.dataset_list))
    group = model.heads[name]
    facts = S.HeadFacts(
        name=name, kind=kind, slots=tuple(slots), dataset_names=tuple(names),
        dataset_to_slot=tuple(int(v) for v in group.dataset_to_slot.cpu().tolist()),
        dense_dead=S._dense_dead(cfg, names), intermediate=int(group.head.intermediate_size),
    )  # fmt: skip
    spec = SimpleNamespace(
        head_slots=len(slots),
        with_stress=kind.endswith("_stress"),
        head_kind=("gradient" if kind in S.GRAD_KINDS else "direct"),
    )
    return spec, facts
