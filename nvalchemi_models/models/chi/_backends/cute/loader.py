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

"""Loading an HF export for the path-2 runtime: export dir -> model + ``ModelSpec`` + weight packs -> pipeline."""

from __future__ import annotations

import logging
from typing import Any

import torch

from nvalchemi_models.models.chi._backends.cute.runtime import (
    ARCH_UNSUPPORTED,
    DSL_VERSION_UNSUPPORTED,
    OptimizedRuntime,
    _runtime_refusal,
    arch_unsupported_reason,
    kernel_switches,
    pipeline_refusal,
)
from nvalchemi_models.models.chi._backends.cute.spec import (
    build_model_spec,
    build_pipeline,
    kernel_package,
    preset_head_slots,
)
from nvalchemi_models.models.chi._layers.attention.cutoff import check_logit_cap
from nvalchemi_models.models.chi._serving.loader import (
    _facts_without_kernels,
    _prepare_model,
    _resolve_options,
)
from nvalchemi_models.models.chi._serving.runtime import OptimizedOptions
from nvalchemi_models.models.chi._serving.spec import ModelOutsideContract

__all__ = [
    "load_release",
]

logger = logging.getLogger("nvalchemi_models.models.chi._backends.cute")


def dsl_unaccepted_reason() -> str | None:
    """The kernel registry's :func:`dsl_unaccepted_reason` (module-level here so a test can stand in a version)."""
    from nvalchemi_models.models.chi._kernels import _operations as registry

    return registry.dsl_unaccepted_reason()


def bind_own_switches(model: Any) -> None:
    """Make the process switches the optimized path reads this model's, and bind them to its config for every predict
    (``runtime._under_own_switches``): its config's list-attention line (the precision class's, :func:`_prepare_model` set it), list
    capacity and, for a model that runs the fused list layer, attention taper width, and the kernel implementation ``auto`` (the release
    routes refuse under ``reference``). The only writer of the kernels' process state. A process without the kernel package has nothing
    to bind."""
    cfg = getattr(model, "config", None)
    sw = kernel_switches()
    if sw is None or not hasattr(
        cfg, "uses_list_attention"
    ):  # no kernel package, or a stand-in model
        return
    from nvalchemi_models.models.chi._kernels import _operations as registry

    # the model area computes from its own config (the values its modules bound at build); the kernels read the optimized side's
    # process switches (``_cute.list_fused_attention``, ``cutoff_mode``): write this model's values there, so the bound snapshot is its own
    own = {"kernel_precision": cfg.kernel_precision, "list_attn_capacity": cfg.list_attn_capacity}
    if cfg.uses_list_attention():  # a dense-attention model never touches the process taper width
        check_logit_cap(cfg.attn_logit_cap)
        own["attn_cutoff_delta"] = float(cfg.attn_cutoff_delta)
    sw.apply(own)
    registry.set_kernel_impl("auto")
    registry.resolve_auto_impl()  # auto on a CUDA device no bundle loads on: the plain-torch reference, logged once
    snap = sw.snapshot(cutoff=cfg.uses_list_attention())
    sw.bind(cfg, snap)
    sw.log(snap, "optimized load")


def load_release(
    model: Any,
    high_precision: bool = False,
    device: str | torch.device = "cuda",
    *,
    options: OptimizedOptions | None = None,
    preset: str | None = None,
    **option_overrides: Any,
) -> OptimizedRuntime:
    """The path-2 runtime of a loaded ``ChiForAtomisticsBase`` (``ChiModel`` builds it from a native checkpoint).

    The model stays resident as the path-1 reference (by default its decoder weights are REPLACED IN PLACE by their class-rounded bf16 values: ``canonical_weights``); the release pipeline is built from its state dict (the bf16
    resident layer pack, the head / embedding tables) for ``high_precision``: ``False`` (bf16) or
    ``True`` (three_term linears + six_term activations).

    Path 1 is an explicit SELECTION, never a fallback: only ``release_bundles='reference'`` gives a runtime whose ``predict`` serves canonical execution (the torch reference model).
    Everything optimized execution cannot serve is a typed :class:`RuntimeRefused` naming the remedy (``release_bundles='reference'``), raised here: an
    absent kernel package (code ``kernel_package_absent``), a non-CUDA device (``no_cuda_device``), a CUDA GPU without a release registry
    row (sm_86, sm_89, sm_120...: ``arch_unsupported``), a model outside the pipeline's contract (``build_model_spec`` / ``build_pipeline``
    refused it: ``model_outside_contract`` or the refusal's own code). Any other build error propagates as itself. ``option_overrides`` are
    :class:`OptimizedOptions` fields (``slots``, ``cuda_graph``, ``workspace_budget_mb``...).

    ``preset``: the served preset; a LoRA variant's preset needs the model with that variant's adapter folded in (``ChiModel`` folds it
    into a serving copy), and the runtime then serves only that variant. Fold the adapter BEFORE this load: the served function is the bf16
    rounding of (fp32 master + adapter), and a model whose decoder weights were already rounded (by an earlier load) computes a different
    function once an adapter is folded into it. The model is mutated: its decoder weights are REPLACED IN PLACE by their class-rounded bf16
    values (silently: the defined semantics) unless ``canonical_weights='stored'`` keeps them, at the cost of canonical execution computing a
    different function than optimized execution (then one ``ClassWeightsWarning`` when they are not bf16 values).
    """
    cls, opts = _resolve_options(high_precision, options, option_overrides)
    _prepare_model(model, opts)
    bind_own_switches(model)
    dev = next(model.parameters()).device
    reason: str | None = None
    spec = facts = pipeline = None
    if opts.release_bundles == "reference":
        reason = "release_bundles='reference' (canonical execution requested)"
    else:
        R, why = kernel_package()
        if R is None:
            raise _runtime_refusal(
                f"the release kernel package is absent: {why}", "kernel_package_absent", None
            )
        dsl_why = dsl_unaccepted_reason()
        if (
            dsl_why is not None
        ):  # never a mixed pipeline (part compiled, part torch): typed, at load
            raise _runtime_refusal(dsl_why, DSL_VERSION_UNSUPPORTED, None)
        if dev.type != "cuda":
            raise _runtime_refusal(
                f"device {dev} is not CUDA (the release kernels run on CUDA GPUs)",
                "no_cuda_device",
                None,
            )
        arch_why = arch_unsupported_reason(R, None, dev)
        if (
            arch_why is not None
        ):  # a GPU with no release registry row (sm_86, sm_89 L4 / L40, sm_120, ...): typed, at load
            raise _runtime_refusal(arch_why, ARCH_UNSUPPORTED, None)
        try:
            keep = preset_head_slots(model, preset) if opts.slice_to_preset else None
            spec, facts = (
                build_model_spec(model)
                if keep is None
                else build_model_spec(model, keep_slots=keep)
            )
            if keep is not None:
                logger.info(
                    "release: preset %r: head slots %s of %d built (load-time slice)",
                    preset,
                    list(keep),
                    len(model.config.heads[facts.name]["slots"]),
                )
            pipeline = build_pipeline(
                model, cls, spec, facts, workspace_budget_mb=opts.workspace_budget_mb
            )
        except (
            ModelOutsideContract,
            R.BundleUnsupported,
        ) as exc:  # outside the pipeline's contract: a typed refusal; any other
            raise pipeline_refusal(
                exc
            ) from exc  # build error (a DSL error, an OOM building the packs) propagates as itself
    if spec is None:
        # canonical execution still needs the head facts to select owner slots
        spec, facts = _facts_without_kernels(model)
    rt = OptimizedRuntime(
        model=model, spec=spec, facts=facts, pipeline=pipeline, options=opts, unavailable_reason=reason,
    )  # fmt: skip
    rt.loaded_preset = preset
    return rt
