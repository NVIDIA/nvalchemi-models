# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The public training surface of the Chi model: how a training loop prepares a model, and the options it can attach.

A trainer owns the loop, the optimizer and the data. It loads a :class:`~nvalchemi_models.models.chi.ChiModel` and trains
``model.potential``: the network (a :class:`ChiForAtomisticsBase`, an ``nn.Module`` holding the base weights) and the supported handle
for training. Its ``forward(batch)`` takes a packed :class:`ChiBatch` and returns the raw
head predictions; ``potential.denormalize_predictions(predictions, batch)`` returns them in physical units (forces and stresses are
the autograd of the energy on a gradient-head model, so a loss on forces differentiates twice)::

    from nvalchemi_models.models.chi.training import Bf16Backbone, DoubleBackward, prepare_for_training

    net = model.potential
    lines = prepare_for_training(net, [Bf16Backbone(), DoubleBackward()])

Training options are *routes* (the ``TrainingRoute`` protocol): frozen dataclasses with ``apply(model) -> str`` that change how the network trains and return one line
saying what they did. :func:`prepare_for_training` sets training mode and applies the routes in the order given. Nothing is on by
default: a network that was not prepared is the inference model and computes exactly what inference computes.

=========================  ==========================================================================================================
route                      what it changes
=========================  ==========================================================================================================
``Bf16Backbone``           the decoder runs the bf16-backbone policy (bf16 operands, fp32 master weights and residual stream)
``FusedNorms``             the fp32 RMSNorms run fused kernels that are twice differentiable
``FusedSwiglu``            the MLP activation runs a fused kernel that is twice differentiable
``FusedListAttention``     the list attention of every layer runs on the CuTe kernels instead of its torch reference
``FusedImageLists``        the periodic image lists of a step are built by the CuTe kernel instead of the torch reference loop
``FusedHeadGemm``         the stacked-head GEMMs (forward and gradient) run the CuTe six_term GEMM instead of the torch reference
``DoubleBackward``         list attention and the displacement moments use their double-backward kernels (a loss on forces)
``FastWeightGradient``     the bf16w decoder linears (high-precision class only) take their weight gradient from a faster, slightly less precise kernel; process-wide
``CompiledForceVjp``       the force backward of a gradient-head model runs compiled
``ForceVjpCudaGraph``      the compiled force backward is recorded as a CUDA graph
``DirectStepCudaGraph``    the direct-head training step is recorded as a CUDA graph
=========================  ==========================================================================================================

A compiled direct-heads step with the bf16 backbone (``DirectStepCudaGraph``) needs torch >= 2.15: on an older torch ``linear_bf16`` with fp32
weight gradients cannot be traced, so those layers run eagerly in the step (and raise under ``torch.compile(fullgraph=True)``). The gradient-head
form (``CompiledForceVjp``) is traceable on older torch.

``FusedListAttention(mode="kernel")`` raises ``FusedListAttentionRefused`` (a ``ValueError``) where ``auto`` would leave the torch reference: a
model or device the kernels do not serve, or a displacement-moments call outside the covered shape.

``FusedImageLists`` sets a process-wide builder (the list build has no model argument): the last ``apply`` wins, ``FusedImageLists.clear()``
restores the torch reference. ``auto`` keeps the torch reference for a call the kernel does not serve (CPU or fp64 inputs, a row window),
logs each reason once and counts it in ``FusedImageLists.fallbacks()``; ``mode="kernel"`` raises ``FusedImageListsRefused`` instead.

``FusedHeadGemm`` serves the stacked heads of every model it was applied to (any number, each with its own ``mode``), while they run in
training mode; any other call of the six_term product (a model it was not applied to, an applied model in evaluation mode) keeps the torch
reference. A product the CuTe GEMM does not serve keeps the reference under ``auto`` (logged once per reason, counted in
``FusedHeadGemm.fallbacks()``; ``FusedHeadGemm.served()`` counts the products it ran, by kernel; both sum over the applied models until
``clear()``); ``mode="kernel"`` raises ``FusedHeadGemmRefused`` instead. ``FusedHeadGemm.clear()`` restores the reference everywhere,
``FusedHeadGemm.clear(model)`` stops serving that one model.

``kernel_switches()`` returns a new dict of the four kernel switches the process holds (``kernel_impl``, ``kernel_precision``,
``list_attn_capacity``, ``attn_cutoff_delta``); it is read-only, and its docstring says what each value means.

``FastWeightGradient(mode="auto")`` (the default) says in its line when it rewired nothing (a model without bf16w decoder linears, a device
without the kernel); ``mode="kernel"`` raises :class:`FastWeightGradientRefused` (a ``ValueError`` naming the missing requirement) instead.

The predictions of a step keep the force and stress derivative graph until they are released: a loop must drop or detach the predictions it
does not backpropagate (for example when the loss of a batch uses only the energy) before the next forward.

Beyond the routes, the module exposes what a training loop needs around them, in groups:

* Building the network: some run-time options bind when the network is built (the list-attention precision line and capacity, the
  decoder linears' GEMM), so a training run builds its network with ``build_training_potential(config, runtime)`` and then calls
  ``prepare_for_training``; ``training_runtime(high_precision=...)`` makes the options of the bf16 line (default) or of the
  high-precision class, and ``ChiRuntimeOptions`` is the record of all of them.
* Energy-only forward: ``node_representations(net, batch)`` returns the backbone's per-atom representations without the heads and
  without a registered force backward; ``without_force_vjp(net)`` is the context manager behind it.
* CUDA-graph step driver: ``prepare_direct_step_graph`` returns the callable to run one step with, ``recover_direct_step_graph`` handles a
  recording failure, ``disable_direct_step_graph`` switches the graphs off (gradient accumulation), ``shutdown_direct_step_graph``
  releases the pools at the end and ``direct_step_graph_stats_line`` is the log line; all act on a network with ``DirectStepCudaGraph``
  applied.
* Missing kernels: ``set_torch_fallback_allowed(True)`` lets a training step on a GPU that a kernel does not cover keep the torch reference
  (warned once); inference never takes it.

* Batch and packing: ``ChiBatch`` is the packed input of the network's forward; ``pack_batch`` packs a batch of systems into one and
  ``scatter_packed_nodes`` maps per-atom values of a packed batch back to the flat atom order.
* Input adapters: ``adapt_chi_input`` turns a batch into the network's input; ``dataset_key_to_id_from_config`` and
  ``dataset_id_to_name`` give the dataset ids of a model's configuration and their inverse; ``max_atoms_in_batch`` reads the largest
  system; ``output_names`` and ``target_field_map`` list the outputs of the heads and the field each target is read from.
* Geometry conventions: ``regularize_cell`` applies the model's own convention for non-periodic and singular cells and
  ``voigt6_to_3x3`` expands a Voigt stress; readers of training data use them so that a trainer and the model agree.
* LoRA fine-tuning: ``LoRAConfig`` describes an adapter set, ``apply_lora`` adds it to a network, ``freeze_except`` freezes everything
  but the named parameters, ``lora_modules`` / ``lora_state_dict`` / ``trainable_parameter_count`` inspect and save it, ``fold_adapters``
  merges an adapter into the base weights and ``combine_stage_adapters`` combines the adapters of several stages.
* Policy and graph helpers: ``round_weights_to_bf16_`` rounds the weights the bf16-backbone policy stores in bf16 (call it after
  building a model and after a warm start from fp32 weights, not on a full resume); ``begin_shared_step`` is called once per step by a
  composite of several models that share one CUDA-graph pool (multi-model distillation).

The names of this module resolve on first use. A name whose implementation is not part of the installed release raises an
:class:`ImportError` naming it; the others are unaffected.
"""

from __future__ import annotations

import importlib
from typing import Any

from nvalchemi_models.models.chi._inputs.batch import ChiBatch
from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
from nvalchemi_models.models.chi._training.routes import TrainingRoute, prepare_for_training

__all__ = (  # noqa: F822  (the names below resolve on first use)
    "Bf16Backbone",
    "ChiBatch",
    "ChiForAtomisticsBase",
    "ChiRuntimeOptions",
    "CompiledForceVjp",
    "DirectStepCudaGraph",
    "DoubleBackward",
    "FastWeightGradient",
    "FastWeightGradientRefused",
    "ForceVjpCudaGraph",
    "FusedImageLists",
    "FusedImageListsRefused",
    "FusedListAttention",
    "FusedListAttentionRefused",
    "FusedHeadGemm",
    "FusedHeadGemmRefused",
    "FusedNorms",
    "FusedSwiglu",
    "LoRAConfig",
    "TrainingRoute",
    "adapt_chi_input",
    "apply_lora",
    "begin_shared_step",
    "build_training_potential",
    "combine_stage_adapters",
    "dataset_id_to_name",
    "dataset_key_to_id_from_config",
    "direct_step_graph_stats_line",
    "disable_direct_step_graph",
    "fold_adapters",
    "kernel_switches",
    "freeze_except",
    "lora_modules",
    "lora_state_dict",
    "max_atoms_in_batch",
    "node_representations",
    "output_names",
    "pack_batch",
    "prepare_direct_step_graph",
    "prepare_for_training",
    "recover_direct_step_graph",
    "regularize_cell",
    "round_weights_to_bf16_",
    "scatter_packed_nodes",
    "set_torch_fallback_allowed",
    "shutdown_direct_step_graph",
    "target_field_map",
    "trainable_parameter_count",
    "training_runtime",
    "voigt6_to_3x3",
    "without_force_vjp",
)

_LAZY_MODULES = {
    "ChiRuntimeOptions": "nvalchemi_models.models.chi._settings",
    "build_training_potential": "nvalchemi_models.models.chi._training.build",
    "direct_step_graph_stats_line": "nvalchemi_models.models.chi._training.direct_step_graph",
    "disable_direct_step_graph": "nvalchemi_models.models.chi._training.direct_step_graph",
    "node_representations": "nvalchemi_models.models.chi._training.build",
    "prepare_direct_step_graph": "nvalchemi_models.models.chi._training.direct_step_graph",
    "recover_direct_step_graph": "nvalchemi_models.models.chi._training.direct_step_graph",
    "set_torch_fallback_allowed": "nvalchemi_models.models.chi._kernels._operations",
    "shutdown_direct_step_graph": "nvalchemi_models.models.chi._training.direct_step_graph",
    "training_runtime": "nvalchemi_models.models.chi._training.build",
    "without_force_vjp": "nvalchemi_models.models.chi._training.build",
    "Bf16Backbone": "nvalchemi_models.models.chi._training.bf16_backbone_modules",
    "CompiledForceVjp": "nvalchemi_models.models.chi._training.force_vjp",
    "DirectStepCudaGraph": "nvalchemi_models.models.chi._training.direct_step_graph",
    "DoubleBackward": "nvalchemi_models.models.chi._backends.cute.training.double_backward",
    "FastWeightGradient": "nvalchemi_models.models.chi._backends.cute.training.weight_gradient",
    "FastWeightGradientRefused": "nvalchemi_models.models.chi._backends.cute.training.weight_gradient",
    "ForceVjpCudaGraph": "nvalchemi_models.models.chi._training.cuda_graph_guard",
    "FusedImageLists": "nvalchemi_models.models.chi._backends.cute.training.fused_image_lists",
    "FusedImageListsRefused": "nvalchemi_models.models.chi._backends.cute.training.fused_image_lists",
    "FusedListAttention": "nvalchemi_models.models.chi._backends.cute.training.fused_list_attention",
    "FusedListAttentionRefused": "nvalchemi_models.models.chi._backends.cute.training.fused_list_attention",
    "FusedHeadGemm": "nvalchemi_models.models.chi._backends.cute.training.fused_head_gemm",
    "FusedHeadGemmRefused": "nvalchemi_models.models.chi._backends.cute.training.fused_head_gemm",
    "FusedNorms": "nvalchemi_models.models.chi._backends.cute.training.fused_norms",
    "FusedSwiglu": "nvalchemi_models.models.chi._backends.cute.training.fused_swiglu",
    "LoRAConfig": "nvalchemi_models.models.chi._layers.lora",
    "kernel_switches": "nvalchemi_models.models.chi._backends.cute.training.kernel_switches",
    "adapt_chi_input": "nvalchemi_models.models.chi._inputs.adapters",
    "apply_lora": "nvalchemi_models.models.chi._layers.lora",
    "begin_shared_step": "nvalchemi_models.models.chi._training.cuda_graph_guard",
    "combine_stage_adapters": "nvalchemi_models.models.chi._layers.lora",
    "dataset_id_to_name": "nvalchemi_models.models.chi._inputs.adapters",
    "dataset_key_to_id_from_config": "nvalchemi_models.models.chi._inputs.adapters",
    "fold_adapters": "nvalchemi_models.models.chi._layers.lora",
    "freeze_except": "nvalchemi_models.models.chi._layers.lora",
    "lora_modules": "nvalchemi_models.models.chi._layers.lora",
    "lora_state_dict": "nvalchemi_models.models.chi._layers.lora",
    "max_atoms_in_batch": "nvalchemi_models.models.chi._inputs.adapters",
    "output_names": "nvalchemi_models.models.chi._inputs.adapters",
    "pack_batch": "nvalchemi_models.models.chi._inputs.packing",
    "regularize_cell": "nvalchemi_models.models.chi._geometry.cell",
    "round_weights_to_bf16_": "nvalchemi_models.models.chi._training.bf16_backbone_modules",
    "scatter_packed_nodes": "nvalchemi_models.models.chi._inputs.packing",
    "target_field_map": "nvalchemi_models.models.chi._inputs.adapters",
    "trainable_parameter_count": "nvalchemi_models.models.chi._layers.lora",
    "voigt6_to_3x3": "nvalchemi_models.models.chi._geometry.cell",
}


_GRAPH_ROUTES = frozenset({"ForceVjpCudaGraph", "DirectStepCudaGraph"})
_GRAPH_KERNEL_SIDE = "nvalchemi_models.models.chi._backends.cute.training.graph_kernel_side"


def __getattr__(name: str) -> Any:
    module_name = _LAZY_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name and not module_name.startswith(f"{error.name}."):
            raise
        raise ImportError(
            f"{name} is not available: its implementation module {module_name} is not installed"
        ) from error
    if name in _GRAPH_ROUTES:
        # recording a CUDA graph needs the kernels' workspace hold and cache warm-up registered with the graph guard: importing the
        # kernel-side module does that, so a caller that only uses the public names gets a working graph route
        importlib.import_module(_GRAPH_KERNEL_SIDE)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
