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

"""Release inference bundles.

Lives WITH the kernels: imports only stdlib, torch, numpy, CuTe DSL and ``nvalchemi_models.models.chi._cute`` (relative imports), never
the model, data, core or inference packages. Bundles take plain
tensors plus a frozen :class:`ModelSpec`; an adapter from the model config builds the spec on the model side.
"""

import importlib
from typing import TYPE_CHECKING, Any

from nvalchemi_models.models.chi._backends.cute.planning import (
    compiled_ops as ops,  # noqa: F401  (registers the chi_release::* custom ops)
)
from nvalchemi_models.models.chi._backends.cute.planning.arena import Arena, ArenaLayout, SliceSpec
from nvalchemi_models.models.chi._backends.cute.planning.compiled_ops import CompiledStep
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    MAX_SLOTS,
    SLOT_GRANULE,
    ArenaCapacityError,
    Bundle,
    BundleUnsupported,
    CapacityOverflow,
    DeviceOutOfMemory,
    EmbeddingBwdInputs,
    EmbeddingBwdOutputs,
    EmbeddingFwdInputs,
    EmbeddingFwdOutputs,
    EmbeddingSaved,
    HeadFwdInputs,
    HeadFwdOutputs,
    LayerBwdInputs,
    LayerBwdOutputs,
    LayerFwdInputs,
    LayerFwdOutputs,
    LayerPending,
    LayerSaved,
    MemoryBudgetExceeded,
    ModelSpec,
    Plan,
    PrecisionClass,
    SaveMode,
    StagePlan,
    route_plan,
    slots_for_live,
    validate_geom,
)
from nvalchemi_models.models.chi._backends.cute.planning.dag import CapturedDag, Dag, capture_dag
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    ARCH_SM80,
    ARCH_SM90,
    ARCH_SM100A,
    ARCH_SM103A,
    Internal,
    InternalSpec,
    bundles_of,
    device_arch,
    internal_spec,
    kernel_usable,
)

if TYPE_CHECKING:
    from nvalchemi_models.models.chi._backends.cute.embedding.stage import (
        embedding_arena,
        embedding_bwd_outputs,
        embedding_bwd_plan,
        embedding_bwd_run,
        embedding_fwd_outputs,
        embedding_fwd_plan,
        embedding_fwd_run,
    )
    from nvalchemi_models.models.chi._backends.cute.embedding.weights import (
        embedding_weight_keys,
        embedding_weights_from_state_dict,
        validate_embedding_weights,
    )
    from nvalchemi_models.models.chi._backends.cute.geometry.prep import (
        GEOM_EXTRA_KEYS,
        GeomPrepConfig,
        geom_prep_outputs,
        geom_prep_requests,
        geom_prep_run,
        md_finish,
        owned_outputs,
        stress_3x3,
    )
    from nvalchemi_models.models.chi._backends.cute.layers.stage import (
        LayerBundle,
        LayerConsts,
        LayerPlan,
        LayerSession,
        LayerWeights,
        layer_bwd_plan,
        layer_fwd_plan,
        layer_weight_pack,
        layer_weights_from_state_dict,
        normalize_layer_geom,
        prepare_layer_weights,
    )
    from nvalchemi_models.models.chi._backends.cute.output_heads.stage import (
        HeadPlan,
        head_fwd_plan,
        head_fwd_run,
        head_fwd_warmup,
        head_outputs_alloc,
        make_arena,
    )
    from nvalchemi_models.models.chi._backends.cute.output_heads.weights import (
        HEAD_TABLE_KEYS,
        HeadWeights,
        head_tables_from_state_dict,
        prepare_head_weights,
    )
    from nvalchemi_models.models.chi._backends.cute.planning.pipeline import (
        CapturedPipeline,
        OptimizedPipeline,
        PipelineOutputs,
        PipelinePlan,
        PipelineWeights,
    )

_LAZY = {
    "CapturedPipeline": "nvalchemi_models.models.chi._backends.cute.planning.pipeline",
    "GEOM_EXTRA_KEYS": "nvalchemi_models.models.chi._backends.cute.geometry.prep",
    "GeomPrepConfig": "nvalchemi_models.models.chi._backends.cute.geometry.prep",
    "HEAD_TABLE_KEYS": "nvalchemi_models.models.chi._backends.cute.output_heads.weights",
    "HeadPlan": "nvalchemi_models.models.chi._backends.cute.output_heads.stage",
    "HeadWeights": "nvalchemi_models.models.chi._backends.cute.output_heads.weights",
    "LayerBundle": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "LayerConsts": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "LayerPlan": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "LayerSession": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "LayerWeights": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "OptimizedPipeline": "nvalchemi_models.models.chi._backends.cute.planning.pipeline",
    "PipelineOutputs": "nvalchemi_models.models.chi._backends.cute.planning.pipeline",
    "PipelinePlan": "nvalchemi_models.models.chi._backends.cute.planning.pipeline",
    "PipelineWeights": "nvalchemi_models.models.chi._backends.cute.planning.pipeline",
    "embedding_arena": "nvalchemi_models.models.chi._backends.cute.embedding.stage",
    "embedding_bwd_outputs": "nvalchemi_models.models.chi._backends.cute.embedding.stage",
    "embedding_bwd_plan": "nvalchemi_models.models.chi._backends.cute.embedding.stage",
    "embedding_bwd_run": "nvalchemi_models.models.chi._backends.cute.embedding.stage",
    "embedding_fwd_outputs": "nvalchemi_models.models.chi._backends.cute.embedding.stage",
    "embedding_fwd_plan": "nvalchemi_models.models.chi._backends.cute.embedding.stage",
    "embedding_fwd_run": "nvalchemi_models.models.chi._backends.cute.embedding.stage",
    "embedding_weight_keys": "nvalchemi_models.models.chi._backends.cute.embedding.weights",
    "embedding_weights_from_state_dict": "nvalchemi_models.models.chi._backends.cute.embedding.weights",
    "geom_prep_outputs": "nvalchemi_models.models.chi._backends.cute.geometry.prep",
    "geom_prep_requests": "nvalchemi_models.models.chi._backends.cute.geometry.prep",
    "geom_prep_run": "nvalchemi_models.models.chi._backends.cute.geometry.prep",
    "head_fwd_plan": "nvalchemi_models.models.chi._backends.cute.output_heads.stage",
    "head_fwd_run": "nvalchemi_models.models.chi._backends.cute.output_heads.stage",
    "head_fwd_warmup": "nvalchemi_models.models.chi._backends.cute.output_heads.stage",
    "head_outputs_alloc": "nvalchemi_models.models.chi._backends.cute.output_heads.stage",
    "head_tables_from_state_dict": "nvalchemi_models.models.chi._backends.cute.output_heads.weights",
    "layer_bwd_plan": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "layer_fwd_plan": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "layer_weight_pack": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "layer_weights_from_state_dict": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "make_arena": "nvalchemi_models.models.chi._backends.cute.output_heads.stage",
    "md_finish": "nvalchemi_models.models.chi._backends.cute.geometry.prep",
    "normalize_layer_geom": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "owned_outputs": "nvalchemi_models.models.chi._backends.cute.geometry.prep",
    "prepare_head_weights": "nvalchemi_models.models.chi._backends.cute.output_heads.weights",
    "prepare_layer_weights": "nvalchemi_models.models.chi._backends.cute.layers.stage",
    "stress_3x3": "nvalchemi_models.models.chi._backends.cute.geometry.prep",
    "validate_embedding_weights": "nvalchemi_models.models.chi._backends.cute.embedding.weights",
}

__all__ = [
    "CompiledStep",
    "ARCH_SM80",
    "ARCH_SM90",
    "ARCH_SM100A",
    "ARCH_SM103A",
    "Arena",
    "ArenaLayout",
    "Bundle",
    "BundleUnsupported",
    "CapacityOverflow",
    "CapturedDag",
    "CapturedPipeline",
    "Dag",
    "EmbeddingBwdInputs",
    "EmbeddingBwdOutputs",
    "EmbeddingFwdInputs",
    "EmbeddingFwdOutputs",
    "EmbeddingSaved",
    "HEAD_TABLE_KEYS",
    "HeadFwdInputs",
    "HeadFwdOutputs",
    "HeadPlan",
    "HeadWeights",
    "Internal",
    "InternalSpec",
    "LayerBundle",
    "LayerConsts",
    "LayerPlan",
    "LayerSession",
    "LayerWeights",
    "LayerBwdInputs",
    "LayerBwdOutputs",
    "LayerFwdInputs",
    "LayerFwdOutputs",
    "LayerPending",
    "LayerSaved",
    "ArenaCapacityError",
    "DeviceOutOfMemory",
    "MemoryBudgetExceeded",
    "ModelSpec",
    "Plan",
    "PipelineOutputs",
    "PipelinePlan",
    "PipelineWeights",
    "PrecisionClass",
    "OptimizedPipeline",
    "SaveMode",
    "SliceSpec",
    "StagePlan",
    "bundles_of",
    "capture_dag",
    "layer_weight_pack",
    "layer_weights_from_state_dict",
    "normalize_layer_geom",
    "prepare_layer_weights",
    "device_arch",
    "embedding_arena",
    "embedding_bwd_outputs",
    "embedding_bwd_plan",
    "embedding_bwd_run",
    "embedding_fwd_outputs",
    "embedding_fwd_plan",
    "embedding_fwd_run",
    "embedding_weight_keys",
    "embedding_weights_from_state_dict",
    "geom_prep_outputs",
    "geom_prep_requests",
    "geom_prep_run",
    "md_finish",
    "owned_outputs",
    "stress_3x3",
    "GEOM_EXTRA_KEYS",
    "GeomPrepConfig",
    "validate_embedding_weights",
    "head_fwd_plan",
    "head_fwd_run",
    "head_fwd_warmup",
    "head_outputs_alloc",
    "head_tables_from_state_dict",
    "internal_spec",
    "kernel_usable",
    "make_arena",
    "prepare_head_weights",
    "layer_bwd_plan",
    "layer_fwd_plan",
    "route_plan",
    "slots_for_live",
    "MAX_SLOTS",
    "SLOT_GRANULE",
    "validate_geom",
]


def __getattr__(name: str) -> Any:
    # imported on first use: the stage packages import this package's leaf modules, so they cannot be imported while it initialises
    if name == "pipeline":
        return importlib.import_module(f"{__name__}.pipeline")
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(mod), name)
    globals()[name] = value
    return value
