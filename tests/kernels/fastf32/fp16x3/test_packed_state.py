# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for the adapters around upstream frozen-state validation."""

import copy

import pytest
import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.fp16x3 import FP16x3Linear
from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import FP16x3GatedFeedForward


def _packed_module(kind):
    source = nn.Linear(32, 32).eval().requires_grad_(False)
    if kind == "fp16x3":
        return FP16x3Linear(source.weight, source.bias), "weight", "bias"
    # Guard initialization needs the source projections, not CUDA-packed buffers.
    module = FP16x3GatedFeedForward.__new__(FP16x3GatedFeedForward)
    nn.Module.__init__(module)
    module.w_in = source
    module.w_out = nn.Linear(32, 32).eval().requires_grad_(False)
    module._record_parameter_bindings()
    return module, "w_in.weight", "w_out.bias"


@pytest.mark.parametrize("kind", ["fp16x3", "gated"])
@pytest.mark.parametrize("parameter", ["weight", "bias"])
@pytest.mark.parametrize("replace", [False, True], ids=["mutate", "replace"])
def test_parameter_binding_rejects_stale_sources(kind, parameter, replace):
    module, weight_path, bias_path = _packed_module(kind)
    module._check_parameter_bindings()
    path = weight_path if parameter == "weight" else bias_path
    parent_path, _, name = path.rpartition(".")
    parent = module.get_submodule(parent_path)
    source = getattr(parent, name)
    if replace:
        setattr(parent, name, nn.Parameter(source.detach().clone(), requires_grad=False))
    else:
        with torch.no_grad():
            source.add_(0.0)
    with pytest.raises(RuntimeError, match="changed after|replaced after"):
        module._check_parameter_bindings()
    with pytest.raises(RuntimeError, match="changed after|replaced after"):
        copy.deepcopy(module)


@pytest.mark.parametrize("kind", ["fp16x3", "gated"])
def test_copied_parameter_bindings_track_the_copy(kind):
    module, weight_path, _ = _packed_module(kind)
    clone = copy.deepcopy(module)
    clone._check_parameter_bindings()
    with torch.no_grad():
        clone.get_parameter(weight_path).add_(0.0)
    with pytest.raises(RuntimeError, match="changed after"):
        clone._check_parameter_bindings()
    module._check_parameter_bindings()


def test_parameter_binding_allows_fake_tensor_tracing():
    from torch.fx.experimental.proxy_tensor import make_fx

    module, _, _ = _packed_module("fp16x3")
    graph = make_fx(module, tracing_mode="fake", _allow_non_fake_inputs=True)(torch.ones(2, 32))
    assert any(
        node.target is torch.ops.nvalchemi_models.fp16x3_linear.default
        for node in graph.graph.nodes
    )
