# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check cache hits and canonical cold compilation without launching CUDA."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.mace._kernels.tensor_product import backward, forward, specs
from nvalchemi_models.models.mace._kernels.tensor_product.i1_fused import forward as i1_forward


@pytest.mark.parametrize("variant", ("forward", "edge_dx", "pair_dx", "fused_i1"))
def test_cold_cache_uses_canonical_descriptor_and_warm_launch_reuses_it(
    variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    forward_call = variant in ("forward", "fused_i1")
    canonical = specs.forward_spec_for_layer(1) if forward_call else specs.vjp_spec_for_layer(1)
    copied_spec = replace(canonical)
    assert copied_spec == canonical and copied_spec is not canonical

    if variant == "forward":
        module, operation_name = forward, "_ReceiverOwnedForward"
    elif variant == "fused_i1":
        module, operation_name = i1_forward, "_I1FusedPairFeatureForward"
    elif variant == "edge_dx":
        module, operation_name = backward, "_EdgeOwnedNodeEdgeVJP"
    else:
        module, operation_name = backward, "_PairOwnedNodeEdgeVJP"
    is_pair_dx = variant == "pair_dx"
    cache = module._PAIR_CACHE if is_pair_dx else module._CACHE
    get_compiled = module._get_pair_compiled if is_pair_dx else module._get_compiled

    compiles = []
    launches = []

    def compile_operation(operation, *args, stream, options):
        assert options == "--enable-tvm-ffi" and stream == "fake stream"
        compiles.append((operation, args))
        return lambda *args: launches.append(args)

    monkeypatch.setattr(module, "CUTE_AVAILABLE", True)
    monkeypatch.setattr(
        module, "cute", SimpleNamespace(sym_int32=object, compile=compile_operation), raising=False
    )
    monkeypatch.setattr(
        module, "cutlass", SimpleNamespace(Float32=torch.float32, Int32=torch.int32), raising=False
    )
    monkeypatch.setattr(
        module, "make_fake_tensor", lambda *args, **kwargs: (args, kwargs), raising=False
    )
    monkeypatch.setattr(module, "make_fake_stream", lambda **kwargs: "fake stream", raising=False)
    monkeypatch.setattr(module, operation_name, lambda *args: args, raising=False)
    monkeypatch.setattr(module, "CUstream", int, raising=False)
    monkeypatch.setattr(module, "current_cuda_stream_handle", lambda device: 11)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 12345)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    if variant == "forward":
        # The physical CUDA check is irrelevant for synthetic, host-only launches.
        monkeypatch.setattr(module, "_validate_tensor", lambda *args, **kwargs: None)

    weights = torch.empty(2, copied_spec.weight_width)
    nodes = torch.empty(3, copied_spec.node_width)
    sh = torch.empty(4 if variant == "edge_dx" else 2, copied_spec.edge_width)
    grad = torch.empty(3, copied_spec.output_width)
    edge_index = torch.zeros(4, dtype=torch.int32)
    row_ptr = torch.zeros(4, dtype=torch.int32)

    def launch() -> None:
        if variant == "forward":
            module.run_receiver_owned_forward(
                weights,
                nodes,
                sh,
                edge_index,
                edge_index,
                row_ptr,
                edge_index,
                interaction_spec=copied_spec,
                pair_features=True,
            )
        elif variant == "fused_i1":
            module.run_i1_fused_pair_feature_forward(
                weights, nodes, sh, edge_index, edge_index, row_ptr, edge_index
            )
        elif variant == "edge_dx":
            module.run_edge_owned_vjp(
                weights, nodes, sh, grad, edge_index, edge_index, edge_index, spec=copied_spec
            )
        else:
            module.run_pair_owned_vjp(
                weights, nodes, sh, grad, edge_index, edge_index, spec=copied_spec
            )

    previous_keys = set(cache)
    try:
        launch()
        launch()
        assert len(compiles) == 1
        assert compiles[0][0][0] is canonical
        assert len(launches) == 2 and all(args[-1] == 11 for args in launches)
        assert get_compiled.cache_info().currsize == len(previous_keys) + 1
    finally:
        # No actual CUDA work or live kernel handles exist for the synthetic device.
        for key in set(cache) - previous_keys:
            del cache[key]
