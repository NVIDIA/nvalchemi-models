# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU metadata checks for the spec-aware dual radial-W1 boundary."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import nvalchemi_models.models.uma._kernels.dispatch as dispatch_module
from nvalchemi_models.models.uma._kernels.dual_radial_w1 import (
    DUAL_RADIAL_W1_EDGE_WIDTH,
    DUAL_RADIAL_W1_INPUT_WIDTH,
    DUAL_RADIAL_W1_MESSAGE_WIDTH,
    DUAL_RADIAL_W1_OUTPUT_WIDTH,
    DUAL_RADIAL_W1_PACKED_WEIGHT_BLOCKS,
    _padded_canonical_blocks,
    uma_dual_radial_w1,
    uma_dual_radial_w1_dx,
)
from nvalchemi_models.models.uma._kernels.sm80.backend import BACKEND as SM80_BACKEND
from nvalchemi_models.models.uma._kernels.sm90.backend import BACKEND as SM90_BACKEND
from nvalchemi_models.models.uma._kernels.spec import UMA_M, UMA_S, UMASpec


def test_legacy_constants_remain_uma_s_aliases() -> None:
    assert UMA_S.dual_radial_w1_input_width == DUAL_RADIAL_W1_INPUT_WIDTH
    assert UMA_S.dual_radial_w1_edge_width == DUAL_RADIAL_W1_EDGE_WIDTH
    assert UMA_S.dual_radial_w1_message_width == DUAL_RADIAL_W1_MESSAGE_WIDTH
    assert UMA_S.dual_radial_w1_output_width == DUAL_RADIAL_W1_OUTPUT_WIDTH
    assert UMA_S.dual_radial_w1_packed_weight_blocks == DUAL_RADIAL_W1_PACKED_WEIGHT_BLOCKS


def test_registered_operator_ids_remain_stable_after_module_rename() -> None:
    for name in ("_fastf32_uma_shared_radial_w1", "_fastf32_uma_shared_radial_w1_dx"):
        operator = getattr(torch.ops.nvalchemi_models, name).default
        assert operator._schema.name == f"nvalchemi_models::{name}"


@pytest.mark.parametrize("spec", [UMA_S, UMA_M], ids=("uma-s", "uma-m"))
def test_canonical_pack_uses_spec_block_geometry(spec: UMASpec) -> None:
    input_width = spec.dual_radial_w1_input_width
    edge_width = spec.dual_radial_w1_edge_width
    message_width = spec.dual_radial_w1_message_width
    edge_weight = torch.arange(input_width * edge_width, dtype=torch.float32).view(
        input_width,
        edge_width,
    )
    message_weight = torch.arange(
        input_width * message_width,
        dtype=torch.float32,
    ).view(input_width, message_width)

    packed = _padded_canonical_blocks(
        edge_weight,
        message_weight,
        spec=spec,
    )

    assert packed.shape == (
        spec.dual_radial_w1_packed_weight_blocks,
        128,
        128,
    )
    outputs = (edge_weight, *message_weight.split(128, dim=1))
    for output_block, output in enumerate(outputs):
        for input_block in range(spec.dual_radial_w1_input_blocks):
            packed_block = packed[output_block * spec.dual_radial_w1_input_blocks + input_block]
            input_begin = input_block * 128
            input_end = min(input_begin + 128, input_width)
            logical_rows = input_end - input_begin
            torch.testing.assert_close(
                packed_block[:logical_rows],
                output[input_begin:input_end],
            )
            if logical_rows < 128:
                assert torch.count_nonzero(packed_block[logical_rows:]) == 0


def test_custom_op_fake_shapes_and_schema_follow_medium_spec() -> None:
    rows = 7
    with FakeTensorMode():
        source = torch.empty(
            (rows, UMA_M.dual_radial_w1_input_width),
            device="cuda",
        )
        forward_big = torch.empty(
            (UMA_M.dual_radial_w1_packed_weight_blocks, 128, 128),
            dtype=torch.bfloat16,
            device="cuda",
        )
        forward_small = torch.empty(
            (2 * UMA_M.dual_radial_w1_packed_weight_blocks, 128, 128),
            dtype=torch.bfloat16,
            device="cuda",
        )
        backward_big = torch.empty_like(forward_big)
        backward_small = torch.empty_like(forward_small)
        bias = torch.empty(
            (UMA_M.dual_radial_w1_output_width,),
            device="cuda",
        )

        edge, message = uma_dual_radial_w1(
            source,
            forward_big,
            forward_small,
            backward_big,
            backward_small,
            bias,
            [],
            [],
            UMA_M.key,
        )
        grad_source = uma_dual_radial_w1_dx(
            edge,
            message,
            backward_big,
            backward_small,
            [],
            [],
            UMA_M.key,
        )

    assert edge.shape == (rows, UMA_M.dual_radial_w1_edge_width)
    assert message.shape == (rows, UMA_M.dual_radial_w1_message_width)
    assert grad_source.shape == (rows, UMA_M.dual_radial_w1_input_width)
    assert 'str spec_key="uma-s"' in str(uma_dual_radial_w1._schema)
    assert 'str spec_key="uma-s"' in str(uma_dual_radial_w1_dx._schema)


class _FakeSM80SharedRadial:
    def __init__(self) -> None:
        self.forward_spec: UMASpec | None = None
        self.backward_spec: UMASpec | None = None

    def run_dual_radial_w1_forward(
        self,
        source: torch.Tensor,
        weight_big: torch.Tensor,
        weight_small: torch.Tensor,
        bias: torch.Tensor,
        *,
        spec: UMASpec,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del weight_big, weight_small, bias
        self.forward_spec = spec
        return source, source

    def run_dual_radial_w1_backward(
        self,
        grad_edge: torch.Tensor,
        grad_message: torch.Tensor,
        weight_big: torch.Tensor,
        weight_small: torch.Tensor,
        *,
        spec: UMASpec,
    ) -> torch.Tensor:
        del grad_message, weight_big, weight_small
        self.backward_spec = spec
        return grad_edge


def test_dispatch_carries_medium_spec_to_sm80(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _FakeSM80SharedRadial()
    monkeypatch.setattr(
        dispatch_module,
        "get_backend",
        lambda _device: SM80_BACKEND,
    )
    monkeypatch.setattr(
        dispatch_module,
        "import_backend_component",
        lambda _backend, _attribute: module,
    )
    with FakeTensorMode():
        tensor = torch.empty(1, device="cuda")

    dispatch_module.run_dual_radial_w1_forward(
        tensor,
        tensor,
        tensor,
        tensor,
        spec=UMA_M,
    )
    dispatch_module.run_dual_radial_w1_backward(
        tensor,
        tensor,
        tensor,
        tensor,
        spec=UMA_M,
    )

    assert module.forward_spec is UMA_M
    assert module.backward_spec is UMA_M


def test_dispatch_rejects_medium_on_uma_s_only_sm90(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        dispatch_module,
        "get_backend",
        lambda _device: SM90_BACKEND,
    )
    monkeypatch.setattr(
        dispatch_module,
        "import_backend_component",
        lambda *_args: pytest.fail("unsupported spec reached module import"),
    )
    with FakeTensorMode():
        tensor = torch.empty(1, device="cuda")

    with pytest.raises(
        ValueError,
        match="sm90 does not support.*supported specs: uma-s",
    ):
        dispatch_module.run_dual_radial_w1_forward(
            tensor,
            tensor,
            tensor,
            tensor,
            spec=UMA_M,
        )
