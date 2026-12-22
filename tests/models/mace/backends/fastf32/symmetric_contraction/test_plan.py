# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for cached cuEq ``uniform_1d`` planning and dispatch metadata."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.mace._kernels.symmetric_contraction import (
    custom_ops,
    prepare_uniform_1d_plan,
    register_uniform_1d_plan,
)


def _fake_ext() -> SimpleNamespace:
    return SimpleNamespace(
        uniform_1d=SimpleNamespace(
            Datatype=SimpleNamespace(
                kFloat64="f64",
                kFloat32="f32",
                kFloat16="f16",
                kBFloat16="bf16",
                kInt32="i32",
                kInt64="i64",
            ),
            Dimension=SimpleNamespace(
                kScalar="scalar",
                kOneDimensional="one_dimensional",
            ),
            BatchDimension=SimpleNamespace(
                kBatched="batched",
                kShared="shared",
                kIndexed="indexed",
            ),
        )
    )


def _primitive(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "BATCH_DIM_BATCHED": 0,
        "BATCH_DIM_SHARED": 1,
        "BATCH_DIM_INDEXED": 2,
        "operand_extent": 2,
        "num_inputs": 2,
        "num_outputs": 1,
        "buffer_dim": (0, 1, 1),
        "buffer_num_segments": (6, 4, 5),
        "dtypes": (-1, -1, -1),
        "num_operands": (3, 2),
        "operations": (0, 1, 1, 0, 1),
        "num_paths": (2, 1),
        "path_indices_start": (0, 4),
        "path_coefficients_start": (0, 2),
        "path_indices": (0, 1, 2, 3, 4, 5),
        "path_coefficients": (1.0, -0.5, 0.25),
        "math_dtype": torch.float32,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _plan(*, layer: int = 0, primitive: SimpleNamespace | None = None):
    return prepare_uniform_1d_plan(
        layer,
        _primitive() if primitive is None else primitive,
        torch.randn(3, 6, dtype=torch.float32),
        _fake_ext(),
    )


def test_prepare_derives_stable_forward_and_feature_adjoint_descriptors() -> None:
    first = _plan()
    second = _plan()

    assert first.key == second.key
    assert first.signature == second.signature
    assert first.weight_shape == (3, 6)
    assert (first.input_width, first.output_width) == (8, 10)
    assert first.expected_value_dtype is torch.float32
    assert first.expected_index_dtype is torch.int32

    assert first.forward.name.endswith("_fwd")
    assert first.forward.batch_dim == ("indexed", "batched", "batched")
    assert first.forward.io_index_buffer == (0, -1, -1)
    assert first.forward.index_extent == (3,)
    assert first.forward.operations == ((0, 1, 1), (0, 1))
    assert first.forward.output_width == 10

    # Buffer 1 occurs three times in the two forward operations, so dX has
    # exactly three derivative paths and writes the original feature width.
    assert first.backward_x.name.endswith("_bwd")
    assert first.backward_x.num_inputs == 3
    assert first.backward_x.output_width == 8
    assert first.backward_x.operations == (
        (0, 3, 1),
        (0, 1, 3),
        (0, 3),
    )
    assert first.backward_x.num_paths == (2, 2, 1)


def test_plan_key_separates_product_layers() -> None:
    assert _plan(layer=0).key != _plan(layer=1).key


@pytest.mark.parametrize(
    (
        "layer",
        "operand_extent",
        "buffer_num_segments",
        "weight_shape",
        "expected_widths",
    ),
    (
        (0, 96, (13, 16, 1), (10, 1248), (1536, 96)),
        (1, 96, (13, 16, 1), (10, 1248), (1536, 96)),
        (0, 128, (29, 16, 4), (10, 3712), (2048, 512)),
        (1, 128, (13, 16, 1), (10, 1664), (2048, 128)),
    ),
    ids=(
        "off23-small-product0",
        "off23-small-product1",
        "off23-medium-product0",
        "off23-medium-product1",
    ),
)
def test_prepare_derives_exact_off23_product_shapes(
    layer: int,
    operand_extent: int,
    buffer_num_segments: tuple[int, int, int],
    weight_shape: tuple[int, int],
    expected_widths: tuple[int, int],
) -> None:
    primitive = _primitive(
        operand_extent=operand_extent,
        buffer_dim=(1, 1, 1),
        buffer_num_segments=buffer_num_segments,
    )
    plan = prepare_uniform_1d_plan(
        layer,
        primitive,
        torch.empty(weight_shape, dtype=torch.float32),
        _fake_ext(),
    )

    assert plan.layer == layer
    assert plan.weight_shape == weight_shape
    assert (plan.input_width, plan.output_width) == expected_widths
    assert plan.forward.buffer_dim == ("one_dimensional",) * 3
    assert plan.forward.buffer_num_segments == buffer_num_segments
    assert plan.forward.index_extent == (10,)
    assert plan.forward.output_width == expected_widths[1]
    assert plan.backward_x.buffer_dim == ("one_dimensional",) * 4
    assert plan.backward_x.buffer_num_segments == (
        *buffer_num_segments,
        buffer_num_segments[1],
    )
    assert plan.backward_x.index_extent == (10,)
    assert plan.backward_x.output_width == expected_widths[0]


@pytest.mark.parametrize(
    ("primitive", "weight", "message"),
    (
        (_primitive(num_inputs=3), torch.randn(3, 6), "two inputs and one output"),
        (_primitive(), torch.randn(3, 6, dtype=torch.float64), "require FP32"),
        (
            _primitive(),
            torch.randn(6, 3).T,
            "contiguous and 2-D",
        ),
        (
            _primitive(
                num_operands=(2,),
                operations=(0, 0),
                num_paths=(1,),
                path_indices_start=(0,),
                path_coefficients_start=(0,),
            ),
            torch.randn(3, 6),
            "no feature derivative",
        ),
    ),
)
def test_prepare_rejects_unsupported_descriptor_contracts(
    primitive: SimpleNamespace,
    weight: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises((RuntimeError, TypeError), match=message):
        prepare_uniform_1d_plan(0, primitive, weight, _fake_ext())


def test_process_registry_is_idempotent_and_rejects_key_collision() -> None:
    plan = _plan()

    register_uniform_1d_plan(plan)
    register_uniform_1d_plan(plan)
    assert custom_ops._plan_for_key(plan.key) is plan

    collision = replace(plan, signature=(*plan.signature, "collision"))
    with pytest.raises(RuntimeError, match="plan-key collision"):
        register_uniform_1d_plan(collision)


def test_guard_versions_reject_prepared_tensor_mutation() -> None:
    prepared = torch.zeros(1)
    sentinel = torch.zeros(1)
    custom_ops.check_guard_versions([prepared], [sentinel])

    prepared.add_(1)
    with pytest.raises(RuntimeError, match="was modified"):
        custom_ops.check_guard_versions([prepared], [sentinel])


def test_fake_dispatch_preserves_dynamic_rows_and_static_widths() -> None:
    features = torch.empty(17, 8, device="meta")
    grad_output = torch.empty(17, 10, device="meta")
    placeholder = torch.empty(0, device="meta")

    output = custom_ops._fake_fastf32_uniform_1d(
        placeholder,
        features,
        torch.empty(17, dtype=torch.int32, device="meta"),
        placeholder,
        placeholder,
        [],
        [],
        [],
        "plan",
        10,
        [],
        [],
    )
    grad_features = custom_ops._fake_fastf32_uniform_1d_dx(
        placeholder,
        features,
        grad_output,
        torch.empty(17, dtype=torch.int32, device="meta"),
        placeholder,
        placeholder,
        [],
        [],
        [],
        "plan",
        8,
        10,
        [],
        [],
    )

    assert output.shape == (17, 10)
    assert grad_features.shape == (17, 8)
