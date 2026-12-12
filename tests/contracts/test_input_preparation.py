# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declared preparation through the public extension and input APIs."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import nvalchemi_models.inputs as input_api
from nvalchemi_models.inputs import prepare_inputs
from nvalchemi_models.specs import ConditioningSpec, ModelSpec, RepresentationSpec, TensorSpec


def _model(*, dtype=torch.int32, required=False, conversions=True):
    field = TensorSpec(
        shape="[B]",
        native_dtype=dtype,
        quantity="conditioning",
        unit=None,
        convertible_shapes=("[B,1]",) if conversions else (),
        convertible_dtypes=("int", "real") if conversions else (),
    )
    spec = ModelSpec(
        representation=RepresentationSpec(name="extension", assumptions=()),
        neighbors=(),
        required_inputs={"q"} if required else set(),
        optional_inputs=set() if required else {"q"},
        tensors={"q": field},
        conditioning={
            "q": ConditioningSpec(
                meaning="test field",
                omission="forbidden" if required else "model_default",
                domain="model-owned",
            )
        },
        outputs={},
    )
    return SimpleNamespace(spec=spec, validate_inputs=False)


def test_native_inputs_reuse_tensors_and_preserve_mapping_and_raw_geometry():
    value = torch.tensor([1, 2], dtype=torch.int32)
    positions = torch.randn(3, 3, dtype=torch.float64)
    batch = {"q": value, "positions": positions, "num_systems": 2}
    result = prepare_inputs(_model(), batch)
    assert result is not batch
    assert result["q"] is value
    assert result["positions"] is positions
    assert result == batch
    assert "q" not in prepare_inputs(_model(), {})


class _RejectScalarReads(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            raise AssertionError("trusted normalization read tensor values on the host")
        return func(*args, **(kwargs or {}))


def test_graph_index_normalization_reuses_native_and_trusts_valid_wide_storage():
    native = torch.tensor([0, 3], dtype=torch.int32)
    original = native.long()
    with _RejectScalarReads():
        assert input_api.normalize_graph_index(native, name="edge_index") is native
        narrow = input_api.normalize_graph_index(original, name="edge_index")
    torch.testing.assert_close(narrow, native)
    assert original.dtype == torch.int64
    with pytest.raises(TypeError, match="int32 or int64"):
        input_api.normalize_graph_index(native.float(), name="edge_index")


def test_checked_graph_index_normalization_validates_before_narrowing():
    with pytest.raises(ValueError, match="representable"):
        input_api.normalize_graph_index(
            torch.tensor([2**32], dtype=torch.int64), name="edge_index", check_values=True
        )
    with pytest.raises(ValueError, match="outside"):
        input_api.normalize_graph_index(
            torch.tensor([4], dtype=torch.int32),
            name="edge_index",
            check_values=True,
            min_value=0,
            max_value=3,
        )


def test_canonical_trusted_index_option_only_skips_declared_graph_index_range():
    original = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    spec = _model().spec
    model = SimpleNamespace(
        spec=replace(
            spec,
            optional_inputs=spec.optional_inputs | {"edge_index"},
            tensors={
                **spec.tensors,
                "edge_index": TensorSpec(
                    shape="[2,E]",
                    native_dtype=torch.int32,
                    quantity="atom_index",
                    unit=None,
                    convertible_dtypes=("int",),
                ),
            },
        ),
    )
    with _RejectScalarReads():
        prepared = prepare_inputs(
            model, {"edge_index": original}, auto_convert_inputs=True, check_index_values=False
        )
    torch.testing.assert_close(prepared["edge_index"], original.int())
    with pytest.raises(ValueError, match="native dtype"):
        prepare_inputs(model, {"edge_index": original})
    with pytest.raises(ValueError, match="representable"):
        prepare_inputs(model, {"edge_index": original + 2**32}, auto_convert_inputs=True)
    with pytest.raises(ValueError, match="representable"):
        prepare_inputs(
            model, {"q": torch.tensor([2**32])}, auto_convert_inputs=True, check_index_values=False
        )


@pytest.mark.parametrize("convert", [False, True])
@pytest.mark.parametrize("shape", [(1, 2), (2, 1, 1), ()])
def test_undeclared_shapes_are_rejected(shape, convert):
    with pytest.raises(ValueError, match="shape"):
        prepare_inputs(
            _model(), {"q": torch.zeros(shape, dtype=torch.int32)}, auto_convert_inputs=convert
        )


@pytest.mark.parametrize(
    "value", [torch.ones(2, 1, dtype=torch.int32), torch.ones(2, dtype=torch.float64)]
)
def test_conversion_is_explicit_and_native_declaration_can_forbid_it(value):
    with pytest.raises(ValueError, match="native"):
        prepare_inputs(_model(), {"q": value})
    result = prepare_inputs(_model(), {"q": value}, auto_convert_inputs=True)
    assert result["q"].shape == (2,)
    assert result["q"].dtype == torch.int32
    assert result["q"].device == value.device
    with pytest.raises(ValueError, match="native"):
        prepare_inputs(_model(conversions=False), {"q": value}, auto_convert_inputs=True)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ],
)
def test_documented_dtype_categories(dtype):
    result = prepare_inputs(
        _model(), {"q": torch.tensor([1, 2], dtype=dtype)}, auto_convert_inputs=True
    )
    torch.testing.assert_close(result["q"], torch.tensor([1, 2], dtype=torch.int32))


@pytest.mark.parametrize(
    "dtype",
    [torch.bool, torch.complex64, torch.complex128, torch.uint16, torch.uint32, torch.uint64],
)
def test_categories_exclude_boolean_complex_and_other_unsigned_storage(dtype):
    with pytest.raises(ValueError, match="dtype"):
        prepare_inputs(_model(), {"q": torch.tensor([1], dtype=dtype)}, auto_convert_inputs=True)


def test_concrete_dtype_declarations_can_accept_boolean_and_complex():
    model = _model(dtype=torch.complex128)
    field = replace(model.spec.tensors["q"], convertible_dtypes=(torch.complex64,))
    model.spec = replace(model.spec, tensors={"q": field})
    value = torch.tensor([1 + 2j], dtype=torch.complex64)
    result = prepare_inputs(model, {"q": value}, auto_convert_inputs=True)
    torch.testing.assert_close(result["q"], value.to(torch.complex128))
    model = _model(dtype=torch.bool)
    result = prepare_inputs(model, {"q": torch.tensor([True])})
    assert result["q"].dtype == torch.bool


@pytest.mark.parametrize(
    "value", [1.5, float("nan"), float("inf"), -float("inf"), 2**31, -(2**31) - 1]
)
def test_integer_cast_checks_original_values_without_diagnostics(value):
    with pytest.raises(ValueError, match="integral|finite|representable"):
        prepare_inputs(
            _model(), {"q": torch.tensor([value], dtype=torch.float64)}, auto_convert_inputs=True
        )


@pytest.mark.parametrize("value", [2**31, -(2**31) - 1, 2**32 + 1])
def test_integer_to_integer_narrowing_cannot_wrap(value):
    with pytest.raises(ValueError, match="representable"):
        prepare_inputs(
            _model(), {"q": torch.tensor([value], dtype=torch.int64)}, auto_convert_inputs=True
        )


@pytest.mark.parametrize("dtype", [torch.int64, torch.float64])
def test_int32_exact_boundaries_remain_valid(dtype):
    original = torch.tensor([-(2**31), 2**31 - 1], dtype=dtype)
    result = prepare_inputs(_model(), {"q": original}, auto_convert_inputs=True)
    torch.testing.assert_close(result["q"], torch.tensor([-(2**31), 2**31 - 1], dtype=torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_floating_upper_bound_does_not_round_int_max_up(dtype):
    with pytest.raises(ValueError, match="representable"):
        prepare_inputs(
            _model(), {"q": torch.tensor([2**31], dtype=dtype)}, auto_convert_inputs=True
        )
    with pytest.raises(ValueError, match="representable"):
        prepare_inputs(
            _model(dtype=torch.int64),
            {"q": torch.tensor([2**63], dtype=dtype)},
            auto_convert_inputs=True,
        )


def test_floating_cast_and_shape_conversion_preserve_fractional_value_and_autograd():
    original = torch.tensor([[0.5], [1.25]], dtype=torch.float64, requires_grad=True)
    prepared = prepare_inputs(
        _model(dtype=torch.float32), {"q": original}, auto_convert_inputs=True
    )
    assert prepared["q"].dtype == torch.float32
    assert prepared["q"].shape == (2,)
    prepared["q"].square().sum().backward()
    torch.testing.assert_close(original.grad, 2 * original.detach())


def test_none_requires_conversion_and_permission_and_never_fills_defaults():
    batch = {"q": None}
    with pytest.raises(TypeError, match="tensor"):
        prepare_inputs(_model(), batch)
    assert prepare_inputs(_model(), batch, auto_convert_inputs=True) == {}
    assert batch == {"q": None}
    with pytest.raises(TypeError, match="tensor"):
        prepare_inputs(_model(required=True), batch, auto_convert_inputs=True)


def test_symbolic_dimensions_follow_authoritative_batch_pointer():
    model = _model()
    pointer = TensorSpec(shape="[B+1]", native_dtype=torch.int32, quantity="pointer", unit=None)
    model.spec = replace(
        model.spec,
        optional_inputs={"q", "batch_ptr"},
        tensors={"q": model.spec.tensors["q"], "batch_ptr": pointer},
    )
    with pytest.raises(ValueError, match="shape"):
        prepare_inputs(
            model,
            {
                "q": torch.ones(1, dtype=torch.int32),
                "batch_ptr": torch.tensor([0, 1, 1], dtype=torch.int32),
            },
        )


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8])
def test_integer_target_boundaries_are_checked_before_conversion(dtype):
    bounds = torch.iinfo(dtype)
    # The upper endpoint itself may be rounded up in float64 for int64.
    upper_valid = bounds.max if dtype != torch.int64 else 2**63 - 1024
    original = torch.tensor([bounds.min, upper_valid], dtype=torch.float64)
    result = prepare_inputs(_model(dtype=dtype), {"q": original}, auto_convert_inputs=True)
    torch.testing.assert_close(result["q"], torch.tensor([bounds.min, upper_valid], dtype=dtype))
    with pytest.raises(ValueError, match="representable"):
        prepare_inputs(
            _model(dtype=dtype),
            {"q": torch.tensor([bounds.max + 1], dtype=torch.float64)},
            auto_convert_inputs=True,
        )


def test_optional_nonconditioning_none_is_not_omission():
    model = _model()
    model.spec = replace(model.spec, conditioning={})
    with pytest.raises(TypeError, match="tensor"):
        prepare_inputs(model, {"q": None}, auto_convert_inputs=True)


@pytest.mark.parametrize("convert", [False, True])
def test_known_model_device_is_checked_without_moving_tensors(convert):
    model = _model()
    model.device = torch.device("cpu")
    value = torch.empty(2, dtype=torch.int32, device="meta")
    batch = {"q": value}
    with pytest.raises(ValueError, match="same device"):
        prepare_inputs(model, batch, auto_convert_inputs=convert)
    assert batch["q"] is value
    assert value.device.type == "meta"
