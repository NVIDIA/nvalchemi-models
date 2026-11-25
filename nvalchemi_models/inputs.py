# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare explicitly declared model input representations before execution."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import torch

from nvalchemi_models.specs import ModelSpec, TensorSpec

__all__ = ("prepare_inputs",)

_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
_REAL_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _dimensions(shape: str) -> tuple[str, ...]:
    """Split a bracketed declaration without interpreting scientific meaning."""
    text = shape.replace(" ", "")
    if not text.startswith("[") or not text.endswith("]"):
        raise ValueError(f"unsupported tensor shape declaration {shape!r}")
    return tuple(text[1:-1].split(",")) if text[1:-1] else ()


def _match_shape(
    shape: torch.Size, declaration: str, symbols: dict[str, int]
) -> dict[str, int] | None:
    """Match rank, fixed dimensions, and repeated symbolic dimensions."""
    dimensions = _dimensions(declaration)
    if len(shape) != len(dimensions):
        return None
    matched = dict(symbols)
    for size, dimension in zip(shape, dimensions, strict=True):
        if dimension.isdecimal():
            if size != int(dimension):
                return None
            continue
        token = re.fullmatch(r"([A-Za-z_]\w*)([+-]\d+)?", dimension)
        if token is None:
            raise ValueError(f"unsupported tensor dimension {dimension!r}")
        name, offset = token.groups()
        value = size - int(offset or 0)
        if value < 0 or (name in matched and matched[name] != value):
            return None
        matched[name] = value
    return matched


def _allows_dtype(declaration: TensorSpec, dtype: torch.dtype) -> bool:
    """Resolve only the documented integer and real storage categories."""
    return any(
        source == dtype
        or (source == "int" and dtype in _INT_DTYPES)
        or (source == "real" and dtype in _REAL_DTYPES)
        for source in declaration.convertible_dtypes
    )


def _check_integer_conversion(value: torch.Tensor, target: torch.dtype, *, name: str) -> None:
    """Check original values before an integer cast, including exact endpoints."""
    try:
        bounds = torch.iinfo(target)
    except TypeError:
        return
    if value.is_complex():
        raise ValueError(f"{name} cannot convert complex values to an integer dtype")
    if value.is_floating_point():
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} integer conversion requires finite values")
        if not bool((value == value.trunc()).all()):
            raise ValueError(f"{name} integer conversion requires integral values")
        # An exclusive power-of-two upper bound remains exact in floating point;
        # comparing to iinfo.max would round that endpoint up for narrow floats.
        outside = (value < bounds.min) | (value >= bounds.max + 1)
    else:
        source_bounds = torch.iinfo(value.dtype) if value.dtype != torch.bool else None
        if source_bounds is None or (
            source_bounds.min >= bounds.min and source_bounds.max <= bounds.max
        ):
            return
        if value.dtype in (torch.uint16, torch.uint32, torch.uint64):
            # PyTorch does not implement ordered comparisons for these dtypes.
            if any(
                x < bounds.min or x > bounds.max for x in value.detach().cpu().reshape(-1).tolist()
            ):
                raise ValueError(f"{name} values are not representable in {target}")
            return
        outside = torch.zeros_like(value, dtype=torch.bool)
        if source_bounds is not None and source_bounds.min < bounds.min:
            outside = outside | (value < bounds.min)
        if source_bounds is not None and source_bounds.max > bounds.max:
            outside = outside | (value > bounds.max)
    if bool(outside.any()):
        raise ValueError(f"{name} values are not representable in {target}")


def prepare_inputs(
    model: Any,
    batch: Mapping[str, Any],
    *,
    auto_convert_inputs: bool = False,
) -> dict[str, Any]:
    """Return a shallow batch copy with declared native input representations.

    Native shapes and dtypes are required by default. Enabling conversion accepts
    only declared alternatives; the supported shape conversion is ``[B,1]`` to
    ``[B]``. Integer casts inspect original finite, integral, representable values
    regardless of model diagnostics. Floating casts preserve autograd connections.

    Raw geometry fields and other undeclared fields pass through for their owning
    helpers to validate. No devices, units, or scientific defaults are changed.
    Only conversion-enabled, omission-permitted conditioning may use ``None`` as
    absence. Final native validation and scientific semantics remain model-owned.
    """
    if not isinstance(batch, Mapping):
        raise TypeError("model inputs must be a mapping")
    if not isinstance(auto_convert_inputs, bool):
        raise TypeError("auto_convert_inputs must be boolean")
    spec = model.spec
    if not isinstance(spec, ModelSpec):
        raise TypeError("model.spec must be a ModelSpec")
    prepared = dict(batch)
    model_device = getattr(model, "device", None)
    if model_device is not None:
        model_device = torch.device(model_device)
    symbols: dict[str, int] = {}
    # Graph pointers establish B before conditioning can establish its own size.
    names = sorted(spec.tensors, key=lambda name: name != "batch_ptr")
    for name in names:
        if name not in prepared:
            continue
        value = prepared[name]
        if value is None:
            conditioning = spec.conditioning.get(name)
            if (
                auto_convert_inputs
                and conditioning is not None
                and conditioning.omission != "forbidden"
            ):
                del prepared[name]
                continue
            raise TypeError(
                f"{name} must be a tensor; omission must be represented by an absent key"
            )
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if model_device is not None and value.device != model_device:
            raise ValueError(f"{name} must be on the same device as the model ({model_device})")
        declaration = spec.tensors[name]
        matched = _match_shape(value.shape, declaration.shape, symbols)
        if matched is None:
            native = declaration.shape.replace(" ", "")
            can_flatten = (
                auto_convert_inputs
                and native == "[B]"
                and any(
                    shape.replace(" ", "") == "[B,1]" for shape in declaration.convertible_shapes
                )
            )
            matched = _match_shape(value.shape, "[B,1]", symbols) if can_flatten else None
            if matched is None:
                raise ValueError(
                    f"{name} must have native shape {declaration.shape}; got {tuple(value.shape)}"
                )
            value = value[:, 0]
        symbols = matched
        if value.dtype != declaration.native_dtype:
            if not auto_convert_inputs or not _allows_dtype(declaration, value.dtype):
                raise ValueError(
                    f"{name} must use native dtype {declaration.native_dtype}; got {value.dtype}"
                )
            _check_integer_conversion(value, declaration.native_dtype, name=name)
            value = value.to(dtype=declaration.native_dtype)
        prepared[name] = value
    return prepared
