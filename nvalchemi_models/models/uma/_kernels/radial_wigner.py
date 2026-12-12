# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched radial-FC3 / Wigner fusion with compiler-owned output buffers.

Both architectures retain the narrow radial source for backward recomputation;
neither materializes the full edge-by-1536 radial or radial-gradient arena.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from nvalchemi_models._kernels.fastf32.linear.plan import (
    GroupedLinearPath,
    PreparedGroupedLinear,
    _prepare_bias,
)
from nvalchemi_models._kernels.fastf32.validation import (
    check_guard_versions,
    custom_op_guard_state,
)
from nvalchemi_models.models.uma._kernels._indices import compact_indices
from nvalchemi_models.models.uma._kernels._registry import get_backend, import_backend_component

_MODE_WIDTHS = (768, 1024, 512)


def _check_tensor(tensor, shape, dtype, device, name) -> None:
    if tensor.device != device or tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype} on {device}")
    if tuple(tensor.shape) != tuple(shape) or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous with shape {tuple(shape)}")
    if tensor.numel() and tensor.data_ptr() % 16:
        raise ValueError(f"{name} must be 16-byte aligned")


def _check_weight_pack(big, small, device, direction) -> None:
    scaled = get_backend(device).name == "sm90"
    dtype = torch.float16 if scaled else torch.bfloat16
    _check_tensor(big, (12, 128, 128), dtype, device, f"{direction}_big")
    _check_tensor(small, (12 if scaled else 24, 128, 128), dtype, device, f"{direction}_small")
    if big.requires_grad or small.requires_grad:
        raise ValueError("radial-Wigner weights must be frozen")


def _validate_inputs(source, big, small, bias, x, edges, wigner) -> None:
    """Validate metadata inside the opaque op, never read CUDA index values."""
    if not source.is_cuda or source.ndim != 2 or source.shape[1] != 128:
        raise ValueError("source must be a CUDA tensor with shape (edges, 128)")
    if x.ndim != 3:
        raise ValueError("x must have shape (nodes, 9, 128)")
    rows, nodes, device = source.shape[0], x.shape[0], source.device
    if rows and not nodes:
        raise ValueError("nonempty edges require at least one node")
    if rows + 127 >= 1 << 31 or nodes >= 1 << 31:
        raise ValueError("radial-Wigner dimensions exceed the int32 index range")
    for tensor, shape, dtype, name in (
        (source, (rows, 128), torch.float32, "source"),
        (bias, (1536,), torch.float32, "bias"),
        (x, (nodes, 9, 128), torch.float32, "x"),
        (edges, (2, rows), torch.int32, "edges"),
        (wigner, (rows, 35), torch.float32, "wigner"),
    ):
        _check_tensor(tensor, shape, dtype, device, name)
    _check_weight_pack(big, small, device, "forward")
    if bias.requires_grad:
        raise ValueError("radial-Wigner bias must be frozen")


def _check_modes(modes, rows, device) -> None:
    for mode, width, name in zip(modes, _MODE_WIDTHS, ("m0", "m1", "m2"), strict=True):
        _check_tensor(mode, (rows, width), torch.float32, device, name)


def _canonical_edge_layout(edges: Tensor) -> Tensor:
    # PyTorch treats every stride as contiguous for a singleton dimension.
    # CuTe requires an explicit unit stride on the leading mode.
    if edges.shape[1] == 1 and edges.stride(1) != 1:
        return edges.as_strided((2, 1), (1, 1))
    return edges


def _native_module(device: torch.device):
    """Select a complete forward/backward pair from the input's exact device."""
    return import_backend_component(get_backend(device), "radial_wigner_module")


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_radial_wigner_forward_out",
    mutates_args=("m0", "m1", "m2", "row_scale"),
    device_types="cuda",
)
def _radial_wigner_forward_out(
    source: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    bias: Tensor,
    x: Tensor,
    edges: Tensor,
    wigner: Tensor,
    m0: Tensor,
    m1: Tensor,
    m2: Tensor,
    guards: list[Tensor],
    sentinels: list[Tensor],
    row_scale: Tensor | None = None,
    source_row_scale: Tensor | None = None,
) -> None:
    edges = compact_indices(edges, name="edges")
    _validate_inputs(source, forward_big, forward_small, bias, x, edges, wigner)
    edges = _canonical_edge_layout(edges)
    _check_modes((m0, m1, m2), source.shape[0], source.device)
    check_guard_versions(guards, sentinels)
    metadata = {}
    if row_scale is not None:
        _check_tensor(row_scale, (source.shape[0],), torch.float32, source.device, "row_scale")
        metadata["row_scale"] = row_scale
    if source_row_scale is not None:
        _check_tensor(
            source_row_scale, (source.shape[0],), torch.float32, source.device, "source_row_scale"
        )
        metadata["source_row_scale"] = source_row_scale
    _native_module(source.device).run_forward_out(
        source, forward_big, forward_small, bias, x, edges, wigner, m0, m1, m2, **metadata
    )


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_radial_wigner_backward_out",
    mutates_args=("grad_source", "grad_wigner", "grad_x"),
    device_types="cuda",
)
def _radial_wigner_backward_out(
    gm0: Tensor,
    gm1: Tensor,
    gm2: Tensor,
    source: Tensor,
    forward_big: Tensor,
    forward_small: Tensor,
    bias: Tensor,
    backward_big: Tensor,
    backward_small: Tensor,
    x: Tensor,
    edges: Tensor,
    wigner: Tensor,
    grad_source: Tensor,
    grad_wigner: Tensor,
    grad_x: Tensor,
    guards: list[Tensor],
    sentinels: list[Tensor],
    source_row_scale: Tensor | None = None,
) -> None:
    edges = compact_indices(edges, name="edges")
    _validate_inputs(source, forward_big, forward_small, bias, x, edges, wigner)
    edges = _canonical_edge_layout(edges)
    _check_modes((gm0, gm1, gm2), source.shape[0], source.device)
    _check_weight_pack(backward_big, backward_small, source.device, "backward")
    for tensor, reference, name in (
        (grad_source, source, "grad_source"),
        (grad_wigner, wigner, "grad_wigner"),
        (grad_x, x, "grad_x"),
    ):
        _check_tensor(tensor, reference.shape, torch.float32, source.device, name)
    check_guard_versions(guards, sentinels)
    metadata = {}
    if source_row_scale is not None:
        _check_tensor(
            source_row_scale, (source.shape[0],), torch.float32, source.device, "source_row_scale"
        )
        metadata["source_row_scale"] = source_row_scale
    _native_module(source.device).run_backward_out(
        gm0,
        gm1,
        gm2,
        source,
        forward_big,
        forward_small,
        bias,
        backward_big,
        backward_small,
        x,
        edges,
        wigner,
        grad_source,
        grad_wigner,
        grad_x,
        **metadata,
    )


class _RadialWigner(torch.autograd.Function):
    """Expose only the source, node and Wigner adjoints for frozen FC3 weights."""

    @staticmethod
    def forward(
        source,
        forward_big,
        forward_small,
        bias,
        backward_big,
        backward_small,
        x,
        edges,
        wigner,
        guards,
        sentinels,
        source_row_scale,
    ):
        output = tuple(source.new_empty((source.shape[0], width)) for width in _MODE_WIDTHS)
        row_scale = source.new_empty((source.shape[0],)) if source_row_scale is not None else None
        _radial_wigner_forward_out(
            source,
            forward_big,
            forward_small,
            bias,
            x,
            edges,
            wigner,
            *output,
            guards,
            sentinels,
            row_scale,
            source_row_scale,
        )
        return output if row_scale is None else (*output, row_scale)

    @staticmethod
    def setup_context(ctx, inputs, output):
        *tensors, guards, sentinels, source_row_scale = inputs
        ctx.row_scaled = source_row_scale is not None
        if ctx.row_scaled:
            tensors.append(source_row_scale)
            ctx.mark_non_differentiable(output[-1])
        # Recompute radial tiles from E-by-128 source, not saved E-by-1536 values.
        ctx.save_for_backward(*tensors, *guards, *sentinels)
        ctx.guard_count = len(guards)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gm0, gm1, gm2, *unused_scale_grad):
        (
            source,
            forward_big,
            forward_small,
            bias,
            backward_big,
            backward_small,
            x,
            edges,
            wigner,
            *saved,
        ) = ctx.saved_tensors
        source_row_scale = saved.pop(0) if ctx.row_scaled else None
        count = ctx.guard_count
        grad_source = torch.empty_like(source)
        grad_wigner = torch.empty_like(wigner)
        grad_x = torch.zeros_like(x)  # Node gradients are accumulated atomically.
        _radial_wigner_backward_out(
            gm0.contiguous(),
            gm1.contiguous(),
            gm2.contiguous(),
            source,
            forward_big,
            forward_small,
            bias,
            backward_big,
            backward_small,
            x,
            edges,
            wigner,
            grad_source,
            grad_wigner,
            grad_x,
            list(saved[:count]),
            list(saved[count:]),
            source_row_scale,
        )
        return (
            grad_source,
            None,
            None,
            None,
            None,
            None,
            grad_x,
            None,
            grad_wigner,
            None,
            None,
            None,
        )


@dataclass(frozen=True, slots=True)
class PreparedRadialWigner:
    """Reuse frozen UMA-S radial-FC3 packs and their mutation guards."""

    forward_big: Tensor
    forward_small: Tensor
    bias: Tensor
    backward_big: Tensor
    backward_small: Tensor
    guards: list[Tensor]
    sentinels: list[Tensor]

    @classmethod
    def from_fp32_weight(cls, weight: Tensor, bias: Tensor) -> PreparedRadialWigner:
        """Prepare bounded-range FP16x3 radial FC3 weights once for SM90.

        The native UMA-S SM90 predictor supplies producer row scales for live
        source values and radial adjoints. Direct calls without that metadata
        retain the fixed-256 FP16 split domain. Weight packing stays fixed-scale.
        """
        from nvalchemi_models.models.uma._kernels._fp16x3 import prepare_fp16x3_weights

        if not isinstance(weight, Tensor) or tuple(weight.shape) != (1536, 128):
            raise ValueError("UMA-S radial FC3 weights must have shape (1536, 128)")
        if bias is None:
            raise ValueError("UMA-S radial FC3 requires a bias tensor")
        if get_backend(weight.device).name != "sm90":
            raise ValueError("FP16x3 radial FC3 requires SM90")
        paths = tuple(GroupedLinearPath(0, group * 128) for group in range(12))
        blocks = tuple(weight.reshape(12, 128, 128).transpose(-1, -2).unbind(0))
        weights = prepare_fp16x3_weights(blocks, paths, guard_sources=(weight,))
        packed_bias, bias_guards = _prepare_bias(bias, output_width=1536, device=weight.device)
        guards, sentinels = custom_op_guard_state(
            weights.source_guards, weights.derived_guards, bias_guards
        )
        return cls(
            weights.forward_big,
            weights.forward_small,
            packed_bias,
            weights.backward_big,
            weights.backward_small,
            guards,
            sentinels,
        )

    @classmethod
    def from_grouped_plan(cls, plan: PreparedGroupedLinear) -> PreparedRadialWigner:
        """Reuse SM80 packs or convert the supplied SM90 plan once to FP16x3.

        Conversion uses the plan's represented BF16 weight values, including
        when canonical source guards were deliberately discarded. Original
        consumed guards remain live alongside the new FP16 pack guards.
        """
        plan.check()
        expected_paths = tuple(GroupedLinearPath(0, group * 128) for group in range(12))
        if (
            plan.route_count != 1
            or plan.input_width != 128
            or plan.output_width != 1536
            or plan.paths != expected_paths
            or not plan.has_bias
        ):
            raise ValueError("radial-Wigner fusion requires the UMA-S shared FC3 plan")
        operands = plan.operands()
        backend = get_backend(operands.forward_big.device)
        if backend.radial_wigner_module is None:
            raise ValueError(f"{backend.name} does not support radial-Wigner fusion")
        # Fused kernels read the packed weights and bias directly. The grouped
        # GEMM work tables are not inputs to either fused direction.
        guards, sentinels = [], []
        for tensor, sentinel in zip(operands.guard_tensors, operands.guard_sentinels, strict=True):
            if tensor is operands.forward_work or tensor is operands.backward_work:
                continue
            guards.append(tensor)
            sentinels.append(sentinel)
        assert operands.bias is not None  # noqa: S101 - Validated biased plan owns its bias tensor.
        if backend.name == "sm90":
            from nvalchemi_models.models.uma._kernels._fp16x3 import prepare_fp16x3_weights

            with torch.inference_mode(False):
                represented = (
                    operands.backward_big.float()
                    + operands.backward_small[:12].float()
                    + operands.backward_small[12:].float()
                )
            weights = prepare_fp16x3_weights(
                tuple(represented.unbind(0)), expected_paths, retain_source_guards=False
            )
            plan.check()
            packed_guards, packed_sentinels = custom_op_guard_state(weights.derived_guards)
            return cls(
                weights.forward_big,
                weights.forward_small,
                operands.bias,
                weights.backward_big,
                weights.backward_small,
                guards + packed_guards,
                sentinels + packed_sentinels,
            )
        return cls(
            operands.forward_big,
            operands.forward_small,
            operands.bias,
            operands.backward_big,
            operands.backward_small,
            guards,
            sentinels,
        )

    def __call__(
        self,
        source: Tensor,
        x: Tensor,
        edges: Tensor,
        wigner: Tensor,
        *,
        source_row_scale: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
        """Apply the matched forward/adjoint, optionally returning row-scale metadata."""
        edges = compact_indices(edges, name="edges")
        return _RadialWigner.apply(
            source,
            self.forward_big,
            self.forward_small,
            self.bias,
            self.backward_big,
            self.backward_small,
            x,
            edges,
            wigner,
            self.guards,
            self.sentinels,
            source_row_scale,
        )


class RadialWignerInput(NamedTuple):
    """Deferred FC3 input consumed directly by the fused Conv1 producer."""

    source: Tensor
    plan: PreparedRadialWigner


__all__ = ["PreparedRadialWigner", "RadialWignerInput"]
