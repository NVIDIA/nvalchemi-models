# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible matched CuTe producer for UMA Conv1."""

from __future__ import annotations

import torch
from torch import Tensor

from nvalchemi_models.models.uma._kernels._indices import compact_indices
from nvalchemi_models.models.uma._kernels.spec import (
    UMASpec,
    canonicalize_uma_spec,
    get_uma_spec,
    resolve_wigner_conv1_uma_spec,
)


def _resolve_producer_spec(
    x_full: Tensor,
    wigner: Tensor,
    radial: Tensor,
    spec: UMASpec | None,
) -> UMASpec:
    """Resolve a registered geometry from explicit metadata or tensor widths."""
    explicit = canonicalize_uma_spec(spec) if spec is not None else None
    if x_full.ndim != 3 or wigner.ndim != 2 or radial.ndim != 2:
        raise ValueError("producer tensors do not match a registered UMA kernel geometry")

    geometry = (
        int(x_full.shape[1]),
        int(x_full.shape[2]),
        int(wigner.shape[1]),
        int(radial.shape[1]),
    )
    if explicit is None:
        return resolve_wigner_conv1_uma_spec(
            full_rows=geometry[0],
            sphere_channels=geometry[1],
            compact_wigner_width=geometry[2],
            radial_width=geometry[3],
        )
    expected = (
        explicit.full_rows,
        explicit.sphere_channels,
        explicit.compact_wigner_width,
        explicit.conv1_radial_width,
    )
    if geometry != expected:
        raise ValueError("producer tensors do not match a registered UMA kernel geometry")
    return explicit


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_wigner_conv1_out",
    mutates_args=("m0", "m1", "m2"),
    device_types="cuda",
)
def _uma_wigner_conv1_out(
    x_full: Tensor,
    edge_index: Tensor,
    wigner: Tensor,
    radial: Tensor,
    m0: Tensor,
    m1: Tensor,
    m2: Tensor,
    spec_key: str,
) -> None:
    """Fill compiler-owned conv1 inputs with the CuTe edge visitor."""
    # Keep CuTe/TVM-FFI opaque to Dynamo and optional outside this backend.
    from nvalchemi_models.models.uma._kernels.common.wigner_conv1_forward import (
        run_wigner_conv1_forward_out,
    )

    spec = get_uma_spec(spec_key)
    edges = edge_index.shape[1]
    expected_wigner = (edges, spec.compact_wigner_width)
    if wigner.ndim != 2 or tuple(wigner.shape) != expected_wigner:
        raise ValueError(f"wigner must have shape {list(expected_wigner)}")
    if not wigner.is_contiguous():
        raise ValueError("wigner must be contiguous")
    run_wigner_conv1_forward_out(
        x_full,
        edge_index,
        wigner,
        radial,
        m0,
        m1,
        m2,
        spec=spec,
    )


@torch.library.custom_op(
    "nvalchemi_models::_fastf32_uma_wigner_conv1_backward_direct_out",
    mutates_args=("grad_x", "grad_wigner", "grad_radial"),
    device_types="cuda",
)
def _uma_wigner_conv1_backward_direct_out(
    gm0: Tensor,
    gm1: Tensor,
    gm2: Tensor,
    wigner_flat: Tensor,
    radial: Tensor,
    x_full: Tensor,
    edge_index: Tensor,
    grad_x: Tensor,
    grad_wigner: Tensor,
    grad_radial: Tensor,
    spec_key: str,
) -> None:
    """Fill compiler-owned node, Wigner, and radial gradient buffers."""
    # Keep CuTe/TVM-FFI opaque to Dynamo and optional outside this backend.
    from nvalchemi_models.models.uma._kernels.common.wigner_conv1_backward import (
        run_wigner_conv1_backward_direct_out,
    )

    spec = get_uma_spec(spec_key)
    run_wigner_conv1_backward_direct_out(
        gm0,
        gm1,
        gm2,
        wigner_flat,
        radial,
        x_full,
        edge_index,
        grad_x,
        grad_wigner,
        grad_radial,
        spec=spec,
    )


def uma_wigner_conv1_backward_direct(
    gm0: Tensor,
    gm1: Tensor,
    gm2: Tensor,
    wigner_flat: Tensor,
    radial: Tensor,
    x_full: Tensor,
    edge_index: Tensor,
    *,
    spec: UMASpec | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Allocate visible gradient buffers and fill them with the CuTe adjoint."""
    edge_index = compact_indices(edge_index, name="edge_index")
    spec = _resolve_producer_spec(x_full, wigner_flat, radial, spec)
    nodes = x_full.shape[0]
    edges = edge_index.shape[1]
    grad_x = torch.zeros(
        (nodes, spec.full_rows, spec.sphere_channels),
        dtype=x_full.dtype,
        device=x_full.device,
    )
    grad_wigner = wigner_flat.new_empty((edges, spec.compact_wigner_width))
    grad_radial = radial.new_empty((edges, spec.conv1_radial_width))
    _uma_wigner_conv1_backward_direct_out(
        gm0,
        gm1,
        gm2,
        wigner_flat,
        radial,
        x_full,
        edge_index,
        grad_x,
        grad_wigner,
        grad_radial,
        spec.key,
    )
    return grad_x, grad_wigner, grad_radial


class _UmaWignerConv1(torch.autograd.Function):
    """Attach the matched adjoint while keeping all allocations in the graph."""

    @staticmethod
    def forward(
        x_full: Tensor,
        edge_index: Tensor,
        wigner: Tensor,
        radial: Tensor,
        spec_key: str,
    ) -> tuple[Tensor, Tensor, Tensor]:
        spec = get_uma_spec(spec_key)
        edges = edge_index.shape[1]
        widths = spec.conv1_input_widths
        m0 = x_full.new_empty((edges, widths[0]))
        m1 = x_full.new_empty((edges, widths[1]))
        m2 = x_full.new_empty((edges, widths[2]))
        _uma_wigner_conv1_out(
            x_full,
            edge_index,
            wigner,
            radial,
            m0,
            m1,
            m2,
            spec_key,
        )
        return m0, m1, m2

    @staticmethod
    def setup_context(
        ctx: object,
        inputs: tuple[Tensor, Tensor, Tensor, Tensor, str],
        output: tuple[Tensor, Tensor, Tensor],
    ) -> None:
        del output
        x_full, edge_index, wigner, radial, spec_key = inputs
        ctx.spec_key = spec_key  # type: ignore[attr-defined]
        ctx.save_for_backward(  # type: ignore[attr-defined]
            edge_index,
            wigner,
            radial,
            x_full,
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: object,
        gm0: Tensor,
        gm1: Tensor,
        gm2: Tensor,
    ) -> tuple[Tensor, None, Tensor, Tensor, None]:
        edge_index, wigner, radial, x_full = (  # type: ignore[attr-defined]
            ctx.saved_tensors
        )
        grad_x, grad_wigner, grad_radial = uma_wigner_conv1_backward_direct(
            gm0.contiguous(),
            gm1.contiguous(),
            gm2.contiguous(),
            wigner,
            radial,
            x_full,
            edge_index,
            spec=get_uma_spec(ctx.spec_key),  # type: ignore[attr-defined]
        )
        return grad_x, None, grad_wigner, grad_radial, None


def uma_wigner_conv1(
    x_full: Tensor,
    edge_index: Tensor,
    wigner: Tensor,
    radial: Tensor,
    *,
    spec: UMASpec | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return three compiler-owned packed conv1 inputs from the CuTe visitor."""
    resolved = _resolve_producer_spec(x_full, wigner, radial, spec)
    edge_index = compact_indices(edge_index, name="edge_index")
    return _UmaWignerConv1.apply(x_full, edge_index, wigner, radial, resolved.key)


__all__ = [
    "uma_wigner_conv1",
    "uma_wigner_conv1_backward_direct",
]
