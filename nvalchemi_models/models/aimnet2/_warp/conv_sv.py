# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Adapted from NVIDIA's MIT-licensed scalar/vector convolution implementation
# in AIMNetCentral, aimnet/kernels/conv_sv_2d_sp_wp.py; comparison release 0.2.0:
# https://github.com/isayevlab/aimnetcentral/blob/v0.2.0/aimnet/kernels/conv_sv_2d_sp_wp.py
# Changes in this implementation split the kernels and Torch wrappers, use local padding and
# shape conventions, and integrate with the shared autograd/transform route.
# NVIDIA additions are Apache-2.0; the upstream NVIDIA MIT notice is retained
# in .licenses/Third_party_attr_source.txt, "AIMNet2 Warp convolution".

"""CUDA-only Warp scalar/vector convolution."""

from __future__ import annotations

import torch
import warp as wp

from nvalchemi_models.models.aimnet2._warp.conv_sv_kernels import (
    conv_sv_backward_basis,
    conv_sv_backward_features,
    conv_sv_double_backward_basis_grad_output,
    conv_sv_double_backward_features_basis,
    conv_sv_double_backward_features_grad_output,
    conv_sv_forward,
)

__all__ = ("conv_sv_2d_sp",)


wp.init()


def _torch_stream(tensor: torch.Tensor) -> wp.Stream:
    """Return the active PyTorch CUDA stream for a Warp launch."""
    return wp.stream_from_torch(torch.cuda.current_stream(tensor.device))


def _from_torch(tensor: torch.Tensor, dtype: type | None = None):
    """Wrap a PyTorch tensor for Warp kernels without Warp autograd ownership.

    Parameters
    ----------
    tensor : torch.Tensor
        PyTorch tensor whose storage is exposed to a Warp kernel.
    dtype : type or None, optional
        Optional Warp element type for reinterpretation, such as ``wp.vec4f``.

    Returns
    -------
    Warp array
        Non-owning Warp view with Warp autograd disabled.
    """
    return wp.from_torch(tensor, dtype=dtype, requires_grad=False, return_ctype=True)


def _check_inputs(
    features: torch.Tensor,
    neighbors: torch.Tensor,
    packed_basis: torch.Tensor,
) -> None:
    if not features.is_cuda or not packed_basis.is_cuda or not neighbors.is_cuda:
        raise ValueError("ConvSV requires CUDA tensors")
    if features.dtype != torch.float32 or packed_basis.dtype != torch.float32:
        raise ValueError("ConvSV features and basis must use float32")
    if neighbors.dtype != torch.int32:
        raise ValueError("ConvSV neighbors must use int32")
    if features.ndim != 3:
        raise ValueError("features must have shape (N, C, R)")
    if neighbors.ndim != 2 or neighbors.shape[0] != features.shape[0]:
        raise ValueError("neighbors must have shape (N, K)")
    if packed_basis.shape != (*neighbors.shape, features.shape[2], 4):
        raise ValueError("packed_basis must have shape (N, K, R, 4)")
    if not (features.device == neighbors.device == packed_basis.device):
        raise ValueError("ConvSV tensors must share a device")


@torch.library.custom_op(
    "nvalchemi_models::conv_sv_2d_sp_fwd", mutates_args=(), device_types=["cuda"]
)
def _conv_sv_forward_op(
    features: torch.Tensor,
    neighbors: torch.Tensor,
    packed_basis: torch.Tensor,
) -> torch.Tensor:
    output = torch.empty((*features.shape, 4), dtype=features.dtype, device=features.device)
    wp.launch(
        conv_sv_forward,
        dim=features.shape,
        inputs=(
            _from_torch(features.detach()),
            _from_torch(neighbors.detach()),
            _from_torch(packed_basis.detach(), dtype=wp.vec4f),
            _from_torch(output, dtype=wp.vec4f),
        ),
        device=wp.device_from_torch(features.device),
        stream=_torch_stream(features),
    )
    return output


@_conv_sv_forward_op.register_fake
def _conv_sv_forward_fake(
    features: torch.Tensor,
    neighbors: torch.Tensor,
    packed_basis: torch.Tensor,
) -> torch.Tensor:
    del neighbors, packed_basis
    return features.new_empty((*features.shape, 4))


@torch.library.custom_op(
    "nvalchemi_models::conv_sv_2d_sp_bwd", mutates_args=(), device_types=["cuda"]
)
def _conv_sv_backward_op(
    grad_output: torch.Tensor,
    features: torch.Tensor,
    neighbors: torch.Tensor,
    packed_basis: torch.Tensor,
) -> list[torch.Tensor]:
    grad_features = torch.zeros_like(features)
    grad_basis = torch.zeros(
        (*neighbors.shape, features.shape[2], 4),
        dtype=packed_basis.dtype,
        device=packed_basis.device,
    )
    grad_output = grad_output.detach().contiguous()

    wp.launch(
        conv_sv_backward_features,
        dim=features.shape,
        inputs=(
            _from_torch(neighbors.detach()),
            _from_torch(packed_basis.detach(), dtype=wp.vec4f),
            _from_torch(grad_output, dtype=wp.vec4f),
            _from_torch(grad_features),
        ),
        device=wp.device_from_torch(features.device),
        stream=_torch_stream(features),
    )
    wp.launch(
        conv_sv_backward_basis,
        dim=(*neighbors.shape, features.shape[2]),
        inputs=(
            _from_torch(features.detach()),
            _from_torch(neighbors.detach()),
            _from_torch(grad_output, dtype=wp.vec4f),
            _from_torch(grad_basis, dtype=wp.vec4f),
        ),
        device=wp.device_from_torch(features.device),
        stream=_torch_stream(features),
    )
    return [grad_features, grad_basis]


@_conv_sv_backward_op.register_fake
def _conv_sv_backward_fake(
    grad_output: torch.Tensor,
    features: torch.Tensor,
    neighbors: torch.Tensor,
    packed_basis: torch.Tensor,
) -> list[torch.Tensor]:
    del grad_output
    return [
        features.new_empty(features.shape),
        packed_basis.new_empty((*neighbors.shape, features.shape[2], 4)),
    ]


@torch.library.custom_op(
    "nvalchemi_models::conv_sv_2d_sp_bwd_bwd", mutates_args=(), device_types=["cuda"]
)
def _conv_sv_double_backward_op(
    grad_output: torch.Tensor,
    grad_grad_features: torch.Tensor,
    grad_grad_basis: torch.Tensor,
    features: torch.Tensor,
    neighbors: torch.Tensor,
    packed_basis: torch.Tensor,
) -> list[torch.Tensor]:
    grad_output_double_from_basis = torch.zeros(
        (*features.shape, 4), dtype=features.dtype, device=features.device
    )
    grad_output_double_from_features = torch.zeros_like(grad_output_double_from_basis)
    grad_features_double = torch.zeros_like(features)
    grad_basis_double = torch.zeros_like(packed_basis)
    grad_output = grad_output.detach().contiguous()
    grad_grad_features = grad_grad_features.detach().contiguous()
    grad_grad_basis = grad_grad_basis.detach().contiguous()

    wp.launch(
        conv_sv_double_backward_basis_grad_output,
        dim=features.shape,
        inputs=(
            _from_torch(features.detach()),
            _from_torch(neighbors.detach()),
            _from_torch(grad_grad_basis, dtype=wp.vec4f),
            _from_torch(grad_output_double_from_basis, dtype=wp.vec4f),
        ),
        device=wp.device_from_torch(features.device),
        stream=_torch_stream(features),
    )
    wp.launch(
        conv_sv_double_backward_features_grad_output,
        dim=features.shape,
        inputs=(
            _from_torch(neighbors.detach()),
            _from_torch(packed_basis.detach(), dtype=wp.vec4f),
            _from_torch(grad_grad_features),
            _from_torch(grad_output_double_from_features, dtype=wp.vec4f),
        ),
        device=wp.device_from_torch(features.device),
        stream=_torch_stream(features),
    )
    wp.launch(
        conv_sv_double_backward_features_basis,
        dim=(*neighbors.shape, features.shape[2]),
        inputs=(
            _from_torch(neighbors.detach()),
            _from_torch(grad_output, dtype=wp.vec4f),
            _from_torch(grad_grad_features),
            _from_torch(grad_basis_double, dtype=wp.vec4f),
        ),
        device=wp.device_from_torch(features.device),
        stream=_torch_stream(features),
    )
    wp.launch(
        conv_sv_backward_features,
        dim=features.shape,
        inputs=(
            _from_torch(neighbors.detach()),
            _from_torch(grad_grad_basis, dtype=wp.vec4f),
            _from_torch(grad_output, dtype=wp.vec4f),
            _from_torch(grad_features_double),
        ),
        device=wp.device_from_torch(features.device),
        stream=_torch_stream(features),
    )
    return [
        grad_output_double_from_basis + grad_output_double_from_features,
        grad_features_double,
        grad_basis_double,
    ]


@_conv_sv_double_backward_op.register_fake
def _conv_sv_double_backward_fake(
    grad_output: torch.Tensor,
    grad_grad_features: torch.Tensor,
    grad_grad_basis: torch.Tensor,
    features: torch.Tensor,
    neighbors: torch.Tensor,
    packed_basis: torch.Tensor,
) -> list[torch.Tensor]:
    del grad_output, grad_grad_features, grad_grad_basis
    return [
        features.new_empty((*features.shape, 4)),
        features.new_empty(features.shape),
        packed_basis.new_empty((*neighbors.shape, features.shape[2], 4)),
    ]


def _conv_sv_save_inputs(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: tuple[torch.Tensor, ...],
    output: torch.Tensor | list[torch.Tensor],
) -> None:
    del output
    ctx.save_for_backward(*inputs)


@torch.compiler.allow_in_graph
def _conv_sv_backward(
    ctx: torch.autograd.function.FunctionCtx,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor, None, torch.Tensor]:
    features, neighbors, packed_basis = ctx.saved_tensors
    grad_features, grad_basis = torch.ops.nvalchemi_models.conv_sv_2d_sp_bwd(
        grad_output.contiguous(),
        features,
        neighbors,
        packed_basis,
    )
    return grad_features, None, grad_basis


@torch.compiler.allow_in_graph
def _conv_sv_double_backward(
    ctx: torch.autograd.function.FunctionCtx,
    *grad_outputs: tuple[torch.Tensor | None, torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor, None, torch.Tensor]:
    grad_grad_features, grad_grad_basis = grad_outputs[0]
    grad_output, features, neighbors, packed_basis = ctx.saved_tensors
    if grad_grad_features is None:
        grad_grad_features = torch.zeros_like(features)
    if grad_grad_basis is None:
        grad_grad_basis = torch.zeros_like(packed_basis)
    grad_output_double, grad_features_double, grad_basis_double = (
        torch.ops.nvalchemi_models.conv_sv_2d_sp_bwd_bwd(
            grad_output,
            grad_grad_features,
            grad_grad_basis,
            features,
            neighbors,
            packed_basis,
        )
    )
    return grad_output_double, grad_features_double, None, grad_basis_double


torch.library.register_autograd(
    "nvalchemi_models::conv_sv_2d_sp_fwd",
    _conv_sv_backward,
    setup_context=_conv_sv_save_inputs,
)
torch.library.register_autograd(
    "nvalchemi_models::conv_sv_2d_sp_bwd",
    _conv_sv_double_backward,
    setup_context=_conv_sv_save_inputs,
)


def conv_sv_2d_sp(
    features: torch.Tensor,
    neighbors: torch.Tensor,
    packed_basis: torch.Tensor,
) -> torch.Tensor:
    """Compute CUDA scalar/vector moments using the nvalchemi_models Warp operator.

    Parameters
    ----------
    features : torch.Tensor, shape (N, C, R), float32
        Per-atom scalar features for each channel and radial basis index.
    neighbors : torch.Tensor, shape (N, K), int32
        Rectangular neighbor indices, with negative entries marking padding.
    packed_basis : torch.Tensor, shape (N, K, R, 4), float32
        Packed scalar/vector basis coefficients for each atom, neighbor, and radial
        index.

    Returns
    -------
    torch.Tensor, shape (N, C, R, 4), float32
        Accumulated scalar and Cartesian vector moments.
    """
    _check_inputs(features, neighbors, packed_basis)
    return torch.ops.nvalchemi_models.conv_sv_2d_sp_fwd(
        features.contiguous(),
        neighbors.contiguous(),
        packed_basis.contiguous(),
    )
