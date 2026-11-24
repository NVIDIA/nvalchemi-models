# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Adapted from NVIDIA's MIT-licensed scalar/vector convolution implementation
# in AIMNetCentral, aimnet/kernels/conv_sv_2d_sp_wp.py; comparison release 0.2.0:
# https://github.com/isayevlab/aimnetcentral/blob/v0.2.0/aimnet/kernels/conv_sv_2d_sp_wp.py
# Changes in this implementation split the kernels and Torch wrappers, use local padding and
# shape conventions, and integrate with the shared autograd/transform route.
# NVIDIA additions are Apache-2.0; the upstream NVIDIA MIT notice is retained
# in .licenses/Third_party_attr_source.txt, "AIMNet2 Warp convolution".

"""Warp kernels for rectangular scalar/vector neighbor moments."""

from __future__ import annotations

import warp as wp


@wp.kernel(enable_backward=False)
def conv_sv_forward(
    features: wp.array3d(dtype=wp.float32),
    neighbors: wp.array2d(dtype=wp.int32),
    packed_basis: wp.array3d(dtype=wp.vec4f),
    output: wp.array3d(dtype=wp.vec4f),
):
    """Accumulate scalar/vector radial moments over one neighbor row.

    Parameters
    ----------
    features : wp.array3d(dtype=wp.float32), shape (N, C, R)
        Per-atom feature values by channel and radial index.
    neighbors : wp.array2d(dtype=wp.int32), shape (N, K)
        Rectangular neighbor indices; negative padding entries are skipped.
    packed_basis : wp.array3d(dtype=wp.vec4f), shape (N, K, R)
        Packed scalar/vector basis coefficient for each atom-neighbor-radial slot.
    output : wp.array3d(dtype=wp.vec4f), shape (N, C, R)
        Accumulation target receiving one four-component moment per input feature.
    """
    atom, channel, radial = wp.tid()
    moment = wp.vec4f(0.0, 0.0, 0.0, 0.0)
    for slot in range(neighbors.shape[1]):
        neighbor = neighbors[atom, slot]
        if neighbor < 0:
            continue
        if neighbor >= features.shape[0]:
            break
        moment = moment + features[neighbor, channel, radial] * packed_basis[atom, slot, radial]
    output[atom, channel, radial] = moment


@wp.kernel(enable_backward=False)
def conv_sv_backward_features(
    neighbors: wp.array2d(dtype=wp.int32),
    packed_basis: wp.array3d(dtype=wp.vec4f),
    grad_output: wp.array3d(dtype=wp.vec4f),
    grad_features: wp.array3d(dtype=wp.float32),
):
    """Accumulate feature gradients from every valid neighbor contribution.

    Parameters
    ----------
    neighbors : wp.array2d(dtype=wp.int32), shape (N, K)
        Rectangular neighbor indices; negative padding entries are skipped.
    packed_basis : wp.array3d(dtype=wp.vec4f), shape (N, K, R)
        Packed scalar/vector basis coefficients from the forward pass.
    grad_output : wp.array3d(dtype=wp.vec4f), shape (N, C, R)
        Cotangent for each accumulated scalar/vector moment.
    grad_features : wp.array3d(dtype=wp.float32), shape (A, C, R)
        In-place feature-gradient accumulator indexed by source atom; A is the
        feature tensor's atom count.
    """
    atom, channel, radial = wp.tid()
    for slot in range(neighbors.shape[1]):
        neighbor = neighbors[atom, slot]
        if neighbor < 0:
            continue
        if neighbor >= grad_features.shape[0]:
            break
        wp.atomic_add(
            grad_features,
            neighbor,
            channel,
            radial,
            wp.dot(grad_output[atom, channel, radial], packed_basis[atom, slot, radial]),
        )


@wp.kernel(enable_backward=False)
def conv_sv_backward_basis(
    features: wp.array3d(dtype=wp.float32),
    neighbors: wp.array2d(dtype=wp.int32),
    grad_output: wp.array3d(dtype=wp.vec4f),
    grad_basis: wp.array3d(dtype=wp.vec4f),
):
    """Compute packed-basis gradients for each valid neighbor slot.

    Parameters
    ----------
    features : wp.array3d(dtype=wp.float32), shape (A, C, R)
        Source feature values contributing to each atom's moment.
    neighbors : wp.array2d(dtype=wp.int32), shape (N, K)
        Rectangular neighbor indices; invalid slots are skipped.
    grad_output : wp.array3d(dtype=wp.vec4f), shape (N, C, R)
        Cotangent for each accumulated scalar/vector moment.
    grad_basis : wp.array3d(dtype=wp.vec4f), shape (N, K, R)
        Output gradient for each packed-basis neighbor slot.
    """
    atom, slot, radial = wp.tid()
    neighbor = neighbors[atom, slot]
    if neighbor < 0 or neighbor >= features.shape[0]:
        return

    gradient = wp.vec4f(0.0, 0.0, 0.0, 0.0)
    for channel in range(features.shape[1]):
        gradient = gradient + (
            features[neighbor, channel, radial] * grad_output[atom, channel, radial]
        )
    grad_basis[atom, slot, radial] = gradient


@wp.kernel(enable_backward=False)
def conv_sv_double_backward_features_basis(
    neighbors: wp.array2d(dtype=wp.int32),
    grad_output: wp.array3d(dtype=wp.vec4f),
    grad_grad_features: wp.array3d(dtype=wp.float32),
    grad_basis: wp.array3d(dtype=wp.vec4f),
):
    """Differentiate feature gradients with respect to the packed basis.

    Parameters
    ----------
    neighbors : wp.array2d(dtype=wp.int32), shape (N, K)
        Rectangular neighbor indices; invalid slots are skipped.
    grad_output : wp.array3d(dtype=wp.vec4f), shape (N, C, R)
        Cotangent for the forward moment output.
    grad_grad_features : wp.array3d(dtype=wp.float32), shape (A, C, R)
        Second-order cotangent for feature gradients, indexed by source atom.
    grad_basis : wp.array3d(dtype=wp.vec4f), shape (N, K, R)
        Output second derivative with respect to each packed basis slot.
    """
    atom, slot, radial = wp.tid()
    neighbor = neighbors[atom, slot]
    if neighbor < 0 or neighbor >= grad_grad_features.shape[0]:
        return

    gradient = wp.vec4f(0.0, 0.0, 0.0, 0.0)
    for channel in range(grad_grad_features.shape[1]):
        gradient = gradient + (
            grad_grad_features[neighbor, channel, radial] * grad_output[atom, channel, radial]
        )
    grad_basis[atom, slot, radial] = gradient


@wp.kernel(enable_backward=False)
def conv_sv_double_backward_features_grad_output(
    neighbors: wp.array2d(dtype=wp.int32),
    packed_basis: wp.array3d(dtype=wp.vec4f),
    grad_grad_features: wp.array3d(dtype=wp.float32),
    grad_output: wp.array3d(dtype=wp.vec4f),
):
    """Differentiate feature gradients with respect to the output cotangent.

    Parameters
    ----------
    neighbors : wp.array2d(dtype=wp.int32), shape (N, K)
        Rectangular neighbor indices; negative padding entries are skipped.
    packed_basis : wp.array3d(dtype=wp.vec4f), shape (N, K, R)
        Packed scalar/vector basis coefficients from the forward pass.
    grad_grad_features : wp.array3d(dtype=wp.float32), shape (A, C, R)
        Second-order cotangent for feature gradients, indexed by source atom.
    grad_output : wp.array3d(dtype=wp.vec4f), shape (N, C, R)
        Output accumulator for the derivative with respect to the original
        moment cotangent.
    """
    atom, channel, radial = wp.tid()
    gradient = wp.vec4f(0.0, 0.0, 0.0, 0.0)
    for slot in range(neighbors.shape[1]):
        neighbor = neighbors[atom, slot]
        if neighbor < 0:
            continue
        if neighbor >= grad_grad_features.shape[0]:
            break
        gradient = gradient + (
            grad_grad_features[neighbor, channel, radial] * packed_basis[atom, slot, radial]
        )
    grad_output[atom, channel, radial] = gradient


@wp.kernel(enable_backward=False)
def conv_sv_double_backward_basis_grad_output(
    features: wp.array3d(dtype=wp.float32),
    neighbors: wp.array2d(dtype=wp.int32),
    grad_grad_basis: wp.array3d(dtype=wp.vec4f),
    grad_output: wp.array3d(dtype=wp.vec4f),
):
    """Differentiate packed-basis gradients with respect to output cotangent.

    Parameters
    ----------
    features : wp.array3d(dtype=wp.float32), shape (A, C, R)
        Source feature values contributing to each atom's moment.
    neighbors : wp.array2d(dtype=wp.int32), shape (N, K)
        Rectangular neighbor indices; negative padding entries are skipped.
    grad_grad_basis : wp.array3d(dtype=wp.vec4f), shape (N, K, R)
        Second-order cotangent for packed-basis gradients.
    grad_output : wp.array3d(dtype=wp.vec4f), shape (N, C, R)
        Output accumulator for the derivative with respect to the original
        moment cotangent.
    """
    atom, channel, radial = wp.tid()
    gradient = wp.vec4f(0.0, 0.0, 0.0, 0.0)
    for slot in range(neighbors.shape[1]):
        neighbor = neighbors[atom, slot]
        if neighbor < 0:
            continue
        if neighbor >= features.shape[0]:
            break
        gradient = gradient + (
            features[neighbor, channel, radial] * grad_grad_basis[atom, slot, radial]
        )
    grad_output[atom, channel, radial] = gradient
