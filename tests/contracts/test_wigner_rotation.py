# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Wigner polynomial and compact-layout values and derivative contracts."""

import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from nvalchemi_models.nn._o3.rotation import SO3WignerRotation, _degree_two_from_rotation


def _rank_two_reference(rotation):
    a, b = 1 / math.sqrt(2), 1 / math.sqrt(6)
    basis = rotation.new_tensor(
        [
            [[0, 0, a], [0, 0, 0], [a, 0, 0]],
            [[0, a, 0], [a, 0, 0], [0, 0, 0]],
            [[-b, 0, 0], [0, 2 * b, 0], [0, 0, -b]],
            [[0, 0, 0], [0, 0, a], [0, a, 0]],
            [[-a, 0, 0], [0, 0, 0], [0, 0, a]],
        ]
    )
    rotated = rotation[:, None] @ basis[None] @ rotation.mT[:, None]
    return torch.einsum("iab,ejab->eij", basis, rotated)


def _pack(full, lmax, mmax, inverse=False):
    blocks = []
    for degree in range(lmax + 1):
        start, width = degree * degree, 2 * degree + 1
        keep = min(degree, mmax)
        retained = slice(start + degree - keep, start + degree + keep + 1)
        block = (
            full[:, start : start + width, retained]
            if inverse
            else full[:, retained, start : start + width]
        )
        blocks.append(block.flatten(1))
    return torch.cat(blocks, -1)


def test_wigner_does_not_launch_tiny_batched_matrix_products():
    class MatrixProducts(TorchDispatchMode):
        def __init__(self):
            self.calls = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.bmm.default, torch.ops.aten.mm.default):
                self.calls.append(func)
            return func(*args, **(kwargs or {}))

    vectors = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
    gamma = torch.randn(7, dtype=torch.float64, requires_grad=True)
    with MatrixProducts() as products:
        result, inverse = SO3WignerRotation(2)(vectors, gamma)
        grad = torch.autograd.grad(result.sum() + inverse.sum(), vectors, create_graph=True)[0]
        torch.autograd.grad(grad.sum(), vectors)
    assert not products.calls


def test_rank_two_polynomial_does_not_assume_exact_orthogonality():
    rotation = torch.randn(3, 3, 3, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(3, 5, 5, dtype=torch.float64)
    actual, reference = _degree_two_from_rotation(rotation), _rank_two_reference(rotation)
    torch.testing.assert_close(actual, reference, atol=2e-12, rtol=2e-12)
    gradients = []
    for values in (actual, reference):
        first = torch.autograd.grad((values * weight).sum(), rotation, create_graph=True)[0]
        second = torch.autograd.grad(first.sum(), rotation)[0]
        gradients.append((first, second))
    for got, want in zip(*gradients, strict=True):
        torch.testing.assert_close(got, want, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("edges", [1, 7, 65])
def test_rank_two_matches_tensor_basis_through_second_derivatives(dtype, edges):
    generator = torch.Generator().manual_seed(1729)
    vectors = torch.randn(edges, 3, generator=generator, dtype=dtype, requires_grad=True)
    gamma = torch.randn(edges, generator=generator, dtype=dtype, requires_grad=True)
    weight = torch.randn(edges, 5, 5, generator=generator, dtype=dtype)
    full, _ = SO3WignerRotation(2)(vectors, gamma)
    actual = full[:, 4:9, 4:9]
    reference = _rank_two_reference(full[:, 1:4, 1:4])
    atol = 3e-5 if dtype == torch.float32 else 2e-12
    torch.testing.assert_close(actual, reference, atol=atol, rtol=atol)
    derivatives = []
    for values in (actual, reference):
        first = torch.autograd.grad(
            (values * weight).sum(), (vectors, gamma), create_graph=True, retain_graph=True
        )
        second = torch.autograd.grad(
            first[0].sum() + first[1].sum(), (vectors, gamma), retain_graph=True
        )
        derivatives.append(first + second)
    for actual_gradient, reference_gradient in zip(*derivatives, strict=True):
        torch.testing.assert_close(actual_gradient, reference_gradient, atol=atol, rtol=atol)


@pytest.mark.parametrize("compact", [False, True])
def test_omitted_roll_matches_explicit_zero_through_second_derivatives(compact):
    vectors = torch.tensor(
        [[0.2, 0.5, -0.1], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    module = SO3WignerRotation(2)
    zero = vectors.new_zeros(vectors.shape[0])
    if compact:
        actual = module.compact(vectors, mmax=1)
        expected = module.compact(vectors, zero, mmax=1)
    else:
        actual = module(vectors)
        expected = module(vectors, zero)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)

    derivatives = []
    for values in (actual, expected):
        loss = sum(
            (value.flatten() * torch.arange(value.numel(), dtype=value.dtype)).sum()
            for value in values
        )
        (first,) = torch.autograd.grad(loss, vectors, create_graph=True)
        (second,) = torch.autograd.grad(first.sum(), vectors)
        derivatives.append((first, second))
    for got, want in zip(*derivatives, strict=True):
        torch.testing.assert_close(got, want, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize(
    "lmax,mmax", [(degree, order) for degree in range(5) for order in range(degree + 1)]
)
@pytest.mark.parametrize("edges", [0, 1, 65])
def test_compact_wigner_matches_dense_layout_and_gradients(lmax, mmax, edges):
    vectors = torch.randn(edges, 3, dtype=torch.float64, requires_grad=True)
    gamma = torch.randn(edges, dtype=torch.float64, requires_grad=True)
    module = SO3WignerRotation(lmax)
    full, inverse = module(vectors, gamma)
    expected = (_pack(full, lmax, mmax), _pack(inverse, lmax, mmax, inverse=True))
    actual = module.compact(vectors, gamma, mmax=mmax)
    for got, want in zip(actual, expected, strict=True):
        assert got.is_contiguous()
        torch.testing.assert_close(got, want, atol=0, rtol=0)
    if lmax == 0:
        return
    weights = tuple(torch.randn_like(value) for value in expected)
    grads = []
    for values in (actual, expected):
        loss = sum((value * weight).sum() for value, weight in zip(values, weights, strict=True))
        first = torch.autograd.grad(loss, (vectors, gamma), create_graph=True, retain_graph=True)
        second = torch.autograd.grad(
            sum(value.sum() for value in first), (vectors, gamma), retain_graph=True
        )
        grads.append(first + second)
    for got, want in zip(*grads, strict=True):
        torch.testing.assert_close(got, want, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("lmax", range(5))
def test_compact_wigner_avoids_the_dense_arena(lmax):
    size = (lmax + 1) ** 2

    class DenseArena(TorchDispatchMode):
        def __init__(self):
            self.shapes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            values = result if isinstance(result, (tuple, list)) else (result,)
            for value in values:
                if isinstance(value, torch.Tensor) and value.shape == (7, size, size):
                    self.shapes.append(value.shape)
            return result

    vectors = torch.randn(7, 3, dtype=torch.float64)
    gamma = torch.randn(7, dtype=torch.float64)
    module = SO3WignerRotation(lmax)
    with DenseArena() as arena:
        packed, inverse = module.compact(vectors, gamma, mmax=min(lmax, 1))
    assert packed.is_contiguous() and inverse.is_contiguous()
    # Degree zero's block is itself the one-element dense representation.
    if lmax > 0:
        assert not arena.shapes


@pytest.mark.parametrize("mmax", [-1, 3])
def test_compact_wigner_rejects_invalid_orders(mmax):
    with pytest.raises(ValueError, match="mmax must be between 0 and lmax"):
        SO3WignerRotation(2).compact(torch.ones(1, 3), torch.zeros(1), mmax=mmax)
