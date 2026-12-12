# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""CPU reference checks for native/full-kernel boundary adaptations."""

import pytest
import torch

from nvalchemi_models.models.uma._layers import SO2Convolution
from nvalchemi_models.nn._o3.rotation import SO3WignerRotation
from nvalchemi_models.nn._so2.layout import DegreeToOrderLayout


@pytest.mark.parametrize("lmax,mmax", [(1, 0), (1, 1), (2, 0), (2, 1), (2, 2)])
def test_compact_blocks_reconstruct_native_rotations_and_adjoint(lmax, mmax):
    rows = (lmax + 1) ** 2
    mapping = DegreeToOrderLayout(lmax, mmax)
    vectors = torch.randn(3, 3, dtype=torch.float64, requires_grad=True)
    gamma = torch.randn(3, dtype=torch.float64, requires_grad=True)
    rotation = SO3WignerRotation(lmax)
    full, _ = rotation(vectors, gamma)
    forward = mapping.to_m.double() @ full
    inverse = full.mT @ mapping.to_m.double().mT
    packed, packed_inv = rotation.compact(vectors, gamma, mmax=mmax)
    expected, expected_inv = [], []
    for degree in range(lmax + 1):
        start, width = degree * degree, 2 * degree + 1
        retained = min(degree, mmax)
        keep = slice(start + degree - retained, start + degree + retained + 1)
        expected.append(full[:, keep, start : start + width].flatten(1))
        expected_inv.append(full.mT[:, start : start + width, keep].flatten(1))
    torch.testing.assert_close(packed, torch.cat(expected, 1))
    torch.testing.assert_close(packed_inv, torch.cat(expected_inv, 1))
    x = torch.randn(3, rows, 2, dtype=torch.float64)
    reduced = forward @ x
    # Packed blocks are L-major within each retained degree, not M-major.
    l_rows = [
        i
        for degree in range(lmax + 1)
        for i in range(
            degree * degree + degree - min(degree, mmax),
            degree * degree + degree + min(degree, mmax) + 1,
        )
    ]
    dense = full[:, l_rows] @ x
    order = mapping._indices.tolist()
    permutation = [l_rows.index(i) for i in order]
    torch.testing.assert_close(dense[:, permutation], reduced)
    assert inverse.shape == (3, rows, len(order))
    packed_grad = torch.autograd.grad(packed.sum() + packed_inv.sum(), (vectors, gamma))
    dense_grad = torch.autograd.grad(
        torch.cat(expected, 1).sum() + torch.cat(expected_inv, 1).sum(), (vectors, gamma)
    )
    for actual, reference in zip(packed_grad, dense_grad, strict=True):
        torch.testing.assert_close(actual, reference, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("dense", [False, True])
def test_native_canonical_banks_preserve_complex_signs_and_expert_routes(dense):
    from nvalchemi_models.models.uma._backends.fastf32.composition import canonical_banks

    conv = SO2Convolution(
        in_channels=2,
        out_channels=3,
        lmax=2,
        mmax=2,
        num_experts=2,
        dense=dense,
        validate_inputs=False,
        radial_widths=None,
    )
    routes = torch.tensor([[0.2, 0.8], [0.7, 0.3]])
    banks = canonical_banks(conv, routes)
    for mode, bank in enumerate(banks):
        layer = conv.fc_m0 if mode == 0 else conv.so2_m_conv[mode - 1].fc
        effective = (
            layer.weight[None] if dense else torch.einsum("re,eoi->roi", routes, layer.weight)
        )
        if mode == 0:
            torch.testing.assert_close(bank, effective.mT)
            continue
        width = conv.so2_m_conv[mode - 1].in_size
        x = torch.randn(bank.shape[0], 2, width)
        projected = torch.einsum("rci,roi->rco", x, effective)
        a, b = projected.chunk(2, -1)
        expected = torch.cat((a[:, 0] - b[:, 1], a[:, 1] + b[:, 0]), -1)
        torch.testing.assert_close(torch.bmm(x.flatten(1)[:, None], bank)[:, 0], expected)


def test_system_signature_rejects_composition_and_conditioning_change():
    from nvalchemi_models.models.uma._backends.fastf32.composition import system_signature

    z = torch.tensor([1, 1, 8, 6, 6], dtype=torch.int32)
    ptr = torch.tensor([0, 3, 5], dtype=torch.int32)
    charge, spin, task = torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor(0)
    signature = system_signature(z, ptr, charge, spin, task)
    assert signature == system_signature(z[[2, 0, 1, 4, 3]], ptr, charge, spin, task)
    assert signature != system_signature(z + 1, ptr, charge, spin, task)
    assert signature != system_signature(z, ptr, charge + 1, spin, task)


def test_unique_coefficients_preserve_exact_values_and_first_use_order():
    from nvalchemi_models.models.uma._backends.fastf32.composition import _unique_coefficients

    a = torch.tensor([0.4, 0.61])
    b = a.clone()
    b[0] = torch.nextafter(b[0], torch.tensor(float("inf")))
    coefficients = torch.stack((a, b, a))
    unique, routes = _unique_coefficients(coefficients)
    assert torch.equal(unique, torch.stack((a, b)))
    assert routes.dtype == torch.int32
    assert routes.tolist() == [0, 1, 0]


def test_unique_coefficients_match_torch_equal_zero_and_nan_semantics():
    from nvalchemi_models.models.uma._backends.fastf32.composition import _unique_coefficients

    coefficients = torch.tensor([[0.0, 1.0], [-0.0, 1.0], [float("nan"), 1.0], [float("nan"), 1.0]])
    unique, routes = _unique_coefficients(coefficients)
    assert routes.tolist() == [0, 0, 1, 2]
    assert unique.shape == (3, 2)
    assert not torch.signbit(unique[0, 0])


def test_unique_coefficients_single_system_skips_host_dedup(monkeypatch):
    from nvalchemi_models.models.uma._backends.fastf32.composition import _unique_coefficients

    coefficients = torch.tensor([[0.4, 0.61]])

    def forbidden(*args, **kwargs):
        pytest.fail("single-system binding must skip host coefficient deduplication")

    monkeypatch.setattr(torch.Tensor, "cpu", forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", forbidden)
    monkeypatch.setattr(torch, "equal", forbidden)
    unique, routes = _unique_coefficients(coefficients)
    assert unique is coefficients
    assert routes.shape == (1,) and routes.dtype == torch.int32
    assert routes[0] == 0
