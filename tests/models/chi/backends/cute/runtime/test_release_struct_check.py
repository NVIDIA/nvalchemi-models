# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``OptimizedRuntime._same_structure``: ONE fused byte compare of the six structure fields (one host sync instead of six) with the per-field semantics: every single-element change of every field is a miss, a shape change is a miss without a device compare, a dtype mismatch takes the per-field ``torch.equal`` loop."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.runtime import OptimizedRuntime

FIELDS = OptimizedRuntime._STRUCT_FIELDS


def _structure(s: int = 3, n: int = 40) -> SimpleNamespace:
    g = torch.Generator().manual_seed(0)
    return SimpleNamespace(
        atomic_numbers=torch.randint(1, 90, (2, n), generator=g),
        sample_id=torch.randint(0, s, (2, n), generator=g),
        dataset_id=torch.randint(0, 4, (s,), generator=g),
        charge=torch.randint(-2, 3, (s,), generator=g).float(),
        spin=torch.ones(s),
        pbc=torch.tensor([[True, True, False]] * s),
    )


def _bucket(inp) -> SimpleNamespace:
    return SimpleNamespace(inputs=inp, struct_ref=None)


def _clone(x: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(**{k: getattr(x, k).clone() for k in FIELDS})


def test_same_structure_is_a_hit_and_caches_the_reference():
    ref = _structure()
    b = _bucket(_clone(ref))
    assert OptimizedRuntime._same_structure(b, _clone(ref))
    assert b.struct_ref is not None and b.struct_ref.dtype == torch.uint8
    assert OptimizedRuntime._same_structure(b, _clone(ref))  # cached reference reused


@pytest.mark.parametrize("field", FIELDS)
def test_every_single_element_change_is_a_miss(field):
    ref = _structure()
    b = _bucket(_clone(ref))
    assert OptimizedRuntime._same_structure(b, _clone(ref))
    other = _clone(ref)
    t = getattr(other, field).reshape(-1)
    t[-1] = (~t[-1]) if t.dtype == torch.bool else t[-1] + 1
    assert not OptimizedRuntime._same_structure(b, other), field
    # the per-field loop agrees (the old semantics)
    assert not all(torch.equal(getattr(b.inputs, k), getattr(other, k)) for k in FIELDS)


def test_shape_change_is_a_miss():
    b = _bucket(_structure(n=40))
    assert not OptimizedRuntime._same_structure(b, _structure(n=41))


def test_dtype_mismatch_takes_the_per_field_loop():
    ref = _structure()
    b = _bucket(_clone(ref))
    other = _clone(ref)
    other.charge = other.charge.double()
    assert OptimizedRuntime._same_structure(b, other) == all(
        torch.equal(getattr(ref, k), getattr(other, k)) for k in FIELDS
    )
    assert b.struct_ref is None  # no byte reference built on that path
