# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The release runtime inside an OUTER CUDA-graph capture (CPU: the guards and the overflow API, with the capture state faked)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import nvalchemi_models.models.chi._backends.cute.runtime as RT
from nvalchemi_models.models.chi._backends.cute.runtime import OptimizedRuntime, _Bucket
from nvalchemi_models.models.chi._serving.runtime import OptimizedNotWarm, OptimizedOptions


def _rt():
    rt = OptimizedRuntime.__new__(OptimizedRuntime)
    rt.options = OptimizedOptions(high_precision=True)
    rt.facts = SimpleNamespace(gradient=True)
    rt._slots, rt._buckets = {}, {}
    rt._ovf_acc = None
    return rt


def _bucket():
    return RT._Bucket(key=(1, 128, 1, 64, True), plan=None, inputs=SimpleNamespace())


@pytest.fixture
def capturing(monkeypatch):
    monkeypatch.setattr(RT, "_capturing", lambda: True)


def test_capture_needs_a_structure_key(capturing):
    with pytest.raises(OptimizedNotWarm, match="structure_key"):
        _rt()._bucket(SimpleNamespace(), (1, 128, 1), None, None)


def test_capture_refuses_an_unplanned_or_uncaptured_bucket(capturing):
    rt = _rt()
    with pytest.raises(OptimizedNotWarm, match="warmed bucket"):
        rt._bucket(SimpleNamespace(), (1, 128, 1), 3, None)  # nothing planned
    rt._slots[(1, 128, 1)] = 128
    rt._buckets[(1, 128, 1, 128, True)] = _Bucket(
        (1, 128, 1, 128, True), None, None, struct_key=3, captured=None, calls=1
    )
    with pytest.raises(OptimizedNotWarm, match="warmed bucket"):
        rt._bucket(
            SimpleNamespace(), (1, 128, 1), 3, None
        )  # planned, one eager call, not captured yet
    rt._buckets[(1, 128, 1, 128, True)].captured = object()
    with pytest.raises(OptimizedNotWarm, match="warmed bucket"):
        rt._bucket(SimpleNamespace(), (1, 128, 1), 4, None)  # another structure
    assert (
        rt._bucket(SimpleNamespace(), (1, 128, 1), 3, None) is rt._buckets[(1, 128, 1, 128, True)]
    )


def test_captured_calls_only_accumulate_the_overflow_word(capturing):
    rt = _rt()
    b = _bucket()
    out = SimpleNamespace(overflow=torch.tensor([0, 4], dtype=torch.int32))
    with pytest.raises(OptimizedNotWarm, match="overflow word"):
        rt._overflow_gate(out, b, None, None)  # no eager warm-up allocated the word
    b.ovf_acc = torch.zeros(2, dtype=torch.int32)
    rt.options.overflow_check_every = 1  # even the every-call read is not done inside a capture
    rt._overflow_gate(out, b, None, None)
    assert b.ovf_acc.tolist() == [0, 4] and b.ovf_unchecked == 0 and rt._ovf_acc is b.ovf_acc


def test_eager_calls_allocate_the_word_even_when_reading_every_call():
    rt = _rt()
    rt.options.overflow_check_every = 1
    seen = []
    rt.pipeline = SimpleNamespace(check_overflow=lambda out: seen.append(out))
    out = SimpleNamespace(overflow=torch.zeros(3, dtype=torch.int32))
    b = _bucket()
    rt._overflow_gate(out, b, None, None)
    assert (
        b.ovf_acc is not None
        and b.ovf_acc.shape == (3,)
        and rt._ovf_acc is b.ovf_acc
        and seen == [out]
    )


def test_read_overflow_reads_once_and_clears(monkeypatch):
    rt = _rt()
    assert rt.read_overflow() is False  # no word yet
    b = _bucket()
    b.ovf_acc = rt._ovf_acc = torch.tensor([0, 0, 8], dtype=torch.int32)
    b.ovf_unchecked = 5
    rt._buckets[b.key] = b
    assert rt.overflow_word() is rt._ovf_acc
    assert rt.read_overflow() is True
    assert rt._ovf_acc.tolist() == [0, 0, 0] and b.ovf_unchecked == 0
    assert rt.read_overflow() is False
    monkeypatch.setattr(RT, "_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="after the replay"):
        rt.read_overflow()
    with pytest.raises(RuntimeError, match="after the replay"):
        rt.grow_and_replan()


def test_packer_refuses_a_repack_inside_a_capture(monkeypatch):
    from nvalchemi_models.models.chi._serving import packer

    m = packer.ServingPacker.__new__(packer.ServingPacker)  # the packer both executions share
    m._cache = None
    monkeypatch.setattr(packer, "_capturing", lambda: True)
    monkeypatch.setattr(packer.ServingPacker, "_fingerprint", staticmethod(lambda data: ("fp",)))
    with pytest.raises(OptimizedNotWarm, match="never packed"):
        m._pack(SimpleNamespace())
    m._cache = {"fp": ("other",)}
    with pytest.raises(OptimizedNotWarm, match="structure changed"):
        m._pack(SimpleNamespace())


def test_an_eager_read_keeps_the_bits_outer_capture_replays_left_in_the_folded_word():
    """``overflow_check_every == 1``: an eager call reads ITS OWN overflow words and leaves the bucket's folded word alone. Bits an outer capture's replays ORed into the folded word stay there and the caller's next ``read_overflow`` reports
    them (before: the eager call's reset dropped them silently)."""
    rt = _rt()
    rt.options.overflow_check_every = 1
    read = []
    rt.pipeline = SimpleNamespace(check_overflow=lambda out: read.append(out.overflow.clone()))
    folded = torch.tensor(
        [0, 4], dtype=torch.int32
    )  # a replay inside the caller's capture overflowed sample 34
    b = RT._Bucket(key=(1, 128, 1, 64, True), plan=None, inputs=SimpleNamespace(ovf_acc=folded))
    rt._buckets[b.key] = b
    out = SimpleNamespace(overflow=torch.zeros(2, dtype=torch.int32))  # this eager call fits
    rt._overflow_gate(out, b, None, None)
    assert len(read) == 1 and read[0].tolist() == [
        0,
        0,
    ]  # the eager call's own words were read (and passed)
    assert b.ovf_acc is folded and folded.tolist() == [0, 4]  # no reset: the replay's bits are kept
    assert rt.read_overflow() is True  # ... and reported to the caller
    assert folded.tolist() == [0, 0] and rt.read_overflow() is False  # read_overflow clears
