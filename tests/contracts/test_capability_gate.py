# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The compute-capability gate in tests/conftest.py, with a fake device (CPU only)."""

from __future__ import annotations

import pytest
import torch

from tests.conftest import pytest_collection_modifyitems as gate


class _Item:
    """The part of ``pytest.Item`` that the gate touches."""

    nodeid = "tests/fake.py::test_fake"

    def __init__(self, *markers: pytest.Mark) -> None:
        self.markers = {marker.name: marker for marker in markers}
        self.added: list[pytest.MarkDecorator] = []

    def get_closest_marker(self, name: str):
        return self.markers.get(name)

    def add_marker(self, marker: pytest.MarkDecorator) -> None:
        self.added.append(marker)

    @property
    def skip_reason(self) -> str | None:
        reasons = [m.kwargs["reason"] for m in self.added if m.name == "skip"]
        return reasons[0] if reasons else None


def _mark(name: str, *args, **kwargs) -> pytest.Mark:
    return getattr(pytest.mark, name)(*args, **kwargs).mark


def _run(monkeypatch, device: tuple[int, int] | None, *markers: pytest.Mark) -> _Item:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: device is not None)
    calls: list[int] = []

    def capability(*_args):
        calls.append(1)
        return device

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_name",
        lambda *_a: pytest.fail("the gate must not read the GPU name"),
    )
    item = _Item(*markers)
    gate(None, [item, _Item(*markers)])
    assert len(calls) <= 1, "the capability is read once per session"
    return item


@pytest.mark.parametrize(
    ("device", "marker", "reason"),
    [
        (
            (8, 0),
            _mark("exact_capability", 9, 0),
            "requires compute capability == 9.0, device is 8.0",
        ),
        ((9, 0), _mark("exact_capability", 9, 0), None),
        (
            (12, 0),
            _mark("exact_capability", 9, 0),
            "requires compute capability == 9.0, device is 12.0",
        ),
        (
            (8, 0),
            _mark("min_capability", 9, 0),
            "requires compute capability >= 9.0, device is 8.0",
        ),
        ((8, 9), _mark("min_capability", 8, 9), None),
        ((12, 0), _mark("min_capability", 9, 0), None),
        ((8, 0), _mark("cuda"), None),
    ],
)
def test_gate_skips_by_capability(monkeypatch, device, marker, reason):
    assert _run(monkeypatch, device, marker).skip_reason == reason


@pytest.mark.parametrize(
    "marker",
    [_mark("cuda"), _mark("min_capability", 8, 0), _mark("exact_capability", 9, 0)],
)
def test_gate_skips_every_cuda_marker_without_a_device(monkeypatch, marker):
    assert _run(monkeypatch, None, marker).skip_reason == "requires a usable CUDA device"


def test_gate_leaves_unmarked_tests_alone(monkeypatch):
    assert _run(monkeypatch, None).skip_reason is None
    assert _run(monkeypatch, (8, 0)).skip_reason is None


@pytest.mark.parametrize(
    "marker",
    [
        _mark("exact_capability"),
        _mark("exact_capability", 9),
        _mark("min_capability", "9", "0"),
        _mark("min_capability", 9, 0, 1),
        _mark("min_capability", 9.0, 0),
        _mark("exact_capability", major=9, minor=0),
        _mark("exact_capability", 0, 0),
    ],
)
def test_gate_rejects_bad_marker_arguments(monkeypatch, marker):
    with pytest.raises(pytest.UsageError, match=marker.name):
        _run(monkeypatch, (9, 0), marker)
    with pytest.raises(pytest.UsageError, match=marker.name):
        _run(monkeypatch, None, marker)


def test_capability_marker_alone_is_selected_by_minus_m_cuda(pytester, monkeypatch):
    """A GPU job selects with ``-m cuda``, so a capability marker must add ``cuda``."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (9, 0))
    pytester.makeini(
        """
        [pytest]
        markers =
            cuda: requires a usable CUDA device
            min_capability(major, minor): needs at least this capability
            exact_capability(major, minor): needs exactly this capability
        """
    )
    pytester.makeconftest("from tests.conftest import pytest_collection_modifyitems  # noqa: F401")
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.exact_capability(9, 0)
        def test_exact():
            pass

        @pytest.mark.min_capability(8, 0)
        def test_min():
            pass

        def test_plain():
            pass
        """
    )
    result = pytester.inline_run("-m", "cuda", "-p", "no:cacheprovider")
    result.assertoutcome(passed=2)
