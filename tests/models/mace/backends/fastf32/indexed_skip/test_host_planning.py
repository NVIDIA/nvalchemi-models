# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only contracts for MACE indexed BF16x6 planning."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.mace._kernels.indexed_skip import dispatch
from nvalchemi_models.models.mace._kernels.indexed_skip import plan as indexed_plan


def test_backward_schedule_omits_logical_zero_tiles() -> None:
    """Launch only real dX GEMMs while retaining the omitted-zero count."""
    components = (
        indexed_plan._DirectionComponent(0, 0, 0),
        indexed_plan._DirectionComponent(128, -1, 0),
        indexed_plan._DirectionComponent(256, -1, 0),
        indexed_plan._DirectionComponent(384, -1, 0),
    )

    tasks, omitted = indexed_plan._task_rows(
        (64, 0, 64),
        components,
        groups_per_route=1,
    )

    assert tasks == [
        (0, 64, 0, 0, 0),
        (64, 64, 0, 2, 0),
    ]
    assert omitted == 6
    assert all(group >= 0 for _, _, _, group, _ in tasks)


def test_direction_components_require_exact_forward_coverage() -> None:
    """Reject missing and multiply-written forward destination blocks."""
    path = indexed_plan.IndexedLinearPath(0, 0)
    with pytest.raises(ValueError, match="missing block at channel 128"):
        indexed_plan._make_direction_components(
            (path,),
            backward=False,
            destination_width=256,
        )

    with pytest.raises(ValueError, match="duplicate at channel 0"):
        indexed_plan._make_direction_components(
            (path, indexed_plan.IndexedLinearPath(128, 0)),
            backward=False,
            destination_width=128,
        )


def test_direction_components_mark_unwritten_dx_blocks() -> None:
    """Represent source blocks with no adjoint path without fake GEMM groups."""
    components = indexed_plan._make_direction_components(
        (indexed_plan.IndexedLinearPath(0, 0),),
        backward=True,
        destination_width=512,
    )

    assert components == (
        indexed_plan._DirectionComponent(0, 0, 0),
        indexed_plan._DirectionComponent(128, -1, 0),
        indexed_plan._DirectionComponent(256, -1, 0),
        indexed_plan._DirectionComponent(384, -1, 0),
    )


def test_width96_paths_build_exact_forward_and_sparse_dx_blocks() -> None:
    """Use the path-owned width for offsets and logical zero destinations."""
    paths = (
        indexed_plan.IndexedLinearPath(0, 0, path_width=96),
        indexed_plan.IndexedLinearPath(96, 96, repeat_count=2, path_width=96),
    )

    forward = indexed_plan._make_direction_components(
        paths,
        backward=False,
        destination_width=288,
    )
    backward = indexed_plan._make_direction_components(
        paths,
        backward=True,
        destination_width=384,
    )

    assert tuple(component.destination_offset for component in forward) == (0, 96, 192)
    assert tuple(component.destination_offset for component in backward) == (0, 96, 192, 288)
    assert backward[-1].local_group == -1


def test_indexed_paths_reject_mixed_widths() -> None:
    """One packed module must own one compile-time matrix width."""
    with pytest.raises(ValueError, match="same path_width"):
        indexed_plan._validate_paths(
            (
                indexed_plan.IndexedLinearPath(0, 0, path_width=96),
                indexed_plan.IndexedLinearPath(0, 0, path_width=128),
            ),
            input_width=384,
            output_width=384,
        )


@pytest.mark.parametrize(
    ("capability", "expected"),
    (
        ((8, 0), "mace_bf16x6_indexed_skip_sm80"),
        ((9, 0), "mace_bf16x6_indexed_skip_sm90"),
    ),
)
def test_production_backend_name_is_device_derived(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected: str,
) -> None:
    """Keep telemetry exact and distinct for Ampere and Hopper kernels."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: capability)
    assert dispatch.backend_for_device(torch.device("cuda", 0)) == expected

    prepared = indexed_plan.PreparedIndexedLinear(
        paths=(),
        route_count=1,
        input_width=128,
        output_width=128,
        path_width=128,
        block_k=32,
        backward_block_k=32,
        _weights=type("FakeWeights", (), {"device": torch.device("cuda", 0)})(),
        _forward_components=(),
        _backward_components=(),
    )
    assert prepared.backend == expected


@pytest.mark.parametrize("capability", ((7, 5), (8, 6), (8, 9), (9, 1), (10, 0)))
def test_indexed_backend_fails_closed_for_unqualified_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
) -> None:
    """Do not treat a nearby architecture as one of the qualified targets."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: capability)
    device = torch.device("cuda", 0)
    assert not dispatch.supports_device(device)
    with pytest.raises(RuntimeError, match="exact SM80 and SM90"):
        dispatch.backend_for_device(device)


def test_indexed_backend_fails_closed_when_capability_query_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken CUDA query must not silently select a device implementation."""

    def fail_query(*_: object) -> tuple[int, int]:
        raise RuntimeError("query failed")

    monkeypatch.setattr(torch.cuda, "get_device_capability", fail_query)
    device = torch.device("cuda", 0)
    assert not dispatch.supports_device(device)
    with pytest.raises(RuntimeError, match="could not query"):
        dispatch.backend_for_device(device)


def test_indexed_backend_rejects_cpu() -> None:
    """Architecture dispatch is CUDA-only even in host-only planning tests."""
    assert not dispatch.supports_device(torch.device("cpu"))
    with pytest.raises(ValueError, match="requires a CUDA device"):
        dispatch.backend_for_device(torch.device("cpu"))


def test_sm80_rejects_unqualified_block_k64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the unused BK64 path unavailable until it is separately qualified."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 0))
    with pytest.raises(ValueError, match="requires block_k=32"):
        dispatch.validate_block_ks(
            torch.device("cuda", 0),
            block_k=64,
            backward_block_k=32,
            path_width=128,
        )


def test_sm90_retains_qualified_block_k64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not narrow the existing Hopper implementation while adding SM80."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    dispatch.validate_block_ks(
        torch.device("cuda", 0),
        block_k=64,
        backward_block_k=64,
        path_width=128,
    )


def test_sm90_rejects_block_k64_for_width96(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 96-channel K extent has no integral BK64 schedule."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    with pytest.raises(ValueError, match="must divide path_width"):
        dispatch.validate_block_ks(
            torch.device("cuda", 0),
            block_k=64,
            backward_block_k=64,
            path_width=96,
        )
