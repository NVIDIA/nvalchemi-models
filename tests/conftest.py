# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA resource gates and deterministic test setup."""

from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch

pytest_plugins = ["pytester", "tests._support.sevennet_backend"]


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("nvalchemi-models qualification")
    group.addoption(
        "--require-cuda",
        action="store_true",
        help="fail instead of skipping CUDA tests when CUDA is unavailable",
    )


def pytest_sessionstart(session: pytest.Session) -> None:
    config = session.config
    if config.getoption("--require-cuda") and not torch.cuda.is_available():
        raise pytest.UsageError("--require-cuda requested but no usable CUDA device is available")


def _capability_marker_args(item: pytest.Item, marker: pytest.Mark) -> tuple[int, int]:
    """Return ``(major, minor)`` from a capability marker, or reject bad arguments."""
    args = marker.args
    if (
        marker.kwargs
        or len(args) != 2
        or not all(isinstance(value, int) and not isinstance(value, bool) for value in args)
        or args[0] < 1
        or args[1] < 0
    ):
        raise pytest.UsageError(
            f"{item.nodeid}: @pytest.mark.{marker.name} takes two integers "
            f"(major, minor), for example {marker.name}(9, 0); "
            f"got args={args!r} kwargs={marker.kwargs!r}"
        )
    return args[0], args[1]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip GPU tests that the visible device cannot run.

    The rule for a new test, by what it needs:

    - Any usable CUDA device: ``@pytest.mark.cuda``.
    - At least some compute capability (bf16 or TMA paths):
      ``@pytest.mark.min_capability(major, minor)``.
    - Exactly one compute capability, such as a CuTe kernel built for sm_90a:
      ``@pytest.mark.exact_capability(9, 0)``.
    - A build check for an architecture that is absent: no capability marker.
      Compile with ``target_sm80``, ``target_sm90`` or ``target_sm120`` and do
      not launch, so the test runs on every machine, GPU or not.

    Both capability markers imply ``cuda``. Markers take a compute capability,
    never a GPU name, and the gate never reads the name. The capability is read
    once per session, and a skip reason names both values, for example
    ``requires compute capability == 9.0, device is 8.0``.
    """
    cuda_missing = not torch.cuda.is_available()
    device = None if cuda_missing else torch.cuda.get_device_capability()
    for item in items:
        # A capability marker implies ``cuda``. Add the mark itself, so that a
        # ``-m cuda`` selection in a GPU job collects the test. This hook runs
        # before the selection by ``-m``.
        if item.get_closest_marker("min_capability") or item.get_closest_marker("exact_capability"):
            item.add_marker(pytest.mark.cuda)
        if item.get_closest_marker("cuda") and cuda_missing:
            item.add_marker(pytest.mark.skip(reason="requires a usable CUDA device"))
        for name, relation in (("min_capability", ">="), ("exact_capability", "==")):
            marker = item.get_closest_marker(name)
            if marker is None:
                continue
            wanted = _capability_marker_args(item, marker)
            if device is None:
                item.add_marker(pytest.mark.skip(reason="requires a usable CUDA device"))
                break
            met = device >= wanted if relation == ">=" else device == wanted
            if not met:
                item.add_marker(
                    pytest.mark.skip(
                        reason=(
                            f"requires compute capability {relation} {wanted[0]}.{wanted[1]}, "
                            f"device is {device[0]}.{device[1]}"
                        )
                    )
                )
                break


def _target_arch(monkeypatch: pytest.MonkeyPatch, arch: str, smem_per_sm: int) -> None:
    """Make every ``cute.compile`` in the test target ``arch``, with no GPU.

    A kernel with ``min_blocks_per_mp > 1`` makes the DSL ask the driver for the
    shared memory of one SM. With no GPU that query fails, so this answers it
    with ``smem_per_sm`` and passes every other query on. The DSL reads the
    compute capability with the same function and caches the architecture of
    the first read, so a wrong answer there would leave a bad architecture for
    later tests.
    """
    cute = pytest.importorskip("cutlass.cute")
    cuda = pytest.importorskip("cutlass.base_dsl.runtime.cuda")
    compile_ = cute.compile

    def for_arch(fn, *args, options=None, **kwargs):
        return compile_(fn, *args, options=f"{options or ''} --gpu-arch {arch}", **kwargs)

    device_attribute = cuda.get_device_attribute
    smem_attribute = (
        cuda.cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
    )

    def attribute(which, *args, **kwargs):
        if which == smem_attribute:
            return smem_per_sm
        return device_attribute(which, *args, **kwargs)

    monkeypatch.setattr(cute, "compile", for_arch)
    monkeypatch.setattr(cuda, "get_device_attribute", attribute)


@pytest.fixture
def target_sm80(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile for sm_80 with no GPU. Shared memory per SM: A100, 164 KiB."""
    _target_arch(monkeypatch, "sm_80", 164 * 1024)


@pytest.fixture
def target_sm90(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile for sm_90a with no GPU. Shared memory per SM: H100, 228 KiB."""
    _target_arch(monkeypatch, "sm_90a", 228 * 1024)


@pytest.fixture
def target_sm120(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile for sm_120a with no GPU. Shared memory per SM: RTX PRO 6000, 100 KiB."""
    # nvidia-cutlass-dsl 4.8 also accepts sm_120. The 100 KB value is from the
    # CUDA Programming Guide, appendix "Compute Capabilities", row "Maximum
    # amount of shared memory per SM", column 12.x:
    # https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
    _target_arch(monkeypatch, "sm_120a", 100 * 1024)


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


@pytest.fixture(autouse=True)
def _release_cuda_memory_between_tests() -> None:
    """Release unused CUDA allocator blocks between tests."""
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Write the qualification report when requested."""
    destination = os.environ.get("NVALCHEMI_QUALIFICATION_REPORT")
    if not destination:
        return
    report_path = Path(destination).expanduser().resolve()
    repository = Path(__file__).resolve().parents[1]
    if report_path.is_relative_to(repository):
        raise pytest.UsageError("NVALCHEMI_QUALIFICATION_REPORT must be outside the repository")
    cuda = {
        "available": torch.cuda.is_available(),
        "count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "runtime": torch.version.cuda,
        "devices": (
            [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else []
        ),
    }
    payload: dict[str, Any] = {
        "exitstatus": int(exitstatus),
        "python": os.sys.version,
        "torch": torch.__version__,
        "cuda": cuda,
        "versions": {
            name: _package_version(name)
            for name in ("jax", "warp-lang", "cuequivariance", "mace-torch", "sevenn")
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
