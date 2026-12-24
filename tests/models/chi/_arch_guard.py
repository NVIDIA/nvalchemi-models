# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chi family's GPU architecture guard on nvalchemi-models."""

from __future__ import annotations

import os
from pathlib import Path

ARCH_ANY = Path(__file__).with_name("arch_any.txt")
KERNELS_ROOT = Path(__file__).resolve().parents[3] / "nvalchemi_models/models/chi/_kernels"


# the capabilities each bundle arch folder serves (the registry declares a bundle's archs from the folders present the same way)
_ARCH_DIRS = {"sm100": ((10, 0), (10, 3)), "sm90": ((9, 0),), "sm80": ((8, 0),)}


def _listed() -> tuple[tuple[int, int], ...]:
    """The architectures the installed kernels serve: the release registry's archs whose ``kernel/sm*`` folders are present in the
    bundles (a package installed without one arch's kernels serves that arch through no kernel at all); none without the kernel
    runtime."""
    try:
        from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import RELEASE_ARCHS
    except ModuleNotFoundError as exc:
        if exc.name and "nvalchemi_models.models.chi._backends.cute.planning".startswith(exc.name):
            return ()
        raise

    return served(KERNELS_ROOT, RELEASE_ARCHS)


def served(bundles: Path, release_archs) -> tuple[tuple[int, int], ...]:
    """``release_archs`` restricted to the capabilities whose ``kernel/sm*`` folder exists in some bundle under ``bundles``."""
    present = {
        d
        for d in _ARCH_DIRS
        if bundles.is_dir()
        and any(p.is_dir() and not p.name.startswith("_") for p in bundles.glob(f"{d}/*"))
    }
    caps = {c for d in present for c in _ARCH_DIRS[d]}
    return tuple(sorted(c for c in release_archs if c in caps))


def device_capability() -> tuple[int, int] | None:
    fake = os.environ.get("CHI_FAKE_CAPABILITY")
    if fake:
        major, minor = fake.split(".")
        return int(major), int(minor)
    import torch

    return tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None


def arch_any_ids(text: str | None = None) -> tuple[str, ...]:
    text = ARCH_ANY.read_text() if text is None else text
    return tuple(s for s in (ln.split("#")[0].strip() for ln in text.splitlines()) if s)


def is_gpu_test(item) -> bool:
    return any(item.get_closest_marker(m) for m in ("cuda", "min_capability", "exact_capability"))


def _backend(cap: tuple[int, int]) -> str:
    """The backend architecture serving ``cap`` (its bundle arch folder; sm100 serves 10.0 and 10.3)."""
    return next((d for d, caps in _ARCH_DIRS.items() if cap in caps), f"sm{cap[0]}{cap[1]}")


def reason(cap: tuple[int, int], listed: tuple[tuple[int, int], ...]) -> str:
    tokens = ",".join(dict.fromkeys(_backend(c) for c in listed))
    caps = ", ".join(f"{a}.{b}" for a, b in listed)
    return (
        f"[requires-arch:{tokens}] chi ships release kernels for compute capability in {{{caps}}}, "
        f"device is {cap[0]}.{cap[1]} (the release path refuses it typed: arch_unsupported)"
    )


def guard(items, hit, cap=None, listed=None, arch_any=None) -> dict[str, list[str]]:
    """Skip the chi GPU tests on an unlisted device; ``hit(item, ids)`` is the conftest's node-id matcher. Returns the node ids
    skipped and kept (both empty on a listed device or without CUDA)."""
    import pytest

    cap = device_capability() if cap is None else cap
    listed = _listed() if listed is None else listed
    out: dict[str, list[str]] = {"skip": [], "run": []}
    if cap is None or cap in listed:
        return out
    keep = arch_any_ids() if arch_any is None else arch_any
    why = reason(cap, listed)
    for it in items:
        if "tests/models/chi/" not in it.nodeid or not is_gpu_test(it):
            continue
        if keep and hit(it, keep):
            out["run"].append(it.nodeid)
        else:
            it.add_marker(pytest.mark.skip(reason=why))
            out["skip"].append(it.nodeid)
    if os.environ.get(
        "CHI_ARCH_GUARD_REPORT"
    ):  # the counts for the PR text (a collection with CHI_FAKE_CAPABILITY)
        import json

        Path(os.environ["CHI_ARCH_GUARD_REPORT"]).write_text(
            json.dumps({"capability": cap, **out}, indent=1)
        )
    return out
