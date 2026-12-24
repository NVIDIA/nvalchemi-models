# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Architecture-inapplicable tests: an explicit skip marker the release gate understands."""

from __future__ import annotations

import contextlib
import os
import re
import subprocess

MARKER = re.compile(r"^\s*\[requires-arch:([A-Za-z0-9_,]+)\]")


# capabilities served by a backend of another name (sm100 = B200 / GB200 / B300 / GB300)
_BACKEND_OF = {(10, 3): "sm100"}


def arch_of(major: int, minor: int) -> str:
    """The backend architecture of a compute capability: ``"sm100"`` for 10.0 and 10.3, else ``sm<major><minor>``."""
    return _BACKEND_OF.get((major, minor), f"sm{major}{minor}")


def arch_matches(tokens, arch: str | None) -> bool:
    """True when ``arch`` (``"sm100"``) is covered by one of ``tokens`` (``"sm100"`` exact, ``"sm10x"`` family)."""
    if not arch:
        return False
    for t in tokens:
        if t.endswith("x"):
            if arch.startswith(t[:-1]) and len(arch) == len(t):
                return True
        elif t == arch:
            return True
    return False


def marker_tokens(reason: str) -> tuple[str, ...] | None:
    """The architecture tokens of a ``[requires-arch:...]`` skip reason, or None when the reason is not marked."""
    m = MARKER.match(reason)
    return tuple(m.group(1).split(",")) if m else None


def marked_reason(tokens, reason: str) -> str:
    return f"[requires-arch:{','.join(tokens)}] {reason}"


def detect_arch() -> str | None:
    """The architecture of GPU 0: ``GS_ARCH`` (an override, e.g. ``sm80``), else nvidia-smi's compute capability, else torch."""
    env = os.environ.get("GS_ARCH")
    if env:
        return env
    with contextlib.suppress(Exception):  # no nvidia-smi: fall through to torch
        out = subprocess.run(  # noqa: S603  the test runs our own tool / interpreter (fixed argv)
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],  # noqa: S607  nvidia-smi from PATH, fixed argv
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.split()
        if out:
            major, minor = out[0].split(".")
            return arch_of(int(major), int(minor))
    with contextlib.suppress(Exception):
        import torch

        if torch.cuda.is_available():
            return arch_of(*torch.cuda.get_device_capability())
    return None


def requires_arch(*tokens: str, reason: str, available: bool = True):
    """``pytest.mark.skipif`` for a test that only exists on ``tokens`` architectures.

    On another architecture the skip is EXPECTED (marker prefix). On a matching architecture where ``available`` is False
    (the DSL or the engine failed to load) the reason carries NO marker, so the gate counts it as a bad skip.
    """
    import pytest

    arch = detect_arch()
    if arch is not None and not arch_matches(tokens, arch):
        return pytest.mark.skipif(True, reason=marked_reason(tokens, reason))
    return pytest.mark.skipif(not available, reason=reason)


def arch_skip_reason(*tokens: str, reason: str) -> str:
    """The reason for a RUNTIME ``pytest.skip`` of a test that exists only on ``tokens`` architectures: marked (expected) on another
    architecture, unmarked (a bad skip: the engine should have been there) on a matching one."""
    arch = detect_arch()
    return (
        marked_reason(tokens, reason)
        if arch is not None and not arch_matches(tokens, arch)
        else reason
    )


# What a package ships (the inference kernel tree, the sm100 / common folders, optionally the sm90 / sm80 folders and the training
# tree). A test of a part a package does not ship skips at run time with a ``[not-shipped:...]`` reason.
def skip_unless_kernel_tree(tree: str) -> None:
    """Skip unless the kernel package ships the tree ``tree`` (``nvalchemi_models.models.chi._kernels.SHIPPED_TREES``; the training tree includes its bundles)."""
    import pytest

    if tree != "inference":
        pytest.skip(
            f"[not-shipped:{tree}] the kernel tree {tree!r} is not in this package (only the inference kernels ship)"
        )


def arch_folders_shipped(arch: str) -> bool:
    """Whether any bundle ships a ``kernel/<arch>/`` folder (the sm90 / sm80 folders ship as one unit)."""
    from nvalchemi_models.models.chi._kernels._operations import BUNDLES

    return any(p.is_dir() and not p.name.startswith("_") for p in BUNDLES.glob(f"{arch}/*"))


def skip_unless_arch_folders(*arches: str) -> None:
    """Skip unless every ``arches`` folder set ships (:func:`arch_folders_shipped`)."""
    import pytest

    missing = [a for a in arches if not arch_folders_shipped(a)]
    if missing:
        pytest.skip(
            f"[not-shipped:{','.join(missing)}] the {'/'.join(missing)} bundle folders are not in this package"
        )
