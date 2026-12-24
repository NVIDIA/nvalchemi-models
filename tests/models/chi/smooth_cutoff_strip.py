# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source scan of the smooth attention cutoff in the CuTe bundles."""

from __future__ import annotations

import re

# a kernel file that evaluates the cutoff envelope (an assignment to ``env*``) or defines the hard-mask constant
# (``HARD = -1e4``) forms attention score terms; a smooth one defines ATTN_CUTOFF_SMOOTH (the source scan that was
# ``cutoff_mode.bundle_implements`` before the hard cutoff was removed)
_ENV_ASSIGN = re.compile(
    r"^\s*(?:\w+\s*,\s*)*env\w*\s*(?:,\s*\w+\s*)*=(?!=)|^HARD\s*=", re.MULTILINE
)
_SMOOTH_DEF = re.compile(r"^ATTN_CUTOFF_SMOOTH\b[^\n=]*=", re.MULTILINE)


def bundle_implements_smooth(name: str) -> bool:
    """Whether every score-forming Blackwell file (``_kernels/<arch>/<op>/kernel/`` + ``kernel/sm100/``) defines ``ATTN_CUTOFF_SMOOTH``."""
    from nvalchemi_models.models.chi._kernels._operations import BUNDLES

    root = BUNDLES / "sm100" / name  # the Blackwell sources (+ common/<op>/ below)
    assert root.is_dir(), name
    return all(
        _SMOOTH_DEF.search(t) or not _ENV_ASSIGN.search(t)
        for t in (
            f.read_text()
            for f in sorted([*(BUNDLES / "common" / name).glob("*.py"), *root.glob("*.py")])
        )
    )
