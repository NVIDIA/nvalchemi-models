# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Presence guard of the training tests: skip unless the named kernel ops have a directory in this package."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._kernels._layout import op_present


def skip_unless_ops(*op_names: str):
    """A ``pytest.mark.skipif`` that skips unless every op in ``op_names`` has a directory under ``_kernels/<arch>/<op>/``."""
    missing = [n for n in op_names if not op_present(n)]
    return pytest.mark.skipif(
        bool(missing), reason=f"kernel ops not in this package: {', '.join(missing)}"
    )
