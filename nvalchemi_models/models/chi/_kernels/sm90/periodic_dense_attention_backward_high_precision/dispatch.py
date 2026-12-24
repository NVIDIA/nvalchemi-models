# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fp32 tiles backward, Hopper: pruned (README), under the bundle entry name; its setup state is None, the release passes none."""

import shape_dispatch as _d


def run(*a):
    _d.run(*a[:25], None, *a[25:])
