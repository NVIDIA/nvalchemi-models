# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native sm100 Chi backend declaration: B200 / GB200 (10.0) and B300 / GB300 (10.3)."""

from __future__ import annotations

from nvalchemi_models.models.chi._kernels._backend_contract import BackendSpec

BACKEND = BackendSpec(
    name="sm100",
    capabilities=((10, 0), (10, 3)),
    arch_dir="sm100",
)
