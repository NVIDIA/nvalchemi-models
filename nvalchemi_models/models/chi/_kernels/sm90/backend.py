# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native sm90 Chi backend declaration."""

from __future__ import annotations

from nvalchemi_models.models.chi._kernels._backend_contract import BackendSpec

BACKEND = BackendSpec(
    name="sm90",
    capabilities=((9, 0),),
    arch_dir="sm90",
)
