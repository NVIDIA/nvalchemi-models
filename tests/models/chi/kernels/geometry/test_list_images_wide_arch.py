# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""list_images route set, CPU only."""

from nvalchemi_models.models.chi._kernels import _operations as REG

KDIR = REG.BUNDLES / "common/list_images"


def test_the_dispatcher_holds_no_arch_branch():
    assert "get_device_capability" not in (KDIR / "entry.py").read_text()
