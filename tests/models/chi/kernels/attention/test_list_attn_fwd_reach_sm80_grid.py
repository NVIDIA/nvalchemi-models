# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""sm_80 reach forward: the list CTAs of a pack go in gridDim.x (2^31 - 1), the packs in gridDim.y."""

import re

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

SRC = KERNELS_ROOT / "sm80/list_attention_forward_high_precision/kernel.py"


def test_list_ctas_are_on_grid_x():
    text = SRC.read_text()
    assert "PACK_X" not in text
    assert re.search(r"^    gx = nlist\n    gy = nrows\n", text, re.MULTILINE), (
        "the per-pack list CTA count must be gridDim.x"
    )
    assert re.search(r"bidx, pz, _ = cute\.arch\.block_idx\(\)", text), (
        "the kernel reads the list CTA from block_idx.x"
    )
