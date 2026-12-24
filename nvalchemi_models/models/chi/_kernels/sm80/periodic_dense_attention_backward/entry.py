# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The default-class (bf16) tiles backward, Ampere: its setup state is None, the release passes none (the problem's run takes state before dq)."""

import kernel as _d

TAKES_VIEWS = True


def run(*a):
    a = list(a)
    a[-3] = a[-3] if a[-3].dim() == 5 else a[-3].unsqueeze(0)
    a[-2] = a[-2] if a[-2].dim() == 3 else a[-2].unsqueeze(0)
    a[-1] = a[-1] if a[-1].dim() == 3 else a[-1].unsqueeze(0)
    _d.run(*a[:25], None, *a[25:])
