# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The default-class (bf16) tiles backward, Hopper."""

import periodic_bwd_small_n as _d
import torch

TAKES_VIEWS = True


LARGE_ROWS = 4096
FIXED_HEADS_ABOVE = LARGE_ROWS
_STATE = {}


def _state(q):
    n, key = int(q.shape[3]), (int(q.shape[3]), str(q.device))
    if key not in _STATE:
        if n > LARGE_ROWS and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"periodic tiles bf16 backward (sm90): no large-N workspace for N = {n} under capture (warm the shape eagerly first)"
            )
        _STATE[key] = _d.setup({"axes": {"N": n}, "device": q.device})["state"]
    return _STATE[key]


def run(*a):
    a = list(a)
    a[-3] = a[-3] if a[-3].dim() == 5 else a[-3].unsqueeze(0)
    a[-2] = a[-2] if a[-2].dim() == 3 else a[-2].unsqueeze(0)
    a[-1] = a[-1] if a[-1].dim() == 3 else a[-1].unsqueeze(0)
    _d.run(*a[:25], _state(a[0]), *a[25:])
