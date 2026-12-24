# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from direct import run as _direct_cvt
from direct import run_owned as _owned

_LONG_RANGE_CUT: dict = {}


def _wide_check(a):
    """Wide-group-over-the-list mode: scope P = 1, M > 16 (the direct list kernel, any row count: its list grid scales with M), and every wide group's clamped cutoff <= the list cutoff (the list holds every pair inside it): else the group would silently miss pairs."""
    import torch

    P, M, env, lc = int(a[15].shape[0]), int(a[4].shape[0]), a[31], float(a[33])
    if P != 1 or not 16 < M:
        raise ValueError(f"long_range_from_list: needs P=1 and M > 16 (got P={P}, M={M})")
    key = (env.data_ptr(), env._version, lc)
    if key not in _LONG_RANGE_CUT:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "long_range_from_list: the env_params check must run once outside graph capture"
            )
        cut = float(env.detach().reshape(-1, 3)[1:, 0].max())
        if not cut <= lc:
            raise ValueError(
                f"long_range_from_list: wide-group cutoff {cut} A exceeds the list cutoff {lc} A"
            )
        _LONG_RANGE_CUT[key] = cut


def run(*a, long_range_from_list=False, dpos_col=None):
    if dpos_col is not None:
        P, M, NC = int(a[15].shape[0]), int(a[4].shape[0]), int(dpos_col.shape[0])
        if long_range_from_list or P != 1 or NC < M or NC * 3 > 2**31 - 1:
            raise ValueError(
                f"owned-row mode: needs P=1, M <= NC, 3 NC < 2**31 and no long_range_from_list (got P={P}, M={M}, NC={NC})"
            )
        _owned(*a, dpos_col)
        return
    if long_range_from_list:
        _wide_check(a)
        _direct_cvt(*a, long_range_from_list=True)
        return
    _direct_cvt(*a)
