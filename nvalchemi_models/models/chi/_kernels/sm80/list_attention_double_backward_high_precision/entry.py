# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Entry of ``list_attention_double_backward_high_precision`` on sm_80: the host glue of the sm_100 ``run_rect`` (the contract check of ``contract.py`` and ``cm_params_tail``: the call passes the (2, 4) table, the runtime taper width is the process ``attn_cutoff_delta`` read on every call) around ``kernel.run``, which takes the pre-tailed 16-float ``params``. Same 45-argument call as the other archs; ``gen_code`` is never read."""

import kernel as _w
import torch
from contract import check_list_dbl_bwd_rect as _check

_CM_TAILS = {}  # (device, delta) -> the device tail [delta, 0 x 7] (cm_params_tail)


def _cm_capturing(t):
    """Whether a CUDA graph capture is underway on the current stream (``t``'s device)."""
    return t.is_cuda and torch.cuda.is_current_stream_capturing()


def cm_params_tail(params):
    """``params`` (2, 4) fp32 -> a fresh flat 16-float buffer ``[params (8), delta, 0 x 7]``: the kernels read the
    RUNTIME taper width at ``params[8]``. ``delta`` = the process attn_cutoff_delta, read on every call.
    CUDA-graph safe: the tail ``[delta, 0 x 7]`` is a device tensor cached per (device, delta), written ONCE outside
    capture; the per-call work is one device-side cat (no host -> device copy, no sync). A delta first seen DURING a
    capture builds an uncached tail with a fill kernel (delta a kernel argument: capture-safe, not cached -- it would
    live in the graph's private pool). Either way a captured graph keeps the delta it was captured with."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    dl = float(_cutoff_mode.attn_cutoff_delta())
    if not dl > 0.0:
        raise ValueError(f"attn_cutoff_delta must be > 0, got {dl}")
    key = (params.device, dl)
    tail = _CM_TAILS.get(key)
    if tail is None:
        tail = torch.zeros(8, dtype=torch.float32, device=params.device)
        tail[:1].fill_(dl)
        if not _cm_capturing(params):
            _CM_TAILS[key] = tail
    return torch.cat((params.reshape(-1).to(torch.float32), tail))


def run(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
        dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o32, lse, go, dD, dd_q, dd_k, dd_v, dd_gq,
        dd_gk, dd_params, dd_nbr_disp, dd_pos, gen_code, g2_q, g2_k, g2_v, g2_gq, g2_gk, g2_params, g2_nbr_disp, g2_pos,
        g2_go, g2_dD):  # fmt: skip
    _check(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
           dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, int(row0), o32, lse, go, dD, dd_q, dd_k, dd_v,
           dd_gq, dd_gk, dd_params, dd_nbr_disp, dd_pos, g2_q, g2_k, g2_v, g2_gq, g2_gk, g2_params, g2_nbr_disp, g2_pos,
           g2_go, g2_dD)  # fmt: skip
    _w.run(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, cm_params_tail(params), head_mask, scale,
           list_cutoff, dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o32, lse, go, dD, dd_q, dd_k,
           dd_v, dd_gq, dd_gk, dd_params, dd_nbr_disp, dd_pos, gen_code, g2_q, g2_k, g2_v, g2_gq, g2_gk, g2_params,
           g2_nbr_disp, g2_pos, g2_go, g2_dD)  # fmt: skip
