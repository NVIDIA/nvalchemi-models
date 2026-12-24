# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Install adapter of the sm_90 ec reach backward: production call order, the untailed params table and the shipped bundle's taper-width contract."""

import torch
from kernel import run as _kernel_run

_TAIL = {}


def _cutoff_delta():
    """The process taper width (``cutoff_mode.attn_cutoff_delta``: ``model.attn_cutoff_delta``, applied with the model's kernel
    switches), read on every call."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    return float(_cutoff_mode.attn_cutoff_delta())


def _check_taper_width():
    dl = _cutoff_delta()
    if dl != 0.5:
        raise RuntimeError(
            f"list_attn_bwd_six_term_reach (sm_90): the taper width is the compile-time constant 0.5, got attn_cutoff_delta={dl}"
        )


def _params_tail(params):
    if params.numel() == 16:
        return params
    tail = _TAIL.get(params.device)
    if tail is None:
        tail = torch.zeros(8, dtype=torch.float32, device=params.device)
        tail[:1].fill_(0.5)
        if not (params.is_cuda and torch.cuda.is_current_stream_capturing()):
            _TAIL[params.device] = tail
    return torch.cat((params.reshape(-1).to(torch.float32), tail))


def run(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, params, head_mask, scale, list_cutoff,
        dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o32, lse, go, dD,
        dq, dk, dv, dgq, dgk, dparams, d_nbr_disp, dpos, d_nbr_disp_acc=None, dpos_acc=None):  # fmt: skip
    _check_taper_width()
    if (d_nbr_disp_acc is None) != (dpos_acc is None):
        raise ValueError("d_nbr_disp_acc and dpos_acc come together")
    if d_nbr_disp_acc is None:
        from nvalchemi_models.models.chi._kernels import _flat_clear as flat_clear

        flat_clear.run(d_nbr_disp, dpos)
        d_nbr_disp_acc, dpos_acc = d_nbr_disp, dpos
    if int(want_geom) == 0 and dpos_acc.data_ptr() == dpos.data_ptr():
        dpos_acc = dpos_acc.clone()
    return _kernel_run(q, k, v, nbr_disp, nbr_dist, nbr_col, gq, gk, pos, amask, sid, _params_tail(params), head_mask, scale, list_cutoff,
                   dv_cubic_scale, want_geom, want_params, tile_rowptr, tile_cols, row0, o32, lse, go, dD,
                   d_nbr_disp_acc, dpos_acc, dq, dk, dv, dgq, dgk, dparams, d_nbr_disp, dpos)  # fmt: skip
