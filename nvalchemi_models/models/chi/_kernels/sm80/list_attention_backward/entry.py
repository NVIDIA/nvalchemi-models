# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import importlib.util
import os
import sys

import torch

_MODULES = {}
_CM_TAILS = {}


def _cutoff_delta():
    """The process taper width (``cutoff_mode.attn_cutoff_delta``: ``model.attn_cutoff_delta``, applied with the model's kernel
    switches), read on every call."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    return float(_cutoff_mode.attn_cutoff_delta())


def _params_tail(params):
    """``params`` (2, 4) fp32 -> a fresh flat 16-float buffer ``[params (8), delta, 0 x 7]``: the kernels (k_gate / k_attn / k_lbwd) read the RUNTIME taper width at ``params[8]`` and an untailed (2, 4) ``params`` makes that an out-of-bounds read of whatever the allocator placed next."""
    dl = _cutoff_delta()
    if not dl > 0.0:
        raise ValueError(f"attn_cutoff_delta must be > 0, got {dl}")
    key = (params.device, dl)
    tail = _CM_TAILS.get(key)
    if tail is None:
        tail = torch.zeros(8, dtype=torch.float32, device=params.device)
        tail[:1].fill_(dl)
        if not (params.is_cuda and torch.cuda.is_current_stream_capturing()):
            _CM_TAILS[key] = tail
    return torch.cat((params.reshape(-1).to(torch.float32), tail))


def _module(H, HL, phase16, gate_bound, attn_threads):
    key = (H, HL, phase16, gate_bound, attn_threads)
    if key not in _MODULES:
        path = "kernel.py"
        name = f"balancedrangelog_h{H}_l{HL}_p{int(phase16)}_g{int(gate_bound)}_t{attn_threads}"
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(os.path.dirname(__file__), path)
        )
        mod = importlib.util.module_from_spec(spec)
        mod._VARHEAD_GEOMETRY = (H, HL)
        mod._PHASE16 = phase16
        mod._GATE_BOUND = gate_bound
        mod._ATTN_THREADS = attn_threads
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _MODULES[key] = mod
    return _MODULES[key]


def _single_system_splits(units, query_tiles, sm_count):
    slots = 2 * sm_count
    qs = 1 if units >= slots else min(query_tiles, 4, max(1, (slots + units // 2) // units))
    if units < slots:

        def cost(s):
            return ((units * s + slots - 1) // slots) * ((query_tiles + s - 1) // s)

        for split in range(1, min(query_tiles, 4) + 1):
            if cost(split) < cost(qs):
                qs = split
    return qs


def run(
    q,
    k,
    v,
    nbr_disp,
    nbr_dist,
    nbr_col,
    gq,
    gk,
    pos,
    amask,
    sid,
    params,
    head_mask,
    scale,
    list_cutoff,
    dv_cubic_scale,
    want_geom,
    want_params,
    tile_rowptr,
    tile_cols,
    row0,
    o32,
    lse,
    go,
    dD,
    d_nbr_disp_acc,
    dpos_acc,
    dq,
    dk,
    dv,
    dgq,
    dgk,
    dparams,
    d_nbr_disp,
    dpos,
):
    P, H, NR, DH = q.shape
    if params.numel() == 8:
        params = _params_tail(params)
    if params.numel() != 16:
        raise ValueError("params must contain the declared 16 float32 values")
    units = P * H * ((k.shape[2] + 31) // 32)
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    if P > 1:
        phase16 = (H == 24 and units >= 384) or (H == 16 and units >= 576)
    else:
        phase16 = units >= 2 * sm_count
    gate_bound = int((H == 24 and P * NR > 3 * sm_count) or (H == 8 and P * NR > 6 * sm_count))
    if H == 24 and P * NR > 9 * sm_count:
        gate_bound = 2
    if P == 1 and H == 24 and gate_bound == 0 and sm_count < NR <= 2 * sm_count:
        gate_bound = 3
    kw = {"qs_force": 1} if (P > 1 and units < 2 * sm_count) else {}
    attn_threads = 128
    if P == 1:
        query_tiles = (NR + 31) // 32
        qs = _single_system_splits(units, query_tiles, sm_count)
        if not phase16 and (query_tiles + qs - 1) // qs == 1:
            attn_threads = 256
        kw = {"qs_force": qs}
    mod = _module(H, gq.shape[2], phase16, gate_bound, attn_threads)
    dpos_grad = torch.empty_like(dpos)
    mod.run(
        q,
        k,
        v,
        nbr_disp,
        nbr_dist,
        nbr_col,
        gq,
        gk,
        pos,
        amask,
        sid,
        params,
        head_mask,
        scale,
        list_cutoff,
        dv_cubic_scale,
        want_geom,
        want_params,
        tile_rowptr,
        tile_cols,
        o32,
        lse,
        go,
        dD,
        d_nbr_disp_acc,
        dq,
        dk,
        dv,
        dgq,
        dgk,
        dparams,
        d_nbr_disp,
        dpos_grad,
        dpos_acc,
        dpos,
        int(row0),
        **kw,
    )
