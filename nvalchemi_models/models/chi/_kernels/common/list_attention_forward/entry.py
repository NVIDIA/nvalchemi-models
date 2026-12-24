# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-arch entry of the bf16 REACH FORWARD (``CuteSpec.extra_capabilities`` carries the arch eligibility; this file only picks the module by the device's compute capability, never by shape)."""

import os

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_MOD = {}
_CM_TAILS = {}
_SMOOTH_OK = {}


def _load(tag, path, extra_path):
    from nvalchemi_models.models.chi._kernels._load_bundle import load_bundle

    return load_bundle(
        tag, path, extra_path, resident=("list_fwd_small_n", "mid_n_long_list", "small_n_upper")
    )


def _module(cc):
    mod = _MOD.get(cc)
    if mod is None:
        if cc == 9:
            mod = _load(
                "_list_attn_fwd_bf16_sm90",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm90",
                    "list_attention_forward",
                    "kernel.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)), "sm90", "list_attention_forward"
                ),
            )
        elif cc == 8:
            mod = _load(
                "_list_attn_fwd_bf16_sm80",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm80",
                    "list_attention_forward",
                    "kernel.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)), "sm80", "list_attention_forward"
                ),
            )
        else:
            mod = _load(
                "_list_attn_fwd_bf16_bw",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm100",
                    "list_attention_forward",
                    "kernel.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)), "sm100", "list_attention_forward"
                ),
            )
        _MOD[cc] = mod
    return mod


def _smooth_only_check():
    """Raise unless the process runs the smooth attention cutoff (the sm90 kernel has no other mode)."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cm

    key = _cm.attn_cutoff_mode()
    if _SMOOTH_OK.get(key):
        return
    if key != "smooth":
        raise RuntimeError(
            f"list_attn_fwd_bf16 (sm90 / sm80) is smooth-only (SMOOTH_CUTOFF.md): process cutoff mode is {key!r}"
        )
    _SMOOTH_OK[key] = True


def _cutoff_delta():
    """The process taper width (``cutoff_mode.attn_cutoff_delta``: ``model.attn_cutoff_delta``, applied with the model's kernel
    switches), read on every call."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    return float(_cutoff_mode.attn_cutoff_delta())


def _params_tail(params):
    """``params`` (2, 4) fp32 -> a fresh flat 16-float buffer ``[params (8), delta, 0 x 7]`` (same construction as the Blackwell ``list_fwd_general.cm_params_tail``: the tail ``[delta, 0 x 7]`` is a device tensor cached per (device, delta), written once outside capture; the per-call work is one device-side cat)."""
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


_SM90_MAX_N = 256


def run(*args):
    """The bf16 reach forward: the 25-argument call ``(q, k, v, ..., params, ..., o, o32, D, lse)`` of ``kernel.py::run``."""
    cc = torch.cuda.get_device_capability(args[0].device)[0]
    if cc == 9 and int(args[1].shape[2]) > _SM90_MAX_N:
        cc = 8
    mod = _module(cc)
    if cc in (8, 9):
        _smooth_only_check()
        params = args[11]
        if params.numel() != 16:
            args = (*args[:11], _params_tail(params), *args[12:])
    return mod.run(*args)
