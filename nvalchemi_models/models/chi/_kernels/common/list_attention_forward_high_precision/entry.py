# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-arch entry of the six_term reach FORWARD (``CuteSpec.extra_capabilities`` carries the arch eligibility; this file only picks the module by the device's compute capability, never by shape)."""

import os

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_MOD = {}


def _load(tag, path, extra_path):
    from nvalchemi_models.models.chi._kernels._load_bundle import load_bundle

    return load_bundle(tag, path, extra_path)


def _module(cc):
    mod = _MOD.get(cc)
    if mod is None:
        if cc == 9:
            mod = _load(
                "_list_attn_fwd_x6_sm90",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm90",
                    "list_attention_forward_high_precision",
                    "kernel.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm90",
                    "list_attention_forward_high_precision",
                ),
            )
        elif cc == 8:
            mod = _load(
                "_list_attn_fwd_x6_sm80",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm80",
                    "list_attention_forward_high_precision",
                    "kernel.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm80",
                    "list_attention_forward_high_precision",
                ),
            )
        else:
            mod = _load(
                "_list_attn_fwd_x6_bw",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm100",
                    "list_attention_forward_high_precision",
                    "entry.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm100",
                    "list_attention_forward_high_precision",
                ),
            )
        _MOD[cc] = mod
    return mod


def _cc(device=None):
    return torch.cuda.get_device_capability(device)[0]


_TAILS_SM80 = {}
_PARAMS_ARG = 11


def _cutoff_delta():
    """The process taper width (``cutoff_mode.attn_cutoff_delta``: ``model.attn_cutoff_delta``, applied with the model's kernel
    switches), read on every call."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    return float(_cutoff_mode.attn_cutoff_delta())


def _params_tail(params):
    """The untailed (2, 4) production table -> the 16-float buffer [params (8), delta, 0 x 7] the sm80 kernel reads (``mPrm[8]``): delta = the process attn_cutoff_delta (default 0.5) read on every call; the device tail is cached per (device, delta) (written once, outside capture)."""
    dl = _cutoff_delta()
    if not dl > 0.0:
        raise ValueError(f"attn_cutoff_delta must be > 0, got {dl}")
    key = (params.device, dl)
    tail = _TAILS_SM80.get(key)
    if tail is None:
        tail = torch.zeros(8, dtype=torch.float32, device=params.device)
        tail[:1].fill_(dl)
        if not (params.is_cuda and torch.cuda.is_current_stream_capturing()):
            _TAILS_SM80[key] = tail
    return torch.cat((params.reshape(-1).to(torch.float32), tail))


def run(*args, **kw):
    """The device's arch module ``run``."""
    cc = _cc(args[0].device)
    mod = _module(cc)
    if cc == 8:
        if len(args) > _PARAMS_ARG and args[_PARAMS_ARG].numel() == 8:
            args = (*args[:_PARAMS_ARG], _params_tail(args[_PARAMS_ARG]), *args[_PARAMS_ARG + 1 :])
        elif "params" in kw and kw["params"].numel() == 8:
            kw["params"] = _params_tail(kw["params"])
    return mod.run(*args, **kw)


def __getattr__(name):
    if name == "HOIST_STAGES":
        return _cc() not in (8, 9) and bool(getattr(_module(_cc()), "HOIST_STAGES", False))
    raise AttributeError(name)
