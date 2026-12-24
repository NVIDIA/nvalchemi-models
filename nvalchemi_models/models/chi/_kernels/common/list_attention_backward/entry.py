# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-arch entry of the bf16 REACH BACKWARD (``CuteSpec.extra_capabilities`` carries the arch eligibility; this file only picks the module by the device's compute capability, never by shape)."""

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
                "_list_attn_bwd_bf16_sm90",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm90",
                    "list_attention_backward",
                    "kernel.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)), "sm90", "list_attention_backward"
                ),
            )
        elif cc == 8:
            mod = _load(
                "_list_attn_bwd_bf16_sm80",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm80",
                    "list_attention_backward",
                    "entry.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)), "sm80", "list_attention_backward"
                ),
            )
        else:
            mod = _load(
                "_list_attn_bwd_bf16_bw",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm100",
                    "list_attention_backward",
                    "kernel.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)), "sm100", "list_attention_backward"
                ),
            )
        _MOD[cc] = mod
    return mod


def run(*args):
    """The bf16 reach backward: 35 positional arguments (accumulating) or 33 (plain; the outputs double as accumulators)."""
    cc = torch.cuda.get_device_capability(args[0].device)[0]
    mod = _module(cc)
    if cc in (8, 9) and len(args) == 33:
        d_nbr_disp, dpos = args[-2], args[-1]
        clear = _MOD.get("clear")
        if clear is None:
            from nvalchemi_models.models.chi._kernels import _flat_clear as clear

            _MOD["clear"] = clear
        clear.run(d_nbr_disp, dpos)
        args = (*args[:25], d_nbr_disp, dpos, *args[25:])
    return mod.run(*args)
