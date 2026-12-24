# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-arch entry of the six_term reach BACKWARD (``CuteSpec.extra_capabilities`` carries the arch eligibility; this file only picks the module by the device's compute capability, never by shape)."""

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
                "_list_attn_bwd_x6_sm90",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm90",
                    "list_attention_backward_high_precision",
                    "entry.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm90",
                    "list_attention_backward_high_precision",
                ),
            )
        elif cc == 8:
            mod = _load(
                "_list_attn_bwd_x6_sm80",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm80",
                    "list_attention_backward_high_precision",
                    "entry.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm80",
                    "list_attention_backward_high_precision",
                ),
            )
        else:
            mod = _load(
                "_list_attn_bwd_x6_bw",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm100",
                    "list_attention_backward_high_precision",
                    "kernel.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm100",
                    "list_attention_backward_high_precision",
                ),
            )
        _MOD[cc] = mod
    return mod


def run(*args, **kw):
    cc = torch.cuda.get_device_capability(args[0].device)[0]
    mod = _module(cc)
    return mod.run(*args, **kw)
