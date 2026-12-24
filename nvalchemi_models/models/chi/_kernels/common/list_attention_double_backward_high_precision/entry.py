# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-architecture entry of ``list_attention_double_backward_high_precision``: cc 9.x runs the sm90 entry, cc 8.x the sm80 entry, every other device the sm100 entry. All take the contract's 45 arguments (``gen_code`` included; none reads it)."""

import os

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_KERNELS = os.path.dirname(os.path.dirname(_DIR))
_OP = os.path.basename(_DIR)
_ENTRY = {}  # compute-capability major -> run


_COMMON = _DIR  # single-source files shared by the three arch folders (gstage_contract.py)


def _load(tag, path, extra_path):
    from nvalchemi_models.models.chi._kernels._load_bundle import load_bundle

    return load_bundle(tag, path, extra_path, _COMMON)


def _entry(args):
    cc = torch.cuda.get_device_capability(args[0].device)[0]
    fn = _ENTRY.get(cc)
    if fn is None:
        if cc == 9:
            fn = _load(
                "_dbl_x6_sm90",
                os.path.join(_KERNELS, "sm90", _OP, "entry.py"),
                os.path.join(_KERNELS, "sm90", _OP),
            ).run
        elif cc == 8:
            fn = _load(
                "_dbl_x6_sm80",
                os.path.join(_KERNELS, "sm80", _OP, "entry.py"),
                os.path.join(_KERNELS, "sm80", _OP),
            ).run
        else:
            fn = _load(
                "_dbl_x6_bw",
                os.path.join(_KERNELS, "sm100", _OP, "entry.py"),
                os.path.join(_KERNELS, "sm100", _OP),
            ).run
        _ENTRY[cc] = fn
    return fn


def run(*args):
    _entry(args)(*args)
