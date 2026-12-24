# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-architecture entry of ``list_attention_double_backward``: picks the module by the device's compute capability (9 -> sm90, 8 -> sm80, every other device sm100), never by shape. The 43-argument call is the sm_100 one (``row0`` after ``tile_cols``, ten ``g2_*`` outputs last). The sm_90 / sm_80 kernels fold the taper width in at import: a call made after the process delta changed raises (``_check_delta``)."""

import os

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_KERNELS = os.path.dirname(os.path.dirname(_DIR))
_OP = os.path.basename(_DIR)
_MOD = {}


def _load(tag, path, extra_path):
    from nvalchemi_models.models.chi._kernels._load_bundle import load_bundle

    return load_bundle(tag, path, extra_path)


def _module(cc):
    mod = _MOD.get(cc)
    if mod is None:
        if cc == 9:
            mod = _load(
                "_list_attn_dbl_bwd_bf16_sm90",
                os.path.join(_KERNELS, "sm90", _OP, "kernel.py"),
                os.path.join(_KERNELS, "sm90", _OP),
            )
        elif cc == 8:
            mod = _load(
                "_list_attn_dbl_bwd_bf16_sm80",
                os.path.join(_KERNELS, "sm80", _OP, "kernel.py"),
                os.path.join(_KERNELS, "sm80", _OP),
            )
        else:
            mod = _load(
                "_list_attn_dbl_bwd_bf16_bw",
                os.path.join(_KERNELS, "sm100", _OP, "entry.py"),
                os.path.join(_KERNELS, "sm100", _OP),
            )
        _MOD[cc] = mod
    return mod


def _check_delta(mod):
    """The port folds the taper width in at import (``CM_DELTA``), while ``set_attn_cutoff_delta`` documents it as a runtime value: a call made after
    the process delta changed would return silently wrong gradients, so it raises (same contract as the Blackwell ``dbl_entry._check_delta``)."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    dl = float(_cutoff_mode.attn_cutoff_delta())
    if dl != mod.CM_DELTA:
        raise RuntimeError(
            f"list_attention_double_backward: attn_cutoff_delta is {dl} but the kernels were compiled with the taper width "
            f"{mod.CM_DELTA}; it is fixed per process"
        )


def run(*args):
    """``run(<20 inputs>, row0, o32, lse, go, dD, <8 dd_*>, <10 g2_* outputs>)`` -- 43 arguments, any ``row0 / NR / N``."""
    if len(args) != 43:
        raise TypeError(
            f"list_attention_double_backward run takes 43 arguments (33 inputs + 10 outputs), got {len(args)}"
        )
    cc = torch.cuda.get_device_capability(args[0].device)[0]
    mod = _module(cc)
    if cc in (8, 9):
        _check_delta(mod)
        return mod._run_one(*args)
    return mod.run(*args)
