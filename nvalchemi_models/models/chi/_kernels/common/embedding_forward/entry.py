# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# distributed under the License is distributed on an "AS IS" BASIS,
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-architecture entry of the FUSED_EMBEDDING embedding forward (the Blackwell files are in ``kernel/sm100/``)."""

import importlib.util
import os
import sys

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_ENTRY = {}


def _load(tag, path, extra_path):
    sys.path.insert(0, extra_path)
    try:
        spec = importlib.util.spec_from_file_location(tag, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[tag] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(extra_path)
    return mod


_ENV_I, _LCUT_I = 35, 38
_WIDE_OK = {}


def _wide_check(args):
    """``long_range_from_list`` (sm90 / sm80): the list holds a pair only within the LIST cutoff, so every wide group's cutoff (env_params[g >= 1, 0]) must not exceed it."""
    env, lcut = args[_ENV_I], float(args[_LCUT_I])
    key = (id(env), env.data_ptr(), env._version, lcut)
    if key not in _WIDE_OK:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "long_range_from_list: the wide cutoff check needs an eager first call per weight version (not inside a graph capture)"
            )
        wide = float(env.detach().reshape(-1, 3)[1:, 0].max())
        if not wide <= lcut:
            raise ValueError(
                f"long_range_from_list: the wide group cutoff {wide} exceeds the list cutoff {lcut}: the image list does not hold every pair the group sums"
            )
        if len(_WIDE_OK) > 64:
            _WIDE_OK.clear()
        _WIDE_OK[key] = True


def _entry(args, long_range_from_list=False):
    cc = torch.cuda.get_device_capability(args[0].device)[0]
    if long_range_from_list and cc in (8, 9):
        _wide_check(args)
    hit = _ENTRY.get(cc)
    if hit is None:
        if cc == 9:
            mod = _load(
                "_fused_embedding_embed_fwd_sm90",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)), "sm90", "embedding_forward", "kernel.py"
                ),
                os.path.join(os.path.dirname(os.path.dirname(_DIR)), "sm90", "embedding_forward"),
            )
            hit = (mod, mod.run)
        elif cc == 8:
            mod = _load(
                "_fused_embedding_embed_fwd_sm80",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)), "sm80", "embedding_forward", "kernel.py"
                ),
                os.path.join(os.path.dirname(os.path.dirname(_DIR)), "sm80", "embedding_forward"),
            )
            hit = (mod, mod.run)
        else:
            mod = _load(
                "_fused_embedding_embed_fwd_bw",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm100",
                    "embedding_forward",
                    "kernel.py",
                ),
                os.path.join(os.path.dirname(os.path.dirname(_DIR)), "sm100", "embedding_forward"),
            )
            hit = (mod, mod._run_eager)
        _ENTRY[cc] = hit
    return hit[1]


def run(*args, long_range_from_list=False):
    _entry(args, long_range_from_list)(
        *args, **({"long_range_from_list": True} if long_range_from_list else {})
    )


def _run_eager(*args, long_range_from_list=False):
    return _entry(args, long_range_from_list)(
        *args, **({"long_range_from_list": True} if long_range_from_list else {})
    )
