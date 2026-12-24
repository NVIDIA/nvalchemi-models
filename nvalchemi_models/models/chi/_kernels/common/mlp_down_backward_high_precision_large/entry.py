# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# distributed under the License is distributed on an "AS IS" BASIS,
# See the License for the specific language governing permissions and
# limitations under the License.

"""Per-architecture entry of the large-M three_term GEMM (the Blackwell files are in ``kernel/sm100/``)."""

import importlib.util
import os
import sys

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_RUN = {}


def _load(tag, path, extra_path=None):
    if extra_path:
        sys.path.insert(0, extra_path)
    try:
        spec = importlib.util.spec_from_file_location(tag, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[tag] = mod
        spec.loader.exec_module(mod)
    finally:
        if extra_path:
            sys.path.remove(extra_path)
    return mod.run


def run(a, w, trans, y):
    cc = torch.cuda.get_device_capability(a.device)[0]
    fn = _RUN.get(cc)
    if fn is None:
        if cc == 8:
            fn = _load(
                "_large_m_three_term_sm80",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm80",
                    "mlp_down_backward_high_precision_large",
                    "entry.py",
                ),
            )
        elif cc == 9:
            fn = _load(
                "_large_m_three_term_sm90",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm90",
                    "mlp_down_backward_high_precision_large",
                    "entry.py",
                ),
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm90",
                    "mlp_down_backward_high_precision_large",
                ),
            )
        else:
            fn = _load(
                "_large_m_three_term_bw",
                os.path.join(
                    os.path.dirname(os.path.dirname(_DIR)),
                    "sm100",
                    "mlp_down_backward_high_precision_large",
                    "entry.py",
                ),
            )
        _RUN[cc] = fn
    return fn(a, w, trans, y)
