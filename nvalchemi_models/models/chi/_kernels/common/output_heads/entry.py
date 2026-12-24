# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-arch entry of the head (``postlayer_mid``): picks the module by the device's compute capability, never by shape (the shape limits are the registry row's)."""

import importlib.util
import os
import sys
import threading

import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
_RUN = {}
_LOCK = threading.Lock()


def _load(tag, path, extra_path):
    """Import ``path`` once under the private name ``tag``; its sibling modules (the Blackwell kernel's ``raw_impl``) stay in ``sys.modules`` under their bare names: ONE copy of every module-level state (compile caches, workspaces), never a second import of a popped sibling."""
    sys.path.insert(0, extra_path)
    try:
        spec = importlib.util.spec_from_file_location(tag, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[tag] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(extra_path)
    return mod.run


def _entry(cc):
    fn = _RUN.get(cc)
    if fn is None:
        with _LOCK:
            fn = _RUN.get(cc)
            if fn is None:
                if cc == 9:
                    fn = _load(
                        "_postlayer_mid_sm90",
                        os.path.join(
                            os.path.dirname(os.path.dirname(_DIR)),
                            "sm90",
                            "output_heads",
                            "kernel.py",
                        ),
                        os.path.join(
                            os.path.dirname(os.path.dirname(_DIR)), "sm90", "output_heads"
                        ),
                    )
                elif cc == 8:
                    fn = _load(
                        "_postlayer_mid_sm80",
                        os.path.join(
                            os.path.dirname(os.path.dirname(_DIR)),
                            "sm80",
                            "output_heads",
                            "kernel.py",
                        ),
                        os.path.join(
                            os.path.dirname(os.path.dirname(_DIR)), "sm80", "output_heads"
                        ),
                    )
                else:
                    fn = _load(
                        "_postlayer_mid_bw",
                        os.path.join(
                            os.path.dirname(os.path.dirname(_DIR)),
                            "sm100",
                            "output_heads",
                            "kernel.py",
                        ),
                        os.path.join(
                            os.path.dirname(os.path.dirname(_DIR)), "sm100", "output_heads"
                        ),
                    )
                _RUN[cc] = fn
    return fn


def preload(device=None):
    """Import the module of ``device`` (default: the current CUDA device) now, on the calling thread: call it at plan build / warm-up, before any CUDA-graph capture and before several host threads can reach the first call together."""
    _entry(torch.cuda.get_device_capability(device)[0])


_SEEN = set()


def _sig(x, args):
    return (tuple(x.shape),) + tuple(tuple(a.shape) if torch.is_tensor(a) else a for a in args)


def run(x, *args):
    cc = torch.cuda.get_device_capability(x.device)[0]
    fn = _entry(cc)
    key = (cc, _sig(x, args))
    if key in _SEEN:
        return fn(x, *args)
    with _LOCK:
        out = fn(x, *args)
        _SEEN.add(key)
    return out
