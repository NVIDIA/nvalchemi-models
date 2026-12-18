# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile-once launch of the SevenNet CuTe DSL kernels.

Compiled kernels are shared by the process through the common ``cached_kernel``
helper (a warm hit takes no lock, misses compile once under the lock) and, between
processes, through the on-disk cache in ``kcache``. The SevenNet kernels keep
their own compile keys: the architecture digest and call site of the kernel, the
device, and the argument types.
"""

from __future__ import annotations

import threading
import time

import cutlass
import torch
from cutlass.cute.runtime import from_dlpack

from nvalchemi_models._kernels.fastf32._compilation import cached_kernel, compile_kernel

from . import kcache

__all__ = ("compile_once", "run_compiled")

_CACHE: dict = {}
_LOCK = threading.RLock()
_JOB = threading.local()  # what the key of the running compile stands for


def _dl(t):
    return from_dlpack(t, assumed_align=16).mark_layout_dynamic()


@cached_kernel(_CACHE, _LOCK)
def _compiled(key):
    """The kernel of ``key``: loaded from the on-disk cache, or compiled and stored there."""
    name, load, build = _JOB.value
    if name is not None:
        kernel = load(name)
        if kernel is not None:
            return kernel
    start = time.perf_counter()
    kernel = build()
    kcache.STATS["misses"] += 1
    kcache.STATS["compile_s"] += time.perf_counter() - start
    return kernel


def compile_once(key, name, load, build):
    """Return the process-wide kernel of ``key``.

    ``name`` is its on-disk entry (``None``: not stored), ``load(name)`` reads that
    entry and ``build()`` compiles the kernel and stores it. Only a miss uses them.
    """
    _JOB.value = (name, load, build)
    try:
        return _compiled(key)
    finally:
        _JOB.value = None


def run_compiled(entry, args, key=None):
    """entry = [jit function, compiled or None]. Compiled once (TVM-FFI calling convention, so
    later calls take torch tensors and ints directly at ~6 µs per launch). Every launch function
    ends with a stream parameter bound to the caller's current torch stream, so launches follow
    torch.cuda.stream(...) contexts and can be captured into CUDA Graphs. With a ``key`` (the
    architecture digest and call site; the kernel must not bake anything else), engines built
    for other parameter values or other model instances reuse the compiled kernel, and later
    processes load it from the on-disk cache (kcache.py) instead of compiling."""
    if entry[1] is None:
        import cutlass.cute as cute

        def build(name=None):
            dl = [_dl(a) if torch.is_tensor(a) else cutlass.Int32(a) for a in args]
            dl.append(cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True))
            kernel = compile_kernel(cute.compile, entry[0], *dl, options="--enable-tvm-ffi")
            if name is not None:
                kcache.store(name, kernel)
            return kernel

        if key is None:  # a kernel private to this engine
            start = time.perf_counter()
            entry[1] = build()
            kcache.STATS["misses"] += 1
            kcache.STATS["compile_s"] += time.perf_counter() - start
        else:
            dev = next((a.device for a in args if torch.is_tensor(a)), None)
            sig = tuple((str(a.dtype), a.dim()) if torch.is_tensor(a) else "i32" for a in args)
            name = kcache.digest(key, sig)
            entry[1] = compile_once((key, str(dev), sig), name, kcache.load, lambda: build(name))
    entry[1](*args)
