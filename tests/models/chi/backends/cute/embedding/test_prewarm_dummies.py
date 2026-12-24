# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A bundle's lazily cached dummy operands exist after load, not first made inside a cudagraph-trees warmup."""

from __future__ import annotations

import types

import pytest
import torch

from nvalchemi_models.models.chi._kernels import _operations as registry

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


def _fake():
    m = types.ModuleType("fake_dummy_bundle")
    m._DUMMY = {}

    def _dummy(dev, dtype, nd):
        key = (dev, dtype, nd)
        t = m._DUMMY.get(key)
        if t is None:
            t = m._DUMMY[key] = torch.empty(
                (16,) * nd if nd == 1 else (1, 16), dtype=dtype, device=dev
            )
        return t

    m._dummy = _dummy
    return m


def test_dummies_built_at_load():
    m = _fake()
    registry._prewarm_param_tails(m)
    dev = torch.device("cuda", torch.cuda.current_device())
    for dt in (torch.float32, torch.bfloat16, torch.int32):
        for nd in (1, 2):
            assert (dev, dt, nd) in m._DUMMY


def test_six_term_family_dummies():
    from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as x6_gemm

    if x6_gemm.impl_for("cuda") == "none":
        pytest.skip("x6 engine not available here")
    fam = x6_gemm.family()
    dev = torch.device("cuda", torch.cuda.current_device())
    for sib in fam._chi_bundle_siblings.values():
        if isinstance(getattr(sib, "_DUMMY", None), dict) and callable(
            getattr(sib, "_dummy", None)
        ):
            assert (dev, torch.float32, 2) in sib._DUMMY, sib.__name__


def test_dummy_miss_in_pool_context_is_not_pool_allocated():
    """A cache MISS made while a memory pool is the thread's allocation target (what the cudagraph-trees warmup
    does) must not allocate the cached tensor from that pool."""
    from nvalchemi_models.models.chi._backends.cute.embedding import six_term_gemm as x6_gemm

    if x6_gemm.impl_for("cuda") == "none":
        pytest.skip("x6 engine not available here")
    fam = x6_gemm.family()
    mods = [
        s for s in fam._chi_bundle_siblings.values() if isinstance(getattr(s, "_DUMMY", None), dict)
    ]
    dev = torch.device("cuda", torch.cuda.current_device())
    pool = torch.cuda.MemPool()
    for m in mods:
        m._DUMMY.clear()  # force a miss
        with torch.cuda.use_mem_pool(pool):
            t = m._dummy(dev, torch.float32, 2)
        ptrs = {
            b["address"] + off for seg in pool.snapshot() for b in seg["blocks"] for off in (0,)
        }
        assert t.data_ptr() not in ptrs, m.__name__
