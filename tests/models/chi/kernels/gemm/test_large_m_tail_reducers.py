# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""large_m_gemm_three_term (sm100): the tail-split path ends in ``three_term_tail_reduce8_kernel`` through the shipped ``arch_entry.run``."""

from __future__ import annotations

import pytest
import torch

from tests.models.chi._arch import requires_arch

requires_sm10x = requires_arch(
    "sm10x",
    reason="the tcgen05 large-M three_term tail path needs sm100 (B200 / GB200 / B300 / GB300) and the CuTe DSL (nvidia-cutlass-dsl 4.9)",
    available=torch.cuda.is_available(),
)

# (name, K, N, trans) of the entry call (a (M, K) fp32, w bf16); the entry computes a @ w (trans=1, w (K, N)) or a @ w.T (trans=0, w (N, K)).
PLAIN_SHAPES = [  # the shapes whose M = 64 call takes reduce8, correct vs fp64
    ("teacher_gate_up_dgrad", 16384, 2048, 1),
    ("teacher_down_fwd", 8192, 2048, 0),
    ("large_gate_up_dgrad", 10240, 1280, 1),
]
# rms error vs the fp64 product:
# measured 2.72e-6 / 1.91e-6 / 2.10e-6 (M 64) and 9.45e-7 (reduce8 case), rounded up to the bounds below.
RMS_BOUND = {
    "teacher_gate_up_dgrad": 8.5e-6,
    "teacher_down_fwd": 6.0e-6,
    "large_gate_up_dgrad": 6.5e-6,
    "teacher_down_dgrad": 3.0e-6,
}
REDUCE8_CASE = (
    "teacher_down_dgrad",
    2048,
    8192,
    1,
    6208,
)  # M 6208 splits the last round at 148 SMs (B300)


def _split_m(k, n, preferred):
    """The first M (``preferred``, then multiples of 64 in 4096..16384) whose last round ``tail_plan`` splits on THIS device:
    the plan deals tiles over ``sms // 4`` clusters, so the split rows move with the SM count."""
    from nvalchemi_models.models.chi._kernels._loading import BUNDLES, import_bundle

    main = import_bundle(BUNDLES / "sm100/mlp_down_backward_high_precision_large/entry.py")
    tail = main._bundle("mlp_down_three_term_dense_tail.py")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for m in [preferred, *range(4096, 16385, 64)]:
        if tail.tail_plan(m, k, n, sms)[0] > 0:
            return m
    raise AssertionError(f"no M in 4096..16384 splits K={k} N={n} at {sms} SMs")


def _launched(run) -> set[str]:
    from torch.profiler import ProfilerActivity, profile

    run()  # warm (compile / first-call setup) outside the profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        run()
        torch.cuda.synchronize()
    return {e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA}


def _case(k, n, trans, m):
    from nvalchemi_models.models.chi._kernels._loading import BUNDLES, import_bundle

    entry = import_bundle(BUNDLES / "common/mlp_down_backward_high_precision_large/entry.py").run
    g = torch.Generator(device="cuda").manual_seed(0)
    w = (
        torch.randn(n if trans == 0 else k, k if trans == 0 else n, device="cuda", generator=g)
        * 0.05
    ).bfloat16()
    a = torch.randn(m, k, device="cuda", generator=g)
    y = torch.empty(m, n, device="cuda")
    names = _launched(lambda: entry(a, w, trans, y))
    ref = a.double() @ (w.double() if trans == 1 else w.double().t())
    rms = float((y.double() - ref).pow(2).mean().sqrt())
    assert bool(torch.isfinite(y).all())
    return names, rms


@requires_sm10x
def test_reduce8_tail_reducer_at_large_m():
    name, k, n, trans, m = REDUCE8_CASE
    m = _split_m(k, n, m)
    names, rms = _case(k, n, trans, m)
    assert [x for x in names if "tail_reduce8_kernel" in x], (
        f"{name} M={m}: no reduce8 launched; kernels: {sorted(names)}"
    )
    assert not [x for x in names if "tail_reduce_kernel" in x and "tail_reduce8" not in x], sorted(
        names
    )  # no plain reducer
    assert rms < RMS_BOUND[name], (rms, RMS_BOUND[name])


@requires_sm10x
@pytest.mark.parametrize(
    ("name", "k", "n", "trans"), PLAIN_SHAPES, ids=[s[0] for s in PLAIN_SHAPES]
)
def test_m64_tail_shapes_use_reduce8(name, k, n, trans):
    names, rms = _case(k, n, trans, 64)
    assert [x for x in names if "tail_reduce8_kernel" in x], sorted(names)
    assert not [x for x in names if "tail_reduce_kernel" in x and "tail_reduce8" not in x], sorted(
        names
    )
    assert rms < RMS_BOUND[name], (rms, RMS_BOUND[name])
