# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``disp_moments`` through the opaque launches: CUDA-graph replay == eager and ``torch.compile`` == eager, forward and first-order backward (the moments, crystal and molecule packs)."""

from __future__ import annotations

import pytest
import torch

from tests.models.chi.backends.cute.embedding.test_disp_moments import (
    LEAVES,
    _kernel_apply,
    _rel,
    _system,
)


def _dm_usable() -> bool:
    if not torch.cuda.is_available():
        return False
    from nvalchemi_models.models.chi._kernels._operations import kernel_usable

    return kernel_usable("displacement_moments_forward") and kernel_usable(
        "displacement_moments_backward"
    )


# dm_fwd / dm_bwd are gated on Blackwell AND H100 / A100 (registry); test_disp_moments.needs_kernels is Blackwell-only
needs_kernels = pytest.mark.skipif(
    not _dm_usable(),
    reason="the displacement_moments_forward / displacement_moments_backward bundles do not load on this device",
)


def _run(x: dict, w_m: torch.Tensor, w_o: torch.Tensor):
    leaves = {k: x[k].clone().requires_grad_(True) for k in LEAVES}
    mom, occ = _kernel_apply({**x, **leaves})
    grads = torch.autograd.grad(
        (mom * w_m).sum() + (occ * w_o).sum(), [leaves[k] for k in LEAVES], allow_unused=True
    )
    return mom, occ, grads


@needs_kernels
@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_cuda_graph_replay_equals_eager(mode):
    x = _system(mode, seed=11, dtype=torch.float32, device="cuda", cap=1024)
    gen = torch.Generator(device="cuda").manual_seed(3)
    shape = _kernel_apply(x)[0].shape
    w_m = torch.randn(shape, generator=gen, device="cuda")
    w_o = torch.randn(shape[:-1], generator=gen, device="cuda")
    mom_e, occ_e, g_e = _run(x, w_m, w_o)
    # warm up (kernel compiles) on a side stream, then capture forward + backward and replay
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            _run(x, w_m, w_o)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mom_g, occ_g, g_g = _run(x, w_m, w_o)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(mom_g, mom_e) and torch.equal(occ_g, occ_e)
    for name, a, b in zip(LEAVES, g_g, g_e, strict=True):
        if a is None or b is None:
            assert a is None and b is None, name
        else:
            assert _rel(a, b) < 1e-6, (name, _rel(a, b))


@needs_kernels
@pytest.mark.parametrize("mode", ["crystal", "molecule"])
def test_compiled_equals_eager(mode):
    x = _system(mode, seed=12, dtype=torch.float32, device="cuda", cap=1024)
    gen = torch.Generator(device="cuda").manual_seed(4)
    shape = _kernel_apply(x)[0].shape
    w_m = torch.randn(shape, generator=gen, device="cuda")
    w_o = torch.randn(shape[:-1], generator=gen, device="cuda")
    mom_e, occ_e, g_e = _run(x, w_m, w_o)

    def fwd(d, nd, ps, ep):
        return _kernel_apply({**d, "nbr_disp": nd, "pos": ps, "eparams": ep})

    cfwd = torch.compile(fwd, backend="inductor")
    leaves = [x[k].clone().requires_grad_(True) for k in LEAVES]
    mom, occ = cfwd(x, *leaves)
    g = torch.autograd.grad((mom * w_m).sum() + (occ * w_o).sum(), leaves, allow_unused=True)
    assert _rel(mom, mom_e) < 1e-6 and _rel(occ, occ_e) < 1e-6
    for name, a, b in zip(LEAVES, g, g_e, strict=True):
        if a is None or b is None:
            assert (a is None or float(a.abs().max()) == 0) and (
                b is None or float(b.abs().max()) == 0
            ), name
        else:
            assert _rel(a, b) < 1e-5, (name, _rel(a, b))
    # no recompile over repeated calls
    n0 = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    for _ in range(3):
        cfwd(x, *leaves)
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] == n0
