# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Layer 0's plain input-norm backward (release 'first_layer_input_norm_backward' part='pre'; ``rows.run_input_norm_bwd``) is a native row kernel on Blackwell, Hopper and Ampere."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.gemm.torch_rows import TorchRowPhases
from nvalchemi_models.models.chi._kernels._operations import cute_available

_GPU = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] in (8, 9, 10)
    and cute_available()
)
pytestmark = pytest.mark.skipif(
    not _GPU,
    reason="needs a Blackwell / Hopper / Ampere GPU (sm100 / sm90 / sm80) and the CuTe DSL",
)

SHAPES = [
    (16, 768),
    (64, 768),
    (48, 2048),
    (256, 768),
    (2048, 768),
    (4096, 1024),
    (160, 4096),
    (2064, 384),
]


def _p3():
    from nvalchemi_models.models.chi._backends.cute.gemm.kernels import load_rows_kernel

    rows = load_rows_kernel()
    return rows, rows._high_precision[1].P


def _inputs(m, d, seed, junk):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dn = torch.randn(m, d, device="cuda", generator=g)
    v = torch.randn(m, d, device="cuda", generator=g) * 3.0
    gain = torch.rand(d, device="cuda", generator=g) + 0.5
    dxr = torch.randn(m, d, device="cuda", generator=g)
    mask = (torch.rand(m, device="cuda", generator=g) > 0.2).to(torch.int32)
    if junk:
        dead = mask == 0
        for t in (dn, v, dxr):
            t[dead] = float("nan")
    return dn, v, gain, dxr, mask


@pytest.mark.parametrize("m,d", SHAPES)
@pytest.mark.parametrize("has_dxr", [False, True])
def test_matches_torch_twin(m, d, has_dxr):
    _, P = _p3()
    dn, v, g, dxr, mask = _inputs(m, d, 7, junk=True)
    dxr = dxr if has_dxr else None
    out = torch.full((m, d), float("nan"), device="cuda")
    P.run_p3_in(dn, v, g, dxr, mask, 1e-6, out)
    live = mask != 0
    ref = torch.zeros(m, d, device="cuda")
    # the twin on the live rows only (NaN junk in the dead rows would propagate through the batched torch ops, not through the kernel)
    sub = torch.empty(int(live.sum()), d, device="cuda")
    TorchRowPhases.run_input_norm_bwd(
        dn[live], v[live], g, 1e-6, mask[live], sub, dx_res=None if dxr is None else dxr[live]
    )
    ref[live] = sub
    assert torch.isfinite(out).all()
    assert (out[~live] == 0).all()
    scale = ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    assert ((out - ref).abs() / scale).max().item() < 5e-6


def test_alias_and_graph_equals_eager():
    rows, P = _p3()
    m, d = 256, 768
    dn, v, g, dxr, mask = _inputs(m, d, 11, junk=False)
    ref = torch.empty(m, d, device="cuda")
    P.run_p3_in(dn, v, g, dxr, mask, 1e-6, ref)
    al = dxr.clone()
    P.run_p3_in(dn, v, g, al, mask, 1e-6, al)  # dx aliases dx_res
    assert torch.equal(al, ref)
    out = torch.empty(m, d, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        rows.run_input_norm_bwd(dn, v, g, 1e-6, mask, out, dx_res=dxr)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rows.run_input_norm_bwd(dn, v, g, 1e-6, mask, out, dx_res=dxr)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_shared_rows_entry_launches_no_aten_kernel():
    from torch.profiler import ProfilerActivity, profile

    rows, _ = _p3()
    m, d = 2048, 768
    dn, v, g, dxr, mask = _inputs(m, d, 3, junk=False)
    out = torch.empty(m, d, device="cuda")
    rows.run_input_norm_bwd(dn, v, g, 1e-6, mask, out, dx_res=dxr)  # compile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        rows.run_input_norm_bwd(dn, v, g, 1e-6, mask, out, dx_res=dxr)
        torch.cuda.synchronize()
    names = [
        k.key for k in prof.key_averages() if str(getattr(k, "device_type", "")).endswith("CUDA")
    ]
    assert names and all(n.startswith("kernel_cutlass_") for n in names), names


def test_out_of_contract_shape_is_a_typed_refusal():
    """A shape outside the rows kernel's contract (rows % 16 != 0) is REFUSED (BundleUnsupported, rows_not_native) since the fallback removal
    : there is no torch twin inside a native step. The release never makes such a call (its rows are padded to the 16-row
        granule); the torch phases stay the oracle."""
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported

    rows, _ = _p3()
    m, d = 20, 768  # rows % 16 != 0
    dn, v, g, dxr, mask = _inputs(m, d, 5, junk=False)
    out = torch.empty(m, d, device="cuda")
    with pytest.raises(BundleUnsupported) as e:
        rows.run_input_norm_bwd(dn, v, g, 1e-6, mask, out, dx_res=dxr)
    assert getattr(e.value, "code", None) == "rows_not_native", e.value
