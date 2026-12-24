# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The small-M / three_term GEMM routes: shapes outside the shipped engines are typed refusals, the shipped rows keep their routes."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported
from nvalchemi_models.models.chi._kernels import _operations as REG
from tests.models.chi._arch import skip_unless_arch_folders

B = REG.BUNDLES


def test_sm90_small_m_fwd_m256_o_dv_row_keeps_its_route():
    """The row (256, 2048, 1280, 192) is served by the intra-CTA route."""
    skip_unless_arch_folders("sm90")
    src = (B / "sm90/layer_gemm_forward/entry.py").read_text()
    head = src[src.index("def run_o_dv(") :]
    head = head[: head.index("_run_o_dv_intra_cta(o, dmom, w_o, w_dv, y)")]
    assert "(256, 2048, 1280, 192)," in head


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell three_term bundle",
)
def test_a_route_without_its_kernel_raises():
    from nvalchemi_models.models.chi._backends.cute.gemm.kernels import load_high_precision

    fwd = load_high_precision().fwd
    x = torch.randn(96, 768, device="cuda")
    w = torch.randn(6144, 768, device="cuda").to(torch.bfloat16)
    h = torch.empty(96, 3072, device="cuda")
    with pytest.raises(
        BundleUnsupported, match="rows are 64 or a multiple of 128"
    ) as exc:  # the typed plan refusal
        fwd.run_gate_up(x, w, h)
    assert exc.value.code == "gemm_no_route"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell default small_m bundle",
)
def test_small_m_fwd_pro0_scatter_is_a_typed_refusal():
    """A PRO-0 (no P2 prologue) dead-head scatter qkv_norm is refused, not left unzeroed."""
    from nvalchemi_models.models.chi._backends.cute.gemm.kernels import load_fwd

    fwd = load_fwd()
    hq, gw2 = 4, 512
    x = torch.randn(128, 768, device="cuda").to(torch.bfloat16)
    w = torch.randn(3 * hq * 128 + gw2, 768, device="cuda").to(torch.bfloat16)
    g = torch.ones(128, device="cuda")
    y = torch.empty(128, 6 * hq * 128 + gw2, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(BundleUnsupported) as exc:
        fwd.run_qkv_norm(x, w, g, g, hq, 1e-6, y, scatter=True)
    assert exc.value.code == "small_m_fwd_pro0_scatter"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell default small_m bundle",
)
@pytest.mark.parametrize("m", [512, 1024, 2048])
@pytest.mark.parametrize("d", [512, 640])
def test_small_m_fwd_short_k_pair_is_a_typed_refusal(d, m):
    """An unscattered no-save qkv_norm at K = 512 / 640 (D 512 / 640, outside the shipped set; the cells that reach the pair route
    with K < 768) raises the typed refusal before any launch."""
    from nvalchemi_models.models.chi._backends.cute.gemm.kernels import load_fwd

    fwd = load_fwd()
    h, hl, dh, nb = 16, 8, 128, 64
    n = 3 * h * dh + 2 * hl * nb
    x = torch.zeros(m, d, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(n, d, device="cuda", dtype=torch.bfloat16)
    g = torch.ones(dh, device="cuda", dtype=torch.float32)
    y = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(BundleUnsupported) as exc:
        fwd.run_qkv_norm(x, w, g, g, h, 1e-6, y, pdl=True)
    assert exc.value.code == "small_m_fwd_pair_short_k"


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell three_term bundle",
)
def test_three_term_mlp_chain_odd_nb_is_planned_off_and_typed(monkeypatch):
    """The fused high-precision MLP chain takes an even NB = I / 128 (every shipped width). plan() keeps an odd-NB width off the fused chain, the reduce itself raises a typed refusal, and the
    unfused MLP route of such a width (no 64-row / small-M engine) is the typed ``gemm_no_route``, not a plain ValueError."""
    from nvalchemi_models.models.chi._backends.cute.gemm.kernels import load_high_precision

    fwd = load_high_precision().fwd
    fc = fwd._chain._fc
    m, d, i = 128, 768, 3200  # NB = 25
    assert fc.plan(m, d, i, (48, 2)) is None
    assert fc.plan(m, d, 3072, (48, 2)) == (48, 2)
    with pytest.raises(BundleUnsupported) as exc:
        fc._compile_reduce(i // 128, False, m, d)
    assert exc.value.code == "small_m_x3_mlp_chain_odd_nb"

    # runtime: an odd-NB class that the fusion table would take never reaches the fused chain; the unfused route refuses typed
    monkeypatch.setitem(fwd._chain._FUSE, (m, (d, i), False), (48, 2))
    called = []
    monkeypatch.setattr(fc, "run", lambda *a, **k: called.append(1))
    f32 = {"device": "cuda", "dtype": torch.float32}
    p2 = (
        1,
        1e-6,
        torch.randn(m, d, **f32),
        None,
        None,
        torch.ones(d, **f32),
        None,
        torch.ones(m, device="cuda", dtype=torch.int32),
        None,
    )
    w_gu = (0.02 * torch.randn(2 * i, d, device="cuda")).to(torch.bfloat16)
    w_d = (0.02 * torch.randn(d, i, device="cuda")).to(torch.bfloat16)
    h = torch.empty(m, i, **f32)
    y = torch.empty(m, d, **f32)
    with pytest.raises(BundleUnsupported) as exc:
        fwd.run_mlp(w_gu, w_d, h, y, pdl=False, p2=p2)
    assert exc.value.code == "gemm_no_route"
    assert not called
