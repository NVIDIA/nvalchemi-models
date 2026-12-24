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

"""The soft radial-gate clamp, kernel side."""

from __future__ import annotations

import types

import pytest
import torch

from nvalchemi_models.models.chi._kernels import _layout as bundle_layout
from nvalchemi_models.models.chi._kernels import _operations as registry
from nvalchemi_models.models.chi._layers.attention import gate_clamp as gc
from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod
from tests.models.chi._arch import skip_unless_kernel_tree
from tests.models.chi._src_text import contains

A, C = gc.KNEE, gc.CAP


# ------------------------------------------------------------------------------------------------ the function
@pytest.mark.parametrize("dt", [torch.float32, torch.float64])
def test_soft_is_bitwise_identity_below_the_knee(dt):
    s = torch.linspace(-A, A, 100_001, dtype=dt)
    assert torch.equal(gc.soft_saturate(s), s)
    assert torch.equal(gc.gate_saturate(s), s)


def test_range_monotone_odd():
    s = torch.linspace(-1e4, 1e4, 200_001, dtype=torch.float64)
    y = gc.soft_saturate(s)
    assert (
        float(y.abs().max()) <= C
    )  # (-c, c) analytically; tanh rounds to 1 in floating point far out
    assert float(gc.soft_saturate(torch.tensor([25.0], dtype=torch.float64)).abs()) < C
    assert bool((y[1:] >= y[:-1]).all())
    assert torch.equal(gc.soft_saturate(-s), -y)
    assert torch.isfinite(gc.soft_saturate(torch.tensor([float("inf"), -float("inf")]))).all()


def test_c1_at_the_knee_finite_differences():
    h = 1e-6
    for k in (A, -A):
        x = torch.tensor([k - 2 * h, k - h, k, k + h, k + 2 * h], dtype=torch.float64)
        y = gc.soft_saturate(x)
        left, right = (y[2] - y[0]) / (2 * h), (y[4] - y[2]) / (2 * h)
        assert abs(float(left) - 1.0) < 1e-6 and abs(float(right) - 1.0) < 1e-6
        assert abs(float(y[2]) - k) == 0.0  # continuous: the knee maps to itself


def test_derivatives_match_autograd_and_closed_form():
    s = torch.cat(
        [torch.linspace(-30, 30, 6001, dtype=torch.float64), torch.tensor([A, -A, C, -C])]
    )
    s.requires_grad_(True)
    (g,) = torch.autograd.grad(gc.soft_saturate(s).sum(), s, create_graph=True)
    assert torch.allclose(g, gc.soft_saturate_grad(s.detach()), rtol=0, atol=1e-14)
    u = (s.detach().abs() - A) / (C - A)
    assert torch.allclose(
        g[s.detach().abs() > A], (1 / torch.cosh(u) ** 2)[s.detach().abs() > A], atol=1e-14
    )
    # the derivative in terms of the soft VALUE (what a kernel can recover from a stored weight)
    y = gc.soft_saturate(s.detach())
    beyond = s.detach().abs() > A
    dy = 1 - ((y.abs() - A) / (C - A)) ** 2
    assert torch.allclose(g.detach()[beyond], dy[beyond], atol=1e-12)
    (g2,) = torch.autograd.grad(g.sum(), s)
    t = torch.tanh(u)
    want2 = torch.where(
        beyond, -2 * torch.sign(s.detach()) * (1 - t * t) * t / (C - A), torch.zeros_like(u)
    )
    assert torch.allclose(g2, want2, atol=1e-13)
    assert torch.isfinite(g2).all()


def test_second_derivative_is_continuous_at_the_knee():
    x = torch.tensor(
        [A - 1e-7, A + 1e-7, -A - 1e-7, -A + 1e-7], dtype=torch.float64, requires_grad=True
    )
    (g,) = torch.autograd.grad(gc.soft_saturate(x).sum(), x, create_graph=True)
    (g2,) = torch.autograd.grad(g.sum(), x)
    assert float(g2.abs().max()) < 1e-6


def test_force_continuity_probe_across_the_cap():
    """A logit crossing the cap under a tiny perturbation: the soft clamp's derivative (the force factor) moves by O(eps)."""
    eps = 1e-5
    x = torch.tensor([C - eps, C + eps], dtype=torch.float64, requires_grad=True)
    (gs,) = torch.autograd.grad(gc.soft_saturate(x).sum(), x)
    # d/ds sech^2(u) at the cap is -2 sech^2(1) tanh(1) / w ~ -0.64 / w: the jump over 2 eps scales with 1 / width
    assert abs(float(gs[0] - gs[1])) < 2 * eps / (C - A)


# --------------------------------------------------------------------------------------------- capability / loaders
def test_the_flag_is_exported():
    skip_unless_kernel_tree("training")
    assert (
        all(gc.bundle_supports_soft(n) for n in gc.GATE_BUNDLES) == gc.SOFT_GATE_CLAMP_SUPPORTED
    )  # a tree that ships every gate bundle
    for name in gc.GATE_BUNDLES:
        assert bundle_layout.op_present(name, registry.BUNDLES), name


def test_capability_reads_the_shipped_gate_bundles_only(monkeypatch):
    """A gate bundle the package does not ship (the training tree's double backwards in the inference-only package) does not decide the
    capability; with none shipped it is False."""
    want = gc.soft_gate_clamp_supported()
    monkeypatch.setattr(gc, "GATE_BUNDLES", gc.GATE_BUNDLES | {"no_such_gate_bundle"})
    assert gc.soft_gate_clamp_supported() == want
    monkeypatch.setattr(gc, "GATE_BUNDLES", frozenset({"no_such_gate_bundle"}))
    assert gc.soft_gate_clamp_supported() is False


def test_the_knee_is_one_below_the_compiled_cap():
    assert gc.KNEE == gc.CAP - 1.0


def test_a_gate_bundle_without_the_soft_clamp_is_refused(monkeypatch):
    monkeypatch.setattr(gc, "bundle_supports_soft", lambda name: name != "list_attention_forward")
    gc.note_bundle_loaded("tile_csr")  # not a gate bundle
    with pytest.raises(RuntimeError, match="does not implement"):
        gc.note_bundle_loaded("list_attention_forward")
    gc.note_bundle_loaded("list_attention_backward")


def test_loaded_module_constants_are_checked(monkeypatch):
    monkeypatch.setattr(gc, "bundle_supports_soft", lambda name: True)
    sib_other = types.SimpleNamespace(__name__="sib", RAD_CLAMP_SOFT_KNEE=A - 1.0)
    entry = types.SimpleNamespace(__name__="entry", _chi_bundle_siblings={"sib": sib_other})
    with pytest.raises(RuntimeError, match="RAD_CLAMP_SOFT_KNEE"):
        gc.note_bundle_loaded("list_attention_forward", entry)
    sib_soft = types.SimpleNamespace(__name__="sib", RAD_CLAMP_SOFT_KNEE=A)
    gc.note_bundle_loaded(
        "list_attention_forward", types.SimpleNamespace(_chi_bundle_siblings={"sib": sib_soft})
    )


def test_bundle_source_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(gc, "_BUNDLES", tmp_path)
    k = tmp_path / "sm100" / "b"
    k.mkdir(parents=True)
    (k / "plain.py").write_text("X = 1\n")
    assert gc.bundle_supports_soft("b")
    (k / "gate.py").write_text("GATE_CLAMP = 10.0\n")
    assert not gc.bundle_supports_soft("b")
    (k / "gate.py").write_text("GATE_CLAMP = 10.0\nRAD_CLAMP_SOFT_KNEE = 9.0\n")
    assert gc.bundle_supports_soft("b")
    (k / "bwd.py").write_text("CLAMP = 10.0\n")
    assert not gc.bundle_supports_soft("b")
    assert not gc.bundle_supports_soft("missing")


_SOFT_LINE = "RAD_CLAMP_SOFT_KNEE = 9.0"


@pytest.mark.parametrize("name", sorted(gc.GATE_BUNDLES))
def test_bundles_that_implement_soft_define_the_soft_knee(name):
    """Every file that defines ``RAD_CLAMP_SOFT_KNEE`` defines the soft knee (no environment read selects the variant)."""
    files = [
        f
        for f in sorted(
            [
                *(registry.BUNDLES / "common" / name).glob("*.py"),
                *(registry.BUNDLES / "sm100" / name).glob("*.py"),
            ]
        )
        if "RAD_CLAMP_SOFT_KNEE =" in f.read_text()
    ]
    for f in files:
        assert contains(f.read_text(), _SOFT_LINE), f


def test_registry_loader_calls_the_hook(tmp_path, monkeypatch):
    """``registry._import_cute_module`` checks a gate bundle's source (refused before the import without the soft knee) and the
    loaded module's constant."""
    d = tmp_path / "common" / "list_attention_forward"  # an op with a per-arch common/<op>/entry.py
    d.mkdir(parents=True)
    (d / "entry.py").write_text(
        "GATE_CLAMP = 10.0\n" + _SOFT_LINE + "\n\ndef run(*a):\n    return RAD_CLAMP_SOFT_KNEE\n"
    )
    monkeypatch.setattr(registry, "_CUTE", tmp_path)
    monkeypatch.setattr(gc, "_BUNDLES", tmp_path)
    monkeypatch.setattr(registry, "cute_available", lambda: True)
    # the fake bundle is FLAT (no arch_entry / kernel/<arch>/ folders): declare Blackwell for it like a flat bundle's FLAT_BUNDLE_CAPS entry (the real bundle declares
    # its archs from its folders since the default pair), so the loader's arch gate admits it on a real Blackwell device too
    # (the loader's arch gate also admits the CURRENT device: the test checks the gate-clamp hook, not the arch gate, so it must not fail on an H100 / A100)
    caps = registry._BW + (
        (tuple(torch.cuda.get_device_capability()),) if torch.cuda.is_available() else ()
    )
    monkeypatch.setitem(registry.FLAT_BUNDLE_CAPS, "list_attention_forward", caps)
    spec = registry.CuteSpec("list_attention_forward", "list_attention_forward", "entry.py")
    import sys

    monkeypatch.delitem(sys.modules, "chi_cute_list_attention_forward", raising=False)
    mod = registry._import_cute_module(spec)
    try:
        assert mod.run() == A
    finally:
        sys.modules.pop("chi_cute_list_attention_forward", None)
    (d / "entry.py").write_text("GATE_CLAMP = 10.0\n\ndef run(*a):\n    return None\n")
    with pytest.raises(RuntimeError, match="does not implement"):
        registry._import_cute_module(spec)
    sys.modules.pop("chi_cute_list_attention_forward", None)


# ---------------------------------------------------------------------------------------------- the reference
def _ref_inputs(gate_std: float, seed: int = 0):
    from tests.models.chi._list_attn_inputs import system_inputs as _system_inputs

    x = _system_inputs("molecule", seed=seed)
    g = torch.Generator().manual_seed(seed + 7)
    with torch.no_grad():
        x["gq"] = (
            torch.randn(x["gq"].shape, generator=g, dtype=torch.float64) * gate_std
        ).requires_grad_(True)
        x["gk"] = (
            torch.randn(x["gk"].shape, generator=g, dtype=torch.float64) * gate_std
        ).requires_grad_(True)
    return x


def _gate_logits(x) -> torch.Tensor:
    """The largest |s| the reference forms on these inputs (same basis / gather as ``_list_rows``)."""
    seen = []
    orig = ref_mod._gate_sat

    def spy(s):
        seen.append(s.detach().abs().max())
        return orig(s)

    ref_mod._gate_sat = spy
    try:
        ref_mod.rect_list_attention_reference(*x.values(), delta=0.5)
    finally:
        ref_mod._gate_sat = orig
    return torch.stack(seen).max()


@pytest.fixture
def fp64_ref(monkeypatch):
    monkeypatch.setattr(ref_mod, "_ROUND_BF16", False)


def test_reference_soft_gradients_gradcheck(fp64_ref):
    """First and second derivatives of the soft reference w.r.t. the gate projections, through the knee."""
    x = _ref_inputs(3.0, seed=1)
    one = {
        k: (v[:1].detach() if torch.is_tensor(v) and v.dim() > 0 and k != "params" else v)
        for k, v in x.items()
    }
    one["params"] = x["params"].detach()
    g = torch.Generator().manual_seed(3)
    dirs = torch.randn((3, *one["gq"].shape), generator=g, dtype=torch.float64)
    coef = torch.zeros(
        3, dtype=torch.float64, requires_grad=True
    )  # gq moves along 3 directions: few FD columns

    def f(c):
        a = dict(one)
        a["gq"] = one["gq"] + torch.einsum("k,k...->...", c, dirs)
        o, D, _ = ref_mod.rect_list_attention_reference(*a.values(), delta=0.5)
        return o.sum((-1, -2)), D.sum(-1)

    with torch.no_grad():
        assert float(_gate_logits(one)) > A  # the knee is exercised
    torch.autograd.gradcheck(f, (coef,), atol=1e-7, rtol=1e-5)
    torch.autograd.gradgradcheck(f, (coef,), atol=1e-6, rtol=1e-4)


def test_kernel_derivative_recovery_from_the_stored_weight():
    """The bwd / dbl-bwd bundles recover the soft derivative (and, in the double backward, its tangent) from the stored
    image weight ``w = exp(x + soft(s))`` (``cm_satp``): the same
    formulas in fp32 here against autograd of the soft saturation."""
    g = torch.Generator().manual_seed(0)
    s = torch.empty(4000, dtype=torch.float64).uniform_(-14, 14, generator=g)
    st = torch.randn(4000, generator=g, dtype=torch.float64)
    x = torch.empty(4000, dtype=torch.float64).uniform_(-23, 0, generator=g)
    xt = torch.randn(4000, generator=g, dtype=torch.float64)
    w = torch.exp(x + gc.soft_saturate(s))
    wt = w * (xt + gc.soft_saturate_grad(s) * st)
    f32 = torch.float32
    y = torch.log(w.to(f32)) - x.to(f32)
    tau = ((y.abs() - A) / (C - A)).clamp(0, 1)
    inside = s.abs() <= A  # the sign flag / bit the producers store in soft mode
    d = torch.where(inside, torch.ones_like(tau), 1 - tau * tau)
    dt = torch.where(
        inside,
        torch.zeros_like(tau),
        -2 / (C - A) * torch.sign(y) * tau * (wt.to(f32) / w.to(f32) - xt.to(f32)),
    )
    sr = s.clone().requires_grad_(True)
    (d_ref,) = torch.autograd.grad(gc.soft_saturate(sr).sum(), sr, create_graph=True)
    (d2_ref,) = torch.autograd.grad(d_ref.sum(), sr)
    assert float((d.double() - d_ref.detach()).abs().max()) < 1e-5
    assert float((dt.double() - d2_ref * st).abs().max()) < 1e-5 * max(1.0, float(st.abs().max()))
