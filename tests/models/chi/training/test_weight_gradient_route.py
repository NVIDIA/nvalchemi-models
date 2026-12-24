# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``FastWeightGradient``: the weight gradient ``g^T x`` of the decoder linears on the three-bf16-product kernel of split fp32 operands.

CPU tests: the route protocol, ``apply`` on a model without a device kernel (nothing changes), and the admission of GEMMs (a GEMM the
kernel does not admit gets ``None``, which keeps the canonical fp32 matmul). CUDA tests: the kernel against the fp64 product and the
fp32 matmul for admitted shapes, row-strided views, the mirrored side, and the registration with the linear layers.
"""

from __future__ import annotations

import inspect

import pytest
import torch
from torch import nn

wg = pytest.importorskip(
    "nvalchemi_models.models.chi._backends.cute.training.weight_gradient",
    reason="the weight-gradient route is not in this tree",
)

from nvalchemi_models.models.chi._kernels._operations import kernel_usable  # noqa: E402
from nvalchemi_models.models.chi._layers.linear import layer_linear  # noqa: E402
from nvalchemi_models.models.chi._training.routes import TrainingRoute  # noqa: E402

_HAS_CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not _HAS_CUDA, reason="needs a CUDA device")
# relative RMS of the three-product result against the exact product (the kernel's own error is about 4.5e-6)
_BAR = 1e-5


def _bf16w_stack(device="cpu"):
    return nn.Sequential(
        layer_linear.Bf16wLayerLinear.wrap(nn.Linear(256, 256)),
        layer_linear.Bf16wLayerLinear.wrap(nn.Linear(256, 512)),
    ).to(device)


@pytest.fixture(autouse=True)
def _restore_the_process_wide_registration():
    prev = getattr(layer_linear, "_WEIGHT_GRADIENT_KERNEL", None)
    yield
    if hasattr(layer_linear, "register_weight_gradient_kernel"):
        layer_linear.register_weight_gradient_kernel(prev)


@pytest.fixture
def kernel():
    if not _HAS_CUDA:
        pytest.skip("needs a CUDA device")
    dev = torch.device("cuda", torch.cuda.current_device())
    if not wg._arch_has_kernel(dev) or not kernel_usable(wg._OP, dev):
        pytest.skip(f"kernel {wg._OP} does not load on {dev}")


# ----------------------------------------------------------------------------------------------------------- CPU
def test_op_name_is_the_three_term_kernel():
    assert wg._OP == "weight_gradient_fast"
    assert "high_precision" not in wg._OP


def test_route_satisfies_the_training_route_protocol():
    assert isinstance(wg.FastWeightGradient(), TrainingRoute)


def test_route_has_one_setting_the_mode_and_is_frozen():
    route = wg.FastWeightGradient()
    assert route.mode == "auto" and wg.FastWeightGradient(mode="kernel").mode == "kernel"
    with pytest.raises(ValueError, match="mode"):
        wg.FastWeightGradient(mode="fast")  # type: ignore[arg-type]
    with pytest.raises(AttributeError):
        route.mode = "kernel"  # type: ignore[misc]


def test_apply_on_a_cpu_model_reports_unchanged_and_registers_nothing(monkeypatch):
    registered = []
    monkeypatch.setattr(
        layer_linear, "register_weight_gradient_kernel", registered.append, raising=False
    )
    model = _bf16w_stack()
    before = {n: p.clone() for n, p in model.named_parameters()}
    line = wg.FastWeightGradient().apply(model)
    assert "no weight-gradient kernel" in line and "canonical fp32 matmul" in line
    assert registered == []
    with pytest.raises(wg.FastWeightGradientRefused, match="capability"):
        wg.FastWeightGradient(mode="kernel").apply(model)
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())


def test_apply_on_a_model_without_parameters():
    assert "without parameters" in wg.FastWeightGradient().apply(nn.Identity())
    with pytest.raises(wg.FastWeightGradientRefused, match="bf16w"):
        wg.FastWeightGradient(mode="kernel").apply(nn.Identity())


def test_a_model_without_bf16w_linears_is_reported_inert_and_registers_nothing(monkeypatch):
    """The default class (plain linears, also under Bf16Backbone): nothing to serve, said in the line; kernel mode refuses."""
    registered = []
    monkeypatch.setattr(
        layer_linear, "register_weight_gradient_kernel", registered.append, raising=False
    )
    model = nn.Sequential(nn.Linear(256, 256), nn.Linear(256, 512))
    line = wg.FastWeightGradient().apply(model)
    assert "no bf16w decoder linears" in line and "nothing rewired" in line, line
    assert registered == []
    with pytest.raises(wg.FastWeightGradientRefused, match="linear_gemm_impl='bf16w'"):
        wg.FastWeightGradient(mode="kernel").apply(model)
    assert registered == []


def test_a_cpu_gemm_is_not_admitted_and_gets_none():
    g, x = torch.randn(512, 256), torch.randn(512, 128)
    assert not wg._admits(g, x)
    assert wg._weight_gradient(g, x) is None


@pytest.mark.parametrize(
    "m,n,ok",
    [(512, 256, True), (4, 128 * 256, True), (512, 128, False), (510, 256, False), (3, 256, False)],
)
def test_aligned_side_table(m, n, ok):
    assert wg._aligned_side(m, n) is ok


def test_aligned_side_range_ends():
    assert wg._aligned_side(524288, 256) and not wg._aligned_side(524292, 256)
    assert wg._aligned_side(4, 32768) and not wg._aligned_side(4, 32896)


def test_registration_hook_signature_when_present():
    register = getattr(layer_linear, "register_weight_gradient_kernel", None)
    if register is None:
        pytest.skip("layer_linear has no register_weight_gradient_kernel in this tree")
    assert len(inspect.signature(register).parameters) == 1


# ----------------------------------------------------------------------------------------------------------- CUDA
def _rel(a, ref):
    return ((a.double() - ref).norm() / ref.norm()).item()


def _operands(r, n, k, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    g = torch.randn(r, n, device="cuda", generator=gen)
    x = torch.randn(r, k, device="cuda", generator=gen)
    return g, x


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize(
    "r,n,k",
    [
        (1, 256, 128),
        (127, 768, 1024),
        (2048, 1024, 768),
        (4096, 100, 512),  # N is the unaligned side: the mirrored case
        (2048, 12, 256),
        (32768, 1024, 256),
    ],
)
def test_admitted_gemm_matches_the_exact_product(kernel, r, n, k):
    g, x = _operands(r, n, k, seed=r + n)
    assert wg._admits(g, x)
    got = wg._weight_gradient(g, x)
    assert got is not None and got.shape == (n, k) and got.dtype == torch.float32
    assert got.is_contiguous()
    exact = g.double().t() @ x.double()
    assert _rel(got, exact) <= _BAR, _rel(got, exact)


@gpu
@pytest.mark.cuda
def test_result_is_deterministic(kernel):
    g, x = _operands(4096, 512, 768, seed=3)
    assert torch.equal(wg._weight_gradient(g, x), wg._weight_gradient(g, x))


@gpu
@pytest.mark.cuda
def test_row_strided_views_are_read_in_place(kernel):
    """One half of a ``[gate | up]`` gradient buffer: unit inner stride, row stride 2N, offset N (both multiples of 4)."""
    r, n, k = 1024, 512, 768
    gen = torch.Generator(device="cuda").manual_seed(4)
    buf = torch.randn(r, 2 * n, device="cuda", generator=gen)
    x = torch.randn(r, k, device="cuda", generator=gen)
    for g in (buf[:, :n], buf[:, n:]):
        assert wg._admits(g, x) and not g.is_contiguous()
        got = wg._weight_gradient(g, x)
        assert _rel(got, g.double().t() @ x.double()) <= _BAR


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize(
    "case",
    [
        "unaligned sides",
        "too many rows",
        "inner stride",
        "storage offset",
        "row stride",
        "wrong rank",
        "device mismatch",
    ],
)
def test_a_gemm_outside_the_admission_gets_none(case):
    if not _HAS_CUDA:
        pytest.skip("needs a CUDA device")
    if case == "unaligned sides":
        g, x = _operands(256, 100, 100)
    elif case == "too many rows":
        g, x = _operands(32769, 256, 256)
    elif case == "inner stride":
        g, x = _operands(256, 512, 256)
        g = g.t().contiguous().t()
    elif case == "storage offset":
        _, x = _operands(256, 512, 256)
        g = torch.randn(256, 516, device="cuda")[:, 1:513]
    elif case == "row stride":
        _, x = _operands(256, 512, 256)
        g = torch.randn(256, 515, device="cuda")[:, :512]
    elif case == "wrong rank":
        g, x = _operands(256, 512, 256)
        x = x.reshape(256, 256, 1)
    else:
        g, x = _operands(256, 512, 256)
        g = g.cpu()
    assert wg._weight_gradient(g, x) is None, case


@gpu
@pytest.mark.cuda
def test_apply_registers_the_kernel_with_the_linear_layers(kernel, monkeypatch):
    registered = []
    monkeypatch.setattr(
        layer_linear, "register_weight_gradient_kernel", registered.append, raising=False
    )
    model = _bf16w_stack("cuda")
    line = wg.FastWeightGradient().apply(model)
    assert registered == [wg._weight_gradient]
    assert wg._OP in line and "2 bf16w decoder linears" in line and "process-wide" in line
    assert "canonical fp32 matmul" in line


@gpu
@pytest.mark.cuda
def test_apply_without_the_registration_hook_is_a_runtime_error(kernel, monkeypatch):
    monkeypatch.delattr(layer_linear, "register_weight_gradient_kernel", raising=False)
    with pytest.raises(RuntimeError, match="registration"):
        wg.FastWeightGradient().apply(_bf16w_stack("cuda"))


class _Counter:
    """Counts the launches of a kernel bundle: every ``kernel(op).module.run*`` entry call (``weight_gradient_fast`` is launched through ``.module.run``)."""

    def __init__(self, monkeypatch):
        self.n = 0
        orig = wg.registry.kernel

        class _Mod:
            def __init__(s, mod):
                s._mod = mod

            def __getattr__(s, name):
                a = getattr(s._mod, name)
                if name.startswith("run") and callable(a):

                    def counted(*x, **k):
                        self.n += 1
                        return a(*x, **k)

                    return counted
                return a

        class _K:
            def __init__(s, k):
                s._k = k

            @property
            def module(s):
                return _Mod(s._k.module)

        monkeypatch.setattr(wg.registry, "kernel", lambda op, device=None: _K(orig(op, device)))


@gpu
@pytest.mark.cuda
@pytest.mark.parametrize("linear_gemm_impl", ["torch", "bf16w"])
def test_the_route_launches_only_for_bf16w_linears(kernel, monkeypatch, linear_gemm_impl):
    """A gradient-head training step: the high-precision class (bf16w linears) launches ``weight_gradient_fast`` and the route
    says it rewired them; the default class has no linear the route serves: 0 launches, the line says so, kernel mode refuses."""
    from nvalchemi_models.models.chi._training.routes import prepare_for_training
    from tests.models.chi.conftest import make_synthetic_packed_batch
    from tests.models.chi.training.test_training_recipes_end_to_end import _model, _step

    model = _model(linear_gemm_impl, "cuda", hidden_size=128)
    batch = make_synthetic_packed_batch(device="cuda", pbc=True)
    counter = _Counter(monkeypatch)
    if linear_gemm_impl == "torch":
        (line,) = prepare_for_training(model, [wg.FastWeightGradient()])
        assert "no bf16w decoder linears" in line and "nothing rewired" in line, line
        with pytest.raises(wg.FastWeightGradientRefused, match="bf16w"):
            wg.FastWeightGradient(mode="kernel").apply(model)
        _step(model, batch, torch.optim.SGD(model.parameters(), lr=1e-6))
        assert counter.n == 0
    else:
        (line,) = prepare_for_training(model, [wg.FastWeightGradient(mode="kernel")])
        assert wg._OP in line and "bf16w decoder linears" in line, line
        _step(model, batch, torch.optim.SGD(model.parameters(), lr=1e-6))
        assert counter.n > 0, "the route reported itself engaged but launched nothing"
