# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""six_term emulated-fp32 GEMM (CuTe DSL kernel + autograd op) and the stacked head on it."""

from __future__ import annotations

import contextlib

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.gemm import six_term_matmul as B
from nvalchemi_models.models.chi._heads.stacked import BatchedHeadStack
from nvalchemi_models.models.chi._layers.linear import six_term_matmul as G

requires_kernel = pytest.mark.skipif(
    not B.six_term_kernel_available(),
    reason="needs a CUDA device and the CuTe DSL (nvidia-cutlass-dsl 4.9)",
)


@contextlib.contextmanager
def _tf32(enabled: bool):
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = enabled
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _operands(kind: str, m: int, k: int, n: int, device, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "randn":
        a = torch.randn(m, k, generator=g)
        b = torch.randn(k, n, generator=g)
    elif kind == "wide_range":
        # per-element magnitudes spanning 2^-24 .. 2^24: every bf16 piece matters
        a = torch.randn(m, k, generator=g) * torch.exp2(
            torch.randint(-24, 25, (m, k), generator=g).float()
        )
        b = torch.randn(k, n, generator=g) * torch.exp2(
            torch.randint(-24, 25, (k, n), generator=g).float()
        )
    elif kind == "cancellation":
        # c_ij = sum of large terms that cancel to a small result: a = [x, -x + d], b = [y; y]
        x = torch.randn(m, k // 2, generator=g) * 1e3
        a = torch.cat([x, -x + 1e-3 * torch.randn(m, k // 2, generator=g)], 1)
        y = torch.randn(k // 2, n, generator=g)
        b = torch.cat([y, y], 0)
    elif kind == "offset":
        # nonzero-mean activations (SiLU outputs) times small weights: the head's down GEMM regime
        a = torch.rand(m, k, generator=g) * 4.0 + 1.0
        b = torch.randn(k, n, generator=g) * 0.005
    else:
        raise ValueError(kind)
    return a.to(device), b.to(device)


def _errors(
    c: torch.Tensor, a: torch.Tensor, b: torch.Tensor, ref: torch.Tensor
) -> tuple[float, float]:
    """(relative Frobenius error, max error over the |A||B| bound) against the float64 product."""
    d = c.double() - ref
    fro = (d.norm() / ref.norm()).item()
    bound = (a.double().abs() @ b.double().abs()).clamp_min(1e-300)
    return fro, (d.abs() / bound).max().item()


def _cublas_bf16x9_reference(a, b):
    return G.six_term_matmul_reference(a, b, terms=9)


# ------------------------------------------------------------------------------------------- CPU (reference op)


def test_split_is_exact() -> None:
    x = torch.randn(4096) * torch.exp2(torch.randint(-30, 30, (4096,)).float())
    hi, mid, lo = G.three_term_split(x)
    # 24 significand bits: the three pieces reconstruct fp32 up to the last bit
    recon = hi.double() + mid.double() + lo.double()
    rel = ((recon - x.double()).abs() / x.double().abs().clamp_min(1e-38)).max().item()
    assert rel <= 2.0**-23, rel


def test_reference_six_term_close_to_fp64_cpu() -> None:
    a, b = _operands("randn", 64, 256, 48, "cpu")
    ref = a.double() @ b.double()
    fro6, _ = _errors(G.six_term_matmul_reference(a, b), a, b, ref)
    fro32, _ = _errors(a @ b, a, b, ref)
    assert fro6 < 4 * fro32 + 1e-7, (fro6, fro32)


def _grad_case(device):
    torch.manual_seed(1)
    a = torch.randn(37, 24, device=device, requires_grad=True)
    b = torch.randn(24, 13, device=device, requires_grad=True)
    w = torch.randn(37, 13, device=device)
    return a, b, w


def _check_grads(device) -> None:
    a, b, w = _grad_case(device)
    c = B.six_term_matmul(a, b)
    ga, gb = torch.autograd.grad((c * w).sum(), (a, b), create_graph=True)
    a64, b64 = a.detach().double().requires_grad_(), b.detach().double().requires_grad_()
    ga64, gb64 = torch.autograd.grad(
        ((a64 @ b64) * w.double()).sum(), (a64, b64), create_graph=True
    )
    torch.testing.assert_close(ga.double(), ga64, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gb.double(), gb64, rtol=1e-5, atol=1e-5)
    # double backward (the gradient heads' force loss differentiates the head's backward)
    gga, ggb = torch.autograd.grad((ga.square().sum() + gb.square().sum()), (a, b))
    gga64, ggb64 = torch.autograd.grad((ga64.square().sum() + gb64.square().sum()), (a64, b64))
    torch.testing.assert_close(gga.double(), gga64, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(ggb.double(), ggb64, rtol=1e-5, atol=1e-4)


def test_grads_and_double_backward_cpu() -> None:
    _check_grads("cpu")


def _fp32_head(head, x, slot=None):
    """The fp32 oracle of the stacked head: its three GEMMs as plain fp32 einsums over every slot (callers turn TF32 off); with
    ``slot`` the routed layout (each atom's own slot channel, zero elsewhere and on unowned atoms)."""
    gate = torch.einsum("pnh,khi->pnki", x, head.gate_W)
    up = torch.einsum("pnh,khi->pnki", x, head.up_W)
    y = torch.einsum("pnki,kio->pnko", head.act_fn(gate) * up, head.down_W)
    out = (y if head.down_scale == 1.0 else y * head.down_scale) + head.down_b
    if slot is None:
        return out
    own = torch.nn.functional.one_hot(slot.clamp_min(0), head.num_slots) * (slot >= 0).unsqueeze(-1)
    return out * own.unsqueeze(-1).to(out.dtype)


def _make_stacks(device, k=3, hidden=64, inter=128, out=10, seed=0):
    """Two heads with the same weights: ``ref`` for :func:`_fp32_head`, ``emu`` run as the module (six_term GEMMs)."""
    torch.manual_seed(seed)
    ref = BatchedHeadStack(k, hidden, inter, out, "silu").to(device)
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0.0, 0.1)
    emu = BatchedHeadStack(k, hidden, inter, out, "silu").to(device)
    emu.load_state_dict(ref.state_dict())
    return ref, emu


def _routing(packs, atoms, k, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    slot = torch.randint(0, k, (packs, atoms), generator=g)
    slot[:, -3:] = -1  # padding atoms
    flat = slot.reshape(-1)
    keys = torch.where(flat >= 0, flat, torch.full_like(flat, k - 1))
    counts = torch.zeros(k, dtype=torch.long).scatter_add_(0, keys, torch.ones_like(keys)).tolist()
    return slot.to(device), counts


def _stack_parity(device, routed: bool, host_counts: bool, tol: float) -> None:
    k = 3
    ref, emu = _make_stacks(device, k=k)
    packs, atoms = 4, 37
    x = torch.randn(packs, atoms, ref.hidden_size, device=device)
    slot, counts = _routing(packs, atoms, k, device)
    args = (slot, counts if host_counts else None) if routed else ()
    with _tf32(False):
        x1 = x.clone().requires_grad_()
        y_ref = _fp32_head(ref, x1, slot if routed else None)
        w = torch.randn_like(y_ref)
        (y_ref * w).sum().backward()
        x2 = x.clone().requires_grad_()
        y_emu = emu(x2, *args)
        (y_emu * w).sum().backward()
    scale = y_ref.abs().max().item()
    assert (y_emu - y_ref).abs().max().item() <= tol * scale
    gs = x1.grad.abs().max().item()
    assert (x2.grad - x1.grad).abs().max().item() <= tol * gs
    for (name, p_ref), (_, p_emu) in zip(
        ref.named_parameters(), emu.named_parameters(), strict=True
    ):
        if p_ref.grad is None:
            assert p_emu.grad is None or p_emu.grad.abs().max() == 0, name
            continue
        d = (p_emu.grad - p_ref.grad).abs().max().item()
        assert d <= tol * max(p_ref.grad.abs().max().item(), 1e-30), (name, d)


@pytest.mark.parametrize("routed", [False, True])
def test_head_stack_six_term_matches_fp32_cpu(routed: bool) -> None:
    _stack_parity("cpu", routed=routed, host_counts=True, tol=1e-5)


# ------------------------------------------------------------------------------------------- GPU (CuTe DSL kernel)

# (M, K, N, a transposed, b transposed): head-like shapes, odd tails, the backward's transposed operands, and the
# down GEMM's out_dim = 10 in each position (those run on the kernel here via the test flag B._SKINNY_KERNEL; in
# production a dimension <= SKINNY_DIM takes the true-fp32 cuBLAS path).
_SHAPES = [
    (128, 32, 128, False, False),
    (1000, 2048, 4096, False, False),  # gate / up forward
    (1000, 4096, 2048, False, True),  # gate / up dgrad: g @ W^T
    (2048, 1000, 4096, True, False),  # gate / up wgrad: x^T @ g
    (1001, 4096, 10, False, False),  # down forward (N = 10)
    (1001, 10, 4096, False, True),  # down dgrad (K = 10)
    (4096, 1001, 10, True, False),  # down wgrad (N = 10, K = rows)
    (77, 36, 70, False, False),
    (300, 520, 264, True, True),
]
# kernel variants: the x6 family (tcgen05) is the only kernel; shapes it does not admit run true-fp32 cuBLAS
_IMPLS = ["x6_family"]


def _use_impl(monkeypatch, variant: str) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the x6 family is tcgen05: sm100 (B200 / GB200 / B300 / GB300)")
    monkeypatch.setattr(B, "_SKINNY_KERNEL", True)


@requires_kernel
@pytest.mark.parametrize("impl", _IMPLS)
@pytest.mark.parametrize("shape", _SHAPES, ids=lambda s: "x".join(str(v) for v in s))
def test_kernel_matches_reference(shape, impl, monkeypatch) -> None:
    _use_impl(monkeypatch, impl)
    m, k, n, at, bt = shape
    dev = "cuda"
    a, b = _operands("randn", m, k, n, dev, seed=m + k + n)
    if at:
        a = a.t().contiguous().t()
    if bt:
        b = b.t().contiguous().t()
    c = B.six_term_matmul(a, b)
    ref6 = G.six_term_matmul_reference(a, b)
    ref = a.double() @ b.double()
    fro_k, bnd_k = _errors(c, a, b, ref)
    fro_r, _ = _errors(ref6, a, b, ref)
    with _tf32(False):
        fro32, bnd32 = _errors(a @ b, a, b, ref)
    assert c.shape == (m, n) and c.dtype == torch.float32
    # fp32-equivalent: within a small factor of the true fp32 GEMM's error
    assert fro_k <= 4 * fro32 + 1e-7, (fro_k, fro32)
    assert bnd_k <= 4 * bnd32 + 1e-7, (bnd_k, bnd32)
    assert abs(fro_k - fro_r) <= 4 * fro32 + 1e-7


@requires_kernel
@pytest.mark.parametrize("impl", _IMPLS)
def test_kernel_exact_on_bf16_integers(impl, monkeypatch) -> None:
    """Small integers are exact in every piece and every product: the kernel must reproduce them bit for bit
    (catches any layout / swizzle / promotion bookkeeping error, including K tails and partial tiles)."""
    _use_impl(monkeypatch, impl)
    g = torch.Generator(device="cpu").manual_seed(5)
    for m, k, n in [(128, 32, 256), (130, 288, 260), (513, 1040, 520)]:
        a = torch.randint(-3, 4, (m, k), generator=g).float().cuda()
        b = torch.randint(-3, 4, (k, n), generator=g).float().cuda()
        torch.testing.assert_close(
            B.six_term_matmul(a, b), (a.double() @ b.double()).float(), rtol=0, atol=0
        )


@requires_kernel
def test_accuracy_table() -> None:
    """fp32 / TF32 / six_term (kernel + reference) / bf16x9 errors vs float64 at a head-like shape."""
    dev = "cuda"
    m, k, n = 2048, 2048, 1024
    print()
    impl = B.x6_gemm.impl_for(torch.device("cuda"))
    print(
        f"accuracy vs float64, M={m} K={k} N={n}, kernel {impl}: relative Frobenius error | max error / (|A||B|)"
    )
    header = f"{'inputs':<14}{'fp32':>22}{'tf32':>22}{'six_term kernel':>22}{'six_term ref':>22}{'bf16x9 ref':>22}"
    print(header)
    for kind in ("randn", "wide_range", "cancellation", "offset"):
        a, b = _operands(kind, m, k, n, dev, seed=7)
        ref = a.double() @ b.double()
        with _tf32(False):
            e32 = _errors(a @ b, a, b, ref)
        with _tf32(True):
            etf = _errors(a @ b, a, b, ref)
        ek = _errors(B.six_term_matmul(a, b), a, b, ref)
        e6 = _errors(G.six_term_matmul_reference(a, b), a, b, ref)
        e9 = _errors(_cublas_bf16x9_reference(a, b), a, b, ref)
        cells = "".join(f"{f'{x[0]:.2e} | {x[1]:.2e}':>22}" for x in (e32, etf, ek, e6, e9))
        print(f"{kind:<14}{cells}")
        assert ek[1] <= 4 * e32[1] + 1e-7, (kind, ek, e32)
        assert ek[1] < etf[1] or etf[1] == 0.0, (kind, ek, etf)


@requires_kernel
def test_grads_and_double_backward_gpu() -> None:
    _check_grads("cuda")


@requires_kernel
def test_noncontiguous_and_broadcast_operands(monkeypatch) -> None:
    monkeypatch.setattr(B, "_SKINNY_KERNEL", True)
    dev = "cuda"
    a = torch.randn(300, 64, device=dev)
    w = torch.randn(64, 1, device=dev).expand(64, 20)  # stride-0 columns (autograd-style cotangent)
    torch.testing.assert_close(
        B.six_term_matmul(a, w), G.six_term_matmul_reference(a, w), rtol=1e-5, atol=1e-5
    )
    big = torch.randn(301, 130, device=dev)
    a2 = big[1:, 2:66]  # misaligned base (8-byte offset) and odd strides -> copied
    torch.testing.assert_close(
        B.six_term_matmul(a2, w), G.six_term_matmul_reference(a2, w), rtol=1e-5, atol=1e-5
    )
    empty = B.six_term_matmul(torch.randn(0, 64, device=dev), w)
    assert empty.shape == (0, 20)


@requires_kernel
def test_weight_pieces_reused_by_forward_and_dgrad() -> None:
    """``split_weight`` pieces give the same product as splitting inside the op, forward and dgrad."""
    dev = "cuda"
    a = torch.randn(700, 512, device=dev, requires_grad=True)
    w = torch.randn(512, 1024, device=dev, requires_grad=True)
    pieces = B.split_weight(w)
    if pieces is None:
        pytest.skip("pre-split path not active on this device")
    recon = pieces[0].double() + pieces[1].double() + pieces[2].double()
    torch.testing.assert_close(recon, w.detach().double(), rtol=0, atol=0)
    g = torch.randn(700, 1024, device=dev)
    c1 = B.six_term_matmul(a, w, pieces)
    ga1, gw1 = torch.autograd.grad((c1 * g).sum(), (a, w))
    c2 = B.six_term_matmul(a, w)
    ga2, gw2 = torch.autograd.grad((c2 * g).sum(), (a, w))
    torch.testing.assert_close(c1, c2, rtol=0, atol=0)
    torch.testing.assert_close(ga1, ga2, rtol=0, atol=0)
    torch.testing.assert_close(gw1, gw2, rtol=0, atol=0)


@requires_kernel
def test_skinny_gemm_is_true_fp32() -> None:
    """min(M, N, K) <= SKINNY_DIM runs cuBLAS fp32 with TF32 off for the call, whatever the process setting."""
    dev = "cuda"
    a = torch.randn(4096, 2048, device=dev)
    b = torch.randn(2048, 10, device=dev)
    with _tf32(True):
        c = B.six_term_matmul(a, b)
        assert torch.backends.cuda.matmul.allow_tf32  # restored
    with _tf32(False):
        ref = a @ b
    torch.testing.assert_close(c, ref, rtol=0, atol=0)


@requires_kernel
@pytest.mark.parametrize(
    "routed,host_counts",
    [(False, False), (True, True), (True, False)],
    ids=["dense", "routed", "routed_devcounts"],
)
def test_head_stack_six_term_matches_fp32_gpu(routed: bool, host_counts: bool) -> None:
    _stack_parity("cuda", routed=routed, host_counts=host_counts, tol=1e-5)


@requires_kernel
def test_head_stack_six_term_production_shape_gpu() -> None:
    """One slot-sliced production-size pass (H 2048, I 4096, out 10, ~20k rows) against the fp32 path."""
    dev = "cuda"
    k, hidden, inter, out = 3, 2048, 4096, 10
    torch.manual_seed(0)
    ref = BatchedHeadStack(k, hidden, inter, out, "silu").to(dev)
    with torch.no_grad():
        ref.gate_W.normal_(0.0, 0.02)
        ref.up_W.normal_(0.0, 0.02)
        ref.down_W.normal_(0.0, 0.005)
    emu = BatchedHeadStack(k, hidden, inter, out, "silu").to(dev)
    emu.load_state_dict(ref.state_dict())
    packs, atoms = 58, 350
    x = torch.randn(packs, atoms, hidden, device=dev)
    slot, counts = _routing(packs, atoms, k, dev, seed=3)
    with _tf32(False):
        x1 = x.clone().requires_grad_()
        y1 = _fp32_head(ref, x1, slot)
        w = torch.randn_like(y1)
        (y1 * w).sum().backward()
        x2 = x.clone().requires_grad_()
        y2 = emu(x2, slot, counts)
        (y2 * w).sum().backward()
    rel = lambda u, v: ((u - v).norm() / v.norm()).item()  # noqa: E731
    print(
        f"\nproduction-shape head, six_term vs fp32 (TF32 off): out {rel(y2, y1):.2e}  dx {rel(x2.grad, x1.grad):.2e}  "
        f"dgate {rel(emu.gate_W.grad, ref.gate_W.grad):.2e}  dup {rel(emu.up_W.grad, ref.up_W.grad):.2e}  "
        f"ddown {rel(emu.down_W.grad, ref.down_W.grad):.2e}"
    )
    assert rel(y2, y1) < 1e-5
    assert rel(x2.grad, x1.grad) < 1e-5
    for name in ("gate_W", "up_W", "down_W", "down_b"):
        assert rel(getattr(emu, name).grad, getattr(ref, name).grad) < 1e-5, name


def test_prefer_fp32_decision_table(monkeypatch) -> None:
    """The measured crossover (six_term_check.py xover, 514 GEMMs): cuBLAS fp32 only where the family cannot take the shape or the reduction is
    <= FP32_MAX_K (the weight gradient of <= 32 rows); the family elsewhere. Pure arithmetic: runs without a device."""
    monkeypatch.setattr(B, "_SMALL_GEMM", "auto")
    dev = torch.device("cpu")
    table = [
        ((256, 4096, 512), False),  # a small-M forward: the family
        ((16, 4096, 512), False),
        ((64, 4096, 512), False),
        ((2048, 4096, 768), False),
        ((4096, 512, 16), True),  # a weight gradient over 16 rows
        ((4096, 512, 32), True),
        ((4096, 512, 64), False),
        ((8, 4096, 512), True),  # below the family's m floor
        ((256, 10, 2048), True),  # the head's out_dim-10 GEMM
        ((256, 2048, 10), True),
    ]
    for (m, n, k), want in table:
        assert B._prefer_fp32(m, n, k, dev) is want, (m, n, k)
    monkeypatch.setattr(
        B, "_SMALL_GEMM", "0"
    )  # the debug override disables the fallback where the family admits the shape
    assert (
        B._prefer_fp32(4096, 512, 16, dev) is False and B._prefer_fp32(256, 10, 2048, dev) is True
    )
