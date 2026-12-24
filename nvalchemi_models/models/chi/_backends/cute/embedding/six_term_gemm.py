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

"""The ONE six_term (fp32-class) GEMM of the model: host entry of the x6 family (``_kernels/<arch>/embedding_gemm_six_term``).

The family replaced the pair kernel (``six_term_gemm.py``) and the large-M bundle (``large_m_gemm_six_term``): ``y[:, :N] = A (w_hi + w_mid + w_lo)^T``
with the fp32 activation split on chip and the weight as three pre-split bf16 planes (:func:`split`), any major mode of A (K-major, or the
M-major view of a ``(K, M)`` row-major buffer: the weight-gradient operand) and of the planes (``(N, K)`` K-major, or the N-major view of a
``(K, N)`` buffer: the activation gradient reads the forward weight in place), M / N / K tails, a padded output row stride. tcgen05 only
(sm100: B200 / GB200 / B300 / GB300, + the CuTe DSL release the bundles target); everything else is the caller's fallback (:func:`impl_for` is ``"none"``).

* :func:`run_presplit` ``(a, bh, bm, bl, c)``: ``c = a @ (bh + bm + bl)^T`` on arbitrary 2-D views (layout detected from the strides).
* :func:`run` ``(a, w_hi, w_mid, w_lo, trans, y)``: the large-M contract of the training linears: ``trans`` 0 ``y = a W^T`` (planes ``(N, K)``),
  1 ``y = a W`` (planes ``(K, N)``), 2 ``y = a^T X`` (``a = dY (R, M)`` read M-major in place, ``X`` pieces ``(R, N)``).
* :func:`split` ``(x, h, m, l)``: the weight pre-split pass (flat fp32 -> three bf16 planes, ``x = h + m + l`` exactly, RN-even).

A reduction ``K > K_MAX`` is chunked (balanced, 64-aligned) with the partials summed in a fixed order. Shapes the engines do not admit
(:func:`admits`) raise ``ValueError``; callers test :func:`admits` first and take their own fallback. Imports only torch and the bundle loader.
"""

from __future__ import annotations

import threading
from typing import Any

import torch

__all__ = [
    "K_MAX",
    "ActUnavailableError",
    "act_available",
    "admits",
    "family",
    "impl_for",
    "run",
    "run_act",
    "run_presplit",
    "split",
]

K_MAX = 16384  # reduction per call (the plain rows' contract); longer reductions are chunked here
K_MIN = 64
N_MIN, N_MAX = 16, 32768
M_MIN, M_MAX = 16, 131072
INT32 = 2**31 - 1
_LOCK = threading.Lock()
_MOD: Any = None


def family() -> Any:
    """The bundle's ``main`` module (imported once, siblings isolated)."""
    global _MOD
    if _MOD is not None:
        return _MOD
    with _LOCK:
        if _MOD is None:
            from nvalchemi_models.models.chi._kernels._loading import import_bundle

            #  load them now,
            # while the bundle directory is on sys.path (a lazy import at call time raises ModuleNotFoundError)
            lazy = (
                ("tma_store_epilogue", "tiny_full_k")
                if torch.cuda.get_device_capability()[0] == 9
                else ()
            )
            mod = import_bundle("embedding_gemm_six_term", lazy_siblings=lazy)
            mod.name = "kernel:embedding_gemm_six_term"
            # lazily cached dummy operands are built now, off the cudagraph-tree warmup pool (see the function)
            from nvalchemi_models.models.chi._kernels._operations import _prewarm_param_tails

            _prewarm_param_tails(mod)
            _MOD = mod
    return _MOD


class ActUnavailableError(NotImplementedError):
    """The fused act entry has no engine on this device: sm100 (B200 / GB200 / B300 / GB300)."""

    code = "six_term_act_not_on_blackwell"


def act_available(device: torch.device | str) -> str | None:
    """None when :func:`run_act` has an engine on ``device``, else the reason. Blackwell has none: the readout's unfused embedding_readout_in / embedding_readout_out (the only
    caller) is never reached on a shipped export there (the fused FUSED_EMBEDDING embedding serves it)."""
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 10:
        return f"{ActUnavailableError.code}: no fused x6 act engine on Blackwell"
    return None


def run_act(
    a, w_hi, w_mid, w_lo, bias, sid, y, y2, *, with_bias: bool, save: bool, pdl: bool = False
) -> None:
    """The fused readout ``y = silu(a W^T [+ bias])`` (``y2`` = the pre-activation when ``save``; Blackwell raises :class:`ActUnavailableError` (:func:`act_available`)."""
    why = act_available(a.device)
    if why is not None:
        raise ActUnavailableError(why)
    mod = family()
    # DLPack refuses tensors that require grad (the path-1 torch route calls in with autograd leaves): detached views are the same memory
    if any(t.requires_grad for t in (a, w_hi, w_mid, w_lo, bias)):
        a, w_hi, w_mid, w_lo, bias = (t.detach() for t in (a, w_hi, w_mid, w_lo, bias))
    variant = (0 if with_bias else 1) + (8 if save else 0) + (16 if pdl else 0)
    mod.run_act(a, w_hi, w_mid, w_lo, bias, sid, variant, y, y2, pdl=pdl)


def warm_cache_tensors(device: torch.device | str | None = None) -> int:
    """Create, now, the placeholder tensors the engines cache lazily (``_dummy`` of ``plain``: float32 (1, 16) and (16,), int32 (16,)). Each is made on the first call of an engine variant that uses it; created
    INSIDE a cudagraph-trees recording it would land in the pool and stay cached behind it ("tensor(s) in the cudagraph pool not tracked as
    outputs"), which is what made the first recording of the direct train forward fail at hidden 1024 / 4k atoms (an engine variant the
    eager prewarm never reached). Call it before any recording. Returns the number of tensors ensured."""
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    main = family()
    n = 0
    for name in ("plain",):
        dummy = getattr(getattr(main, name, None), "_dummy", None)
        if dummy is None:
            continue
        for dtype, nd in ((torch.float32, 2), (torch.float32, 1), (torch.int32, 1)):
            dummy(dev, dtype, nd)
            n += 1
    ph = getattr(
        main, "_placeholder", None
    )  # the sm_90 bundle's plain-epilogue bias / sid placeholder
    if ph is not None:
        ph(dev)
        n += 1
    return n


def impl_for(device: torch.device | str) -> str:
    """The family's engine on this device where the CuTe DSL release loads: ``"tcgen05"`` (sm100), ``"wgmma"`` (sm_90: the H100 kernel
    ``kernel/sm90``) or ``"mma"``; else ``"none"``. Callers test ``!= "none"``."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return "none"
    from nvalchemi_models.models.chi._kernels._operations import cute_usable

    if not cute_usable():
        return "none"
    major, _ = torch.cuda.get_device_capability(dev)
    return {10: "tcgen05", 9: "wgmma", 8: "mma"}.get(major, "none")


def split(x: torch.Tensor, h: torch.Tensor, m: torch.Tensor, l: torch.Tensor) -> None:  # noqa: E741
    """Flat contiguous fp32 ``x`` (numel % 8 == 0, 16-byte base) -> flat bf16 ``h`` / ``m`` / ``l`` (``x = h + m + l`` exactly)."""
    mod = family()
    if hasattr(mod, "split"):
        mod.split(x, h, m, l)
        return
    # sm_90 / sm_80 bundles carry no split pass: the same exact RN-even decomposition in torch (weights are pre-split once at prepare time, never per step)
    hi = x.to(torch.bfloat16)
    r = x - hi.float()
    mid = r.to(torch.bfloat16)
    h.copy_(hi)
    m.copy_(mid)
    l.copy_((r - mid.float()).to(torch.bfloat16))


def _ceil(x: int, q: int) -> int:
    return -(-x // q) * q


def admits(m: int, n: int, k: int) -> bool:
    """Whether the engines take ``(m, k) @ (k, n)`` as is (K at most ``K_MAX`` per call is chunked by the caller of the engine)."""
    return (
        M_MIN <= m <= M_MAX
        and N_MIN <= n <= N_MAX
        and k >= 1
        and m * n <= INT32
        and m * min(k, K_MAX) <= INT32
    )


def _k_chunks(k: int) -> tuple[tuple[int, int], ...]:
    n = max(1, -(-k // K_MAX))
    step = _ceil(-(-k // n), 64)
    return tuple((k0, min(k, k0 + step)) for k0 in range(0, k, step))


def _aligned_contig(t: torch.Tensor) -> torch.Tensor:
    """``t`` contiguous with a 16-byte base: ``.contiguous()`` alone returns a contiguous VIEW (an odd storage offset) unchanged, and the engines' TMA
    loads fault on it (cudaErrorMisalignedAddress); a fresh copy then."""
    t = t.contiguous()
    return t if t.data_ptr() % 16 == 0 else t.clone()


def _canon_a(a: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """``(a_arg, a_mn)`` in the family's operand convention: K-major ``a`` as is, the M-major view of a ``(K, M)`` row-major buffer as that
    buffer reshaped ``(M, K)`` (``main.run_plain``'s A_MN convention); anything else: a K-major copy."""
    m, k = a.shape
    if a.stride(1) == 1 and a.stride(0) % 4 == 0 and a.stride(0) >= k and a.data_ptr() % 16 == 0:
        return a, False
    if a.stride(0) == 1 and a.stride(1) == m and a.data_ptr() % 16 == 0 and m % 4 == 0:
        return a.t().reshape(-1).view(
            m, k
        ), True  # a.t() is the contiguous (K, M) buffer: this aliases it, no copy
    return _aligned_contig(a), False


def _canon_planes(planes: tuple[torch.Tensor, ...]) -> tuple[tuple[torch.Tensor, ...], bool]:
    """``(planes_arg, b_nm)``: K-major ``(N, K)`` views as is, N-major (the ``(K, N)`` buffer) as the ``(K, N)`` views (``run_plain``'s B_NMAJOR)."""
    p = planes[0]
    n, k = p.shape
    same = all(q.stride() == p.stride() and q.shape == p.shape for q in planes)
    if (
        same
        and p.stride(1) == 1
        and p.stride(0) % 8 == 0
        and p.stride(0) >= k
        and p.data_ptr() % 16 == 0
        and all(q.data_ptr() % 16 == 0 for q in planes)
    ):
        return planes, False
    if (
        same
        and p.stride(0) == 1
        and p.stride(1) % 8 == 0
        and p.stride(1) >= n
        and all(q.data_ptr() % 16 == 0 for q in planes)
    ):
        return tuple(q.t() for q in planes), True
    return tuple(_aligned_contig(q) for q in planes), False


def _plain_one(
    a: torch.Tensor, planes: tuple[torch.Tensor, ...], y: torch.Tensor, pdl: bool
) -> None:
    """One engine call: ``y (M, N) = a (M, K) @ planes^T`` with ``K`` in the engine's scope (``y`` a view with unit column stride)."""
    mod = family()
    a_arg, a_mn = _canon_a(a)
    p_arg, b_nm = _canon_planes(planes)
    variant = 6 + (32 if a_mn else 0) + (64 if b_nm else 0)
    mod.run_plain(a_arg, p_arg[0], p_arg[1], p_arg[2], variant, y, pdl=pdl)


def _k_free(a: torch.Tensor, planes: tuple[torch.Tensor, ...]) -> bool:
    """True when neither ``a`` nor the planes are K-contiguous (the M-major / N-major forms of the large-M weight gradient: ``trans`` 2 and 1): the
    reduction runs along the slow dimension of both operands, so its length needs no 16-byte alignment and the engines' native K tail applies (no
    zero-padded copies of the operands: at R = 19950 rows those copies cost ~8 % of the high-precision training step)."""
    return a.stride(1) != 1 and planes[0].stride(1) != 1


def _pad_k(a: torch.Tensor, planes: tuple[torch.Tensor, ...], kp: int):
    m, k = a.shape
    ap = a.new_zeros((m, kp))
    ap[:, :k] = a
    pp = []
    for q in planes:
        t = q.new_zeros((q.shape[0], kp))
        t[:, :k] = q
        pp.append(t)
    return ap, tuple(pp)


def _run_views(
    a: torch.Tensor, planes: tuple[torch.Tensor, ...], c: torch.Tensor, pdl: bool = False
) -> None:
    """``c = a @ (p0 + p1 + p2)^T`` on 2-D views: ``a (M, K)``, planes ``(N, K)``, ``c (M, N)`` with unit column stride."""
    m, k = a.shape
    n = planes[0].shape[0]
    if tuple(c.shape) != (m, n) or (c.stride(1) != 1 and n > 1):
        raise ValueError(
            f"x6_gemm: shape mismatch a {tuple(a.shape)} planes {tuple(planes[0].shape)} c {tuple(c.shape)}"
        )
    if m == 0 or n == 0:
        return
    if k == 0:
        c.zero_()
        return
    if not admits(m, n, k):
        raise ValueError(f"x6_gemm: ({m}, {k}) @ ({k}, {n}) outside the engine scope")
    mp = max(M_MIN, _ceil(m, 4))
    if (
        mp != m or c.stride(0) < n
    ):  # an M tail the plain engines do not take (M % 4, M < 16): zero rows, temporary output
        ap = a.new_zeros((mp, k))
        ap[:m] = a
        yt = torch.empty((mp, _ceil(n, 16)), dtype=torch.float32, device=c.device)[
            :, :n
        ]  # ceil16(N) rows: stored in place by the engine, no second temporary
        _run_views(ap, planes, yt, pdl)
        c.copy_(yt[:m])
        return
    if (
        k <= K_MAX and k >= K_MIN and (not k % 4 or _k_free(a, planes))
    ):  # the common call: one engine launch on the operands as given (no per-call view creation)
        yy, tmp = _out_view(c)
        _plain_one(a, planes, yy, pdl)
        if tmp is not None:
            c.copy_(yy[:, :n])
        return
    kc = _k_chunks(k) if k > K_MAX else ((0, k),)
    acc = None
    for k0, k1 in kc:
        ak, pk = a[:, k0:k1], tuple(q[:, k0:k1] for q in planes)
        if k1 - k0 < K_MIN or (
            (k1 - k0) % 4 and not _k_free(ak, pk)
        ):  # a reduction the engines do not take (K < 64, K % 4 on a K-major operand): zero-pad K
            ak, pk = _pad_k(ak, pk, max(K_MIN, _ceil(k1 - k0, 4)))
        if acc is None:
            tgt = c
        else:
            tgt = torch.empty((m, n), dtype=torch.float32, device=c.device)
        yy, tmp = _out_view(tgt)
        _plain_one(ak, pk, yy, pdl and acc is None)
        if tmp is not None:
            tgt.copy_(yy[:, :n])
        if acc is not None:
            c.add_(tgt)  # chunk partials in a fixed order (fp32 RN adds)
        acc = True


def _out_view(c: torch.Tensor):
    """``(y, tmp)``: the family's store view of ``c`` -- contiguous rows as is, a row stride of ``ceil16(N)`` (the arena slice) as the full
    ``(M, ldc)`` rows (the engines write the padding columns), any other stride a contiguous temporary (``tmp`` is then not None)."""
    m, n = c.shape
    ld = c.stride(0)
    if (
        ld == n and not n % 8 and c.data_ptr() % 16 == 0
    ):  # (N % 8: a contiguous output of a row stride that is not a multiple of 8 floats faults the persistent engine at M >= ~12k,
        return (
            c,
            None,
        )  # cudaErrorMisalignedAddress: a direction-value GEMM with N = 76 on a large pack,
    if ld == _ceil(n, 16) and ld > n and c.data_ptr() % 16 == 0:
        need = c.storage_offset() + m * ld
        if need * 4 <= c.untyped_storage().nbytes():
            return c.as_strided((m, ld), (ld, 1)), None
    t = torch.empty(
        (m, _ceil(n, 16)), dtype=torch.float32, device=c.device
    )  # a ceil16(N) row stride: the family's store layout (the caller copies ``t[:, :n]``)
    return t, t


_ROUTES: dict = {}


def _route_kind(mod, a, bh, bm, bl, c) -> int:
    """The engine entry for a K-major / contiguous-C call (the bundle's ``run_plain`` routing for variant 6, decided once per layout class):
    2 the persistent plain engine; -1 = not a hot-case call (the general path handles it)."""
    if not a.is_cuda or a.dtype is not torch.float32 or c.dtype is not torch.float32:
        return -1
    if (
        bh.dtype is not torch.bfloat16
        or bm.dtype is not torch.bfloat16
        or bl.dtype is not torch.bfloat16
    ):
        return -1
    m, k = a.shape
    n = bh.shape[0]
    if (
        a.stride(1) != 1
        or bh.stride(1) != 1
        or c.stride(1) != 1
        or c.stride(0) != n
        or bm.stride(0) != bh.stride(0)
        or bl.stride(0) != bh.stride(0)
        or bm.shape != bh.shape
        or bl.shape != bh.shape
        or bm.stride(1) != 1
        or bl.stride(1) != 1
        or bh.shape[1] != k
        or c.shape[0] != m
        or c.shape[1] != n
        or not (M_MIN <= m <= M_MAX and not m % 4)
        or not (K_MIN <= k <= K_MAX and not k % 8)
        or not (N_MIN <= n <= N_MAX and not n % 8)
        or a.stride(0) % 4
        or bh.stride(0) % 8
        or m * n >= INT32
        or m * k >= INT32
    ):
        return -1
    return 2


def run_presplit(
    a: torch.Tensor, bh: torch.Tensor, bm: torch.Tensor, bl: torch.Tensor, c: torch.Tensor
) -> None:
    """``c = a @ (bh + bm + bl)^T``: ``a (M, K)`` fp32 (K- or M-major view), planes ``(N, K)`` bf16 (K-major, or N-major views of a ``(K, N)``
    buffer), ``c (M, N)`` fp32 with unit column stride. Runs on torch's current stream."""
    mod = _MOD
    if (
        a.requires_grad or bh.requires_grad or bm.requires_grad or bl.requires_grad
    ):  # DLPack refuses tensors that require grad; same memory
        a, bh, bm, bl = a.detach(), bh.detach(), bm.detach(), bl.detach()
    if mod is not None and hasattr(mod, "plain"):  # the tcgen05 bundle's engines
        # route cache: the layout / dtype class of the call -> the engine entry chosen once (no recording, no replay: every launch is the engine's own
        # call, so graph capture sees what it always saw); a hit costs one tuple key, one dict lookup and the alignment test
        key = (
            a.shape,
            a.stride(),
            bh.shape,
            bh.stride(),
            bm.shape,
            bm.stride(),
            bl.shape,
            bl.stride(),
            c.shape,
            c.stride(),
            a.dtype,
            bh.dtype,
            bm.dtype,
            bl.dtype,
            c.dtype,
            a.device,
        )
        kind = _ROUTES.get(key)
        if kind is None:
            kind = _ROUTES[key] = _route_kind(mod, a, bh, bm, bl, c)
        if (
            kind >= 0
            and not (a.data_ptr() | bh.data_ptr() | bm.data_ptr() | bl.data_ptr() | c.data_ptr())
            & 15
        ):
            mod.plain.gemm(a, bh, bm, bl, c, bh.shape[0], 0, True, pdl=False)
            return
    m, k = a.shape
    n = bh.shape[0]
    if (  # the hot case, one flat test with no helper layers: K-major A and planes, contiguous C, every alignment / scope bound met
        mod is not None
        and a.is_cuda
        and a.stride(1) == 1
        and bh.stride(1) == 1
        and c.stride(1) == 1
        and c.stride(0) == n
        and bm.stride(0) == bh.stride(0)
        and bl.stride(0) == bh.stride(0)
        and M_MIN <= m <= M_MAX
        and not m % 4
        and K_MIN <= k <= K_MAX
        and not k % 8
        and N_MIN <= n <= N_MAX
        and not n % 8
        and not a.stride(0) % 4
        and not bh.stride(0) % 8
        and a.dtype is torch.float32
        and c.dtype is torch.float32
        and bh.dtype is torch.bfloat16
        and bm.dtype is torch.bfloat16
        and bl.dtype is torch.bfloat16
        and bh.shape[1] == k
        and c.shape[0] == m
        and m * n < INT32
        and m * k < INT32
        and not (a.data_ptr() | bh.data_ptr() | bm.data_ptr() | bl.data_ptr() | c.data_ptr()) & 15
    ):
        mod.run_plain(a, bh, bm, bl, 6, c)
        return
    if a.dtype != torch.float32 or c.dtype != torch.float32 or not a.is_cuda:
        raise ValueError("x6_gemm.run_presplit: fp32 CUDA a / c")
    if (
        bh.dtype != torch.bfloat16
        or tuple(bm.shape) != tuple(bh.shape)
        or tuple(bl.shape) != tuple(bh.shape)
        or bh.shape[1] != a.shape[1]
    ):
        raise ValueError("x6_gemm.run_presplit: bf16 planes (N, K) matching a")
    family()  # (the first call imports the bundle; later calls take the hot case above)
    _run_views(a, (bh, bm, bl), c)


def run(
    a: torch.Tensor,
    w_hi: torch.Tensor,
    w_mid: torch.Tensor,
    w_lo: torch.Tensor,
    trans: int,
    y: torch.Tensor,
) -> None:
    """The large-M contract of the training linears (destination passing), ``y (M, N)``: ``trans`` 0 ``y = a W^T`` (``a (M, K)``, planes
    ``(N, K)``), 1 ``y = a W`` (planes ``(K, N)`` row-major, read N-contiguous in place), 2 ``y = a^T X`` (``a (R, M)`` row-major read
    M-major in place, planes ``X (R, N)`` row-major, any ``R >= 1``)."""
    t = int(trans)
    p = (w_hi, w_mid, w_lo)
    if t == 0:
        run_presplit(a, w_hi, w_mid, w_lo, y)
    elif t == 1:
        _run_views(a, tuple(q.t() for q in p), y)
    elif t == 2:
        _run_views(a.t(), tuple(q.t() for q in p), y)
    else:
        raise ValueError(f"trans must be 0, 1 or 2, got {trans}")
