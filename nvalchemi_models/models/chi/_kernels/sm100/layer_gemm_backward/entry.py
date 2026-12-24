# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm100) named entries of the default (bf16) layer backward GEMMs (``layer_gemm_backward``), called through the op's entry table."""

import cutlass
import cutlass.cute as cute
import layer_bwd_down_mid_m as DS
import layer_bwd_prologue_rows as R
import layer_bwd_small_m as G
import torch
from cutlass import Float32, Int32, const_expr

try:
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported
except ImportError:  # pragma: no cover

    class BundleUnsupported(Exception):
        def __init__(self, reason, code="unsupported"):
            super().__init__(reason)
            self.reason, self.code = reason, code


BM = G.BM
BK = G.BK


@cute.jit
def _rows(
    dn, xv, yb, dr, ga, gb, sc, mask, dt, Pr, dws, dT, M, eps, stream, cfg: cutlass.Constexpr
):
    """The rows launch of a host graph (cfg: the rows kernel class, `layer_bwd_prologue_rows.rows_cfg`)."""
    R.launch_rows(dn, xv, yb, dr, ga, gb, sc, mask, dt, Pr, dws, dT, M, eps, stream, cfg)


class _DownBwdP(G._DownBwd):
    """rows -> `_DownBwd`'s swap-AB GEMM on the bf16 operand `P` (no cast prologue)."""

    def __init__(self, tile_n, kg, mode, S, bk, sliced, mc, two, rows):
        super().__init__(tile_n, kg, mode, S, bk, sliced, mc, two)
        self.rows = rows

    @cute.jit
    def __call__(
        self, dn, xv, yb, dr, ga, gb, sc, mask, dt, Pr, dws, dT, P, w, ws, y16, eps: Float32, stream
    ):
        M = P.shape[0]
        N = w.shape[0]
        K = w.shape[1]
        _rows(dn, xv, yb, dr, ga, gb, sc, mask, dt, Pr, dws, dT, M, eps, stream, self.rows)
        mA = G._wview(w)
        num_g = (K + BM * self.kg - 1) // (BM * self.kg)
        if const_expr(self.mode != "ws"):
            self.gemm.launch(
                mA,
                mA,
                num_g,
                P,
                G._wview(y16),
                num_g,
                M // self.tile_n,
                self.S,
                N // self.bk,
                stream,
            )
        else:
            self.gemm.launch(
                mA,
                mA,
                num_g,
                P,
                G._wsview(ws),
                num_g,
                M // self.tile_n,
                ws.shape[0],
                N // self.bk,
                stream,
            )
            G._launch_reduce(ws, y16, y16, M, K // 4, Int32(0), 1, stream, self.sliced, self.S)


class _ODvBwdP(G._ODvBwd):
    """rows -> `_ODvBwd`'s swap-AB GEMM on the bf16 operand `P` (no cast prologue)."""

    def __init__(self, tile_n, kg, mode, S, bk, sliced, mc, splitprod, rows):
        super().__init__(tile_n, kg, mode, S, bk, sliced, mc, splitprod)
        self.rows = rows

    @cute.jit
    def __call__(
        self,
        dn,
        xv,
        yb,
        dr,
        ga,
        gb,
        sc,
        mask,
        dt,
        Pr,
        dws,
        dT,
        P,
        w,
        w2,
        ws,
        y16,
        y32,
        eps: Float32,
        stream,
    ):
        M = P.shape[0]
        N = w.shape[0]
        K = w.shape[1]
        _rows(dn, xv, yb, dr, ga, gb, sc, mask, dt, Pr, dws, dT, M, eps, stream, self.rows)
        g1 = (K + BM - 1) // BM
        num_g = g1 + (w2.shape[1] + BM - 1) // BM
        if const_expr(self.mode != "ws"):
            self.gemm.launch(
                G._wview(w),
                G._wview(w2),
                g1,
                P,
                G._wview(y16),
                num_g,
                M // self.tile_n,
                self.S,
                N // self.bk,
                stream,
                G._wview(y32),
            )
        else:
            self.gemm.launch(
                G._wview(w),
                G._wview(w2),
                g1,
                P,
                G._wsview(ws),
                num_g,
                M // self.tile_n,
                ws.shape[0],
                N // self.bk,
                stream,
            )
            G._launch_reduce(
                ws,
                y16,
                y32,
                M,
                (g1 * BM + w2.shape[1]) // 4,
                K // 4,
                2,
                stream,
                self.sliced,
                self.S,
            )


class _MidP:
    """rows -> the 2-CTA mid engine on `P` (one chunk), split reduce behind."""

    def __init__(self, n_mma, odv, split, rows):
        self.odv = odv
        self.split = split
        self.nch = 1
        self.rows = rows
        self.gemm = G._MidGemm(n_mma, 2 if odv else 1, split=split, wpre=P3_WPRE)

    @cute.jit
    def __call__(
        self,
        dn,
        xv,
        yb,
        dr,
        ga,
        gb,
        sc,
        mask,
        dt,
        Pr,
        dws,
        dT,
        P,
        w,
        w2,
        ws,
        y16,
        y32,
        n_cl: Int32,
        eps: Float32,
        stream,
    ):
        M = P.shape[0]
        _rows(dn, xv, yb, dr, ga, gb, sc, mask, dt, Pr, dws, dT, M, eps, stream, self.rows)
        G._mid_gemm_chunk(self, P, w, w2, y16, y32, ws, 0, M, n_cl, stream, last=True)
        if const_expr(self.odv):
            G._mid_reduce(self, ws, y16, y32, M, w.shape[1], w2.shape[1], 2, stream)
        else:
            G._mid_reduce(self, ws, y16, y16, M, w.shape[1], 0, 1, stream)


class _MidDownP:
    """rows -> the persistent 2-CTA down engine on `P`."""

    def __init__(self, mac, tn, rows):
        self.mac = mac
        self.rows = rows
        self.gemm = DS._PGemm(tile_n=tn, wpre=P3_WPRE)

    @cute.jit
    def __call__(
        self, dn, xv, yb, dr, ga, gb, sc, mask, dt, Pr, dws, dT, P, w, ws, y16, eps: Float32, stream
    ):
        M = P.shape[0]
        N = P.shape[1]
        K = w.shape[1]
        _rows(dn, xv, yb, dr, ga, gb, sc, mask, dt, Pr, dws, dT, M, eps, stream, self.rows)
        self.gemm.launch(DS._v3(P, M, N), DS._v3t(w, N, K), DS._v3(y16, M, K), self.mac, stream)


P3_WPRE = True
P3_BK128_MAX_M = 0
P3_CL_MAX_M = 2048


def _down_route(m, n, k, pdl):
    nm = G._mid_nmma(m, k, G.MID_MIN_M_DOWN) if k >= 4096 else None
    if nm is not None:
        nm = G.MID_NM.get((k, m), nm)
        sp, f, nch, ncl = G._mid_sched(m, n, (k + nm - 1) // nm, k, n * 6, (1,))
        return ("mid", nm, sp, ncl)
    num_kt = (k + BM - 1) // BM
    tn, kg, bk, mode, ns = G._plan(m, n, k, num_kt, G.FORCE)
    mc = G._mcast(m, tn, mode, num_kt * (m // tn) * ns, (n // BK) // ns, (m, n, k, num_kt))
    sl = mode == "ws" and G._sliced(m, k, ns)
    if mode == "ws" and m <= P3_CL_MAX_M:
        tn2, kg2, bk2, mode2, S = G._plan(m, n, k, num_kt, "cl")
        if mode2 == "cl" and S > 1:
            tn, kg, bk, mode, ns, sl, mc = tn2, kg2, bk2, "cl", S, False, 1
    if m <= P3_BK128_MAX_M and n % 128 == 0 and mode != "ws":
        bk = 128
    return ("gemm", tn, kg, bk, mode, ns, sl, mc, False)


def _odv_route(m, n, k, k2, pdl):
    _lo = pdl and m <= G.LO_PDL_M
    num_kt = (k + BM - 1) // BM + (k2 + BM - 1) // BM
    tn, kg, bk, mode, ns = G._plan(m, n, k, num_kt, G.FORCE)
    mc = G._mcast(m, tn, mode, num_kt * (m // tn) * ns, (n // BK) // ns, (m, n, k, num_kt))
    t1 = next((t for t in (32, 64, 128, 256) if m % t == 0 and num_kt * (m // t) <= G._sms()), None)
    if k not in (1536, 3072) and m >= 512 and t1 is not None and (k > 512 or n > 768):
        tn, kg, bk, mode, ns = t1, 1, BK, "direct", 1
        mc = 2 if (m // tn) % 2 == 0 else 1
    splitprod = not (m == 1024 and n >= 1280 and k == 3072)
    sl = mode == "ws" and G._sliced(m, num_kt * BM, ns)
    if mode == "ws" and m <= P3_CL_MAX_M:
        tn2, kg2, bk2, mode2, S = G._plan(m, n, k, num_kt, "cl")
        if mode2 == "cl" and S > 1:
            tn, kg, bk, mode, ns, sl, mc = tn2, kg2, bk2, "cl", S, False, 1
    if m <= P3_BK128_MAX_M and n % 128 == 0 and mode != "ws":
        bk = 128
    return ("gemm", tn, kg, bk, mode, ns, sl, mc, splitprod)


def _p3_check(p3, m, n, dev):
    eps, dn, x_v, y_br, g_a, g_b, scalar, dx_res, mask, dt_out = p3
    if isinstance(dn, R.DeferredDn):
        dn = dn.direct if dn.direct is not None else x_v
    if tuple(x_v.shape) != (m, n) or tuple(dn.shape) != (m, n) or tuple(y_br.shape) != (m, n):
        raise ValueError("P3: dn / x_v / y_br must be (M, N)")
    if tuple(dt_out.shape) != (m, n) or tuple(mask.shape) != (m,):
        raise ValueError("P3: dt_out must be (M, N), mask (M,)")
    if dx_res is not None and tuple(dx_res.shape) != (m, n):
        raise ValueError("P3: dx_res must be (M, N)")
    if m * n >= (1 << 31):
        raise ValueError("P3: activation tensor at or above 2^31 elements")


DeferredDn = R.DeferredDn


def _deferred(spec, ws, dx):
    if spec is None:
        return None
    ns, sliced, t, _ = spec
    return R.DeferredDn(ws, ns, sliced, dx if t < dx.shape[0] else None)


def gate_up_bwd_defer(m, n, k, *, pdl=False):
    """(ns, sliced, T, cols): the fp32 workspace shape (ns, T, cols) that `run_gate_up_bwd(..., defer_ws=)` fills instead of launching its split-K reduce at this shape, or None (that route writes dx itself)."""
    return G.gate_up_bwd_defer(int(m), int(n), int(k), bool(pdl))


def qkv_norm_bwd_defer(m, n, k, hq, gw, qkw, *, pdl=False):
    """As `gate_up_bwd_defer` for qkv_norm_bwd (hq heads, gw = dgq width, qkw = saved qk width)."""
    return G.qkv_norm_bwd_defer(int(m), int(n), int(k), int(hq), int(gw), int(qkw), bool(pdl))


def run_qkv_norm_bwd(
    dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, *, pdl=False, defer_ws=None
):
    """`defer_ws` given: returns a `DeferredDn` (the consumer's P3 `dn`) when the route left its partials there, else None."""
    spec = G.run_qkv_norm_bwd(
        dq, dk, dv, dgq, dgk, qk, w, g_q, g_k, hq, eps, dx, pdl=pdl, defer_ws=defer_ws
    )
    return _deferred(spec, defer_ws, dx)


def run_gate_up_bwd(dh, gu, w, dx, *, pdl=False, defer_ws=None):
    """`defer_ws` given: returns a `DeferredDn` (the consumer's P3 `dn`) when the route left its partials there, else None."""
    spec = G.run_gate_up_bwd(dh, gu, w, dx, pdl=pdl, defer_ws=defer_ws)
    return _deferred(spec, defer_ws, dx)


def run_o_dv_bwd(dy, w_o, w_dv, go, gd, *, pdl=False, p3=None):
    """o_dv_bwd (phase 1): `go = bf16(dy) @ W_o` (bf16), `gd = bf16(dy) @ W_dv` (fp32); P3 fused in front when `p3` is given."""
    if p3 is None:
        raise ValueError("o_dv_bwd: the P3-fused entry only (pass p3=)")
    m, n = p3[2].shape
    k = w_o.shape[1]
    k2 = w_dv.shape[1]
    if n != w_o.shape[0] or n != w_dv.shape[0]:
        raise ValueError("P3: the reduction length of the weights must equal the rows' width")
    dev = w_o.device
    _p3_check(p3, m, n, dev)
    route = _odv_route(m, n, k, k2, bool(pdl))
    eps = float(p3[0])
    rc = R.rows_cfg(p3, m, n, True)
    P = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    _, tn, kg, bk, mode, ns, sl, mc, splitprod = route
    num_kt = (k + BM - 1) // BM + (k2 + BM - 1) // BM
    fn = G._get(
        ("p3odv", tn, kg, bk, mode, ns, sl, mc, splitprod, rc),
        lambda: cute.compile(
            _ODvBwdP(tn, kg, mode, ns, bk, sl, mc, splitprod, rc),
            *R.rows_fakes(rc),
            G._f16(),
            G._f16(),
            G._f16(),
            G._f32(3),
            G._f16(),
            G._f32(),
            Float32(1e-6),
            G._stream(),
            options="--enable-tvm-ffi",
        ),
    )
    ws = G._ws(ns, m, num_kt * BM, mode, dev)
    fn(*R.rows_args(p3, P), P, w_o, w_dv, ws, go, gd, eps)


def run_down_bwd(dy, w, dh, *, pdl=False, p3=None):
    """down_bwd (phase 3): `dh = bf16(dy) @ W_d` (bf16); P3 fused in front when `p3` is given."""
    if p3 is None:
        raise ValueError("down_bwd: the P3-fused entry only (pass p3=)")
    m, n = p3[2].shape
    k = w.shape[1]
    if n != w.shape[0]:
        raise ValueError("P3: the reduction length of the weight must equal the rows' width")
    dev = w.device
    _p3_check(p3, m, n, dev)
    route = _down_route(m, n, k, bool(pdl))
    eps = float(p3[0])
    rc = R.rows_cfg(p3, m, n, True)
    P = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    if route[0] == "mid":
        _, nm, sp, ncl = route
        fn = G._get(
            ("p3middown", nm, sp > 1, rc),
            lambda: cute.compile(
                _MidP(nm, False, sp > 1, rc),
                *R.rows_fakes(rc),
                G._f16(),
                G._f16(),
                G._f16(),
                G._f32(3),
                G._f16(),
                G._f32(),
                Int32(1),
                Float32(1e-6),
                G._stream(),
                options="--enable-tvm-ffi",
            ),
        )
        ws = G._mid_ws(sp, m, k, dev)
        fn(*R.rows_args(p3, P), P, w, w, ws, dh, G._fdummy2(dev), ncl, eps)
        return
    _, tn, kg, bk, mode, ns, sl, mc, two = route
    num_kt = (k + BM - 1) // BM
    fn = G._get(
        ("p3down", tn, kg, bk, mode, ns, sl, mc, two, rc),
        lambda: cute.compile(
            _DownBwdP(tn, kg, mode, ns, bk, sl, mc, two, rc),
            *R.rows_fakes(rc),
            G._f16(),
            G._f16(),
            G._f32(3),
            G._f16(),
            Float32(1e-6),
            G._stream(),
            options="--enable-tvm-ffi",
        ),
    )
    ws = G._ws(ns, m, num_kt * BM, mode, dev)
    fn(*R.rows_args(p3, P), P, w, ws, dh, eps)
