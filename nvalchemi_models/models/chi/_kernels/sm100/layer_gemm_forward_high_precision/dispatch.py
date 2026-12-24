# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL (sm100) named entries of the high-precision (three-term) layer forward GEMMs (``layer_gemm_forward_high_precision``), called through the op's entry table."""

import layer_fwd_three_term_mid_m as _var
import layer_fwd_three_term_persistent as _pers
import narrow_n as _narrow
import persistent_pair as _pers2
import persistent_pair_stream_k as _pers2_k64
import short_m as _short32
import split_k as _k128
import torch
import wide_tile as _wide

DH, NB, CD, BLK = 128, 64, 24, 128
M_MAX = 131072
INT32 = 1 << 31


def _check(a, w, *outs, k2=None):
    if a.dtype != torch.float32 or a.dim() != 2 or w.dtype != torch.bfloat16 or w.dim() != 2:
        raise ValueError("the activation must be 2-D fp32 and the weight 2-D bf16")
    m, k = a.shape
    if m % 16 or not 64 <= m <= M_MAX:
        raise ValueError(
            f"M {m} outside the contract (multiple of 16 in [64, {M_MAX}]: the pack-64 floor)"
        )
    n = w.shape[0]
    if w.shape[1] != k or k % 64 or not 64 <= k <= 16384 or n % 128 or not 128 <= n <= 32768:
        raise ValueError(f"shapes outside the contract: a {tuple(a.shape)}, w {tuple(w.shape)}")
    for t in (a, *outs):
        if t is not None and t.numel() > INT32:
            raise ValueError(
                f"a tensor of {t.numel()} elements > 2^31: outside the int32 element-offset scope"
            )
        if t is not None and (t.dtype != torch.float32 or t.dim() != 2 or t.shape[0] != m):
            raise ValueError("activation-side tensors must be 2-D fp32 with M rows")
    if k2 is not None and (k2 % (4 * CD) or not 4 * CD <= k2 <= 16 * CD):
        raise ValueError(f"o_dv: dmom width {k2} != HL CD with HL a multiple of 4 in [4, 16]")


_NCFG = {
    (128, 2048, 8192): (96, 6),
    (128, 2048, 3360): (96, 6),
    (128, 2048, 1824): (96, 6),
    (128, 2048, 2240): (96, 6),
    (128, 2048, 1120): (96, 6),
    (128, 1280, 5120): (96, 8),
    (128, 1280, 3360): (96, 8),
}


def _narrow_cfg(a, w, k_full):
    m, n = a.shape[0], w.shape[0]
    cfg = _NCFG.get((m, n, k_full))
    if cfg is not None:
        return cfg
    if 512 < m <= 1024 and n == 768 and k_full < 4096:
        return (96, 2)
    if 16 < m <= 128 and 2048 <= n <= 2304 and 4096 <= k_full <= 8192:
        return (96, 6)
    if not 16 < m <= 128 or k_full >= 4096 and n != 768:
        return None
    if n == 768:
        return (48, 6) if 1024 <= k_full < 1200 else (64, 8)
    if 2048 <= n <= 2304:
        return (80, 5)
    return None


def _hb96(a, w):
    """128 x 192 persistent tiles when they fill more SMs in one round than 128 x 256 tiles (N = 768 at mid M)."""
    mt = (a.shape[0] + 127) // 128
    n = w.shape[0]
    return (
        n % 192 == 0
        and mt * (n // 256) < _nsm(a)
        and 2 * mt * (n // 192) >= _nsm(a)
        and mt * (n // 192) <= _nsm(a)
    )


def _use_wide(phase, a, w):
    m, k = a.shape
    n = w.shape[0]
    if phase == 0 and n == 6144:
        return m >= 1024 and n % 256 == 0
    if phase == 1 and n == 768 and k <= 1536:
        return False
    threshold = 512
    return m >= threshold and n % 256 == 0


class NoRoute(NotImplementedError):
    """No engine serves this (phase, M, N, K)."""


def _no_route(phase, m, n, k):
    """The M < 128 shapes the 64-row class does not take: their engines (``twotile_x3_engine``, such a call raises ``NoRoute``."""
    raise NoRoute(
        f"small_m_gemm_three_term_fwd {phase}: no kernel for M={m} N={n} K={k} (rows are 64 or a multiple of 128)"
    )


def _nsm(a):
    nsm = _wide._NSM.get(a.device.index)
    if nsm is None:
        nsm = torch.cuda.get_device_properties(a.device).multi_processor_count
        _wide._NSM[a.device.index] = nsm
    return nsm


def _use_tail(phase, a, w, k2=0):
    """One or two full persistent rounds plus a split-K launch of the remainder (layer_fwd_three_term_persistent.one_round_tail)."""
    m, k = a.shape
    n = w.shape[0]
    if m < 512 or n % 256:
        return False
    return _pers.one_round_tail(m, k, k2, n, _nsm(a))


def _use_x2_lin(phase, a, w):
    """Wide-N (>= 2048) o_dv at 4096 <= M <= 16384 and down at 8192 <= M <= 16384, and N = 768 at 8192 < M <= 16384, on the 2-CTA engine (halved per-SM weight traffic)."""
    m, n = a.shape[0], w.shape[0]
    if n % 256 or m > 16384:
        return False
    if n < 2048:
        return n == 768 and m > 8192
    return m >= 4096 if phase == 1 else m >= 8192


def _use_x2_mid(phase, a, w, scatter=False, save=None):
    """Further M = 512 / 1024 shapes on the 2-CTA pair-tile engine (half-tile last round): unscattered qkv_norm with 768 < k <= 1280 (and k > 768 at M = 1024), and saved gate_up with k >= 2048 at M = 512 or k >= 1280 at M = 1024."""
    m, k = a.shape
    if w.shape[0] % 256 or m not in (512, 1024):
        return False
    if phase == 0:
        return not scatter and (768 < k <= 1280 or (m == 1024 and k > 768))
    return save is not None and k >= (2048 if m == 512 else 1280)


def _use_x2(phase, a, w, k2=0):
    """qkv_norm / gate_up on the 2-CTA (cta_group::2) persistent pair-tile engine: 2048 <= M <= 16384, and the short-k M = 512 / 1024 qkv (K <= 768) and M = 1024 gate_up (K = 768) shapes, whose partial last round runs as half tiles."""
    m, k = a.shape
    n = w.shape[0]
    if n % 256 or m > 16384:
        return False
    if m < 2048:
        return (m in (512, 1024) and phase == 0 and k <= 768) or (
            m == 1024 and phase == 2 and k == 768
        )
    return True


def _k128_qkv(a, w):
    """Narrow-N qkv (few gate / head blocks) at M 512 .. 1024: the 128 x 128 split-K engine fills the SMs."""
    m, n = a.shape[0], w.shape[0]
    return 512 <= m <= 1024 and (n <= 2048 or (m == 512 and n <= 3584))


def _wide_s1(a, w, a2=None):
    """True when the 128x256 route would run without split-K: use the persistent overlapped engine instead."""
    m, k = a.shape
    k2 = 0 if a2 is None else a2.shape[1]
    nsm = _wide._NSM.get(a.device.index)
    if nsm is None:
        nsm = torch.cuda.get_device_properties(a.device).multi_processor_count
        _wide._NSM[a.device.index] = nsm
    if _wide._plan(m, k, k2, w.shape[0], nsm) == 1:
        return True
    return a2 is None and ((m + 127) // 128) * (w.shape[0] // 256) >= (4 * nsm) // 5


def _pair_fill(a, w):
    """Wave fill of the 2-CTA engine's 256 x 256 pair tiles: tiles / (rounds x pairs)."""
    npair = _nsm(a) // 2
    ntp2 = ((a.shape[0] + 255) // 256) * (w.shape[0] // 256)
    return ntp2 / (((ntp2 + npair - 1) // npair) * npair)


def _lin2_engine(phase, a, w):
    """The K64 window engine where it is admitted, else the bounded 2-CTA engine."""
    m, k = a.shape
    if phase == 1:
        return _pers2_k64 if m < 16384 or w.shape[0] == 1280 else _pers2
    if m < 16384:
        return _pers2_k64
    return _pers2 if 2048 < k < 4096 or k >= 8192 else _pers2_k64


def _qkv2_engine(x, scatter, save):
    """Use the longest bias-clean window admitted by each qkv shape class."""
    m, k = x.shape
    if scatter:
        return _pers2_k64 if m < 4096 else _pers2
    if (m == 16384 and k >= 1280) or (m == 8192 and k >= 1536):
        return _pers2
    if k <= 1024:
        return _pers2_k64 if m >= 4096 else _pers2
    if k < 1536:
        return _pers2_k64 if m <= 1024 else _pers2
    return _pers2_k64 if m <= 4096 else _pers2


def _gate2_engine(x, save):
    """K64 window at moderate M, the bounded 2-CTA engine on deep long grids."""
    m, k = x.shape
    if save is None:
        return _pers2
    if (
        (m == 1024 and k == 1280)
        or (m == 512 and k >= 1536)
        or (m == 16384 and k >= 768)
        or (m >= 4096 and k >= 1536)
    ):
        return _pers2
    if k <= 1024:
        return _pers2_k64 if m <= 4096 else _pers2
    if k < 1536:
        return _pers2_k64 if 2048 <= m <= 4096 else _pers2
    return _pers2_k64 if 1024 <= m <= 2048 else _pers2


def _k32_class(phase, a, w, scatter=False, save=None):
    """Every 1-CTA split-K route runs its 12-MMA K32 windows."""
    return True


def _k64_class(phase, a, w, scatter=False, save=None):
    """Whether a 1-CTA route uses one checkerboard-promoted K64 window per unit."""
    if phase in (1, 3):
        return _lin2_engine(phase, a, w) is _pers2_k64
    if phase == 0:
        return _qkv2_engine(a, scatter, save) is _pers2_k64
    return _gate2_engine(a, save) is _pers2_k64


def _k128_gemm(phase, a, w, a2, w2, g_q, g_k, hq, eps, y, ys, **kw):
    """The split-K 128 x 128 engine with the shape class's K64, K32, or mirrored promotion path."""
    sc = bool(kw.get("scatter", False))
    return _k128.gemm(
        phase,
        a,
        w,
        a2,
        w2,
        g_q,
        g_k,
        hq,
        eps,
        y,
        ys,
        k32=_k32_class(phase, a, w, sc, ys),
        k64=_k64_class(phase, a, w, sc, ys),
        **kw,
    )


def _lin2(phase, a, w, a2, w2, y, pdl):
    """o_dv / down on the 2-CTA engine, or -- when its pair tiles fill under 60 % of the waves at M >= 2048 (narrow D at mid M) -- the variable-tile split-K engine, whose cluster split fills the SMs (measured on B300)."""
    nu = a.shape[1] // 64 + (0 if a2 is None else (a2.shape[1] + 63) // 64)
    npair = _nsm(a) // 2
    rounds, remainder = divmod(((a.shape[0] + 255) // 256) * (w.shape[0] // 256), npair)
    pair_sk = nu >= 16 and rounds >= 1 and remainder > 0 and npair // remainder >= 2
    if 2048 <= a.shape[0] <= 16384 and _pair_fill(a, w) < 0.6 and not pair_sk:
        _var.gemm(
            phase,
            a,
            w,
            a2,
            w2,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(phase, a, w),
            k64=_k64_class(phase, a, w),
        )
    elif phase == 1:
        _lin2_engine(phase, a, w).run_o_dv(a, a2, w, w2, y, pdl=bool(pdl))
    else:
        _lin2_engine(phase, a, w).run_down(a, w, y, pdl=bool(pdl))


def _pair_two_rounds(a, w):
    """M=1024 shapes whose 256x256 pair tiles need two balanced 2-CTA rounds."""
    npair = _nsm(a) // 2
    ntp2 = ((a.shape[0] + 255) // 256) * (w.shape[0] // 256)
    return (
        a.shape[0] == 1024
        and a.shape[1] > 768
        and w.shape[0] % 256 == 0
        and 3 * npair < 2 * ntp2 <= 4 * npair
    )


def qkv_window_ok(m, k, n, device, scatter=False):
    """Whether ``run_qkv_norm(y_col0=)`` (the key side only, into a column window) runs on this shape: unscattered, 4096 <= M <= 16384 (the 2-CTA pair-tile route ``x3p2``, the one the full store takes there too: the window is bitwise the full store's columns), one launch (no stream-K pieces, no split-K tail)."""
    if scatter or not 4096 <= m <= 16384 or n % 256 or k % 64:
        return False
    nsm = _wide._NSM.get(device.index)
    if nsm is None:
        nsm = torch.cuda.get_device_properties(device).multi_processor_count
        _wide._NSM[device.index] = nsm
    return _pers2.window_ok(m, k, n, nsm)


def run_qkv_norm(
    x, w, g_q, g_k, hq, eps, y, *, pdl=False, scatter=False, save=None, prep=None, pro=0, y_col0=0
):
    """``y (M, 3 hq DH + 2 GW)`` fp32 (``scatter``: ``(M, 6 hq DH + 2 GW)``, dead heads 0); ``save``: ``qk``."""
    _check(x, w, y, save)
    hq = int(hq)
    if hq % 4 or not 4 <= hq <= 32 or (scatter and hq > 16):
        raise ValueError(f"hq {hq} outside the contract")
    n = w.shape[0]
    gw2 = n - 3 * hq * DH
    if gw2 % (8 * NB) or not 8 * NB <= gw2 <= 32 * NB:
        raise ValueError(
            f"qkv width {n}: 2 GW = {gw2} is not 2 HL NB with HL a multiple of 4 in [4, 16]"
        )
    if y.shape[1] != (6 * hq * DH + gw2 if scatter else n) - int(y_col0):
        raise ValueError(f"y width {y.shape[1]} does not match the variant")
    if save is not None and save.shape[1] != 2 * hq * DH:
        raise ValueError(f"save width {save.shape[1]} != 2 hq DH")
    eps, pdl, scatter = float(eps), bool(pdl), bool(scatter)
    if y_col0:
        if not qkv_window_ok(x.shape[0], x.shape[1], n, x.device, scatter):
            raise ValueError(
                f"y column window: shape M {x.shape[0]} K {x.shape[1]} N {n} outside qkv_window_ok"
            )
        if prep is not None:
            x, _f = prep(False, False, False)
        _pers2.run_qkv_norm(
            x,
            w,
            g_q,
            g_k,
            hq,
            eps,
            y,
            pdl=pdl,
            scatter=False,
            save=save,
            zero_dead=False,
            y_col0=int(y_col0),
        )
        return
    launch, gz, fus = _qkv_route(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save, pro)
    gz = gz and scatter
    f = None
    if prep is not None:
        x, f = prep(gz, fus, _k128_small(launch, x))
    launch(x, gz, f)


def _k128_small(launch, x):
    """True when the route is a full-smem (~224 KB) 1-CTA/SM engine at M <= 256 (k128, x3_128, var, gate_leader): the P2 rows launch then packs two row groups per CTA so that more SMs are free for that engine's CTAs (which cannot share an SM with a rows CTA) during the rows kernel."""
    return x.shape[0] <= 256 and getattr(launch, "_k128", False)


def _k128_route(fn):
    fn._k128 = True
    return fn


def _qkv_route(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save, pro):
    """(launch(a, zero_dead, p2f), the route writes the scatter dead-head zeros, the route fuses the P2 operand) of the qkv_norm shape class."""
    n = w.shape[0]
    m, k = x.shape
    if (
        (m == 128 and not scatter and 2048 < n <= 4096 and k <= 1024)
        or (256 < m < 512 and not scatter and n > 4096)
        or (128 < m <= 256 and scatter and n <= 2048 and k <= 1024)
        or (m == 128 and scatter and 2048 < n <= 4096 and k >= 1280)
    ):
        return (
            _k128_route(
                lambda a, z, f: _var.gemm(
                    0,
                    a,
                    w,
                    None,
                    None,
                    g_q,
                    g_k,
                    hq,
                    eps,
                    y,
                    save,
                    scatter,
                    pdl,
                    k32=_k32_class(0, a, w, scatter, save),
                    k64=_k64_class(0, a, w, scatter, save),
                )
            ),
            True,
            False,
        )
    if 256 < m < 512 and not scatter and n <= 4096:
        return (
            _k128_route(
                lambda a, z, f: _k128_gemm(
                    0, a, w, None, None, g_q, g_k, hq, eps, y, save, pdl=pdl, scatter=scatter
                )
            ),
            False,
            False,
        )
    if scatter and 32 < m <= 128 and n <= 2048:
        return (
            _k128_route(
                lambda a, z, f: _k128_gemm(
                    0, a, w, None, None, g_q, g_k, hq, eps, y, save, pdl=pdl, scatter=scatter
                )
            ),
            False,
            False,
        )
    if m <= 64:

        def launch(a, z, f):
            return _short32.run_qkv_norm(
                a, w, g_q, g_k, hq, eps, y, pdl=pdl, scatter=scatter, save=save
            )

        return launch, False, False
    if 128 < m <= 256:
        if n >= 8192:
            return _pers_qkv(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save)
        launch = _k128_route(
            lambda a, z, f: _k128_gemm(
                0, a, w, None, None, g_q, g_k, hq, eps, y, save, pdl=pdl, scatter=scatter
            )
        )
        return launch, False, False
    if m < 128:
        _no_route("qkv_norm", m, n, k)
    if m == 128 and scatter and n > 2048 and k >= 1280:
        return (
            (
                lambda a, z, f: _var.gemm(
                    0,
                    a,
                    w,
                    None,
                    None,
                    g_q,
                    g_k,
                    hq,
                    eps,
                    y,
                    save,
                    True,
                    pdl,
                    k32=_k32_class(0, a, w, True, save),
                    k64=_k64_class(0, a, w, True, save),
                )
            ),
            True,
            False,
        )
    if m == 128 and k >= 1280 and not scatter and not (k <= 2048 and 4096 < n <= 8192):
        return (
            (
                lambda a, z, f: _var.gemm(
                    0,
                    a,
                    w,
                    None,
                    None,
                    g_q,
                    g_k,
                    hq,
                    eps,
                    y,
                    save,
                    False,
                    pdl,
                    k32=_k32_class(0, a, w, False, save),
                    k64=_k64_class(0, a, w, False, save),
                )
            ),
            True,
            False,
        )
    if m == 128 or _k128_qkv(x, w):
        launch = _k128_route(
            lambda a, z, f: _k128_gemm(
                0, a, w, None, None, g_q, g_k, hq, eps, y, save, pdl=pdl, scatter=scatter
            )
        )
        return launch, False, False
    if (m == 1024 and 3072 < n <= 4096) or (m == 2048 and n <= 2048):
        return _pers_qkv(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save)
    if (
        512 <= m <= 2048
        and k <= 1280
        and n % 256 == 0
        and ((m + 127) // 128) * (n // 256) <= _nsm(x)
    ):
        return _pers_qkv(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save)
    if (
        _use_x2(0, x, w)
        or _use_x2_mid(0, x, w, scatter=scatter)
        or (scatter and _pair_two_rounds(x, w))
    ):
        return _pers2_qkv(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save)
    if m == 1024 and k >= 768:
        return _pers2_qkv(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save)
    if _use_tail(0, x, w) or (_use_wide(0, x, w) and _wide_s1(x, w)):
        return _pers_qkv(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save)

    def launch(a, z, f):
        return _k128_gemm(0, a, w, None, None, g_q, g_k, hq, eps, y, save, pdl=pdl, scatter=scatter)

    return launch, False, False


def _pers_qkv(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save):
    return _pers2_qkv(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save)


def _pers2_qkv(x, w, g_q, g_k, hq, eps, y, pdl, scatter, save):
    engine = _qkv2_engine(x, scatter, save)
    return (
        (
            lambda a, z, f: engine.run_qkv_norm(
                a, w, g_q, g_k, hq, eps, y, pdl=pdl, scatter=scatter, save=save, zero_dead=z
            )
        ),
        True,
        False,
    )


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    """``y (M, D)`` fp32 = ``o @ w_o^T + dmom @ w_dv^T``."""
    _check(o, w_o, y, dmom, k2=dmom.shape[1])
    if w_dv.dtype != torch.bfloat16 or tuple(w_dv.shape) != (w_o.shape[0], dmom.shape[1]):
        raise ValueError("w_dv must be bf16 (D, K2DV)")
    if y.shape[1] != w_o.shape[0]:
        raise ValueError("y width != D")
    m, n, k_full = o.shape[0], w_o.shape[0], o.shape[1] + dmom.shape[1]
    if 32 < m <= 64 and n == 1280 and k_full < 4096:
        _narrow.gemm(
            1,
            o,
            w_o,
            dmom,
            w_dv,
            y,
            pdl=bool(pdl),
            k32=_k32_class(1, o, w_o),
            k64=_k64_class(1, o, w_o),
            cfg=(64, 6),
        )
        return
    if m <= 64 and n <= 1280:
        _short32.run_o_dv(o, dmom, w_o, w_dv, y, pdl=bool(pdl))
        return
    if m == 1024 and n == 768 and k_full < 4096:
        _var.gemm(
            1,
            o,
            w_o,
            dmom,
            w_dv,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(1, o, w_o),
            k64=_k64_class(1, o, w_o),
        )
        return
    if m == 256 and n == 768 and k_full < 1536:
        _narrow.gemm(
            1,
            o,
            w_o,
            dmom,
            w_dv,
            y,
            pdl=bool(pdl),
            k32=_k32_class(1, o, w_o),
            k64=_k64_class(1, o, w_o),
            cfg=(64, 4),
        )
        return
    if 256 < m <= 384 and n <= 768:
        _var.gemm(
            1,
            o,
            w_o,
            dmom,
            w_dv,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(1, o, w_o),
            k64=_k64_class(1, o, w_o),
        )
        return
    if k_full < 1536 and ((16 < m <= 128 and n == 1024) or (256 <= m <= 384 and n == 1024)):
        _narrow.gemm(
            1,
            o,
            w_o,
            dmom,
            w_dv,
            y,
            pdl=bool(pdl),
            k32=_k32_class(1, o, w_o),
            k64=_k64_class(1, o, w_o),
            cfg=((48, 6) if m <= 128 else ((64, 3) if m == 256 else (80, 3))),
        )
        return
    if k_full < 4096 and (
        (32 < m <= 64 and n in (1280, 2048))
        or (m == 128 and n == 1280)
        or (128 < m <= 256 and n == 1280)
    ):
        _narrow.gemm(
            1,
            o,
            w_o,
            dmom,
            w_dv,
            y,
            pdl=bool(pdl),
            k32=_k32_class(1, o, w_o),
            k64=_k64_class(1, o, w_o),
            cfg=(96, 6)
            if n == 2048
            else ((80, 4) if m > 128 else ((64, 6) if m <= 64 else (96, 8))),
        )
        return
    if (384 < m <= 512 and n <= 1024) or (256 < m <= 512 and n == 2048):
        _var.gemm(
            1,
            o,
            w_o,
            dmom,
            w_dv,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(1, o, w_o),
            k64=_k64_class(1, o, w_o),
        )
        return
    if m == 1024 and (n == 1280 or (n == 768 and k_full >= 4096) or (n == 2048 and k_full >= 1792)):
        _var.gemm(
            1,
            o,
            w_o,
            dmom,
            w_dv,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(1, o, w_o),
            k64=_k64_class(1, o, w_o),
        )
        return
    if (
        (m == 128 and n == 4096 and k_full == 4480)
        or (512 < m <= 1024 and n == 2048 and k_full < 1536)
        or (256 <= m <= 512 and n <= 768)
        or (128 < m <= 256 and n == 2048)
    ):
        _k128_gemm(1, o, w_o, dmom, w_dv, None, None, 24, 1e-6, y, None, pdl=bool(pdl))
        return
    if m > 8192 and n == 768 and o.shape[1] <= 1536:
        _lin2(1, o, w_o, dmom, w_dv, y, pdl)
        return
    ncfg = _narrow_cfg(o, w_o, o.shape[1] + dmom.shape[1])
    if ncfg is not None:
        _narrow.gemm(
            1,
            o,
            w_o,
            dmom,
            w_dv,
            y,
            pdl=bool(pdl),
            k32=_k32_class(1, o, w_o),
            k64=_k64_class(1, o, w_o),
            cfg=ncfg,
        )
    elif o.shape[0] < 128:
        _no_route("o_dv", o.shape[0], w_o.shape[0], o.shape[1])
    elif o.shape[0] >= 512 and _hb96(o, w_o):
        _pers.run_o_dv(o, dmom, w_o, w_dv, y, pdl=bool(pdl), hb=96)
    elif _use_x2_lin(1, o, w_o):
        _lin2(1, o, w_o, dmom, w_dv, y, pdl)
    elif _use_tail(1, o, w_o, dmom.shape[1]) or (_use_wide(1, o, w_o) and _wide_s1(o, w_o, dmom)):
        _lin2(1, o, w_o, dmom, w_dv, y, pdl)
    elif _use_wide(1, o, w_o):
        _lin2(1, o, w_o, dmom, w_dv, y, pdl)
    else:
        _k128_gemm(1, o, w_o, dmom, w_dv, None, None, 24, 1e-6, y, None, pdl=bool(pdl))


def run_gate_up(x, w, h, *, pdl=False, save=None, prep=None):
    """``h (M, I)`` fp32 = silu(gate) * up; ``save``: ``gu (M, 2 I)`` = the accumulator."""
    _check(x, w, h, save)
    n = w.shape[0]
    if n % 256 or h.shape[1] * 2 != n or (save is not None and save.shape[1] != n):
        raise ValueError("gate_up widths outside the contract")
    launch, fus = _gate_route(x, w, h, bool(pdl), save)
    if prep is None:
        launch(x, None)
    else:
        launch(*prep(fus, _k128_small(launch, x)))


def _gate_route(x, w, h, pdl, save):
    """(launch(a, p2f), fusable) of the gate_up shape class."""
    n = w.shape[0]
    m, k = x.shape
    pers = (
        (lambda a, f: _pers.run_gate_up(a, w, h, pdl=pdl, save=save, p2f=f)),
        _pers.fusable(m, k, n, _nsm(x)),
    )
    engine2 = _gate2_engine(x, save)
    pers2 = (lambda a, f: engine2.run_gate_up(a, w, h, pdl=pdl, save=save)), False
    if 32 < m <= 64 or (m == 128 and k <= 768):
        return (lambda a, f: _short32.run_gate_up(a, w, h, pdl=pdl, save=save)), False
    if (128 < m <= 256 and (n < 8192 or (n == 8192 and k <= 1024))) or (
        256 < m < 512 and n <= 6144
    ):
        return _k128_route(
            lambda a, f: _k128_gemm(2, a, w, None, None, None, None, 24, 1e-6, h, save, pdl=pdl)
        ), False
    if 128 < m < 512 and n >= 8192:
        return pers
    if m < 128:
        _no_route("gate_up", m, n, k)
    if m == 128 and k >= 1280:
        return (
            lambda a, f: _var.gemm(
                2,
                a,
                w,
                None,
                None,
                None,
                None,
                24,
                1e-6,
                h,
                save,
                False,
                pdl,
                cfg=(256, 1) if 5 * (n // 256) >= 3 * _nsm(x) else None,
                k32=True,
                k64=True,
            )
        ), False
    if m == 128:
        return _k128_route(
            lambda a, f: _k128_gemm(2, a, w, None, None, None, None, 24, 1e-6, h, save, pdl=pdl)
        ), False
    if _use_x2(2, x, w) or _use_x2_mid(2, x, w, save=save):
        return pers2
    if _use_tail(2, x, w) or (_use_wide(2, x, w) and _wide_s1(x, w)):
        if m == 1024 and k in (768, 2048):
            return pers2
        return pers
    return (
        lambda a, f: _k128_gemm(2, a, w, None, None, None, None, 24, 1e-6, h, save, pdl=pdl)
    ), False


def run_down(h, w, y, *, pdl=False):
    """``y (M, D)`` fp32 = ``h @ w^T``."""
    _check(h, w, y)
    if y.shape[1] != w.shape[0]:
        raise ValueError("y width != D")
    if 16 < h.shape[0] <= 64 and w.shape[0] == 1280 and h.shape[1] >= 4096:
        _narrow.gemm(
            3,
            h,
            w,
            None,
            None,
            y,
            pdl=bool(pdl),
            k32=_k32_class(3, h, w),
            k64=_k64_class(3, h, w),
            cfg=(96, 8),
        )
        return
    if h.shape[0] <= 64 and w.shape[0] <= 1280:
        _short32.run_down(h, w, y, pdl=bool(pdl))
        return
    if h.shape[0] == 1024 and w.shape[0] == 768 and h.shape[1] < 4096:
        _var.gemm(
            3,
            h,
            w,
            None,
            None,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(3, h, w),
            k64=_k64_class(3, h, w),
        )
        return
    if h.shape[0] == 1024 and w.shape[0] == 2048 and h.shape[1] >= 4096:
        _var.gemm(
            3,
            h,
            w,
            None,
            None,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(3, h, w),
            k64=_k64_class(3, h, w),
        )
        return
    if h.shape[1] >= 4096 and (
        (16 < h.shape[0] <= 128 and w.shape[0] == 1024)
        or (16 < h.shape[0] <= 64 and w.shape[0] == 1280)
    ):
        _narrow.gemm(
            3,
            h,
            w,
            None,
            None,
            y,
            pdl=bool(pdl),
            k32=_k32_class(3, h, w),
            k64=_k64_class(3, h, w),
            cfg=(80, 8) if w.shape[0] == 1024 else (96, 8),
        )
        return
    if 256 < h.shape[0] <= 512 and w.shape[0] in (1024, 2048) and h.shape[1] >= 4096:
        _var.gemm(
            3,
            h,
            w,
            None,
            None,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(3, h, w),
            k64=_k64_class(3, h, w),
        )
        return
    if h.shape[0] == 1024 and w.shape[0] == 1280:
        _var.gemm(
            3,
            h,
            w,
            None,
            None,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(3, h, w),
            k64=_k64_class(3, h, w),
        )
        return
    if h.shape[0] == 256 and w.shape[0] in (768, 1024):
        _var.gemm(
            3,
            h,
            w,
            None,
            None,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(3, h, w),
            k64=_k64_class(3, h, w),
        )
        return
    if 256 < h.shape[0] < 512 and w.shape[0] <= 768:
        _var.gemm(
            3,
            h,
            w,
            None,
            None,
            None,
            None,
            24,
            1e-6,
            y,
            None,
            False,
            bool(pdl),
            k32=_k32_class(3, h, w),
            k64=_k64_class(3, h, w),
        )
        return
    if h.shape[0] == 512 and w.shape[0] <= 768:
        _k128_gemm(3, h, w, None, None, None, None, 24, 1e-6, y, None, pdl=bool(pdl))
        return
    ncfg = _narrow_cfg(h, w, h.shape[1])
    if ncfg is not None:
        _narrow.gemm(
            3,
            h,
            w,
            None,
            None,
            y,
            pdl=bool(pdl),
            k32=_k32_class(3, h, w),
            k64=_k64_class(3, h, w),
            cfg=ncfg,
        )
    elif h.shape[0] < 128:
        _no_route("down", h.shape[0], w.shape[0], h.shape[1])
    elif h.shape[0] >= 512 and _hb96(h, w):
        e2 = _lin2_engine(3, h, w)
        if e2 is _pers2_k64 and e2.uses_sk(h.shape[0], h.shape[1], 0, w.shape[0], _nsm(h)):
            e2.run_down(h, w, y, pdl=bool(pdl))
        else:
            _pers.run_down(h, w, y, pdl=bool(pdl), hb=96)
    elif _use_x2_lin(3, h, w):
        _lin2(3, h, w, None, None, y, pdl)
    elif _use_tail(3, h, w) or (
        _use_wide(3, h, w) and _wide._plan(h.shape[0], h.shape[1], 0, w.shape[0], _nsm(h)) == 1
    ):
        _lin2(3, h, w, None, None, y, pdl)
    elif _use_wide(3, h, w):
        _lin2(3, h, w, None, None, y, pdl)
    else:
        _k128_gemm(3, h, w, None, None, None, None, 24, 1e-6, y, None, pdl=bool(pdl))
