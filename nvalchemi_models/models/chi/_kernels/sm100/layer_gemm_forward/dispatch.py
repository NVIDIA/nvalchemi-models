# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import dense_down as engine_dense_down
import layer_fwd_mid_m as engine_tma_mid
import layer_fwd_small_m as EM
import layer_fwd_small_m as engine_main
import narrow_tile as engine_narrow
import odv_mid_m as engine_odv_mid
import odv_pair_cta as engine_odv_pair
import pair_cta as engine_2cta

try:
    from nvalchemi_models.models.chi._backends.cute.planning.contracts import BundleUnsupported
except ImportError:  # pragma: no cover

    class BundleUnsupported(Exception):
        def __init__(self, reason, code="unsupported"):
            super().__init__(reason)
            self.reason, self.code = reason, code


EM_FLAG_MAX_M = 128
EM_GU_SAVE_MAX_M = 64


def _narrow_pair_tiles(m, n, k, variant):
    if not (128 < m <= 256) or n % 256:
        return False
    if variant == 2 and k < 1024:
        return False
    return (n // 256) * ((m + 95) // 96) <= 2 * (EM._sms() // 2)


def _pair_tail_rounds(m, n, ncl):
    T = (n // 256) * ((m + 127) // 128)
    R = (T + ncl - 1) // ncl
    Rt = T - (R - 1) * ncl
    return (R - 0.5) if (R >= 2 and 2 * Rt <= ncl) else float(R)


def _mid_rounds(m, n, ncl):
    T = (n // 256) * ((m + 255) // 256)
    R = (T + ncl - 1) // ncl
    Rt = T - (R - 1) * ncl
    return 2.0 * ((R - 0.5) if (R >= 2 and 2 * Rt <= ncl) else R)


def _qkv_route(
    x,
    w_qkv,
    g_q,
    g_k,
    hq,
    eps,
    y,
    *,
    pdl=False,
    scatter=False,
    save=None,
    pdl_all=False,
    pro=0,
    zdead=False,
):
    pdl = pdl and (pdl_all or x.shape[0] <= 2048)
    m_, k_ = x.shape
    n_ = w_qkv.shape[0]
    if pdl_all and save is not None and scatter and m_ == 256 and k_ == 2048 and n_ == 6144:
        engine_2cta._launch(
            0,
            x,
            w_qkv,
            g_q,
            g_k,
            y,
            int(hq),
            float(eps),
            bn_ovr=96,
            save=save,
            scatter=True,
            lp=pdl,
        )
        return
    bma = p2_main_tile(m_, k_, n_, scatter, save is not None) if pdl_all else 0
    if bma:
        if m_ <= 64:
            early = 8 if (k_ == 1280 or (k_ in (768, 1024) and not scatter)) else 6
        elif m_ == 128 and not scatter:
            early = 9 if k_ == 768 else 8
        elif m_ == 128:
            early = 8 if scatter and k_ in (768, 1024, 1280) else -1
        elif m_ == 256 and not scatter:
            early = 6 if bma >= 128 else 8
        else:
            early = 7 if scatter else -1
        engine_main.run_qkv_norm(
            x,
            w_qkv,
            g_q,
            g_k,
            hq,
            eps,
            y,
            scatter=scatter,
            save=save,
            lp=int(bool(pdl)),
            ns=0,
            early=early,
            te=int(bool(pdl)),
            bma_ovr=bma,
            s_ovr=4 if (scatter and m_ == 64 and k_ == 768) else 0,
            zd=int(bool(zdead)),
        )
        return zdead
    if (
        pdl_all
        and save is not None
        and not scatter
        and n_ % 256 == 0
        and m_ == 384
        and k_ > 1280
        and (n_ // 128) * 2 > EM._sms()
    ):
        engine_2cta._launch(
            0, x, w_qkv, g_q, g_k, y, int(hq), float(eps), tail=True, bn_ovr=128, save=save, lp=pdl
        )
        return
    if (
        pdl_all
        and save is not None
        and not scatter
        and m_ == 512
        and k_ <= 1280
        and n_ % 128 == 0
        and (n_ // 128) * ((m_ + 127) // 128) <= EM._sms()
    ):
        engine_main.run_qkv_norm(
            x,
            w_qkv,
            g_q,
            g_k,
            hq,
            eps,
            y,
            save=save,
            lp=int(bool(pdl)),
            ns=0,
            te=int(bool(pdl)),
            bma_ovr=128,
        )
        return
    m, k = x.shape
    n = w_qkv.shape[0]
    ihq = int(hq)
    gw = (n - 3 * ihq * 128) // 2
    hq_is_hl = gw == ihq * 64
    if pdl_all and save is not None and not scatter and m <= 128 and k >= 4096 and n % 128 == 0:
        raise BundleUnsupported(
            f"small_m_gemm_fwd: no route for qkv_norm save rows m={m} k={k} (K > 2048 is outside the release envelope)",
            "small_m_fwd_deep_k",
        )
    if (save is not None or scatter) and m <= EM_FLAG_MAX_M and n % 128 == 0:
        early = 6 if pdl_all and k == 768 and m in (16, 64) else -1
        if pdl_all and k == 2048 and m <= 64:
            early = 4
        engine_main.run_qkv_norm(
            x,
            w_qkv,
            g_q,
            g_k,
            hq,
            eps,
            y,
            scatter=scatter,
            save=save,
            lp=int(bool(pdl)),
            ns=0,
            early=early,
            te=int(bool(pdl) and k in (768, 2048)),
        )
        return
    if pdl_all and save is not None and not scatter and m == 256 and n % 256 == 0:
        if _narrow_pair_tiles(m, n, k, 0):
            bn = 64 if (n // 256) * ((m + 63) // 64) <= 2 * (EM._sms() // 2) else 96
            engine_2cta._launch(
                0, x, w_qkv, g_q, g_k, y, ihq, float(eps), bn_ovr=bn, save=save, lp=pdl
            )
            return
    if (scatter or save is not None) and m == 1024 and n <= 4096:
        return engine_tma_mid.run_qkv_norm(
            x, w_qkv, g_q, g_k, hq, eps, y, scatter=scatter, save=save, bn=128, pdl=pdl, zdead=zdead
        )
    if (
        not scatter
        and save is None
        and 1024 < m <= 4096
        and n <= 4096
        and n % 256 == 0
        and k >= 768
        and _pair_tail_rounds(m, n, engine_tma_mid._ncl())
        < 0.9 * _mid_rounds(m, n, engine_tma_mid._ncl())
    ):
        engine_2cta._launch(0, x, w_qkv, g_q, g_k, y, int(hq), float(eps), tail=True, bn_ovr=128)
        return
    if k == 768 and (
        (
            save is not None
            and (
                (scatter and m >= 4096)
                or (not scatter and (m >= 8192 or (m == 4096 and n >= 4096)))
            )
        )
        or (not scatter and save is None and ((m >= 16384 and n >= 7168) or m >= 65536))
    ):
        return engine_tma_mid.run_qkv_norm(
            x,
            w_qkv,
            g_q,
            g_k,
            hq,
            eps,
            y,
            scatter=scatter,
            save=save,
            pdl=pdl,
            tafull=True,
            zdead=zdead,
        )
    if (
        512 <= m <= 2048
        and (scatter or save is not None or k >= 1024)
        and 2 * (n // 256) * ((m + 255) // 256) <= engine_tma_mid._ncl()
    ):
        return engine_tma_mid.run_qkv_norm(
            x, w_qkv, g_q, g_k, hq, eps, y, scatter=scatter, save=save, bn=128, pdl=pdl, zdead=zdead
        )
    if not scatter and save is None and (m == 512 or m == 1024) and k >= 2048:
        engine_tma_mid.run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, pdl=pdl)
        return
    if m == 8192 and k == 2048 and not scatter and save is None:
        engine_tma_mid.run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, grp=16, pdl=pdl)
        return
    if m == 8192 and k == 1280 and not scatter and save is None:
        engine_tma_mid.run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, grp=16, pdl=pdl)
        return
    if m >= 12288 and k == 1280 and not scatter and save is None:
        engine_tma_mid.run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, grp=16, pdl=pdl)
        return
    if m == 12288 and k == 1280 and scatter and save is None:
        return engine_tma_mid.run_qkv_norm(
            x, w_qkv, g_q, g_k, hq, eps, y, scatter=True, grp=16, pdl=pdl, zdead=zdead
        )
    if k >= 2048 and (
        (m >= 12288 and not scatter and save is None)
        or (m >= 8192 and save is not None and not scatter)
    ):
        engine_tma_mid.run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, save=save, grp=16, pdl=pdl)
        return
    if (
        (m >= 2560 and (k <= 1024 or (m >= 16384 and k >= 2048)) or m == 2560)
        and not scatter
        and save is None
    ):
        engine_tma_mid.run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, pdl=pdl)
        return
    if (
        (m in (4096, 8192, 12288) or (m == 16384 and k < 2048))
        and k > 1024
        and not scatter
        and save is None
    ):
        engine_tma_mid.run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, pdl=pdl)
        return
    if m > 2560 and k > 1024 and not (m >= 16384 and k >= 2048) and not scatter and save is None:
        engine_2cta.run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, pdl=False)
        return
    if scatter or save is not None or m >= 2560:
        bn = (
            128
            if (m <= 256 or (m == 1024 and (k <= 512 or 1024 < k <= 1536))) and not scatter
            else 256
        )
        nb = 0
        if (
            (not pdl_all or scatter or pro == 1)
            and save is not None
            and m == 1024
            and k >= 2048
            and bn == 256
        ):
            nb = 2 if (n // 256) * ((m + 255) // 256) <= 3 * engine_tma_mid._ncl() else 0
        engine_tma_mid.run_qkv_norm(
            x,
            w_qkv,
            g_q,
            g_k,
            hq,
            eps,
            y,
            scatter=scatter,
            save=save,
            bn=bn,
            pdl=pdl,
            nbuf=nb,
            zdead=zdead,
        )
        return zdead
    if 64 < m <= 128 and k >= 2048 and hq_is_hl and n % 128 == 0:
        raise BundleUnsupported(
            f"small_m_gemm_fwd: no route for unscattered qkv_norm with hq == group-0 heads, m={m} k={k} (outside the release envelope)",
            "small_m_fwd_hq_group0_unscattered",
        )
    if _narrow_pair_tiles(m, w_qkv.shape[0], k, 0):
        engine_2cta._launch(0, x, w_qkv, g_q, g_k, y, int(hq), float(eps), bn_ovr=96)
        return
    if engine_2cta.use_pair(0, m, w_qkv.shape[0], k):
        if k < 768:
            raise BundleUnsupported(
                f"small_m_gemm_fwd: no pair route for k={k} < 768 (outside the release envelope)",
                "small_m_fwd_pair_short_k",
            )
        pair_engine = engine_2cta
        pair_engine.run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, pdl=pdl)
    elif 32 < m <= 64 and k >= 2048:
        EM._launch(EM.V_QKV, x, w_qkv, None, None, g_q, g_k, y, int(hq), float(eps), rot=1)
    else:
        engine_main.run_qkv_norm(x, w_qkv, g_q, g_k, hq, eps, y, pdl=pdl)


def p2_main_tile(m, k, n, scatter, save):
    """Activation tile of the main-engine P2 route (0: another route): the narrowest of 32 (up to 128 rows) / 64 / 128 / 192 / 256 rows whose tiles fit one wave, for K <= 1280 (scatter beyond 128 rows: K <= 2048) and up to 384 rows (save or scatter beyond 128 rows)."""
    if n % 128 or m > 384 or (m > 128 and not (save or scatter)):
        return 0
    if k > 1280 and not (scatter and m > 128 and k <= 2048):
        return 0
    if scatter and save and m == 256 and n == 2048 and k in (768, 1024):
        return 32
    if m == 384 and k in (768, 1024) and n == 3584 and save and not scatter:
        return 96
    for bma in (32, 64) if m <= 128 else (64, 128, 192, 256):
        if (n // 128) * ((m + bma - 1) // bma) <= EM._sms():
            return bma
    return 0


def zeros_in_gemm(m, k, save, n=0):
    """Fold the P2 scatter zeros into the GEMM's epilogue warps (main-engine small-M routes, tma_mid past them)."""
    if n and p2_main_tile(m, k, n, True, save):
        return not (save and m == 256 and k == 2048 and n == 6144)
    return m > EM_FLAG_MAX_M and not (k == 768 and save and m >= 4096)


def run_qkv_norm(
    x,
    w_qkv,
    g_q,
    g_k,
    hq,
    eps,
    y,
    *,
    pdl=False,
    scatter=False,
    save=None,
    pdl_all=False,
    pro=0,
    zdead=False,
):
    done = _qkv_route(
        x,
        w_qkv,
        g_q,
        g_k,
        hq,
        eps,
        y,
        pdl=pdl,
        scatter=scatter,
        save=save,
        pdl_all=pdl_all,
        pro=pro,
        zdead=zdead and scatter,
    )
    if zdead and scatter and not done:
        raise BundleUnsupported(
            f"small_m_gemm_fwd: the qkv route for m={int(x.shape[0])} did not write the dead-head zeros",
            "small_m_fwd_zdead_unwritten",
        )


def run_gate_up(x, w_gu, h, *, pdl=False, save=None, pdl_all=False):
    pdl = pdl and (pdl_all or x.shape[0] <= 2048)
    m, k = x.shape
    n = w_gu.shape[0]
    if (
        pdl_all
        and k <= 1024
        and n % 256 == 0
        and (m <= 128 or (save is not None and 256 < m <= 384))
    ):
        for bma in (32,) if m <= 64 else (64,) if m <= 128 else (128, 192):
            if (n // 128) * ((m + bma - 1) // bma) <= EM._sms():
                engine_main.run_gate_up(
                    x,
                    w_gu,
                    h,
                    save=save,
                    lp=int(bool(pdl)),
                    ns=0,
                    te=int(bool(pdl)),
                    bma_ovr=bma,
                    hp=1,
                    early=8 if m <= 64 else 7 if m <= 128 and k == 768 else -1,
                )
                return
    if (
        pdl_all
        and save is not None
        and n % 256 == 0
        and m == 384
        and k > 1280
        and 8192 < n <= 16384
    ):
        g = EM._dummy_g(x)
        engine_2cta._launch(2, x, w_gu, g, g, h, 24, 1e-6, bn_ovr=192, save=save, lp=pdl)
        return
    if (
        pdl_all
        and save is not None
        and n % 256 == 0
        and n <= 10240
        and ((m == 512 and n <= 6144) or (1024 < k <= 1280 and 256 <= m <= 384))
    ):
        for bn in (64, 96, 128, 256):
            if (n // 256) * ((m + bn - 1) // bn) <= 2 * (EM._sms() // 2):
                g = EM._dummy_g(x)
                engine_2cta._launch(2, x, w_gu, g, g, h, 24, 1e-6, bn_ovr=bn, save=save, lp=pdl)
                return
    if (
        save is not None
        and n % 256 == 0
        and (m <= EM_GU_SAVE_MAX_M or (m <= 256 and (n // 128) * ((m + 127) // 128) <= EM._sms()))
    ):
        engine_main.run_gate_up(
            x,
            w_gu,
            h,
            save=save,
            lp=int(bool(pdl)),
            ns=0,
            te=int(
                bool(pdl)
                and (k == 768 or (pdl_all and k <= 1280) or (pdl_all and k == 2048 and m == 128))
            ),
            bma_ovr=96 if (m == 256 and k == 768 and n == 6144) else 0,
            early=10
            if pdl_all and bool(pdl) and k == 1280 and m == 128
            else 4
            if pdl_all and k == 2048 and m == 128
            else 6
            if pdl_all and k == 1280 and m <= 64
            else -1,
        )
        return
    if save is None and m == 2560 and k == 768:
        engine_tma_mid.run_gate_up(x, w_gu, h, pdl=pdl)
        return
    if save is None and m == 1024 and k == 768:
        engine_tma_mid.run_gate_up(x, w_gu, h, pdl=pdl)
        return
    if save is None and m == 8192 and k == 2048:
        engine_tma_mid.run_gate_up(x, w_gu, h, grp=16, pdl=pdl)
        return
    if save is not None:
        engine_tma_mid.run_gate_up(
            x, w_gu, h, save=save, nbuf=2 if (k <= 512 and m == 4096) else 0, pdl=pdl
        )
        return
    if m == 2560 and k > 1280:
        engine_tma_mid.run_gate_up(x, w_gu, h, pdl=pdl)
        return
    if 64 < m <= 128 and 768 < k <= 1280 and w_gu.shape[0] % 256 == 0:
        engine_main.run_gate_up(x, w_gu, h, pdl=pdl)
        return
    if _narrow_pair_tiles(m, w_gu.shape[0], k, 2):
        g = EM._dummy_g(x)
        engine_2cta._launch(2, x, w_gu, g, g, h, 24, 1e-6, bn_ovr=96)
        return
    if engine_2cta.use_pair(2, m, w_gu.shape[0], k):
        if k < 768:
            raise BundleUnsupported(
                f"small_m_gemm_fwd: no pair route for k={k} < 768 (outside the release envelope)",
                "small_m_fwd_pair_short_k",
            )
        pair_engine = engine_2cta
        pair_engine.run_gate_up(x, w_gu, h, pdl=pdl)
        return
    engine_main.run_gate_up(x, w_gu, h, pdl=pdl)


V_ODV_, V_DOWN_ = 1, 3
NARROW_RULES = (
    (V_DOWN_, 128, 256, 1024, 1280, 4096, 96, 4),
    (V_DOWN_, 32, 64, 512, 768, 3072, 32, 8),
    (V_DOWN_, 64, 128, 768, 1024, 4096, 32, 4),
)


def _narrow_override(variant, m, n, k):
    for v, mlo, mhi, nlo, nhi, kmin, bn, split in NARROW_RULES:
        if v == variant and mlo < m <= mhi and nlo < n <= nhi and k >= kmin:
            if bn == 96:
                cfg = engine_narrow._config96(variant, m, n, k, split)
            else:
                if bn % 8 or bn % split:
                    continue
                cfg = engine_narrow._config_tile(variant, m, n, k, bn, split)
            if ((m + bn - 1) // bn) * (n // 128) * split <= EM._sms():
                return cfg
    return None


def run_o_dv(o, dmom, w_o, w_dv, y, *, pdl=False):
    pdl = False
    m, k = o.shape
    n = w_o.shape[0]
    if m == 256 and k == 1024 and n in (768, 1024) and dmom.shape[1] == 96:
        cfg = engine_narrow._config_tile(V_ODV_, m, n, k, 32, 2, 96)
        g = engine_narrow._gain_placeholder(o.device)
        engine_narrow._launch(V_ODV_, o, w_o, dmom, w_dv, g, g, y, 0, 0.0, pdl, cfg)
        return
    if 256 < m <= 512 and n == 1024 and k == 1024 and dmom.shape[1] == 96:
        cfg = engine_narrow._config_tile(V_ODV_, m, n, k, 32, 1)
        g = engine_narrow._gain_placeholder(o.device)
        engine_narrow._launch(V_ODV_, o, w_o, dmom, w_dv, g, g, y, 0, 0.0, pdl, cfg)
        return
    if 384 < m <= 512 and n == 768 and k == 1024 and dmom.shape[1] == 96:
        cfg = engine_narrow._config_tile(V_ODV_, m, n, k, 32, 1)
        g = engine_narrow._gain_placeholder(o.device)
        engine_narrow._launch(V_ODV_, o, w_o, dmom, w_dv, g, g, y, 0, 0.0, pdl, cfg)
        return
    if 256 < m <= 384 and n == 768:
        cfg = engine_narrow._config_tile(V_ODV_, m, n, k, 32, 2)
        g = engine_narrow._gain_placeholder(o.device)
        engine_narrow._launch(V_ODV_, o, w_o, dmom, w_dv, g, g, y, 0, 0.0, pdl, cfg)
        return
    if (
        (m == 4096 and (n == 768 or (n == 1280 and k <= 1536)))
        or (m == 2560 and (n == 1280 or (n == 2048 and k <= 1536)))
        or (m == 8192 and k <= 1536 and n in (768, 1280))
    ):
        engine_odv_pair.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl, bn=192)
        return
    if m >= 2560 and n % 256 == 0:
        t = (n // 256) * ((m + 255) // 256)
        if t > 64 and not (k < 2048 and engine_odv_mid._ncl() < t <= 100):
            engine_odv_mid.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
        else:
            engine_odv_pair.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
        return
    if m >= 1024 and n >= 1280 and n % 256 == 0:
        engine_odv_pair.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)
        return
    engine_narrow.run_o_dv(o, dmom, w_o, w_dv, y, pdl=pdl)


def _dense_tile(m, n):
    pairs = engine_dense_down._max_active_clusters()
    for t in range(32, 257, 32):
        if (n // 128) * ((m + t - 1) // t) <= pairs:
            return (128, t)
    return None


def run_down(h, w_d, y, *, pdl=False):
    pdl = False
    m = h.shape[0]
    n = w_d.shape[0]
    if m == 256 and n == 1024 and h.shape[1] == 4096:
        cfg = engine_narrow._config_tile(V_DOWN_, m, n, h.shape[1], 64, 4)
        g = engine_narrow._gain_placeholder(h.device)
        engine_narrow._launch(V_DOWN_, h, w_d, None, None, g, g, y, 0, 0.0, pdl, cfg)
        return
    if m == 384 and n == 1024 and h.shape[1] == 4096:
        engine_dense_down.run_down(h, w_d, y, pdl=pdl, tile=(128, 64), cl=(2, 2))
        return
    if 256 < m <= 384 and n == 768 and h.shape[1] == 3072:
        cfg = engine_narrow._config96(V_DOWN_, m, n, h.shape[1], 4)
        g = engine_narrow._gain_placeholder(h.device)
        engine_narrow._launch(V_DOWN_, h, w_d, None, None, g, g, y, 0, 0.0, pdl, cfg)
        return
    if 256 < m <= 384 and n >= 768:
        tile = _dense_tile(m, n)
        if tile is not None:
            engine_dense_down.run_down(h, w_d, y, pdl=pdl, tile=tile)
            return
    if n == 2048 and m == 2048 and h.shape[1] == 8192:
        engine_dense_down.run_down(h, w_d, y, pdl=pdl, tile=(256, 256))
        return
    if n == 768 and 4096 <= m <= 8192:
        engine_dense_down.run_down(h, w_d, y, pdl=pdl, tile=(256, 192))
        return
    if n == 1280 and m in (8192, 16384):
        engine_dense_down.run_down(h, w_d, y, pdl=pdl, tile=(256, 224 if m == 16384 else 192))
        return
    if n == 2048 and m == 16384:
        engine_dense_down.run_down(h, w_d, y, pdl=pdl, tile=(256, 256), swizzle=2)
        return
    if (
        (n == 512 and m == 12288)
        or (n == 768 and m >= 12288)
        or (n == 1280 and (m == 2560 or m == 12288 or m >= 65536))
        or (n == 2048 and m >= 8192)
    ):
        engine_tma_mid.run_down(h, w_d, y, pdl=pdl)
        return
    if n == 1280 and m >= 4096:
        engine_dense_down.run_down(h, w_d, y, pdl=pdl, tile=(256, 160))
        return
    if n == 2048 and 2560 <= m <= 4096:
        engine_dense_down.run_down(h, w_d, y, pdl=pdl, tile=(256, 160))
        return
    if n % 128 == 0 and (m >= 1024 or (m >= 512 and n >= 768)):
        tile = _dense_tile(m, n)
        if tile is not None:
            engine_dense_down.run_down(h, w_d, y, pdl=pdl, tile=tile)
            return
    if m >= 2560 and n % 128 == 0:
        tile = (128, 256)
        if n <= 768:
            tile = (256, 256) if m <= 4096 else (256, 128)
        engine_dense_down.run_down(h, w_d, y, pdl=pdl, tile=tile)
        return
    cfg = _narrow_override(V_DOWN_, m, n, h.shape[1])
    if cfg is not None:
        g = engine_narrow._gain_placeholder(h.device)
        engine_narrow._launch(V_DOWN_, h, w_d, None, None, g, g, y, 0, 0.0, pdl, cfg)
        return
    if m >= 1024 and n >= 1280:
        engine_dense_down.run_down(h, w_d, y, pdl=pdl)
        return
    use_helper = n <= 768 or (n <= 1280 and (m <= 64 or m >= 512)) or (n > 1280 and m <= 64)
    if use_helper:
        engine_narrow.run_down(h, w_d, y, pdl=pdl)
    else:
        engine_main.run_down(h, w_d, y, pdl=pdl)
