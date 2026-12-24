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

"""``reference``: the torch fp64 definition of every hook.

The prologue is evaluated in fp64 from the fp32 inputs and rounded to the mode's DEFINED operand (``bf16``: one RNE to bf16
of the fp32-rounded value; ``three_term`` / ``six_term``: the fp32 value, its split is exact); the product is the exact product of
the defined operands (the pack's weight values); the epilogue runs in fp64 and each output is rounded ONCE to its dtype
(``e_atom`` stays fp64). Row-stats use the 128-column granule format; rows marked padding (``sid < 0`` or ``row_mask == 0``)
are exactly ``+0.0`` in every output and write 0 to every stats granule. Runs on any device (CPU in the tests).
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute.gemm.pack import WeightPack
from nvalchemi_models.models.chi._backends.cute.gemm.spec import (
    GRANULE,
    Act,
    Bias,
    Gather,
    GemmSpec,
    HeadNorm,
    HeadNormBwd,
    Load,
    Precision,
    ResNorm,
    ResNormBwd,
    RowStats,
    Swiglu,
    SwigluBwd,
    Zero,
)

__all__ = ["granule_sums", "reference", "stats_total"]

_DT = {"f32": torch.float32, "f64": torch.float64, "bf16": torch.bfloat16, "i32": torch.int32}
F64 = torch.float64
_NORM_EPS = 1e-8  # the model's arcsinh_norm radius floor


def _dtype(spec: GemmSpec, name: str) -> torch.dtype:
    return _DT[spec.a_dtype() if name == "act" else name]


def _rms(x: Tensor, eps: float) -> Tensor:
    return torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def granule_sums(v: Tensor) -> Tensor:
    """``(M, ceil(N / 128))`` per-granule sums of a ``(M, N)`` tensor (fp64), the row-stats partial of the 128-column granule."""
    m, n = v.shape
    g = -(-n // GRANULE)
    pad = torch.zeros(m, g * GRANULE, dtype=v.dtype, device=v.device)
    pad[:, :n] = v
    return pad.view(m, g, GRANULE).sum(-1)


def stats_total(stats: Tensor, width: int) -> Tensor:
    """The consumer's reduction of a granule array: ascending-``j`` fp32 sum / ``width`` -> ``(M, 1)`` (the mean)."""
    acc = torch.zeros(stats.shape[0], dtype=torch.float32, device=stats.device)
    for j in range(stats.shape[1]):
        acc = acc + stats[:, j].float()
    return (acc / width).double().unsqueeze(1)


def _live(t: Mapping[str, Tensor], m: int, device) -> Tensor:
    if "row_mask" in t:
        return t["row_mask"].reshape(-1) != 0
    if "sid" in t:
        return t["sid"].reshape(-1) >= 0
    return torch.ones(m, dtype=torch.bool, device=device)


# ------------------------------------------------------------------------------------------------------ prologues
def _p2(seg: ResNorm, t, live, outs, want_save: bool) -> Tensor:
    m = live.shape[0]
    x = (
        t["res_table"].double()[t["sid"].reshape(-1).clamp(min=0).long()]
        if seg.residual == "table"
        else t["x_res"].double()
    )
    g_b = t["g_b"].double()
    if seg.branch:
        y = t["y_br"].double()
        if seg.stats_in and "ystats" in t:
            ms = stats_total(t["ystats"], seg.width)
            rstd_y = torch.rsqrt(ms + seg.eps)
        else:
            rstd_y = _rms(y, seg.eps)
        v = x + y * rstd_y * t["g_a"].double()
    else:
        rstd_y, v = None, x
    if seg.scaled:
        v = v * t["scalar"].double().reshape(())
    v = torch.where(live.unsqueeze(1), v, torch.zeros_like(v))
    rstd_v = _rms(v, seg.eps)
    a = v * rstd_v * g_b
    a = torch.where(live.unsqueeze(1), a, torch.zeros_like(a))
    outs["v_out"] = v.float()
    if want_save:
        outs["rstd_v"] = torch.where(
            live, rstd_v.squeeze(1), torch.zeros(m, dtype=F64, device=live.device)
        ).float()
        if rstd_y is not None:
            outs["rstd_y"] = torch.where(
                live, rstd_y.squeeze(1), torch.zeros(m, dtype=F64, device=live.device)
            ).float()
    return a


def _p3(seg: ResNormBwd, t, live, outs) -> Tensor:
    dn, v, g_b = t["dn"].double(), t["v"].double(), t["g_b"].double()
    if seg.stats_in and "dstats" in t:
        mean_dot = stats_total(t["dstats"], seg.width)
    else:
        mean_dot = (dn * v * g_b).mean(-1, keepdim=True)
    r = _rms(v, seg.eps)
    dv = r * (g_b * dn - v * r * r * mean_dot)
    if seg.dx_res:
        dv = dv + t["dx_res"].double()
    dt = dv * (t["scalar"].double().reshape(()) if seg.scaled else 1.0)
    dt = torch.where(live.unsqueeze(1), dt, torch.zeros_like(dt))
    outs["dt_out"] = dt.float()
    if seg.branch:
        y, g_a = t["y_br"].double(), t["g_a"].double()
        ry = _rms(y, seg.eps)
        c = (y * g_a * dt).mean(-1, keepdim=True)
        a = ry * (g_a * dt - y * ry * ry * c)
    else:
        a = dt
    if seg.act_pre:
        z = t["act_pre"].double()
        sg = torch.sigmoid(z)
        a = a * sg * (1 + z * (1 - sg))
    return torch.where(live.unsqueeze(1), a, torch.zeros_like(a))


def _silu_grad(z: Tensor) -> Tensor:
    s = torch.sigmoid(z)
    return s * (1 + z * (1 - s))


def _p4(seg: SwigluBwd, t) -> Tensor:
    gu = t["gu"].double()
    m, i = gu.shape[0], seg.inter
    blocks = []
    for k in range(max(seg.slots, 1)):
        sl = gu[:, k * 2 * i : (k + 1) * 2 * i].reshape(m, i // GRANULE, 2, GRANULE)
        g, u = sl[:, :, 0], sl[:, :, 1]
        if seg.slots:
            tt = (t["g_row"].double()[:, k : k + 1] * t["w_col"].double()[k : k + 1]).reshape(
                m, i // GRANULE, GRANULE
            )
        else:
            tt = t["dh"].double().reshape(m, i // GRANULE, GRANULE)
        blk = torch.stack([tt * u * _silu_grad(g), tt * F.silu(g)], 2)
        blocks.append(blk.reshape(m, 2 * i))
    return torch.cat(blocks, 1)


def _headnorm_bwd(qk: Tensor, d: Tensor, gain: Tensor, hq: int, dh: int, eps: float) -> Tensor:
    """``d (M, hq, dh)`` (the cotangent of the normed head), ``qk (M, hq, dh)`` the pre-norm value."""
    inv = _rms(qk, eps)
    wg = d * gain
    return inv * (wg - qk * (inv * inv * (wg * qk).mean(-1, keepdim=True)))


def _p5(seg: HeadNormBwd, t) -> Tensor:
    hq, dh = seg.hq, seg.dh
    qk = t["qk"].double()
    m = qk.shape[0]
    x = qk.view(m, 2, hq, dh)
    dq = _headnorm_bwd(
        x[:, 0], t["dq"].double().transpose(0, 1), t["g_q"].double(), hq, dh, seg.eps
    ).reshape(m, hq * dh)
    dk = _headnorm_bwd(
        x[:, 1], t["dk"].double().transpose(0, 1), t["g_k"].double(), hq, dh, seg.eps
    ).reshape(m, hq * dh)
    dv = t["dv"].double().transpose(0, 1).reshape(m, hq * dh)
    return torch.cat([dq, t["dgq"].double(), dk, dv, t["dgk"].double()], 1)


def _prologue(seg, t, live, outs, spec: GemmSpec) -> Tensor:
    m = live.shape[0]
    if isinstance(seg, Load):
        a = t[seg.name].double()[:, : seg.width]
        return (
            torch.where(live.unsqueeze(1), a, torch.zeros_like(a))
            if "row_mask" in t or "sid" in t
            else a
        )
    if isinstance(seg, Gather):
        idx = t[seg.idx].reshape(-1).long()
        ok = (idx >= 0) & live
        a = t[seg.table].double()[idx.clamp(min=0)]
        return torch.where(ok.unsqueeze(1), a, torch.zeros_like(a))
    if isinstance(seg, ResNorm):
        return _p2(seg, t, live, outs, spec.want_save)
    if isinstance(seg, ResNormBwd):
        return _p3(seg, t, live, outs)
    if isinstance(seg, SwigluBwd):
        return _p4(seg, t)
    if isinstance(seg, HeadNormBwd):
        return _p5(seg, t)
    if isinstance(seg, Zero):
        return torch.zeros(m, seg.width, dtype=F64, device=_first_device(t))
    raise TypeError(seg)


def _operand(a: Tensor, precision: Precision) -> Tensor:
    a32 = a.float()
    return (a32.to(torch.bfloat16) if precision is Precision.BF16 else a32).double()


# ------------------------------------------------------------------------------------------------------ epilogues
def _headnorm(acc: Tensor, e: HeadNorm, t, outs, want_save: bool) -> Tensor:
    m = acc.shape[0]
    qd, gw, dh = e.hq * e.dh, e.gw, e.dh
    out = acc.clone()
    pre = []
    for which, c0, g in ((0, 0, t["g_q"]), (1, qd + gw, t["g_k"])):
        blk = acc[:, c0 : c0 + qd].reshape(m, e.hq, dh)
        pre.append(blk.reshape(m, qd))
        out[:, c0 : c0 + qd] = (blk * _rms(blk, e.eps) * g.double()).reshape(m, qd)
    if want_save:
        outs["qk"] = torch.cat(pre, 1).float()
    return out


def reference(
    spec: GemmSpec, a: Mapping[str, Tensor], pack: WeightPack, side: Mapping[str, Tensor]
) -> dict[str, Tensor]:
    """The numerics the spec DEFINES, on any device: ``{output name: tensor}`` (outputs rounded to their dtype; fp64 ``e_atom``).

    ``a`` / ``side`` are the named tensors of :meth:`GemmSpec.io` (the split-form ``a_norm`` is not an input: the prologue is
    evaluated from its sources). Save outputs are produced iff ``spec.want_save``; E5 stats iff the spec carries the hook."""
    t = {**a, **side}
    first = next(iter(a.values()), None)
    if first is None:  # table-residual P2: the row count is the padding marker's
        first = side["sid"] if "sid" in side else side["row_mask"]
    m = int(first.shape[0]) if first.dim() else 1
    live = _live(t, m, first.device)
    outs: dict[str, Tensor] = {}
    segs = [_prologue(s, t, live, outs, spec) for s in spec.prologue]
    big = torch.cat(segs, 1)
    w = pack.values().to(first.device)
    if spec.trans_w:
        col0 = spec.p("w_col0", 0)
        acc = _operand(big, spec.precision) @ w[:, col0 : col0 + spec.p("N", w.shape[1] - col0)]
    else:
        acc = _operand(big, spec.precision) @ w.t()
    has_rows = "row_mask" in t or "sid" in t
    if has_rows:  # padding rows are exactly +0.0 through bias / SiLU / norms and every save
        acc = torch.where(live.unsqueeze(1), acc, torch.zeros_like(acc))
    for e in spec.epilogue:
        if isinstance(e, Bias):
            acc = acc + t[e.name].double()
            if has_rows:
                acc = torch.where(live.unsqueeze(1), acc, torch.zeros_like(acc))
        elif isinstance(e, HeadNorm):
            acc = _headnorm(acc, e, t, outs, spec.want_save)
        elif isinstance(e, Swiglu):
            n = acc.shape[1]
            blk = acc.reshape(acc.shape[0], n // (2 * GRANULE), 2, GRANULE)
            if spec.want_save:
                outs["gu"] = acc.to(_DT[spec.p("gu_dtype") or spec.a_dtype()])
            acc = (F.silu(blk[:, :, 0]) * blk[:, :, 1]).reshape(acc.shape[0], n // 2)
        elif isinstance(e, Act):
            if e.kind == "silu_bwd":
                acc = acc * _silu_grad(t[e.pre].double())
            else:
                if spec.want_save:
                    outs[spec.p("pre_name", "pre")] = acc.float()
                acc = F.silu(acc)
        elif isinstance(e, RowStats):
            stored = acc.float().double()
            v = stored * stored if e.kind == "sumsq" else stored * t[e.z].double() * t[e.g].double()
            v = torch.where(live.unsqueeze(1), v, torch.zeros_like(v))
            outs["stats"] = granule_sums(v).float()
    acc = (
        torch.where(live.unsqueeze(1), acc, torch.zeros_like(acc))
        if ("row_mask" in t or "sid" in t)
        else acc
    )
    for seg in spec.out:
        dst = outs.setdefault(
            seg.dst,
            torch.zeros(
                acc.shape[0], seg.dst_width, dtype=_dtype(spec, seg.dtype), device=acc.device
            ),
        )
        dst[:, seg.dst_col0 : seg.dst_col0 + seg.width] = acc[
            :, seg.src_col0 : seg.src_col0 + seg.width
        ].to(dst.dtype)
    return outs


def _first_device(t) -> torch.device:
    return next((v.device for v in t.values() if isinstance(v, torch.Tensor)), torch.device("cpu"))
