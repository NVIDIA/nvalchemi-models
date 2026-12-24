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

"""Runners of the layer instances (F4-F7, B4-B7) and the universal ``reference`` row.

:class:`PhaseRunner` maps an instance onto the phase entry of an installed bundle (``run_qkv_norm`` / ``run_o_dv`` / ...): the
kernel fuses FUSED_EMBEDDING / E3 / P4 / P5 and the dead-head scatter and reads PLAIN A, so P2 / P3 are the split rows pre-pass
(:func:`~.glue.rows_pre`). The torch phase classes plug into the same runner (any device). :class:`ReferenceRunner` runs
:func:`~..reference.reference` (fp64) and copies into the destination tensors: the day-one implementation of every instance.
Imports only torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute.gemm.fp64 import granule_sums, reference
from nvalchemi_models.models.chi._backends.cute.gemm.spec import (
    BLK,
    NB,
    GemmSpec,
    HeadNorm,
    HeadNormBwd,
    Precision,
    ResNorm,
    ResNormBwd,
    RowStats,
)

# Split-form glue of ``gemm_core``: the P2 / P3 rows pre-pass dispatch and the torch E5 / rstd stats for rows that do not fuse them.
#
# The rows pre-pass is the fused bundles' shared row kernels (``rows_shared``) (or its torch twin): ``A = bf16 / fp32(v rstd g)`` is written to the
# split form's ``a_norm`` and the residual stream ``v_out`` / cotangent ``dt_out`` beside it, exactly the stage the layer ran
# before gemm_core. E5 granules and the ``rstd`` saves are produced here only when the caller asks (passes ``stats`` / ``rstd_*`` in
# ``outs``): a split consumer recomputes the statistic itself. Imports only torch.


def _mask(side: Mapping[str, Tensor]) -> Tensor:
    if "row_mask" in side:
        return side["row_mask"]
    return (side["sid"].reshape(-1) >= 0).to(torch.int32)


def rows_pre(rows, spec: GemmSpec, a, side, outs, pdl: bool) -> None:
    """P2 / P3 as the rows pre-pass (``rows``: the shared row entries or ``TorchRowPhases``)."""
    seg = next(s for s in spec.prologue if isinstance(s, (ResNorm, ResNormBwd)))
    mask = _mask(side)
    if isinstance(seg, ResNorm):
        if seg.residual != "x":
            raise NotImplementedError("split P2 with a residual table: not wired (reference rows)")
        if not seg.branch:  # the plain input norm of the residual stream (layer input, recompute)
            rows.run_input_norm(a["x_res"], side["g_b"], seg.eps, mask, outs["a_norm"], pdl=pdl)
            return
        rows.run_residual_norms(
            a["y_br"], a["x_res"], side["g_a"], side["g_b"], seg.eps, mask, outs["v_out"], outs["a_norm"],
            scalar=side.get("scalar") if seg.scaled else None, pdl=pdl,
        )  # fmt: skip
        if "rstd_v" in outs:
            _rstd(outs["v_out"], seg.eps, mask, outs["rstd_v"])
        if "rstd_y" in outs:
            _rstd(a["y_br"], seg.eps, mask, outs["rstd_y"])
        return
    if seg.act_pre:
        raise NotImplementedError("split P3 with act_pre: not wired (reference rows)")
    if (
        not seg.branch
    ):  # the plain input-norm backward (layer 0): dx = rms_bwd(v, g_b, dn) [+ dx_res]
        rows.run_input_norm_bwd(
            a["dn"],
            a["v"],
            side["g_b"],
            seg.eps,
            mask,
            outs["dt_out"],
            dx_res=a.get("dx_res") if seg.dx_res else None,
            pdl=pdl,
        )
        return
    rows.run_residual_norms_bwd(
        a["dn"], a.get("dx_res"), a["y_br"], a["v"], side["g_a"], side["g_b"], seg.eps, mask, outs["a_norm"], outs["dt_out"],
        scalar=side.get("scalar") if seg.scaled else None, pdl=pdl,
    )  # fmt: skip


def _rstd(x: Tensor, eps: float, mask: Tensor, out: Tensor) -> None:
    r = torch.rsqrt(x.float().pow(2).mean(-1) + eps)
    out.copy_(torch.where(mask != 0, r, torch.zeros_like(r)))


def stats_glue(spec: GemmSpec, a, side, outs) -> None:
    """E5 for a row that does not fuse it: granule partials of the stored value (only when ``stats`` is in ``outs``)."""
    e = next((h for h in spec.epilogue if isinstance(h, RowStats)), None)
    if e is None or "stats" not in outs or not spec.out:
        return
    y = outs[spec.out[0].dst]
    n = spec.p("N")
    v = y[:, :n].double()
    v = v * v if e.kind == "sumsq" else v * a[e.z].double() * side[e.g].double()
    outs["stats"].copy_(granule_sums(v).float())


__all__ = [
    "FusedPhaseRunner",
    "live_index",
    "PhaseRunner",
    "ReferenceRunner",
    "rows_pre",
    "stats_glue",
]

_BF16, _F32 = torch.bfloat16, torch.float32
_NATIVE_HOOKS = frozenset({"P4", "P5", "FUSED_EMBEDDING", "E3"})


def live_index(h: int, hl: int, device: torch.device, dh: int = BLK) -> torch.Tensor:
    """Columns of the full ``(M, W)`` operand buffer that the list-heads-only ``(M, Wl)`` GEMM output fills."""
    qd, ql, gw = h * dh, hl * dh, hl * NB
    return torch.cat(
        [
            torch.arange(0, ql),  # q, list heads
            torch.arange(qd, qd + gw + ql),  # gq + k, list heads (adjacent in both layouts)
            torch.arange(2 * qd + gw, 2 * qd + gw + ql),  # v, list heads
            torch.arange(3 * qd + gw, 3 * qd + 2 * gw),  # gk
        ]
    ).to(device)


def _takes_kw(f: Any, kw: str) -> bool:
    import inspect

    try:
        params = inspect.signature(f).parameters
    except (TypeError, ValueError):
        return False
    return kw in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class PhaseRunner:
    """One entries object (an installed bundle or a torch phase class) behind the instance names."""

    def __init__(self, entries: Any, *, native: bool = True) -> None:
        self.e = entries
        self.name = getattr(entries, "name", type(entries).__name__)
        self.STRIDED_A = bool(getattr(entries, "STRIDED_A", False))
        self.INHERENT = _NATIVE_HOOKS if native else frozenset()
        self.native = native
        self._idx: dict = {}

    def scatter_native(self) -> bool:
        return self.native and _takes_kw(getattr(self.e, "run_qkv_norm", None), "scatter")

    def prepare(self, spec: GemmSpec, rows: int, pack, device):
        """attention_qkv with the dead-head scatter on a row without it: the live-layout scratch (the column index is built on first use)."""
        if (
            spec.name == "attention_qkv"
            and spec.p("scatter")
            and spec.p("hq") != spec.p("h")
            and not self.scatter_native()
        ):
            nb = rows * spec.p("N") * (2 if spec.precision is Precision.BF16 else 4)
            return None, -(-nb // 256) * 256
        return None, 0

    def _live_idx(self, spec: GemmSpec, device: torch.device) -> torch.Tensor:
        key = (spec.p("h"), spec.p("hl"), device)
        hit = self._idx.get(key)
        if hit is None:
            hit = self._idx[key] = live_index(spec.p("h"), spec.p("hl"), device, spec.p("dh"))
        return hit

    # ------------------------------------------------------------------------------------- deferred split-K
    def defer_spec(self, plan, pdl: bool = True):
        """mlp_gate_up_backward / attention_qkv_backward on a bundle with deferrable split-K routes: ``(ns, sliced, T, cols)``, the fp32 workspace ``(ns, T, cols)``
        the row fills INSTEAD of launching its split-K reduce at ``plan.rows`` (the consumer's P3 rows sum it:
        ``DeferredDn``), or None (no reduce launch on that route / an entries object without the feature)."""
        if not self.native:
            return None
        spec, m = plan.spec, plan.rows
        if spec.name == "mlp_gate_up_backward":
            q = getattr(self.e, "gate_up_bwd_defer", None)
            ok = _takes_kw(getattr(self.e, "run_gate_up_bwd", None), "defer_ws")
            return q(m, spec.k_red, spec.p("N"), pdl=pdl) if (q is not None and ok) else None
        if spec.name == "attention_qkv_backward":
            q = getattr(self.e, "qkv_norm_bwd_defer", None)
            ok = _takes_kw(getattr(self.e, "run_qkv_norm_bwd", None), "defer_ws")
            if q is None or not ok:
                return None
            io = spec.io(m)
            return q(
                m,
                spec.k_red,
                spec.p("N"),
                spec.p("hq"),
                io["dgq"].shape[1],
                io["qk"].shape[1],
                pdl=pdl,
            )
        return None

    def deferred_dn(self, ws, spec, direct):
        """The consumer-side ``dn`` of a deferred producer (``defer_spec``'s ``spec`` over the workspace ``ws``)."""
        own = getattr(
            self.e, "deferred_dn", None
        )  # a bundle with its own spec layout (the three_term one)
        if own is not None:
            return own(ws, spec, direct)
        ns, sliced, t, _ = spec
        return self.e.DeferredDn(ws, ns, sliced, direct if t < direct.shape[0] else None)

    def takes_deferred_dn(self, spec) -> bool:
        """attention_output_backward / mlp_down_backward: the row's P3 rows accept a ``DeferredDn`` ``dn`` (the bundle's fused P3 entry)."""
        fn = FusedPhaseRunner._ENTRY.get(spec.name)
        return (
            self.native and fn is not None and hasattr(self.e, "DeferredDn") and _takes_kw(getattr(self.e, fn[0], None), "p3")
            and getattr(self, "FUSES_PROLOGUE", False)
        )  # fmt: skip

    # ----------------------------------------------------------------------------------------------- dispatch
    def run(self, plan, a, pack, side, outs, ws, pdl) -> None:
        getattr(self, "_" + plan.spec.name.lower())(plan, a, pack, side, outs, ws, bool(pdl))

    def _attention_qkv(self, plan, a, pack, side, outs, ws, pdl):
        spec = plan.spec
        hq, h = spec.p("hq"), spec.p("h")
        eps = spec.hook(HeadNorm).eps
        kw = {"save": outs["qk"]} if (spec.want_save and "qk" in outs) else {}
        xn, wq, qkv = a["a_norm"], pack.plane(0), outs["qkv"]
        if spec.p("scatter") and hq != h:
            if plan.scatter_native:
                self.e.run_qkv_norm(
                    xn, wq, side["g_q"], side["g_k"], hq, eps, qkv, pdl=pdl, scatter=True, **kw
                )
                return
            idx = self._live_idx(spec, qkv.device)
            dt = _BF16 if spec.precision is Precision.BF16 else _F32
            nb = plan.rows * spec.p("N") * (2 if dt is _BF16 else 4)
            if ws is None or ws.numel() < nb:
                raise ValueError(
                    f"attention_qkv scatter: workspace of {nb} bytes required (plan.ws_bytes)"
                )
            y_live = ws[:nb].view(dt).view(plan.rows, spec.p("N"))
            self.e.run_qkv_norm(xn, wq, side["g_q"], side["g_k"], hq, eps, y_live, pdl=pdl, **kw)
            qkv.index_copy_(1, idx, y_live)
            return
        self.e.run_qkv_norm(xn, wq, side["g_q"], side["g_k"], hq, eps, qkv, pdl=pdl, **kw)

    def _attention_output(self, plan, a, pack, side, outs, ws, pdl):
        spec = plan.spec
        hq, h = spec.p("hq"), spec.p("h")
        o = a["o"]
        if hq != h and pack.k_segments[0][1] == hq * spec.p("dh"):
            o = o[
                :, : hq * spec.p("dh")
            ]  # the live-head pack: only the list heads' columns of ``o``
        self.e.run_o_dv(o, a["dmom"], pack.planes[0][0], pack.planes[1][0], outs["y_attn"], pdl=pdl)

    def _mlp_gate_up(self, plan, a, pack, side, outs, ws, pdl):
        kw = {"save": outs["gu"]} if (plan.spec.want_save and "gu" in outs) else {}
        self.e.run_gate_up(a["a_norm"], pack.plane(0), outs["h"], pdl=pdl, **kw)

    def _mlp_down(self, plan, a, pack, side, outs, ws, pdl):
        self.e.run_down(a["h"], pack.plane(0), outs["y_mlp"], pdl=pdl)

    def _attention_qkv_backward(self, plan, a, pack, side, outs, ws, pdl):
        seg = plan.spec.prologue[0]
        if not isinstance(seg, HeadNormBwd):
            raise TypeError(
                f"attention_qkv_backward: the first prologue segment must be HeadNormBwd, got {type(seg).__name__}"
            )
        self.e.run_qkv_norm_bwd(
            a["dq"], a["dk"], a["dv"], a["dgq"], a["dgk"], a["qk"], pack.plane(0), side["g_q"], side["g_k"], seg.hq, seg.eps,
            outs["dxn"], pdl=pdl, **({"defer_ws": outs["defer_ws"]} if "defer_ws" in outs else {}),
        )  # fmt: skip

    def _attention_output_backward(self, plan, a, pack, side, outs, ws, pdl):
        spec = plan.spec
        hq, h = spec.p("hq"), spec.p("h")
        go = outs["go"]
        if hq != h and pack.k_segments[0][1] == hq * spec.p("dh"):
            go = go[:, : hq * spec.p("dh")]
        self.e.run_o_dv_bwd(
            a["a_norm"], pack.planes[0][0], pack.planes[1][0], go, outs["gd"], pdl=pdl
        )

    def _mlp_gate_up_backward(self, plan, a, pack, side, outs, ws, pdl):
        kw = {"defer_ws": outs["defer_ws"]} if "defer_ws" in outs else {}
        self.e.run_gate_up_bwd(a["dh"], a["gu"], pack.plane(0), outs["dxn2"], pdl=pdl, **kw)

    def _mlp_down_backward(self, plan, a, pack, side, outs, ws, pdl):
        self.e.run_down_bwd(a["a_norm"], pack.plane(0), outs["dh"], pdl=pdl)


class FusedPhaseRunner(PhaseRunner):
    """The layer rows (attention_qkv / mlp_gate_up / attention_output_backward / mlp_down_backward) with the P2 / P3 prologue INSIDE the runner (``FUSES_PROLOGUE``): the layer hands
       the residual sources (``x_res`` / ``y_br`` / ``dn`` / ``v`` ...) and the runner either calls the bundle's fused entry
    or, for an entries object without it (the torch phases, the default
       bundles until their twins land), COMPOSES the rows kernel (``rows``: a loader of the row-phase entries) with the plain
       GEMM entry on an ``a_norm`` carved from the front of ``ws`` (``prepare`` sizes it)."""

    FUSES_PROLOGUE = True
    _ENTRY = {
        "attention_qkv": ("run_qkv_norm", "p2"),
        "mlp_gate_up": ("run_gate_up", "p2"),
        "attention_output_backward": ("run_o_dv_bwd", "p3"),
        "mlp_down_backward": ("run_down_bwd", "p3"),
    }

    def __init__(
        self, entries: Any, *, native: bool = True, rows: Any = None, native_rows: Any = None
    ) -> None:
        super().__init__(entries, native=native)
        self._rows_loader, self._rows_obj, self._native_rows = rows, None, native_rows

    def bind_native(self, native: bool) -> None:
        """Plan time: a torch-GEMM row of a native plan keeps the rows KERNEL for the composed prologue (the layer's rows
        stay native whatever the GEMM row is); a ``native=False`` plan keeps the torch rows (the reference arm)."""
        if native and self._native_rows is not None:
            self._rows_loader, self._rows_obj = self._native_rows, None

    def _fused_entry(self, spec: GemmSpec) -> bool:
        fn = self._ENTRY.get(spec.name)
        return fn is not None and _takes_kw(getattr(self.e, fn[0], None), fn[1])

    def _rows(self) -> Any:
        if self._rows_obj is None:
            self._rows_obj = self._rows_loader()
        return self._rows_obj

    @staticmethod
    def _a_bytes(spec: GemmSpec, rows: int) -> int:
        seg = next(s for s in spec.prologue if isinstance(s, (ResNorm, ResNormBwd)))
        return -(-rows * seg.width * (2 if spec.precision is Precision.BF16 else 4) // 256) * 256

    def prepare(self, spec: GemmSpec, rows: int, pack, device):
        extras, ws = super().prepare(spec, rows, pack, device)
        if spec.name in self._ENTRY and not self._fused_entry(spec):
            if self._rows_loader is None:
                raise RuntimeError(f"{spec.name}: no fused entry and no rows loader")
            return extras, ws + self._a_bytes(spec, rows)
        return extras, ws

    def run(self, plan, a, pack, side, outs, ws, pdl) -> None:
        spec = plan.spec
        if spec.name not in self._ENTRY:
            return super().run(plan, a, pack, side, outs, ws, pdl)
        if self._fused_entry(spec):
            return getattr(self, "_fused_" + spec.name.lower())(
                plan, a, pack, side, outs, bool(pdl)
            )
        seg = next(s for s in spec.prologue if isinstance(s, (ResNorm, ResNormBwd)))
        nb = self._a_bytes(spec, plan.rows)
        if ws is None or ws.numel() < nb:
            raise ValueError(
                f"{spec.name}: workspace of {nb}+ bytes required (plan.ws_bytes), got {None if ws is None else ws.numel()}"
            )
        dt = _BF16 if spec.precision is Precision.BF16 else _F32
        a_norm = (
            ws[: plan.rows * seg.width * (2 if dt is _BF16 else 4)]
            .view(dt)
            .view(plan.rows, seg.width)
        )
        t_out = {**outs, "a_norm": a_norm}
        rows_pre(self._rows(), spec, a, side, t_out, bool(pdl))
        super().run(plan, {**a, "a_norm": a_norm}, pack, side, t_out, ws[nb:], pdl)

    def kvg_window(self, plan, device) -> int:
        """attention_qkv (unscattered, fused entry): the column ``W - WK`` from which the bundle can store the qkv output's key side ``[k | v | gk]``
        ALONE into a row-strided ``outs["kvg"]`` (C's chunk key buffer rows; ``layer_s1(kvg=)``), or 0 (no such store on this plan: the
        caller copies the columns out of the full ``qkv``)."""
        spec = plan.spec
        if (
            spec.name != "attention_qkv"
            or not self.native
            or not self._fused_entry(spec)
            or (spec.p("scatter") and spec.p("hq") != spec.p("h"))
        ):
            return 0
        ok = getattr(self.e, "qkv_window_ok", None)
        if ok is None or not _takes_kw(getattr(self.e, "run_qkv_norm", None), "y_col0"):
            return 0
        d = spec.prologue[0].width
        if not ok(plan.rows, d, spec.p("N"), device):
            return 0
        return int(spec.p("hq") * spec.p("dh") + spec.p("gw"))

    # ------------------------------------------------------------------------------------ fused entries
    def _fused_attention_qkv(self, plan, a, pack, side, outs, pdl):
        spec = plan.spec
        seg = spec.prologue[0]
        hq, h = spec.p("hq"), spec.p("h")
        mask = side["row_mask"]
        if seg.branch:
            p2 = (
                2,
                seg.eps,
                a["x_res"],
                a["y_br"],
                side["g_a"],
                side["g_b"],
                None,
                mask,
                outs["v_out"],
            )
        else:
            p2 = (1, seg.eps, a["x_res"], None, None, side["g_b"], None, mask, None)
        kw = {"save": outs["qk"]} if (spec.want_save and "qk" in outs) else {}
        scatter = bool(spec.p("scatter") and hq != h)
        if scatter and not plan.scatter_native:
            raise RuntimeError(
                "fused attention_qkv with the dead-head scatter needs a scatter-native entry"
            )
        if "kvg" in outs:  # the key side alone into C's key buffer rows (kvg_window)
            kw["y_col0"] = int(hq * spec.p("dh") + spec.p("gw"))
        y = outs["kvg"] if "kvg" in outs else outs["qkv"]
        self.e.run_qkv_norm(None, pack.plane(0), side["g_q"], side["g_k"], hq, spec.hook(HeadNorm).eps, y,
                            pdl=pdl, scatter=scatter, p2=p2, **kw)  # fmt: skip

    def chain_ok(self, plan6, plan7) -> bool:
        """mlp_gate_up + mlp_down as ONE entry (``run_mlp``: gate_up + swiglu + down, h kept on chip): a native plan on the fused mlp_gate_up entry, no ``gu`` save (training keeps the h buffer the down wgrad reads),
        and the bundle serves the shape (``mlp_ok``)."""
        s6, s7 = plan6.spec, plan7.spec
        ok = getattr(self.e, "mlp_ok", None)
        if (
            not self.native
            or ok is None
            or getattr(self.e, "run_mlp", None) is None
            or s6.want_save
            or not self._fused_entry(s6)
        ):
            return False
        return (
            bool(ok(plan6.rows, s6.prologue[0].width, s6.p("N") // 2, False))
            and s7.name == "mlp_down"
        )

    def mlp_chain(self, plan6, plan7, a, pack6, pack7, side, outs6, outs7, pdl):
        spec = plan6.spec
        seg = spec.prologue[0]
        p2 = (
            2,
            seg.eps,
            a["x_res"],
            a["y_br"],
            side["g_a"],
            side["g_b"],
            None,
            side["row_mask"],
            outs6["v_out"],
        )
        self.e.run_mlp(pack6.plane(0), pack7.plane(0), outs6["h"], outs7["y_mlp"], pdl=pdl, p2=p2)

    def _fused_mlp_gate_up(self, plan, a, pack, side, outs, pdl):
        spec = plan.spec
        seg = spec.prologue[0]
        p2 = (
            2,
            seg.eps,
            a["x_res"],
            a["y_br"],
            side["g_a"],
            side["g_b"],
            None,
            side["row_mask"],
            outs["v_out"],
        )
        kw = {"save": outs["gu"]} if (spec.want_save and "gu" in outs) else {}
        self.e.run_gate_up(None, pack.plane(0), outs["h"], pdl=pdl, p2=p2, **kw)

    @staticmethod
    def _p3(spec, a, side, outs):
        seg = spec.prologue[0]
        return (seg.eps, a["dn"], a["v"], a["y_br"], side["g_a"], side["g_b"], None,
                a.get("dx_res") if seg.dx_res else None, side["row_mask"], outs["dt_out"])  # fmt: skip

    def _fused_attention_output_backward(self, plan, a, pack, side, outs, pdl):
        spec = plan.spec
        hq, h = spec.p("hq"), spec.p("h")
        go = outs["go"]
        if hq != h and pack.k_segments[0][1] == hq * spec.p("dh"):
            go = go[:, : hq * spec.p("dh")]
        self.e.run_o_dv_bwd(
            None,
            pack.planes[0][0],
            pack.planes[1][0],
            go,
            outs["gd"],
            pdl=pdl,
            p3=self._p3(spec, a, side, outs),
        )

    def _fused_mlp_down_backward(self, plan, a, pack, side, outs, pdl):
        self.e.run_down_bwd(
            None, pack.plane(0), outs["dh"], pdl=pdl, p3=self._p3(plan.spec, a, side, outs)
        )


class ReferenceRunner:
    """The fp64 :func:`~..reference.reference` behind ANY instance (any device; slow, allocating): the universal fallback row
    and the oracle the tests compare the native rows against. Writes every output present in ``outs``."""

    name = "reference"
    FUSES_PROLOGUE = (
        True  # the whole prologue / epilogue is evaluated by ``run`` (no rows pre-pass)
    )
    INHERENT = frozenset({"P1", "P2", "P3", "P4", "P5", "E1", "FUSED_EMBEDDING", "E3", "E4", "E5"})

    def run(self, plan, a, pack, side, outs, ws, pdl) -> None:
        src = {k: v for k, v in a.items() if k != "a_norm"}
        res = reference(plan.spec, src, pack, side)
        for k, v in res.items():
            if k in outs:
                outs[k].copy_(v.to(outs[k].device))
