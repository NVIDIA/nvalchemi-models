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

"""``gemm_core`` spec layer: precisions, the closed hook set and :class:`GemmSpec`.

One GEMM operation, ``Y = epilogue(prologue(A) @ W^T)`` (``trans_w``: ``@ W``), is described by a frozen, hashable
:class:`GemmSpec` built from a CLOSED set of hooks:

===== ============== =========================================================================================
id class meaning
===== ============== =========================================================================================
P0 :class:`Load` plain A segment (cast / split on chip)
P1 :class:`Gather` ``table[idx]`` rows (the embedding's atom table)
P2 :class:`ResNorm` residual add + sandwich norm + next input norm (forward row phase)
P3 :class:`ResNormBwd` the backward of P2 (cotangent through the two norms and the residual)
P4 :class:`SwigluBwd` SwiGLU backward from the saved ``gu`` (dense ``dh`` or the head's rank-1 seed)
P5 :class:`HeadNormBwd` per-head q / k norm backward packed into the ``[q | gq | k | v | gk]`` cotangent
E0 :class:`OutSeg` the store map (column ranges, the split of one product, the dead-head scatter)
E1 :class:`Bias` ``acc + b``
FUSED_EMBEDDING :class:`HeadNorm` per 128-column head RMSNorm of the q / k column ranges (+ save the pre-norm ``qk``)
E3 :class:`Swiglu` ``silu(gate) * up`` on the 128-block interleave (+ save ``gu``)
E4 :class:`Act` SiLU (+ save the pre-activation) / ``acc * silu'(pre)``
E5 :class:`RowStats` per (row, 128-column granule) partial sums (``sumsq`` / ``dot``)
E7 :class:`Accumulate` RESERVED (no v3 instance, not in scope; refused at construction)
===== ============== =========================================================================================

:meth:`GemmSpec.io` resolves the named tensors of one call (``a`` activations, ``side`` constants / gains / tables,
``outs`` outputs) with dtype and shape for a row count ``M``: Imports only stdlib.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

__all__ = [
    "Accumulate",
    "Act",
    "ASeg",
    "attention_output",
    "attention_output_backward",
    "attention_qkv",
    "attention_qkv_backward",
    "Bias",
    "BLK",
    "BWD_INSTANCES",
    "CD",
    "CH",
    "embedding_node_linear",
    "embedding_node_linear_backward",
    "embedding_readout_in",
    "embedding_readout_out",
    "Epi",
    "FWD_INSTANCES",
    "Gather",
    "GemmSpec",
    "GRANULE",
    "HeadNorm",
    "HeadNormBwd",
    "INSTANCES",
    "Load",
    "mlp_down",
    "mlp_down_backward",
    "mlp_gate_up",
    "mlp_gate_up_backward",
    "NB",
    "OutSeg",
    "Precision",
    "ResNorm",
    "ResNormBwd",
    "RowStats",
    "Sig",
    "Swiglu",
    "SwigluBwd",
    "Zero",
]

BLK = 128  # gate / up interleave block, the head dimension of every norm block
NB = 64  # radial-gate basis per list head: GW = HL * NB
CH = 19  # live dir-value channels (monomials up to the cubic block)
CD = 24  # padded dir-value channels per list head (the kernels' contract)
GRANULE = 128  # the row-stats granule: output columns per partial


class Precision(Enum):
    """The three mainloop modes (constexpr of a spec: a captured graph never branches on it)."""

    BF16 = "bf16"  # default: A rounded once to bf16, one product per k16
    THREE_TERM = "three_term"  # high_precision: fp32 A split in three exact bf16 pieces against the bf16-valued weight
    SIX_TERM = (
        "six_term"  # fp32 class: three pieces x the fp32 master's three planes (six products)
    )


@dataclass(frozen=True)
class Sig:
    """One named tensor of a call: ``shape`` (ints, resolved for ``M``), ``dtype`` name, ``role`` and flags.

    ``optional``: an output (save / stats / side result) an implementation writes only when the caller passes it in ``outs``.
    ``strided``: a row-strided view is allowed (the last dim stays contiguous)."""

    shape: tuple[int, ...]
    dtype: str
    role: str = "a"  # a | side | out
    optional: bool = False
    strided: bool = False
    note: str = ""


# ------------------------------------------------------------------------------------------------------ prologues
@dataclass(frozen=True)
class Load:
    """P0: ``A[:, seg] = src[:, :width]`` (``src_width`` >= ``width``: the live prefix of a wider row-strided buffer).

    ``dtype``: ``"act"`` (the class activation dtype: bf16 for default, fp32 otherwise) or ``"f32"`` (fp32 in every class: rounded
    once to bf16 by the default prologue, split on chip by three_term / x6)."""

    name: str
    width: int
    dtype: str = "act"
    src_width: int | None = None


@dataclass(frozen=True)
class Gather:
    """P1: ``A[:, seg] = table[idx[r]]`` (0 where ``idx < 0``); ``table`` (rows, width) fp32 in ``side``, ``idx`` (M,) int32."""

    table: str
    idx: str
    width: int
    rows: int = 128


@dataclass(frozen=True)
class ResNorm:
    """P2: ``v = (x_res + y_br * rsqrt(mean(y_br^2) + eps) * g_a) * s``; ``A = v * rsqrt(mean(v^2) + eps) * g_b``.

    ``branch=False``: plain RMSNorm of ``x_res`` (the embedding's disp norm, the head's final norm, a layer-0 input norm).
    ``residual="table"``: ``x_res`` is ``res_table[sid]`` (layer 0's per-sample terms). ``stats_in``: ``ystats`` (M, w/128)
    from the producer's E5 replaces the recompute of ``mean(y_br^2)`` (an accelerator, never a dependency). Side results:
    ``v_out`` (the residual stream), ``rstd_v`` / ``rstd_y`` (saves). Rows with a padding marker: ``v = A = 0``."""

    width: int
    branch: bool = True
    residual: str = "x"  # "x" | "table"
    stats_in: bool = False
    scaled: bool = False
    eps: float = 1e-6


@dataclass(frozen=True)
class ResNormBwd:
    """P3: ``dv = [dx_res +] rstd_v (g_b dn - v rstd_v^2 mean(dn v g_b))``, ``dt = s dv``; with a branch
    ``A = rstd_y (g_a dt - y_br rstd_y^2 mean(y_br g_a dt))`` else ``A = dt``; ``A *= silu'(act_pre)`` when ``act_pre``.

    ``dt_out`` (the residual cotangent handed upstream) is a side result. ``stats_in``: ``dstats`` (M, w/128) kind ``dot``."""

    width: int
    dx_res: bool = False
    branch: bool = True
    act_pre: bool = False
    stats_in: bool = False
    scaled: bool = False
    eps: float = 1e-6


@dataclass(frozen=True)
class SwigluBwd:
    """P4: from the saved ``gu`` (M, 2I) (gate / up in 128-blocks) and ``dh`` (M, I): ``A[:, 256j + c] = t u silu'(g)``,
    ``A[:, 256j + 128 + c] = t silu(g)``. ``slots > 0``: the head's rank-1 seed, ``t = g_row[r, k] * w_col[k, c]`` per slot ``k``
    (``A`` is ``slots * 2I`` wide)."""

    inter: int
    slots: int = 0


@dataclass(frozen=True)
class HeadNormBwd:
    """P5: the packed ``[q | gq | k | v | gk]`` cotangent from ``dq, dk, dv`` (hq, M, 128), ``dgq, dgk`` (M, GW) and the saved
    pre-norm ``qk`` (M, 2 hq 128): per 128-block ``inv (dy g - x inv^2 mean(dy g x))`` on q / k, pass-through elsewhere."""

    hq: int
    gw: int
    dh: int = BLK
    eps: float = 1e-6


@dataclass(frozen=True)
class Zero:
    """A zero K segment (padding to the pack's K multiple)."""

    width: int


ASeg = Load | Gather | ResNorm | ResNormBwd | SwigluBwd | HeadNormBwd | Zero


# ------------------------------------------------------------------------------------------------------ epilogues
@dataclass(frozen=True)
class Bias:
    """E1: ``acc + b``; ``b`` (N,) fp32 in ``side['bias']`` (per group for ``G > 1``)."""

    name: str = "bias"


@dataclass(frozen=True)
class HeadNorm:
    """FUSED_EMBEDDING: per 128-column RMSNorm (gains ``g_q`` / ``g_k``) of the q columns ``[0, hq 128)`` and k columns
    ``[hq 128 + gw, 2 hq 128 + gw)`` of the accumulator; other columns pass. Saves the PRE-norm ``qk`` (M, 2 hq 128)."""

    hq: int
    gw: int
    dh: int = BLK
    eps: float = 1e-6


@dataclass(frozen=True)
class Swiglu:
    """E3: ``h[:, 128 j + c] = silu(acc[:, 256 j + c]) * acc[:, 256 j + 128 + c]`` (width N / 2); saves ``gu`` = ``acc``."""


@dataclass(frozen=True)
class Act:
    """E4: ``silu`` (optionally saving the pre-activation) or ``silu_bwd`` (``acc * silu'(pre)``, ``pre`` (M, N) fp32 in ``a``)."""

    kind: str = "silu"  # "silu" | "silu_bwd"
    pre: str = "pre"


@dataclass(frozen=True)
class RowStats:
    """E5: per (row, 128-column granule) fp32 partial of the stored value: ``sumsq`` = sum y^2, ``dot`` = sum y z g
    (``z`` (M, N) in ``a``, ``g`` (N,) in ``side``). Output ``stats`` (M, ceil(N / 128)); padding rows write 0."""

    kind: str = "sumsq"
    z: str = "z"
    g: str = "g"


@dataclass(frozen=True)
class Accumulate:
    """E7: ``Y = Y + acc``. RESERVED: no v3 instance; a spec carrying it is refused."""


Epi = Bias | HeadNorm | Swiglu | Act | RowStats | Accumulate


@dataclass(frozen=True)
class OutSeg:
    """E0: output columns ``[src_col0, src_col0 + width)`` of the (post-hook) accumulator -> columns ``[dst_col0, ...)`` of the
    row-strided destination ``dst`` of ``dst_width`` columns. ``dtype``: ``"act"`` | ``"f32"`` | ``"f64"``. Columns outside every
    segment of a destination are untouched (the dead-head scatter relies on it)."""

    dst: str
    src_col0: int
    dst_col0: int
    width: int
    dst_width: int
    dtype: str = "f32"


# ------------------------------------------------------------------------------------------------------- the spec
def _act_dtype(precision: Precision) -> str:
    return "bf16" if precision is Precision.BF16 else "f32"


@dataclass(frozen=True)
class GemmSpec:
    """One GEMM instance (hashable; the plan cache key together with ``M`` and the pack).

    Attributes:
        name: The instance id (``embedding_readout_in`` .. ``mlp_down``, ``embedding_node_linear_backward`` .. ``mlp_down_backward``).
        precision: The mainloop mode.
        trans_w: ``Y = prologue(A) @ W`` (the activation gradient; the reduction runs over the pack's N).
        prologue: One :data:`ASeg` per K segment, in K order.
        epilogue: Ordered hooks; fixed order bias -> {headnorm | swiglu | act} -> rowstats.
        out: The store map (E0).
        want_save: A grad step: the save outputs of the hooks are written (``qk``, ``gu``, ``h_pre``, ...).
        params: Shape facts of the instance as ``(key, value)`` pairs (``D``, ``I``, ``hq`` ...; hashable).
    """

    name: str
    precision: Precision
    trans_w: bool
    prologue: tuple[ASeg, ...]
    epilogue: tuple[Epi, ...]
    out: tuple[OutSeg, ...]
    want_save: bool = False
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if any(isinstance(e, Accumulate) for e in self.epilogue):
            raise NotImplementedError(
                "E7 `accumulate` is reserved: no Chi model instance, not in scope"
            )

    # ------------------------------------------------------------------------------------------ lookups
    def p(self, key: str, default: Any = None) -> Any:
        return dict(self.params).get(key, default)

    def has(self, hook: type) -> bool:
        return any(isinstance(h, hook) for h in (*self.prologue, *self.epilogue))

    def hook(self, hook: type) -> Any:
        return next((h for h in (*self.prologue, *self.epilogue) if isinstance(h, hook)), None)

    @property
    def hooks(self) -> tuple[str, ...]:
        """Ids of the optional hooks the spec uses (``P1`` .. ``P5``, ``E1`` .. ``E5``), sorted."""
        ids = {Gather: "P1", ResNorm: "P2", ResNormBwd: "P3", SwigluBwd: "P4", HeadNormBwd: "P5", Bias: "E1", HeadNorm: "FUSED_EMBEDDING",
               Swiglu: "E3", Act: "E4", RowStats: "E5"}  # fmt: skip
        return tuple(
            sorted({ids[type(h)] for h in (*self.prologue, *self.epilogue) if type(h) in ids})
        )

    @property
    def k_red(self) -> int:
        """The reduction length of the product (sum of the K segments; with ``trans_w`` the pack's N)."""
        return sum(_seg_width(s) for s in self.prologue)

    def a_dtype(self) -> str:
        return _act_dtype(self.precision)

    # ------------------------------------------------------------------------------------------------ io
    def io(self, rows: int) -> dict[str, Sig]:
        """Every named tensor of a call at ``rows`` = M: ``{name: Sig}`` over ``a`` / ``side`` / ``outs`` (role in the Sig)."""
        return _io(self, int(rows))


def _seg_width(s: ASeg) -> int:
    if isinstance(s, SwigluBwd):
        return 2 * s.inter * max(s.slots, 1)
    if isinstance(s, HeadNormBwd):
        return 3 * s.hq * s.dh + 2 * s.gw
    return s.width


def _resolve(dtype: str, spec: GemmSpec) -> str:
    return spec.a_dtype() if dtype == "act" else dtype


def _io(spec: GemmSpec, m: int) -> dict[str, Sig]:
    out: dict[str, Sig] = {}
    ad = spec.a_dtype()

    def put(name: str, sig: Sig) -> None:
        out[name] = sig

    for seg in spec.prologue:
        if isinstance(seg, Load):
            put(
                seg.name,
                Sig((m, seg.src_width or seg.width), _resolve(seg.dtype, spec), "a", strided=True),
            )
        elif isinstance(seg, Gather):
            put(seg.table, Sig((seg.rows, seg.width), "f32", "side"))
            put(seg.idx, Sig((m,), "i32", "a"))
        elif isinstance(seg, ResNorm):
            w = seg.width
            if seg.residual == "table":
                put("res_table", Sig((spec.p("samples", 1), w), "f32", "side"))
            else:
                put("x_res", Sig((m, w), "f32", "a"))
            if seg.branch:
                put("y_br", Sig((m, w), "f32", "a"))
                put("g_a", Sig((w,), "f32", "side"))
            if seg.stats_in:
                put("ystats", Sig((m, -(-w // GRANULE)), "f32", "a", optional=True))
            put("g_b", Sig((w,), "f32", "side"))
            if seg.scaled:
                put("scalar", Sig((1,), "f32", "side"))
            put(
                "v_out",
                Sig((m, w), "f32", "out", note="the residual stream; must not alias x_res / y_br"),
            )
            if spec.want_save:
                put("rstd_v", Sig((m,), "f32", "out", optional=True))
                if seg.branch:
                    put("rstd_y", Sig((m,), "f32", "out", optional=True))
            put(
                "a_norm",
                Sig(
                    (m, w),
                    ad,
                    "out",
                    optional=True,
                    note="the split form's normed A (caller buffer or workspace)",
                ),
            )
        elif isinstance(seg, ResNormBwd):
            w = seg.width
            put("dn", Sig((m, w), "f32", "a"))
            put("v", Sig((m, w), "f32", "a"))
            put("g_b", Sig((w,), "f32", "side"))
            if seg.dx_res:
                put("dx_res", Sig((m, w), "f32", "a"))
            if seg.branch:
                put("y_br", Sig((m, w), "f32", "a"))
                put("g_a", Sig((w,), "f32", "side"))
            if seg.act_pre:
                put("act_pre", Sig((m, w), "f32", "a"))
            if seg.stats_in:
                put("dstats", Sig((m, -(-w // GRANULE)), "f32", "a", optional=True))
            if seg.scaled:
                put("scalar", Sig((1,), "f32", "side"))
            put("dt_out", Sig((m, w), "f32", "out"))
            put(
                "a_norm",
                Sig(
                    (m, w),
                    ad,
                    "out",
                    optional=True,
                    note="the split form's A (caller buffer or workspace)",
                ),
            )
        elif isinstance(seg, SwigluBwd):
            put(
                "gu",
                Sig(
                    (m, 2 * seg.inter * max(seg.slots, 1)),
                    ad if spec.p("gu_dtype") is None else spec.p("gu_dtype"),
                    "a",
                ),
            )
            if seg.slots:
                put("g_row", Sig((m, seg.slots), "f32", "a"))
                put("w_col", Sig((seg.slots, seg.inter), "f32", "side"))
            else:
                put("dh", Sig((m, seg.inter), ad, "a"))
        elif isinstance(seg, HeadNormBwd):
            for n in ("dq", "dk", "dv"):
                put(n, Sig((seg.hq, m, seg.dh), ad, "a"))
            put("dgq", Sig((m, seg.gw), "f32", "a"))
            put("dgk", Sig((m, seg.gw), "f32", "a"))
            put("qk", Sig((m, 2 * seg.hq * seg.dh), "f32", "a"))
            put("g_q", Sig((seg.dh,), "f32", "side"))
            put("g_k", Sig((seg.dh,), "f32", "side"))
    for e in spec.epilogue:
        if isinstance(e, Bias):
            put(e.name, Sig((spec.p("bias_n", spec.p("N", 0)),), "f32", "side"))
        elif isinstance(e, HeadNorm):
            put("g_q", Sig((e.dh,), "f32", "side"))
            put("g_k", Sig((e.dh,), "f32", "side"))
            put(
                "qk",
                Sig(
                    (m, 2 * e.hq * e.dh),
                    "f32",
                    "out",
                    optional=True,
                    note="save: the PRE-norm q / k accumulator",
                ),
            )
        elif isinstance(e, Swiglu):
            put("gu", Sig((m, spec.p("N", 0)), ad if spec.p("gu_dtype") is None else spec.p("gu_dtype"), "out", optional=True,
                          note="save: the whole accumulator"))  # fmt: skip
        elif isinstance(e, Act):
            if e.kind == "silu_bwd":
                put(e.pre, Sig((m, spec.p("N", 0)), "f32", "a"))
            else:
                put(
                    spec.p("pre_name", "pre"),
                    Sig(
                        (m, spec.p("N", 0)),
                        "f32",
                        "out",
                        optional=True,
                        note="save: the pre-activation",
                    ),
                )
        elif isinstance(e, RowStats):
            n = spec.p("N", 0)
            put(
                "stats",
                Sig(
                    (m, -(-n // GRANULE)),
                    "f32",
                    "out",
                    optional=True,
                    note=f"E5 {e.kind}, 128-column granules",
                ),
            )
            if e.kind == "dot":
                put(e.z, Sig((m, n), "f32", "a"))
                put(e.g, Sig((n,), "f32", "side"))
    for seg in spec.out:
        dt = _resolve(seg.dtype, spec)
        if seg.dst not in out:
            put(seg.dst, Sig((m, seg.dst_width), dt, "out", strided=True))
    if any(isinstance(s, (ResNorm, ResNormBwd)) for s in spec.prologue):
        pass
    if "sid" not in out and "row_mask" not in out:
        put(
            spec.p("row_key", "sid"),
            Sig(
                (m,),
                "i32",
                "side",
                note="padding marker: sid < 0 (or row_mask == 0): the row is exact +0.0",
            ),
        )
    return out


# The 12 ``gemm_core`` instances as :class:`GemmSpec` constructors.
#
# ``embedding_readout_in`` .. ``mlp_down`` forward, ``embedding_node_linear_backward`` .. ``mlp_down_backward`` backward (the head runs as
# postlayer_mid's whole-head kernel, the embedding backward through fused_embedding_embed_bwd / col_segsum / the moments backward).
# Constructors take plain ints (no model type). ``stats=False`` drops the E5 producer where the consumer is the split row
# pre-pass (it recomputes the statistic itself: the stats input of a consumer is an accelerator, never a dependency).
# ``row_key`` is the padding marker input: ``"row_mask"`` (the layer's ``amask``, nonzero = live) or ``"sid"`` (``sid < 0`` = pad).
# Imports only stdlib.


def _params(**kw) -> tuple:
    return tuple(sorted(kw.items()))


def _stats(stats: bool, kind: str = "sumsq", **kw) -> tuple:
    return (RowStats(kind, **kw),) if stats else ()


# ------------------------------------------------------------------------------------------------ embedding (x6)
def embedding_readout_in(feat: int = 1024, n: int = 1024, *, want_save: bool = False) -> GemmSpec:
    """E2a readout ``post.0``: ``hsil = silu(feat W^T + b)``; save ``h_pre``."""
    return GemmSpec("embedding_readout_in", Precision.SIX_TERM, False, (Load("feat", feat, "f32"),), (Bias(), Act("silu")),
                    (OutSeg("hsil", 0, 0, n, n, "f32"),), want_save, _params(N=n, bias_n=n, pre_name="h_pre"))  # fmt: skip


def embedding_readout_out(
    k: int = 1024, d: int = 512, *, want_save: bool = False, stats: bool = True
) -> GemmSpec:
    """E2b ``post.2``: ``p2 = silu(hsil W^T)`` (+ sumsq granules); save ``p2_pre``."""
    return GemmSpec("embedding_readout_out", Precision.SIX_TERM, False, (Load("hsil", k, "f32"),), (Act("silu"), *_stats(stats)),
                    (OutSeg("p2", 0, 0, d, d, "f32"),), want_save, _params(N=d, pre_name="p2_pre"))  # fmt: skip


def embedding_node_linear(
    d: int = 512,
    *,
    want_save: bool = False,
    stats: bool = True,
    atoms: int = 128,
    eps: float = 1e-6,
) -> GemmSpec:
    """E2c node linear: A = ``[an[z] | rms(p2) g_disp]`` (P1 | P2 without residual), ``node = silu(A W^T)`` (+ sumsq); save ``node_pre``."""
    return GemmSpec("embedding_node_linear", Precision.SIX_TERM, False, (Gather("an_table", "z", d, atoms), ResNorm(d, branch=False, eps=eps)),
                    (Act("silu"), *_stats(stats)), (OutSeg("node", 0, 0, d, d, "f32"),), want_save,
                    _params(N=d, d=d, pre_name="node_pre"))  # fmt: skip


# ------------------------------------------------------------------------------------------------------- layer
def _live(hq: int, hl: int, h: int, gw: int, dh: int = BLK) -> tuple[OutSeg, ...]:
    """E0 map of the dead-head scatter: the live-heads qkv layout ``(M, Wl)`` into the full ``(M, W)`` operand buffer."""
    w = 3 * h * dh + 2 * gw
    ql, qd = hl * dh, h * dh
    return (
        OutSeg("qkv", 0, 0, ql, w, "act"),  # q, list heads
        OutSeg("qkv", ql, qd, gw + ql, w, "act"),  # gq + k (adjacent in both layouts)
        OutSeg("qkv", ql + gw + ql, 2 * qd + gw, ql, w, "act"),  # v
        OutSeg("qkv", ql + gw + ql + ql, 3 * qd + gw, gw, w, "act"),  # gk
    )


def attention_qkv(
    precision: Precision, d: int, h: int, hl: int, hq: int | None = None, *, scatter: bool = False,
    residual: str = "x", branch: bool = True, want_save: bool = False, eps: float = 1e-6, dh: int = BLK,
) -> GemmSpec:  # fmt: skip
    """S1 qkv: ``P2 -> GEMM -> FUSED_EMBEDDING headnorm -> E0`` (``scatter``: the dead-head scatter into the full-head layout)."""
    hq = h if hq is None else hq
    gw = hl * NB
    wl = 3 * hq * dh + 2 * gw
    w = 3 * h * dh + 2 * gw
    out = (
        _live(hq, hl, h, gw, dh) if (scatter and hq != h) else (OutSeg("qkv", 0, 0, wl, wl, "act"),)
    )
    return GemmSpec("attention_qkv", precision, False, (ResNorm(d, branch, residual, eps=eps),), (HeadNorm(hq, gw, dh, eps),), out,
                    want_save, _params(N=wl, hq=hq, h=h, hl=hl, gw=gw, d=d, dh=dh, W=w, row_key="row_mask", scatter=scatter))  # fmt: skip


def attention_output(
    precision: Precision,
    d: int,
    h: int,
    hl: int,
    hq: int | None = None,
    *,
    stats: bool = True,
    dh: int = BLK,
) -> GemmSpec:
    """S3a o_dv: ``[o[:, :hq 128] | dmom] @ [W_o | W_dv]^T`` (+ sumsq granules)."""
    hq = h if hq is None else hq
    return GemmSpec("attention_output", precision, False, (Load("o", hq * dh, "act", h * dh), Load("dmom", hl * CD, "f32")),
                    _stats(stats), (OutSeg("y_attn", 0, 0, d, d, "f32"),), False,
                    _params(N=d, d=d, hq=hq, h=h, hl=hl, dh=dh, row_key="row_mask"))  # fmt: skip


def mlp_gate_up(
    precision: Precision, d: int, i: int, *, want_save: bool = False, eps: float = 1e-6
) -> GemmSpec:
    """S3b.1 gate_up: ``P2 -> GEMM -> E3 swiglu`` (save ``gu``)."""
    return GemmSpec("mlp_gate_up", precision, False, (ResNorm(d, True, eps=eps),), (Swiglu(),), (OutSeg("h", 0, 0, i, i, "act"),),
                    want_save, _params(N=2 * i, d=d, i=i, row_key="row_mask"))  # fmt: skip


def mlp_down(precision: Precision, d: int, i: int, *, stats: bool = True) -> GemmSpec:
    """S3b.2 down: ``y_mlp = h W^T`` (+ sumsq granules)."""
    return GemmSpec("mlp_down", precision, False, (Load("h", i, "act"),), _stats(stats), (OutSeg("y_mlp", 0, 0, d, d, "f32"),),
                    False, _params(N=d, d=d, i=i, row_key="row_mask"))  # fmt: skip


# --------------------------------------------------------------------------------------------------- backward
def mlp_down_backward(
    precision: Precision, d: int, i: int, *, dx_res: bool = True, eps: float = 1e-6
) -> GemmSpec:
    """down_bwd: ``P3 (dn, v, branch y_mlp) -> trans_w GEMM`` -> ``dh``."""
    return GemmSpec("mlp_down_backward", precision, True, (ResNormBwd(d, dx_res, True, eps=eps),), (), (OutSeg("dh", 0, 0, i, i, "act"),), False,
                    _params(N=i, d=d, i=i, row_key="row_mask"))  # fmt: skip


def mlp_gate_up_backward(precision: Precision, d: int, i: int, *, stats: bool = True) -> GemmSpec:
    """gate_up_bwd: ``P4 (dh, gu) -> trans_w GEMM -> E5 dot`` -> ``dxn2``."""
    return GemmSpec("mlp_gate_up_backward", precision, True, (SwigluBwd(i),), _stats(stats, "dot"), (OutSeg("dxn2", 0, 0, d, d, "f32"),), False,
                    _params(N=d, d=d, i=i, row_key="row_mask"))  # fmt: skip


def attention_output_backward(
    precision: Precision,
    d: int,
    h: int,
    hl: int,
    hq: int | None = None,
    *,
    eps: float = 1e-6,
    dh: int = BLK,
) -> GemmSpec:
    """o_dv_bwd: ``P3 (branch y_attn) -> trans_w GEMM`` -> ``go`` (live columns of the row-strided buffer) + ``gd``."""
    hq = h if hq is None else hq
    return GemmSpec("attention_output_backward", precision, True, (ResNormBwd(d, True, True, eps=eps),), (),
                    (OutSeg("go", 0, 0, hq * dh, h * dh, "act"), OutSeg("gd", hq * dh, 0, hl * CD, hl * CD, "f32")), False,
                    _params(N=hq * dh + hl * CD, d=d, h=h, hl=hl, hq=hq, dh=dh, row_key="row_mask"))  # fmt: skip


def attention_qkv_backward(
    precision: Precision,
    d: int,
    h: int,
    hl: int,
    hq: int | None = None,
    *,
    stats: bool = True,
    eps: float = 1e-6,
    dh: int = BLK,
) -> GemmSpec:
    """qkv_bwd: ``P5 -> trans_w GEMM -> E5 dot`` -> ``dxn``."""
    hq = h if hq is None else hq
    return GemmSpec("attention_qkv_backward", precision, True, (HeadNormBwd(hq, hl * NB, dh, eps),), _stats(stats, "dot"), (OutSeg("dxn", 0, 0, d, d, "f32"),),
                    False, _params(N=d, d=d, hq=hq, h=h, hl=hl, gw=hl * NB, dh=dh, row_key="row_mask"))  # fmt: skip


def embedding_node_linear_backward(
    d: int = 512,
    *,
    stats: bool = True,
    branch: bool = True,
    act_pre: bool = True,
    dx_res: bool = True,
) -> GemmSpec:
    """E2c' node: ``P3 (dn, v = x0, branch nd, act_pre = node_pre)`` -> ``trans_w`` (the ``dn`` half of ``W_node``) -> E5 dot."""
    return GemmSpec("embedding_node_linear_backward", Precision.SIX_TERM, True, (ResNormBwd(d, dx_res, branch, act_pre),), _stats(stats, "dot"),
                    (OutSeg("d_dn", 0, 0, d, d, "f32"),), False, _params(N=d, d=d, w_col0=d))  # fmt: skip


INSTANCES = {
    f.__name__: f
    for f in (
        embedding_readout_in,
        embedding_readout_out,
        embedding_node_linear,
        attention_qkv,
        attention_output,
        mlp_gate_up,
        mlp_down,
        embedding_node_linear_backward,
        attention_qkv_backward,
        attention_output_backward,
        mlp_gate_up_backward,
        mlp_down_backward,
    )
}
FWD_INSTANCES = tuple(n for n in INSTANCES if not n.endswith("_backward"))
BWD_INSTANCES = tuple(n for n in INSTANCES if n.endswith("_backward"))
