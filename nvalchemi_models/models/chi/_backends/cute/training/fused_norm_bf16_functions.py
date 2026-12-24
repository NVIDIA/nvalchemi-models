# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused twice-differentiable RMSNorm of the bf16-backbone policy: ``y = RNE16(RNE16(x) rstd RNE16(g))``.

``RNE16`` is round-to-nearest-even to bf16, ``rstd = (mean(RNE16(x)^2) + eps)^-1/2`` in fp32. Forward, force-leg backward, outer backward
and double backward are entries 1-4 of one kernel op per kind, on the destination-passing contract of :mod:`fused_norm_functions`,

    run(x, g, dy, dyo, ddx, ddg, rstd_in, gen_code, eps, entry, has_ddg, y, rstd, dx, dxo, dgo, d_dy, dx2, dg2)

Two kinds, one op each:

* ``hidden`` (op ``rmsnorm_hidden``): ``x (M, D)`` fp32 contiguous (rounded to bf16 on load), ``g (D,)`` fp32; ``y`` bf16, ``dy`` bf16,
  ``ddx`` fp32, ``d_dy`` bf16.
* ``query_key`` (op ``rmsnorm_query_key``): ``x (M, H, DH)`` bf16 read through the strides of the fused projection's output, ONE fp32
  gain ``g (DH,)``; ``y``, ``dy``, ``ddx`` and ``d_dy`` bf16.

Rounding points: ``dx`` (entry 2) is RNE16 of the fp32 closed form held in an fp32 container; ``dxo``, ``dgo``, ``dx2`` and ``dg2``
(entries 3 and 4) leave the kernels as unrounded fp32 pieces. The pieces of ``x`` (and of ``g``) from different backward paths meet in one
fp32 accumulation, and :class:`_GradRound` rounds that sum once: an identity in front of the inputs whose backward is RNE16 of the
accumulated gradient.

Wiring: :class:`_FusedRMSNormBwdFn` forward is entry 2 (``dx`` only) when the gain's gradient is not wanted by the running backward, entry 3
(``dx`` and ``dg``) when it is; its backward is entry 4. A cotangent on the gain gradient (``has_ddg = 1``) raises
:class:`FusedNormShapeError`, as does any call outside the layout tables below; there is no torch path behind a fused call. Stream order,
the runtime registry, row chunking and the opaque launchers are those of :mod:`fused_norm_functions`; the runtime keys here use the kinds
``hidden_bf16`` / ``query_key_bf16`` so they never share a stream order with the fp32 kinds. Both Functions are in the ``setup_context``
form and registered with Dynamo, so the compiled force backward traces them.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from nvalchemi_models.models.chi._backends.cute.training.fused_norm_functions import (
    EPS,
    MAX_ROWS,
    FusedNormShapeError,
    NormRuntime,
    _engine_will_execute,
    _runtime,
    register_runtime,
)
from nvalchemi_models.models.chi._common.opaque import OpaqueKernel, allow_in_graph, misaligned
from nvalchemi_models.models.chi._kernels._operations import kernel

__all__ = [
    "BF16_KIND_OPS",
    "EPS",
    "FusedNormShapeError",
    "NormRuntime",
    "fused_rmsnorm_bf16",
    "register_runtime",
    "validate_hidden_layout_bf16",
    "validate_query_key_layout_bf16",
]

BF16_KIND_OPS = {"hidden": "rmsnorm_hidden", "query_key": "rmsnorm_query_key"}
_RT_KIND = {"hidden": "hidden_bf16", "query_key": "query_key_bf16"}  # NormRuntime stream-order keys
_ENTRY_OUTS = {1: ("y", "rstd"), 2: ("dx",), 3: ("dxo", "dgo"), 4: ("d_dy", "dx2", "dg2")}
_HIDDEN_MAX_D_SM100 = (
    2048  # entries 3 and 4 of the sm100 op keep the gain accumulators in shared memory up to this D
)
_HIDDEN_MAX_D = 4096
_F32 = torch.float32
_BF16 = torch.bfloat16


# ------------------------------------------------------------------------------------------------ layout checks
def validate_hidden_layout_bf16(x: Tensor, g: Tensor) -> str | None:
    """``None`` when ``x (M, D)`` / ``g (D,)`` are inside the hidden op's table, else the reason.

    Both fp32, ``x`` contiguous, ``g`` contiguous ``(D,)``, 16-byte aligned bases, ``D`` a multiple of 128 in [128, 4096]; on sm100 (compute
    capability >= 10) the backward entries cap ``D`` at 2048, so the table there is [128, 2048]."""
    if x.dim() != 2:
        return f"hidden x must be (M, D), got {tuple(x.shape)}"
    d = int(x.shape[1])
    if x.dtype != _F32 or g.dtype != _F32:
        return f"hidden kind takes fp32 x / g (x {x.dtype}, g {g.dtype})"
    if d % 128 or not 128 <= d <= _HIDDEN_MAX_D:
        return f"hidden D {d} outside the table (a multiple of 128 in [128, {_HIDDEN_MAX_D}])"
    if (
        d > _HIDDEN_MAX_D_SM100
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device)[0] >= 10
    ):
        return f"hidden D {d} above the sm100 table's {_HIDDEN_MAX_D_SM100}"
    if not x.is_contiguous():
        return "hidden x must be contiguous"
    if tuple(g.shape) != (d,) or not g.is_contiguous():
        return f"gain must be contiguous ({d},), got {tuple(g.shape)}"
    if misaligned(x) or misaligned(g):
        return "hidden x / g base not 16-byte aligned"
    return None


def validate_query_key_layout_bf16(x: Tensor, g: Tensor | None = None) -> str | None:
    """``None`` when ``x (M, H, DH)`` (the bf16 fused-projection view) is inside the query / key op's table, else the reason.

    bf16, unit inner stride, ``H`` in [1, 64], ``DH`` in {64, 128}, row / head strides multiples of 4 elements, head stride >= ``DH``, row
    stride >= ``(H - 1)`` head strides + ``DH``, a 16-byte aligned base; ``g`` (optional) a contiguous fp32 ``(DH,)``."""
    if x.dim() != 3:
        return f"query_key x must be (M, H, DH), got {tuple(x.shape)}"
    m, h, dh = (int(v) for v in x.shape)
    rs, hs, us = (int(v) for v in x.stride())
    if x.dtype != _BF16:
        return f"query_key x must be bf16, got {x.dtype}"
    if dh not in (64, 128):
        return f"query_key DH {dh} not in (64, 128)"
    if not 1 <= h <= 64:
        return f"query_key H {h} outside [1, 64]"
    if us != 1 and dh > 1:
        return f"query_key x inner stride must be 1, got {us}"
    if hs % 4 or (m > 1 and rs % 4):
        return f"query_key strides (RS {rs}, HS {hs}) must be multiples of 4 elements"
    if h > 1 and hs < dh:
        return f"query_key head stride HS {hs} < DH {dh}"
    if m > 1 and rs < (h - 1) * hs + dh:
        return f"query_key row stride RS {rs} < (H - 1) HS + DH = {(h - 1) * hs + dh}"
    if misaligned(x):
        return "query_key x base not 16-byte aligned"
    if g is not None and (g.dtype != _F32 or tuple(g.shape) != (dh,) or not g.is_contiguous()):
        return f"query_key gain must be contiguous fp32 ({dh},), got {tuple(g.shape)} {g.dtype}"
    return None


# ------------------------------------------------------------------------------------------------ one kernel entry
def _shapes(x: Tensor) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    n = int(x.shape[-1])
    full, rows = tuple(x.shape), tuple(x.shape[:-1])
    return {"y": (full, _BF16), "rstd": (rows, _F32), "dx": (full, _F32), "dxo": (full, _F32), "dgo": ((n,), _F32),
            "d_dy": (full, _BF16), "dx2": (full, _F32), "dg2": ((n,), _F32)}  # fmt: skip


def _launch_chunk(kind, entry, x, g, eps, dy, dyo, ddx, rstd_in, out, rt: NormRuntime) -> None:
    """One call of the kind's op on a row chunk. ``out`` holds the entry's outputs; every other slot of the contract gets a placeholder of
    the right dtype taken from the call's own tensors (the fp32 ``dx`` / ``dxo`` / ``dx2`` slots a zero-stride view of one row), and
    unused gain-gradient slots a fresh ``(N,)`` scratch, never the gain."""
    n = int(x.shape[-1])
    dev = x.device
    y, rstd = out.get("y"), out.get("rstd")
    dx_, dxo, dgo = out.get("dx"), out.get("dxo"), out.get("dgo")
    d_dy, dx2, dg2 = out.get("d_dy"), out.get("dx2"), out.get("dg2")
    if entry == 1:
        dy = dyo = y
        ddx, rstd_in = x, rstd
        dx_ = dxo = dx2 = torch.empty((n,), dtype=_F32, device=dev).expand(x.shape)
        d_dy = y
        dgo = dg2 = torch.empty((n,), dtype=_F32, device=dev)
    elif entry == 2:
        dyo, ddx = dy, x
        y = d_dy = dy
        rstd = rstd_in
        dxo = dx2 = dx_
        dgo = dg2 = torch.empty((n,), dtype=_F32, device=dev)
    elif entry == 3:
        dy, ddx = dyo, x
        y = d_dy = dyo
        rstd = rstd_in
        dx_ = dx2 = dxo
        dg2 = torch.empty((n,), dtype=_F32, device=dev)
    else:
        dyo = dy
        y = d_dy
        rstd = rstd_in
        dx_ = dxo = dx2
        dgo = torch.empty((n,), dtype=_F32, device=dev)
    gen_code = torch.empty(
        (entry, 1, 1) if kind == "hidden" else (entry, 1, 1, 1), dtype=torch.int32, device=dev
    )
    kernel(BF16_KIND_OPS[kind], dev).run(
        x, g, dy, dyo, ddx, rt.zeros(n, dev), rstd_in, gen_code, float(eps), int(entry), 0,
        y, rstd, dx_, dxo, dgo, d_dy, dx2, dg2,
    )  # fmt: skip


def _run_entry(
    rt: NormRuntime, kind: str, entry: int, x: Tensor, g: Tensor, eps: float, *, dy=None, dyo=None, ddx=None, rstd_in=None,
) -> dict[str, Tensor]:  # fmt: skip
    """Run one entry over all rows (chunks of ``MAX_ROWS``; the unrounded gain-gradient pieces summed in fp32) and return its outputs."""
    m = int(x.shape[0])
    dev = x.device
    spec = _shapes(x)
    if entry == 4 and (
        tuple(ddx.shape) != tuple(x.shape)
        or tuple(ddx.stride()) != tuple(x.stride())
        or ddx.dtype != x.dtype
    ):
        raise FusedNormShapeError(
            f"fused norm [{kind}] double backward: ddx must have x's dtype and layout (the kernel indexes it with x's strides): "
            f"ddx {ddx.dtype} {tuple(ddx.shape)} / {tuple(ddx.stride())} vs x {x.dtype} {tuple(x.shape)} / {tuple(x.stride())}"
        )
    out = {k: torch.empty(spec[k][0], dtype=spec[k][1], device=dev) for k in _ENTRY_OUTS[entry]}
    gain_keys = [k for k in ("dgo", "dg2") if k in out]
    if m == 0:
        for k in gain_keys:
            out[k].zero_()
        return out
    rt_kind = _RT_KIND[kind]
    stream = torch.cuda.current_stream(dev)
    capturing = bool(torch.cuda.is_current_stream_capturing())
    key = rt.enter(
        dev.index if dev.index is not None else torch.cuda.current_device(), rt_kind, stream
    )
    try:
        chunks = [(r0, min(m, r0 + MAX_ROWS)) for r0 in range(0, m, MAX_ROWS)]
        partial = []
        for r0, r1 in chunks:
            if len(chunks) == 1:
                o, xs, dys, dyos, ddxs, rs = out, x, dy, dyo, ddx, rstd_in
            else:
                sl = slice(r0, r1)
                o = {k: (torch.empty_like(v) if k in gain_keys else v[sl]) for k, v in out.items()}
                xs = x[sl]
                dys = None if dy is None else dy[sl]
                dyos = None if dyo is None else dyo[sl]
                ddxs = None if ddx is None else ddx[sl]
                rs = None if rstd_in is None else rstd_in[sl]
            _launch_chunk(kind, entry, xs, g, eps, dys, dyos, ddxs, rs, o, rt)
            if len(chunks) > 1 and gain_keys:
                partial.append({k: o[k] for k in gain_keys})
        for k in gain_keys if len(chunks) > 1 else ():
            torch.sum(torch.stack([p[k] for p in partial]), 0, out=out[k])
        rt.note_warm((rt_kind, entry, 0, tuple(x.shape), tuple(x.stride())), capturing)
    finally:
        rt.leave(key, stream)
    return out


# ------------------------------------------------------------------------------------------------ launches
# One OpaqueKernel per entry: a direct call in eager and in a CUDA-graph capture, a custom op with a shape-only fake while
# ``torch.compile`` traces the Functions. The runtime is found by its registered int id inside the launcher.
def _fakes(x: Tensor, names: tuple[str, ...]) -> tuple[Tensor, ...]:
    spec = _shapes(x)
    return tuple(x.new_empty(spec[k][0], dtype=spec[k][1]) for k in names)


def _fwd_launch(x: Tensor, g: Tensor, eps: float, kind: str, rt_id: int) -> tuple[Tensor, Tensor]:
    o = _run_entry(_runtime(rt_id), kind, 1, x, g, eps)
    return o["y"], o["rstd"]


def _fwd_fake(x: Tensor, g: Tensor, eps: float, kind: str, rt_id: int) -> tuple[Tensor, Tensor]:
    return _fakes(x, ("y", "rstd"))


def _force_launch(
    dy: Tensor, x: Tensor, g: Tensor, rstd: Tensor, eps: float, kind: str, rt_id: int
) -> Tensor:
    return _run_entry(_runtime(rt_id), kind, 2, x, g, eps, dy=dy, rstd_in=rstd)["dx"]


def _force_fake(
    dy: Tensor, x: Tensor, g: Tensor, rstd: Tensor, eps: float, kind: str, rt_id: int
) -> Tensor:
    return _fakes(x, ("dx",))[0]


def _outer_launch(
    dy: Tensor, x: Tensor, g: Tensor, rstd: Tensor, eps: float, kind: str, rt_id: int
) -> tuple[Tensor, Tensor]:
    o = _run_entry(_runtime(rt_id), kind, 3, x, g, eps, dyo=dy, rstd_in=rstd)
    return o["dxo"], o["dgo"]


def _outer_fake(
    dy: Tensor, x: Tensor, g: Tensor, rstd: Tensor, eps: float, kind: str, rt_id: int
) -> tuple[Tensor, Tensor]:
    return _fakes(x, ("dxo", "dgo"))


def _dbl_launch(
    dy: Tensor, x: Tensor, g: Tensor, ddx: Tensor, rstd: Tensor, eps: float, kind: str, rt_id: int
) -> tuple[Tensor, Tensor, Tensor]:
    o = _run_entry(_runtime(rt_id), kind, 4, x, g, eps, dy=dy, ddx=ddx, rstd_in=rstd)
    return o["d_dy"], o["dx2"], o["dg2"]


def _dbl_fake(
    dy: Tensor, x: Tensor, g: Tensor, ddx: Tensor, rstd: Tensor, eps: float, kind: str, rt_id: int
) -> tuple[Tensor, Tensor, Tensor]:
    return _fakes(x, ("d_dy", "dx2", "dg2"))


_FWD = OpaqueKernel("rmsnorm_bf16_fwd", _fwd_launch, _fwd_fake)
_FORCE = OpaqueKernel("rmsnorm_bf16_bwd_force", _force_launch, _force_fake)
_OUTER = OpaqueKernel("rmsnorm_bf16_bwd_outer", _outer_launch, _outer_fake)
_DBL = OpaqueKernel("rmsnorm_bf16_dbl_bwd", _dbl_launch, _dbl_fake)


# ------------------------------------------------------------------------------------------------ autograd
def _like_x(x: Tensor, t: Tensor | None = None) -> Tensor:
    """``t`` (or zeros) in ``x``'s dtype and layout: the kernels index ``ddx`` with ``x``'s strides. Passed through when it already
    matches; otherwise one copy into a buffer spanning ``x``'s strides (an fp32 ``t`` under bf16 ``x`` rounds RNE16 there)."""
    if (
        t is not None
        and t.dtype == x.dtype
        and t.shape == x.shape
        and t.stride() == x.stride()
        and not misaligned(t)
    ):
        return t
    out = torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)
    if t is None:
        out.zero_()
    else:
        out.copy_(t)
    return out


class _GradRound(torch.autograd.Function):
    """The cast ``t -> RNE16(t) -> fp32`` as far as autograd is concerned: the engine accumulates every cotangent of the norm's input in
    fp32 at this node's output and the backward rounds the sum once. Forward: a zero-memory fp32 stand-in of ``t``'s shape (a stride-0
    view; the fused Function reads the real ``x``) when ``standin``, else an alias of ``t``. Backward: RNE16 of the accumulated fp32
    gradient, in ``t``'s dtype."""

    @staticmethod
    def forward(t, standin):  # type: ignore[override]
        if standin:
            return torch.empty((), dtype=_F32, device=t.device).expand(t.shape)
        return t.view_as(t)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.dtype = inputs[0].dtype

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        return grad.to(_BF16).to(ctx.dtype), None


class _FusedRMSNormFn(torch.autograd.Function):
    """``y = RNE16(RNE16(x) rstd RNE16(g))``: forward = entry 1, backward = :class:`_FusedRMSNormBwdFn`. ``x_edge`` is the fp32 autograd
    edge of ``x`` (no data), ``x`` its real data. Returns ``(y, rstd)``; ``rstd`` is non-differentiable."""

    @staticmethod
    def forward(x_edge, g, x, eps, kind, rt_id):  # type: ignore[override]
        return _FWD(x, g, float(eps), kind, rt_id)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x_edge, g, x, eps, kind, rt_id = inputs
        _y, rstd = output
        ctx.mark_non_differentiable(rstd)
        ctx.save_for_backward(x_edge, x, g, rstd)
        ctx.cfg = (float(eps), kind, rt_id)
        ctx.g_node = torch.autograd.graph.get_gradient_edge(g).node if g.requires_grad else None

    @staticmethod
    def backward(ctx, dy, _drstd):  # type: ignore[override]
        x_edge, x, g, rstd = ctx.saved_tensors
        eps, kind, rt_id = ctx.cfg
        need_x, need_g = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        want_dg = bool(need_g) and (ctx.g_node is None or _engine_will_execute(ctx.g_node))
        if not (need_x or want_dg):
            return (None,) * 6
        dy = dy.to(_BF16).contiguous()
        # the last argument: this backward's grad mode (False = a first-order backward, which records no graph)
        dx, dg = _FusedRMSNormBwdFn.apply(
            dy, x_edge, g, x, rstd.detach(), eps, kind, rt_id, want_dg, torch.is_grad_enabled()
        )
        return (dx if need_x else None), (dg if want_dg else None), None, None, None, None


class _FusedRMSNormBwdFn(torch.autograd.Function):
    """The backward as a Function: forward = entry 2 (force leg, ``dg`` None) or entry 3 (outer, with ``dg``); backward = entry 4. Its
    outputs are fp32 gradients of the fp32 edges (``dx`` rounded by the kernel, ``dxo`` / ``dgo`` / ``dx2`` / ``dg2`` unrounded pieces)."""

    @staticmethod
    def forward(dy, x_edge, g, x, rstd, eps, kind, rt_id, want_dg, keep=True):  # type: ignore[override]
        dy = dy.to(_BF16).contiguous()
        if want_dg:
            return _OUTER(dy, x, g, rstd, float(eps), kind, rt_id)
        return _FORCE(dy, x, g, rstd, float(eps), kind, rt_id), None

    @staticmethod
    def setup_context(ctx, inputs, output):
        dy, x_edge, g, x, rstd, eps, kind, rt_id, want_dg, *rest = inputs
        ctx.set_materialize_grads(
            False
        )  # an unused output (the gain gradient) reaches backward as None, not as zeros
        ctx.cfg = (float(eps), kind, rt_id, bool(want_dg))
        if rest and not rest[0]:
            return
        ctx.save_for_backward(dy.to(_BF16).contiguous(), x, g, rstd)

    @staticmethod
    @once_differentiable
    def backward(ctx, ddx, ddg):  # type: ignore[override]
        dy, x, g, rstd = ctx.saved_tensors
        eps, kind, rt_id, want_dg = ctx.cfg
        if want_dg and ddg is not None:
            raise FusedNormShapeError(
                "a cotangent on the gain gradient (has_ddg = 1, a third derivative through the gain) is outside the fused double backward"
            )
        if ddx is None:
            return (None,) * 10
        d_dy, dx2, dg2 = _DBL(dy, x, g, _like_x(x, ddx), rstd, float(eps), kind, rt_id)
        need = ctx.needs_input_grad
        return (d_dy if need[0] else None, dx2 if need[1] else None, dg2 if need[2] else None,
                None, None, None, None, None, None, None)  # fmt: skip


def _as_rows(kind: str, x: Tensor) -> Tensor:
    """The (M, D) / (M, H, DH) row view of ``x`` (leading dims merged WITHOUT a copy)."""
    nd = 2 if kind == "hidden" else 3
    if x.dim() < nd:
        raise FusedNormShapeError(f"{kind} x needs >= {nd} dims, got {tuple(x.shape)}")
    if x.dim() == nd:
        return x
    try:
        return x.view(-1, *x.shape[-(nd - 1) :])
    except RuntimeError as e:
        raise FusedNormShapeError(
            f"{kind} x {tuple(x.shape)} / {tuple(x.stride())}: leading dims not mergeable without a copy"
        ) from e


def fused_rmsnorm_bf16(
    x: Tensor, g: Tensor, rt_id: int, eps: float = EPS, *, kind: str = "hidden"
) -> Tensor:
    """``y = RNE16(RNE16(x) * (mean(RNE16(x)^2) + eps)^-1/2 * RNE16(g))`` over the last dim on the fused twice-differentiable kernels, bf16 out.

    ``kind="hidden"``: ``x (..., D)`` fp32 contiguous, ``g (D,)`` fp32. ``kind="query_key"``: ``x (..., H, DH)`` bf16 (the query / key
    block of the fused projection's output, read through its strides) with ONE gain ``g (DH,)`` fp32. ``rt_id`` is the id returned by
    :func:`register_runtime`. Raises :class:`FusedNormShapeError` for any input outside the layout tables."""
    if kind not in BF16_KIND_OPS:
        raise ValueError(f"kind must be one of {tuple(BF16_KIND_OPS)}, got {kind!r}")
    if not x.is_cuda:
        raise FusedNormShapeError(f"fused norm [{kind}] needs a CUDA tensor, got {x.device}")
    xr = _as_rows(kind, x)
    g = g.contiguous() if g.dtype == _F32 else g.to(_F32).contiguous()
    reason = (
        validate_hidden_layout_bf16(xr, g)
        if kind == "hidden"
        else validate_query_key_layout_bf16(xr, g)
    )
    if reason is not None:
        raise FusedNormShapeError(f"fused norm [{kind}]: {reason}")
    x_edge = (
        _GradRound.apply(xr, True)
        if xr.requires_grad
        else torch.empty((), dtype=_F32, device=xr.device).expand(xr.shape)
    )
    g_edge = _GradRound.apply(g, False) if g.requires_grad else g
    y = _FusedRMSNormFn.apply(x_edge, g_edge, xr.detach(), float(eps), kind, rt_id)[0]
    return y if y.shape == x.shape else y.view(x.shape)


for _fn in (_GradRound, _FusedRMSNormFn, _FusedRMSNormBwdFn):
    allow_in_graph(_fn)
del _fn
