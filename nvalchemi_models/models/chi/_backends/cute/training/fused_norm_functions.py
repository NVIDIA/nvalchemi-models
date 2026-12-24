# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused twice-differentiable RMSNorm: an autograd Function pair whose forward, backward and double backward are each one kernel entry.

Per norm row ``r = (mean(x^2) + eps)^-1/2``, ``xh = x r``, ``y = g xh``, all fp32. The kernel ops share one destination-passing contract,

    run(x, g, dy, dyo, ddx, ddg, rstd_in, gen_code, eps, entry, has_ddg, y, rstd, dx, dxo, dgo, d_dy, dx2, dg2)

with ``entry`` 1 forward (``y``, ``rstd``), 2 force-leg backward (``dx``), 3 outer backward (``dxo``, ``dgo``). The double backward
(``d_dy``, ``dx2``, ``dg2``) is its own op, ``rmsnorm_double_backward_high_precision``, for both kinds:
``run(dy, x, g, ddx, ddg, rstd, eps, has_ddg, d_dy, dx2, dg2)`` on ``(M, H, DH)`` rows (the hidden kind as ``H = 1``).

Two kinds, one op each:

* ``hidden`` (op ``rmsnorm_hidden_high_precision``): ``x (M, D)`` fp32 contiguous, ``g (D,)`` fp32, ``D`` a multiple of 128 in
  [128, 4096]; ``y`` and every cotangent and gradient fp32.
* ``query_key`` (op ``rmsnorm_query_key_high_precision``): ``x (M, H, DH)`` fp32 read through the strides of the fused projection's
  output (no copy), ONE gain ``g (DH,)`` fp32 shared by the heads, ``H`` in [1, 64], ``DH`` in {64, 128}, row / head strides
  multiples of 4, head stride >= ``DH``, row stride >= ``(H - 1)`` head strides + ``DH``, a 16-byte aligned base; ``y`` contiguous fp32.

A call outside these tables raises :class:`FusedNormShapeError`; there is no torch path behind a fused call.

Wiring:

* :class:`_FusedRMSNormFn` forward = entry 1 (saves ``x``, ``g``, ``rstd``); backward = :class:`_FusedRMSNormBwdFn`.
* :class:`_FusedRMSNormBwdFn` forward = entry 2 (the force leg: ``dx`` only) when the gain's gradient is not wanted by this backward,
  entry 3 (the outer backward: ``dx`` and ``dg``) when it is. "Wanted" = ``needs_input_grad`` on the gain AND the engine executing the
  gain's gradient node: False in ``autograd.grad(E, pos, create_graph=True)`` (the force leg), True in the loss backward. Its backward
  is the double backward, with ``ddx`` the cotangent of ``dx`` and ``ddg`` the cotangent of ``dg`` (the ``ddg`` terms only when entry 3
  produced a ``dg`` that received a cotangent). Third derivatives are not supported.

Layout: the kernels index ``ddx`` with ``x``'s strides, so the double backward hands them the cotangent of ``dx`` in ``x``'s layout.

Stream order: the kernels keep per-device work counters and workspaces of their own, so two calls of one kind that overlap on two
streams would corrupt the gain gradients at large row counts. :class:`NormRuntime` orders them: on a stream switch the new stream waits
on the event the previous call of that (device, kind) recorded (free when the streams are already ordered); same-stream calls pay
nothing. Under CUDA-graph capture an event recorded outside the capture is never waited on inside it. The runtime object belongs to the
modules a route installed (:mod:`fused_norms`) and is found by the launch functions through a small int id;
graph replays are not seen by it. The first call of a shape inside a capture compiles and
allocates its workspaces there, so run one eager warm-up call with the same shapes before capturing (a warning says so).

Both Functions are in the ``setup_context`` form and registered with Dynamo; every kernel call is an :class:`OpaqueKernel` launch, so the
compiled force backward traces them (forward and double backward included).
"""

from __future__ import annotations

import threading
import warnings
import weakref
from typing import Any

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from nvalchemi_models.models.chi._common.opaque import OpaqueKernel, allow_in_graph, misaligned
from nvalchemi_models.models.chi._kernels._operations import kernel

__all__ = [
    "DOUBLE_BACKWARD_OP",
    "EPS",
    "KIND_OPS",
    "FusedNormShapeError",
    "NormRuntime",
    "fused_rmsnorm",
    "register_runtime",
    "validate_hidden_layout",
    "validate_query_key_layout",
]

KIND_OPS = {
    "hidden": "rmsnorm_hidden_high_precision",
    "query_key": "rmsnorm_query_key_high_precision",
}
DOUBLE_BACKWARD_OP = "rmsnorm_double_backward_high_precision"  # entry 4 of both kinds
EPS = 1e-6
MAX_ROWS = (
    65536  # rows per kernel call; longer inputs are cut into row chunks (gain gradients summed)
)
_ENTRY_OUTS = {1: ("y", "rstd"), 2: ("dx",), 3: ("dxo", "dgo")}
_F32 = torch.float32


class FusedNormShapeError(ValueError):
    """A fused norm call outside the kernel's admitted table (dtype, layout, size range, device)."""


# ------------------------------------------------------------------------------------------------ layout checks
def validate_hidden_layout(x: Tensor, g: Tensor) -> str | None:
    """``None`` when ``x (M, D)`` / ``g (D,)`` are inside the hidden op's table, else the reason."""
    if x.dim() != 2:
        return f"hidden x must be (M, D), got {tuple(x.shape)}"
    d = int(x.shape[1])
    if x.dtype != _F32 or g.dtype != _F32:
        return f"hidden kind is fp32 only (x {x.dtype}, g {g.dtype})"
    if d % 128 or not 128 <= d <= 4096:
        return f"hidden D {d} outside the table (a multiple of 128 in [128, 4096])"
    if not x.is_contiguous():
        return "hidden x must be contiguous"
    if tuple(g.shape) != (d,) or not g.is_contiguous():
        return f"gain must be contiguous ({d},), got {tuple(g.shape)}"
    if misaligned(x):
        return "hidden x base not 16-byte aligned"
    return None


def validate_query_key_layout(x: Tensor, g: Tensor | None = None) -> str | None:
    """``None`` when ``x (M, H, DH)`` (the fused-projection view) is inside the query / key op's table, else the reason."""
    if x.dim() != 3:
        return f"query_key x must be (M, H, DH), got {tuple(x.shape)}"
    m, h, dh = (int(v) for v in x.shape)
    rs, hs, us = (int(v) for v in x.stride())
    if x.dtype != _F32:
        return f"query_key x must be fp32, got {x.dtype}"
    if dh not in (64, 128):
        return f"query_key DH {dh} not in (64, 128)"
    if not 1 <= h <= 64:
        return f"query_key H {h} outside [1, 64]"
    if us != 1 and dh > 1:
        return f"query_key x inner stride must be 1, got {us}"
    if hs % 4 or (m > 1 and rs % 4):
        return f"query_key strides (RS {rs}, HS {hs}) must be multiples of 4 (16-byte head rows)"
    if h > 1 and hs < dh:
        return f"query_key head stride HS {hs} < DH {dh}"
    if m > 1 and rs < (h - 1) * hs + dh:
        return f"query_key row stride RS {rs} < (H - 1) HS + DH = {(h - 1) * hs + dh}"
    if misaligned(x):
        return "query_key x base not 16-byte aligned"
    if g is not None and (g.dtype != _F32 or tuple(g.shape) != (dh,) or not g.is_contiguous()):
        return f"query_key gain must be contiguous fp32 ({dh},), got {tuple(g.shape)} {g.dtype}"
    return None


# ------------------------------------------------------------------------------------------------ stream order
def _capture_id(stream: torch.cuda.Stream) -> int | None:
    """The CUDA capture sequence id of ``stream`` (cuda-python), or None where it cannot be read."""
    try:
        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart  # type: ignore[no-redef]
        res = cudart.cudaStreamGetCaptureInfo(stream.cuda_stream)
        return int(res[2]) if int(res[0]) == 0 else None
    except Exception:  # noqa: BLE001 -- no cuda-python / another ABI: the capture is keyed as unknown
        return None


class NormRuntime:
    """The state the fused norm calls of one installed route share: the stream order per (device, kind), the cached ``ddg`` placeholders
    and the shapes seen eagerly. Nothing here belongs to a model's weights; the route stores it on the modules it installs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[tuple, tuple[int, Any]] = {}  # key -> (stream id, event of the last call)
        self._events: dict[tuple, Any] = {}  # (key, stream id) -> reusable event
        self._zeros: dict[tuple, Tensor] = {}
        self._warm: set[tuple] = set()
        self._warned = False
        self.rid = -1

    @staticmethod
    def _sid(stream: Any) -> int:
        return int(getattr(stream, "cuda_stream", id(stream)))

    def enter(self, device_index: int, kind: str, stream: Any) -> tuple:
        """Before a kernel call: make ``stream`` wait on the previous call of this (device, kind) when it ran on another stream."""
        cap = bool(torch.cuda.is_current_stream_capturing())
        key = (device_index, kind, ("capture", _capture_id(stream)) if cap else "eager")
        sid = self._sid(stream)
        with self._lock:
            prev = self._state.get(key)
        if prev is not None and prev[0] != sid:
            stream.wait_event(prev[1])
        return key

    def leave(self, key: tuple, stream: Any) -> None:
        """After a kernel call: record this stream's event for the next call to wait on."""
        sid = self._sid(stream)
        with self._lock:
            ev = self._events.get((key, sid))
            if ev is None:
                ev = self._events[(key, sid)] = torch.cuda.Event()
            ev.record(stream)
            self._state[key] = (sid, ev)

    def note_warm(self, sig: tuple, capturing: bool) -> None:
        if not capturing:
            if len(self._warm) > 4096:
                self._warm.clear()
            self._warm.add(sig)
        elif sig not in self._warm and not self._warned:
            self._warned = True
            warnings.warn(
                f"fused norm: first call of {sig[:3]} with these shapes is inside a CUDA-graph capture; the kernels compile and allocate "
                "their per-device workspaces on first call: run one eager warm-up call with the same shapes before capturing",
                stacklevel=3,
            )

    def zeros(self, n: int, dev: torch.device) -> Tensor:
        """The ``ddg`` placeholder of a call without a gain double-gradient: an input the kernels read only with ``has_ddg`` and never
        write, so one buffer per (device, n) replaces an allocation and fill per call. Never first allocated inside a capture."""
        if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return torch.zeros((n,), dtype=_F32, device=dev)
        key = (dev, n)
        z = self._zeros.get(key)
        if z is None:
            z = self._zeros[key] = torch.zeros((n,), dtype=_F32, device=dev)
        return z


_RUNTIMES: weakref.WeakValueDictionary[int, NormRuntime] = weakref.WeakValueDictionary()
_NEXT_ID = [0]
_ID_LOCK = threading.Lock()


def register_runtime(rt: NormRuntime) -> int:
    """The small int the launch functions find ``rt`` by: a plain int rides the custom ops' schemas (a runtime object cannot), and the
    registry holds the runtime weakly, so it lives exactly as long as the modules a route installed it on."""
    with _ID_LOCK:
        _NEXT_ID[0] += 1
        rid = _NEXT_ID[0]
        _RUNTIMES[rid] = rt
    rt.rid = rid
    return rid


# ------------------------------------------------------------------------------------------------ one kernel entry
def _dbl_call(kind: str, x, g, dy, ddx, ddg, rstd, eps, has_ddg, out, rt: NormRuntime) -> None:
    """Entry 4 on the double-backward op: ``run(dy, x, g, ddx, ddg, rstd, eps, has_ddg, d_dy, dx2, dg2)`` on ``(M, H, DH)`` rows (the
    hidden kind as ``H = 1``: an unsqueezed view). ``rstd`` is flat over the ``M * H`` rows."""

    def rows3(t):
        return t.unsqueeze(1) if kind == "hidden" else t

    if int(has_ddg):
        raise FusedNormShapeError(
            "a cotangent on the gain gradient (has_ddg = 1, a third derivative through the gain) is outside the fused double backward"
        )
    ddg_ = rt.zeros(int(x.shape[-1]), x.device)
    kernel(DOUBLE_BACKWARD_OP, x.device).run(
        rows3(dy), rows3(x), g, rows3(ddx), ddg_, rstd, float(eps), int(has_ddg),
        rows3(out["d_dy"]), rows3(out["dx2"]), out["dg2"],
    )  # fmt: skip


def _launch_chunk(kind, entry, x, g, eps, dy, dyo, rstd_in, out, rt: NormRuntime) -> None:
    """One call of the kind's op on a row chunk (entries 1-3). ``out`` holds the entry's outputs; every other slot of the contract gets a
    placeholder from the call's own tensors: the kernels read ``x`` strides and the 32-byte alignment of the row operands for their vector
    path, so the placeholders are the call's own aligned tensors; unused gain-gradient slots get a fresh ``(N,)`` scratch (never the
    gain)."""
    n = int(x.shape[-1])
    dev = x.device
    y, rstd = out.get("y"), out.get("rstd")
    dx_, dxo, dgo = out.get("dx"), out.get("dxo"), out.get("dgo")
    ddx = x
    if entry == 1:
        dy = dyo = y
        rstd_in = rstd
        dx_ = dxo = dx2 = (
            x  # fp32, full shape, aligned (the query / key view is strided: only its data_ptr is looked at)
        )
        d_dy = y
        dgo = dg2 = torch.empty((n,), dtype=_F32, device=dev)
    elif entry == 2:
        dyo = dy
        y = d_dy = dy
        rstd = rstd_in
        dxo = dx2 = dx_
        dgo = dg2 = torch.empty((n,), dtype=_F32, device=dev)
    else:
        dy = dyo
        y = d_dy = dyo
        rstd = rstd_in
        dx_ = dx2 = dxo
        dg2 = torch.empty((n,), dtype=_F32, device=dev)
    ddg = rt.zeros(n, dev)
    gen_code = torch.empty(
        (entry, 1, 1) if kind == "hidden" else (entry, 1, 1, 1), dtype=torch.int32, device=dev
    )
    kernel(KIND_OPS[kind], dev).run(
        x, g, dy, dyo, ddx, ddg, rstd_in, gen_code, float(eps), int(entry), 0,
        y, rstd, dx_, dxo, dgo, d_dy, dx2, dg2,
    )  # fmt: skip


def _shapes(x: Tensor) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    n = int(x.shape[-1])
    full, rows = tuple(x.shape), tuple(x.shape[:-1])
    return {"y": (full, _F32), "rstd": (rows, _F32), "dx": (full, _F32), "dxo": (full, _F32), "dgo": ((n,), _F32),
            "d_dy": (full, _F32), "dx2": (full, _F32), "dg2": ((n,), _F32)}  # fmt: skip


def _run_entry(
    rt: NormRuntime, kind: str, entry: int, x: Tensor, g: Tensor, eps: float, *, dy=None, dyo=None, ddx=None, ddg=None,
    rstd_in=None, has_ddg: int = 0,
) -> dict[str, Tensor]:  # fmt: skip
    """Run one entry over all rows (chunks of :data:`MAX_ROWS`; gain gradients summed) and return its outputs."""
    m = int(x.shape[0])
    dev = x.device
    spec = _shapes(x)
    if entry == 4 and (
        tuple(ddx.shape) != tuple(x.shape) or tuple(ddx.stride()) != tuple(x.stride())
    ):
        raise FusedNormShapeError(
            f"fused norm [{kind}] double backward: ddx must have x's layout (the kernel indexes it with x's strides): "
            f"ddx {tuple(ddx.shape)} / {tuple(ddx.stride())} vs x {tuple(x.shape)} / {tuple(x.stride())}"
        )
    names = ("d_dy", "dx2", "dg2") if entry == 4 else _ENTRY_OUTS[entry]
    out = {k: torch.empty(spec[k][0], dtype=spec[k][1], device=dev) for k in names}
    gain_keys = [k for k in ("dgo", "dg2") if k in out]
    if m == 0:
        for k in gain_keys:
            out[k].zero_()
        return out
    stream = torch.cuda.current_stream(dev)
    capturing = bool(torch.cuda.is_current_stream_capturing())
    key = rt.enter(
        dev.index if dev.index is not None else torch.cuda.current_device(), kind, stream
    )
    try:
        chunks = [(r0, min(m, r0 + MAX_ROWS)) for r0 in range(0, m, MAX_ROWS)]
        partial = []
        for r0, r1 in chunks:
            if len(chunks) == 1:  # one chunk = every row: the operands as they are
                o, xs, dys, dyos, ddxs, rs = out, x, dy, dyo, ddx, rstd_in
            else:
                sl = slice(r0, r1)
                o = {k: (torch.empty_like(v) if k in gain_keys else v[sl]) for k, v in out.items()}
                xs = x[sl]
                dys = None if dy is None else dy[sl]
                dyos = None if dyo is None else dyo[sl]
                ddxs = None if ddx is None else ddx[sl]
                rs = None if rstd_in is None else rstd_in[sl]
            if entry == 4:
                _dbl_call(kind, xs, g, dys, ddxs, ddg, rs, eps, has_ddg, o, rt)
            else:
                _launch_chunk(kind, entry, xs, g, eps, dys, dyos, rs, o, rt)
            if len(chunks) > 1 and gain_keys:
                partial.append({k: o[k] for k in gain_keys})
        for k in gain_keys if len(chunks) > 1 else ():
            torch.sum(torch.stack([p[k] for p in partial]), 0, out=out[k])
        rt.note_warm((kind, entry, int(has_ddg), tuple(x.shape), tuple(x.stride())), capturing)
    finally:
        rt.leave(key, stream)
    return out


# ------------------------------------------------------------------------------------------------ launches
# One launcher per kernel entry, each an OpaqueKernel: called directly in eager and in a CUDA-graph capture, a custom op with a
# shape-only fake while ``torch.compile`` traces the Functions. The stream, the stream order and every other runtime state are resolved
# INSIDE the launcher (the device from the tensors, the runtime from its registered int id), so nothing but tensors, floats, strings
# and ints crosses the op schema.


def _runtime(rt_id: int) -> NormRuntime:
    rt = _RUNTIMES.get(rt_id)
    if rt is None:
        raise FusedNormShapeError(
            f"fused norm runtime {rt_id} is gone: the modules that installed it were released"
        )
    return rt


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
    dy: Tensor,
    x: Tensor,
    g: Tensor,
    ddx: Tensor,
    ddg: Tensor | None,
    rstd: Tensor,
    eps: float,
    kind: str,
    rt_id: int,
    has_ddg: int,
) -> tuple[Tensor, Tensor, Tensor]:
    o = _run_entry(
        _runtime(rt_id), kind, 4, x, g, eps, dy=dy, ddx=ddx, ddg=ddg, rstd_in=rstd, has_ddg=has_ddg
    )
    return o["d_dy"], o["dx2"], o["dg2"]


def _dbl_fake(
    dy: Tensor,
    x: Tensor,
    g: Tensor,
    ddx: Tensor,
    ddg: Tensor | None,
    rstd: Tensor,
    eps: float,
    kind: str,
    rt_id: int,
    has_ddg: int,
) -> tuple[Tensor, Tensor, Tensor]:
    return _fakes(x, ("d_dy", "dx2", "dg2"))


_FWD = OpaqueKernel("rmsnorm_fwd", _fwd_launch, _fwd_fake)
_FORCE = OpaqueKernel("rmsnorm_bwd_force", _force_launch, _force_fake)
_OUTER = OpaqueKernel("rmsnorm_bwd_outer", _outer_launch, _outer_fake)
_DBL = OpaqueKernel("rmsnorm_dbl_bwd", _dbl_launch, _dbl_fake)


# ------------------------------------------------------------------------------------------------ autograd
def _like_x(x: Tensor, t: Tensor | None = None) -> Tensor:
    """``t`` (or zeros) in ``x``'s LAYOUT: same shape and strides, fp32. The kernels index ``ddx`` with ``x``'s strides (the query / key
    row and head strides), so a contiguous ``ddx`` under a strided ``x`` would read out of bounds. Passed through when it already matches;
    else a buffer spanning x's strides is filled by one copy."""
    if (
        t is not None
        and t.dtype == _F32
        and t.shape == x.shape
        and t.stride() == x.stride()
        and not misaligned(t)
    ):
        return t
    out = torch.empty_strided(x.shape, x.stride(), dtype=_F32, device=x.device)
    if t is None:
        out.zero_()
    else:
        out.copy_(t)
    return out


def _engine_will_execute(node: Any) -> bool:
    """Whether the running backward computes the gradient behind ``node`` (the gain's AccumulateGrad / grad_fn).

    ``loss.backward()``: every node in the graph, True. ``autograd.grad(E, pos, create_graph=True)`` (the force leg): the gain's
    AccumulateGrad is not on a path to ``pos``, False. ``autograd.grad(L, [.., g])`` with the gain itself an input: torch refuses to answer
    for a captured leaf, which happens only when its gradient is requested, True."""
    try:
        return bool(torch._C._will_engine_execute_node(node))
    except RuntimeError as e:
        if "leaf node" in str(e):
            return True
        raise


class _FusedRMSNormFn(torch.autograd.Function):
    """``y = g * x * rstd(x)``: forward = entry 1, backward = :class:`_FusedRMSNormBwdFn`. Returns ``(y, rstd)``; ``rstd`` is
    non-differentiable."""

    @staticmethod
    def forward(x, g, eps, kind, rt_id):  # type: ignore[override]
        return _FWD(x, g, float(eps), kind, rt_id)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, g, eps, kind, rt_id = inputs
        _y, rstd = output
        ctx.mark_non_differentiable(rstd)
        ctx.save_for_backward(x, g, rstd)
        ctx.cfg = (float(eps), kind, rt_id)
        # the gain's gradient node (its AccumulateGrad for a leaf): asked in backward whether THIS backward runs it
        ctx.g_node = torch.autograd.graph.get_gradient_edge(g).node if g.requires_grad else None

    @staticmethod
    def backward(ctx, dy, _drstd):  # type: ignore[override]
        x, g, rstd = ctx.saved_tensors
        eps, kind, rt_id = ctx.cfg
        need_x, need_g = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        want_dg = bool(need_g) and (ctx.g_node is None or _engine_will_execute(ctx.g_node))
        if not (need_x or want_dg):
            return None, None, None, None, None
        dy = dy.to(_F32).contiguous()
        # the last argument: this backward's grad mode (False = a first-order backward, which records no graph, so the double backward's
        # operands are not saved)
        dx, dg = _FusedRMSNormBwdFn.apply(
            dy, x, g, rstd.detach(), eps, kind, rt_id, want_dg, torch.is_grad_enabled()
        )
        return (dx if need_x else None), (dg if want_dg else None), None, None, None


class _FusedRMSNormBwdFn(torch.autograd.Function):
    """The backward as a Function: forward = entry 2 (force leg, ``dg`` None) or entry 3 (outer, with ``dg``); backward = the double
    backward."""

    @staticmethod
    def forward(dy, x, g, rstd, eps, kind, rt_id, want_dg, keep=True):  # type: ignore[override]
        dy = dy.to(_F32).contiguous()
        if want_dg:
            return _OUTER(dy, x, g, rstd, float(eps), kind, rt_id)
        return _FORCE(dy, x, g, rstd, float(eps), kind, rt_id), None

    @staticmethod
    def setup_context(ctx, inputs, output):
        dy, x, g, rstd, eps, kind, rt_id, want_dg, *rest = inputs
        ctx.set_materialize_grads(
            False
        )  # an unused output (the gain gradient) reaches backward as None, not as zeros
        ctx.cfg = (float(eps), kind, rt_id, bool(want_dg))
        if rest and not rest[0]:
            return
        ctx.save_for_backward(dy.to(_F32).contiguous(), x, g, rstd)

    @staticmethod
    @once_differentiable
    def backward(ctx, ddx, ddg):  # type: ignore[override]
        dy, x, g, rstd = ctx.saved_tensors
        eps, kind, rt_id, want_dg = ctx.cfg
        has_ddg = int(want_dg and ddg is not None)
        if ddx is None and not has_ddg:
            return (None,) * 9
        ddx = _like_x(x, ddx)
        ddg_t = ddg.to(_F32).contiguous() if has_ddg else None
        d_dy, dx2, dg2 = _DBL(dy, x, g, ddx, ddg_t, rstd, float(eps), kind, rt_id, has_ddg)
        need = ctx.needs_input_grad
        return (d_dy if need[0] else None, dx2 if need[1] else None, dg2 if need[2] else None,
                None, None, None, None, None, None)  # fmt: skip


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


def fused_rmsnorm(
    x: Tensor, g: Tensor, rt_id: int, eps: float = EPS, *, kind: str = "hidden"
) -> Tensor:
    """RMSNorm on the fused twice-differentiable kernels: ``y = g * x * (mean(x^2) + eps)^-1/2`` over the last dim, fp32.

    ``kind="hidden"``: ``x (..., D)`` fp32 contiguous. ``kind="query_key"``: ``x (..., H, DH)`` fp32 (the query / key block of the fused
    projection's output, read through its strides) with ONE gain ``g (DH,)``, ``y`` contiguous. Raises :class:`FusedNormShapeError` for
    any input outside the op's table (the call has no other path)."""
    if kind not in KIND_OPS:
        raise ValueError(f"kind must be one of {tuple(KIND_OPS)}, got {kind!r}")
    if not x.is_cuda:
        raise FusedNormShapeError(f"fused norm [{kind}] needs a CUDA tensor, got {x.device}")
    xr = _as_rows(kind, x)
    g = g.contiguous()
    reason = validate_hidden_layout(xr, g) if kind == "hidden" else validate_query_key_layout(xr, g)
    if reason is not None:
        raise FusedNormShapeError(f"fused norm [{kind}]: {reason}")
    y = _FusedRMSNormFn.apply(xr, g, float(eps), kind, rt_id)[0]
    return y if y.shape == x.shape else y.view(x.shape)


allow_in_graph(_FusedRMSNormFn)
allow_in_graph(_FusedRMSNormBwdFn)
