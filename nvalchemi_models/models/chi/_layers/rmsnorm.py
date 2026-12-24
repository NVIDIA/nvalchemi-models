# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row RMSNorm for Chi's inference norms: cuDNN (frontend graph API) where it wins, else torch.

:func:`rms_norm` is the dispatcher ``ChiRMSNorm`` calls on CUDA in eval mode. It runs cuDNN's rmsnorm
(:func:`cudnn_rms_norm`) when :func:`cudnn_available` and the weight is fp32, else ``torch.nn.functional.rms_norm``.
``out_dtype`` fuses the cast to the consumer's dtype into the norm (the list kernels take bf16 q / k).

 The per-head q / k norm over
``(N * 24, 128)`` fp32 takes 2.02 ms in torch's fused ``F.rms_norm`` (5.8x off HBM bandwidth; 2.8 ms on the strided
slice of the fused projection GEMM, 3.4 ms with a bf16 input) and 0.39 ms in cuDNN's rmsnorm (1.1x the roofline);
TransformerEngine 0.49, apex 1.8. The 2048-wide layer norms are at the roofline in torch already (0.28 ms) and stay
there in cuDNN."""

from __future__ import annotations

import torch
import torch.utils.checkpoint

try:
    import cudnn as _cudnn  # nvidia-cudnn-frontend

    _HAVE = hasattr(_cudnn, "pygraph") and hasattr(_cudnn, "norm_forward_phase")
except Exception:  # noqa: BLE001
    _cudnn = None
    _HAVE = False

_ENABLED = True  # ``set_cudnn_enabled(False)``: the torch norm everywhere
MAX_ROWS = 1 << 20  # rows per cuDNN graph (the 2.4M-row q / k norm runs as 3 launches)
# torch's fused kernel is at the roofline on wide rows (B300, 100k rows: D 2048 torch 0.28 vs cuDNN 0.35 ms, D 768 equal);
# cuDNN wins on the narrow per-head rows (D 128: 0.39 vs 2.0). Route by width. Never by SIZE: that made the single-GPU
# reference (all rows) and a graph-parallel rank (its owned rows) pick different kernels for the same norm and broke the
# bit-exact parity invariant.
CUDNN_MAX_D = 1023
_HANDLES: dict[int, object] = {}
_GRAPHS: dict[tuple, object] = {}
_EPS: dict[float, torch.Tensor] = {}  # pass-by-value eps tensors (host), one per value
_DISABLED_REASON: str | None = None

# activation checkpointing (torch.utils.checkpoint, use_reentrant=False) stops a recompute early by raising through
# the recomputed forward; swallowing that here would disable cuDNN and let the torch fallback pack a tensor into a
# frame that already stopped
_CHECKPOINT_CONTROL: tuple[type[BaseException], ...] = tuple(
    t
    for t in (
        getattr(torch.utils.checkpoint, "_StopRecomputationError", None),
        getattr(torch.utils.checkpoint, "CheckpointError", None),
    )
    if t is not None
)


def set_cudnn_enabled(on: bool) -> None:
    global _ENABLED
    _ENABLED = bool(on)


def cudnn_available(x: torch.Tensor, out_dtype: torch.dtype | None = None) -> bool:
    """cuDNN for the narrow rows, and for ANY width when the caller wants a different output dtype (the norm then
    fuses the cast its bf16 consumer would otherwise pay as a separate pass)."""
    return (
        _ENABLED
        and _HAVE
        and _DISABLED_REASON is None
        and x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16)
        and (int(x.shape[-1]) <= CUDNN_MAX_D or (out_dtype is not None and out_dtype != x.dtype))
        and not torch.compiler.is_compiling()
    )


def _dt(t: torch.dtype):
    return _cudnn.data_type.BFLOAT16 if t == torch.bfloat16 else _cudnn.data_type.FLOAT


def _handle(device: torch.device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    h = _HANDLES.get(idx)
    if h is None:
        with torch.cuda.device(idx):
            h = _cudnn.create_handle()
        _HANDLES[idx] = h
    return h


class _Fwd:
    """cuDNN forward graph for ``rows x d`` (contiguous), in / out dtypes, optional inverse-RMS output."""

    def __init__(
        self,
        rows: int,
        d: int,
        in_dtype: torch.dtype,
        out_dtype: torch.dtype,
        training: bool,
        device,
    ):
        self.handle = _handle(device)
        g = _cudnn.pygraph(
            intermediate_data_type=_cudnn.data_type.FLOAT,
            compute_data_type=_cudnn.data_type.FLOAT,
            handle=self.handle,
        )
        self.X = g.tensor(
            name="X", dim=[rows, d, 1, 1], stride=[d, 1, 1, 1], data_type=_dt(in_dtype)
        )
        self.S = g.tensor(
            name="S", dim=[1, d, 1, 1], stride=[d, 1, 1, 1], data_type=_cudnn.data_type.FLOAT
        )
        self.E = g.tensor(
            name="E",
            dim=[1, 1, 1, 1],
            stride=[1, 1, 1, 1],
            data_type=_cudnn.data_type.FLOAT,
            is_pass_by_value=True,
        )
        phase = (
            _cudnn.norm_forward_phase.TRAINING if training else _cudnn.norm_forward_phase.INFERENCE
        )
        self.Y, self.INV = g.rmsnorm(
            name="rms", norm_forward_phase=phase, input=self.X, scale=self.S, epsilon=self.E
        )
        self.Y.set_output(True).set_data_type(_dt(out_dtype))
        if training:
            self.INV.set_output(True).set_data_type(_cudnn.data_type.FLOAT)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([_cudnn.heur_mode.A])
        g.check_support()
        g.build_plans()
        self.g, self.training = g, training
        self.ws = torch.empty(max(int(g.get_workspace_size()), 1), dtype=torch.uint8, device=device)
        self._stream = None

    def run(self, x, w, eps_t, y, inv):
        feed = {self.X: x, self.S: w, self.E: eps_t, self.Y: y}
        if self.training:
            feed[self.INV] = inv
        st = torch.cuda.current_stream(x.device).cuda_stream
        if (
            st != self._stream
        ):  # cuDNN's handle follows torch's current stream (CUDA-graph capture included)
            _cudnn.set_stream(handle=self.handle, stream=st)
            self._stream = st
        self.g.execute(feed, self.ws, handle=self.handle)


class _Bwd:
    def __init__(
        self,
        rows: int,
        d: int,
        in_dtype: torch.dtype,
        out_dtype: torch.dtype,
        want_dw: bool,
        device,
    ):
        self.handle = _handle(device)
        g = _cudnn.pygraph(
            intermediate_data_type=_cudnn.data_type.FLOAT,
            compute_data_type=_cudnn.data_type.FLOAT,
            handle=self.handle,
        )
        self.X = g.tensor(
            name="X", dim=[rows, d, 1, 1], stride=[d, 1, 1, 1], data_type=_dt(in_dtype)
        )
        self.DY = g.tensor(
            name="DY", dim=[rows, d, 1, 1], stride=[d, 1, 1, 1], data_type=_dt(out_dtype)
        )
        self.S = g.tensor(
            name="S", dim=[1, d, 1, 1], stride=[d, 1, 1, 1], data_type=_cudnn.data_type.FLOAT
        )
        self.INV = g.tensor(
            name="INV", dim=[rows, 1, 1, 1], stride=[1, 1, 1, 1], data_type=_cudnn.data_type.FLOAT
        )
        self.DX, self.DS, _ = g.rmsnorm_backward(
            name="rmsb",
            grad=self.DY,
            input=self.X,
            scale=self.S,
            inv_variance=self.INV,
            has_dbias=False,
        )
        self.DX.set_output(True).set_data_type(_dt(in_dtype))
        self.DS.set_output(True).set_data_type(_cudnn.data_type.FLOAT)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([_cudnn.heur_mode.A])
        g.check_support()
        g.build_plans()
        self.g = g
        self.ws = torch.empty(max(int(g.get_workspace_size()), 1), dtype=torch.uint8, device=device)
        self._stream = None

    def run(self, x, dy, w, inv, dx, ds):
        st = torch.cuda.current_stream(x.device).cuda_stream
        if st != self._stream:
            _cudnn.set_stream(handle=self.handle, stream=st)
            self._stream = st
        self.g.execute(
            {self.X: x, self.DY: dy, self.S: w, self.INV: inv, self.DX: dx, self.DS: ds},
            self.ws,
            handle=self.handle,
        )


def _graph(kind: str, rows: int, d: int, in_dtype, out_dtype, flag: bool, device):
    key = (kind, rows, d, in_dtype, out_dtype, flag, device.index)
    g = _GRAPHS.get(key)
    if g is None:
        g = (_Fwd if kind == "fwd" else _Bwd)(rows, d, in_dtype, out_dtype, flag, device)
        _GRAPHS[key] = g
    return g


def _chunks(rows: int) -> list[tuple[int, int]]:
    n = (rows + MAX_ROWS - 1) // MAX_ROWS
    out, a = [], 0
    for i in range(n):
        b = rows * (i + 1) // n
        out.append((a, b))
        a = b
    return out


class _CudnnRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype):  # type: ignore[override]
        rows, d = x2.shape
        training = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        y = torch.empty((rows, d), dtype=out_dtype, device=x2.device)
        inv = torch.empty((rows,), dtype=torch.float32, device=x2.device) if training else None
        eps_t = _EPS.get(float(eps))
        if eps_t is None:
            eps_t = _EPS[float(eps)] = torch.full((1, 1, 1, 1), float(eps), dtype=torch.float32)
        w = weight.detach()
        if w.dtype != torch.float32 or not w.is_contiguous():
            w = w.float().contiguous()
        for a, b in _chunks(rows):
            _graph("fwd", b - a, d, x2.dtype, out_dtype, training, x2.device).run(
                x2[a:b], w, eps_t, y[a:b], None if inv is None else inv[a:b]
            )
        if training:
            ctx.save_for_backward(x2, w, inv)
            ctx.out_dtype = out_dtype
        return y

    @staticmethod
    def backward(ctx, g: torch.Tensor):  # type: ignore[override]
        x2, w, inv = ctx.saved_tensors
        rows, d = x2.shape
        g = g.contiguous().to(ctx.out_dtype)
        dx = torch.empty_like(x2)
        ds = torch.zeros((d,), dtype=torch.float32, device=x2.device)
        ds_part = torch.empty((d,), dtype=torch.float32, device=x2.device)
        want_dw = bool(ctx.needs_input_grad[1])
        for a, b in _chunks(rows):
            _graph("bwd", b - a, d, x2.dtype, ctx.out_dtype, True, x2.device).run(
                x2[a:b], g[a:b], w, inv[a:b], dx[a:b], ds_part
            )
            if want_dw:
                ds += ds_part
        return dx, (ds if want_dw else None), None, None


def cudnn_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """``F.rms_norm(x, (D,), weight, eps)`` on cuDNN; ``out_dtype`` lets a bf16 consumer skip a cast. Falls back to
    torch (and disables cuDNN for the process, warning once) if cuDNN refuses a graph."""
    global _DISABLED_REASON
    d = int(x.shape[-1])
    out_dtype = out_dtype or x.dtype
    x2 = x.reshape(-1, d)  # the strided q / k slice is copied here (reshape of a non-dense view)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    try:
        y = _CudnnRMSNorm.apply(x2, weight, float(eps), out_dtype)
    except Exception as e:  # noqa: BLE001 -- an unsupported shape / build falls back for good
        if isinstance(e, _CHECKPOINT_CONTROL):
            raise  # the checkpoint recompute's early stop, not a cuDNN failure
        import warnings

        _DISABLED_REASON = f"{type(e).__name__}: {str(e)[:160]}"
        warnings.warn(
            f"cuDNN rmsnorm disabled for this process ({_DISABLED_REASON}); torch F.rms_norm instead",
            stacklevel=2,
        )
        return torch.nn.functional.rms_norm(x, (d,), weight, eps).to(out_dtype)
    return y.view(*x.shape[:-1], d)


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float | None, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """``F.rms_norm(x, (D,), weight, eps)`` in ``out_dtype`` (default: x's): cuDNN's rmsnorm when
    :func:`cudnn_available` (the off-the-shelf kernel at the bandwidth roofline on narrow rows), else torch. A bf16
    ``out_dtype`` from an fp32 input is what the list kernels consume: one fused pass (B300, 100k atoms: 1.06 ms)
    instead of an fp32 norm plus a cast, or a bf16-input norm (2.9 ms in cuDNN, 3.4 in torch)."""
    if eps is None:
        eps = torch.finfo(x.dtype).eps
    if weight is not None and weight.dtype == torch.float32 and cudnn_available(x, out_dtype):
        return cudnn_rms_norm(x, weight, float(eps), out_dtype)
    y = torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, eps)
    return y if out_dtype in (None, y.dtype) else y.to(out_dtype)
