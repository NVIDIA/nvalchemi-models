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
"""The decoder layer linears of ``model.linear_gemm_impl: bf16w`` (bf16 weights x the exactly split fp32 activation).

Plain torch on every device: the same arithmetic on CPU and GPU, no kernel package.

:func:`bf16w_linear`: the weight is rounded to bf16 ONCE per call (``W_b = bf16(W)``; the fp32 master Parameter is untouched, a
bf16 Parameter is taken as-is) and the fp32 activation is split EXACTLY into bf16 terms ``x = x_h + x_l + x_ul``
(:func:`act_split`). The forward is ``y = sum_k x_k W_b^T`` and the activation gradient ``dX = sum_k dY_k W_b`` over the first
``terms`` pieces (``model.linear_act_terms`` 3 | 2 | 1 for the ``a W_b^T`` orientation, ``model.linear_act_terms_dgrad`` for the
``a W_b`` one), computed as ``sum_k fp32(x_k) @ fp32(W_b)`` with TF32 off (:func:`_emulate_mm`): every product of two bf16 values
is exact in fp32, the accumulation is fp32.

The weight gradient goes to the fp32 master Parameter straight through the rounding: ``dW = dY^T X`` on fp32 operands (TF32
off, :func:`weight_gradient`), computed only when the master takes a gradient (a frozen weight, as in inference, pays nothing).
``W_b`` itself enters the GEMMs detached (:func:`bf16w_round_weight`). Bias is added outside the GEMM. Both GEMMs are
``torch.library`` custom ops (opaque to ``torch.compile``) whose backward calls the other op, so the activation gradient is
itself differentiable and a loss on forces and stresses reaches the weights through both ops.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from nvalchemi_models.models.chi._common.opaque import OpaqueKernel, allow_in_graph, tracing
from nvalchemi_models.models.chi._layers.linear.six_term_matmul import bf16_widen

# ``model.linear_gemm_impl``'s ONE vocabulary (ChiSettings and the serving record validate against it)
LINEAR_GEMM_IMPLS = ("torch", "bf16w")
# ``linear_gemm_impl: bf16w``: the exact bf16 activation pieces per GEMM (``model.linear_act_terms`` / ``linear_act_terms_dgrad``)
ACT_TERMS = (1, 2, 3)


def validate_linear_gemm_impl(impl: Any) -> str:
    if impl not in LINEAR_GEMM_IMPLS:
        raise ValueError(f"linear_gemm_impl must be one of {LINEAR_GEMM_IMPLS}, got {impl!r}")
    return str(impl)


def validate_act_terms(terms: Any, *, allow_none: bool = False) -> int | None:
    """``model.linear_act_terms`` (1 | 2 | 3) / ``linear_act_terms_dgrad`` (also ``None`` = same as the forward)."""
    if terms is None and allow_none:
        return None
    if (
        isinstance(terms, bool)
        or not isinstance(terms, int | str)
        or str(terms).strip() not in ("1", "2", "3")
    ):
        raise ValueError(f"linear_act_terms must be one of {ACT_TERMS}, got {terms!r}")
    return int(terms)


# ------------------------------------------------------------------------------------------------- the GEMMs


def act_split(x: torch.Tensor, terms: int = 3) -> tuple[torch.Tensor, ...]:
    """The first ``terms`` bf16 pieces of the EXACT split of fp32 ``x``: ``x_h = bf16(x)``, ``x_l = bf16(x - x_h)``,
    ``x_ul = bf16(x - x_h - x_l)`` (round-to-nearest-even; every residual is exact in fp32).

    For normal fp32 ``x`` with ``|x_ul| >= 2^-133`` (bf16's smallest subnormal step) ``x_h + x_l + x_ul == x`` bitwise:
    ``x - x_h`` spans at most 16 significant bits, ``x - x_h - x_l`` at most 8, which a bf16 holds. Below that (``|x|``
    under ~2^-110) the last piece loses bits; fp32 subnormals are not exact either; ``|x| >= 2^128 (1 - 2^-9)`` rounds
    ``x_h`` to inf (bf16's max is below fp32's) -- none of it occurs for activations or gradients."""
    x = x.float()
    out = []
    r = x
    for _ in range(int(terms)):
        p = r.to(torch.bfloat16)
        out.append(p)
        r = r - bf16_widen(p)
    return tuple(out)


def bf16w_round_weight(w: torch.Tensor) -> torch.Tensor:
    """``W_b``: the bf16 rounding of the fp32 master weight, detached here (the one place the bf16w GEMMs drop the weight from
    autograd; a bf16 Parameter is taken as-is)."""
    with torch.no_grad():
        return w.detach() if w.dtype == torch.bfloat16 else w.detach().to(torch.bfloat16)


def _emulate_mm(a: torch.Tensor, wb_t: torch.Tensor, terms: int) -> torch.Tensor:
    """``sum_k fp32(a_k) @ fp32(wb_t)`` over the first ``terms`` exact bf16 pieces of fp32 ``a`` (:func:`act_split`), ``wb_t`` the bf16
    weight ``(K, N)``, with TF32 off: every product of two bf16 values is exact in fp32, the accumulation is fp32. The pieces'
    products are summed smallest first."""
    pieces = act_split(a, terms)[::-1]
    w32 = wb_t.float()
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        out = None
        for p in pieces:
            y = bf16_widen(p) @ w32
            out = y if out is None else out.add_(y)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    return out


def _bw_gemm(a: torch.Tensor, wb: torch.Tensor, terms: int, trans: int) -> torch.Tensor:
    """``a @ wb^T`` (``trans`` 0, the forward orientation) or ``a @ wb`` (``trans`` 1, the activation gradient), ``a``
    fp32 truncated to ``terms`` exact bf16 pieces, ``wb`` the bf16 weight ``(N, K)``."""
    return _emulate_mm(a, wb.t() if trans == 0 else wb, terms)


def weight_gradient_torch(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``g (R, N)^T @ x (R, K)`` -> ``(N, K)``: the weight gradient of ``y = x W^T``, on fp32 operands with TF32 off."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return g.float().t() @ x.float()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


_WEIGHT_GRADIENT_KERNEL: Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None] | None = None


def register_weight_gradient_kernel(
    kernel: Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None] | None,
) -> None:
    """Route the weight gradient of the bf16w linears to ``kernel(g, x)``, which returns ``None`` for a GEMM it does not admit
    (that call takes :func:`weight_gradient_torch`); ``None`` restores the torch route. One process-wide registration, made by
    the route that owns the kernel."""
    global _WEIGHT_GRADIENT_KERNEL
    _WEIGHT_GRADIENT_KERNEL = kernel


def weight_gradient(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The weight gradient ``g^T x`` of a bf16w linear: the registered kernel where it admits the GEMM, else torch."""
    if _WEIGHT_GRADIENT_KERNEL is not None:
        out = _WEIGHT_GRADIENT_KERNEL(g, x)
        if out is not None:
            return out
    return weight_gradient_torch(g, x)


@torch.library.custom_op("chi::bf16w_lin_fwd", mutates_args=())
def _bw_fwd(x: torch.Tensor, w: torch.Tensor, wb: torch.Tensor, tf: int, td: int) -> torch.Tensor:
    return _bw_gemm(x, wb, tf, 0).contiguous()


@_bw_fwd.register_fake
def _(x, w, wb, tf, td):
    return x.new_empty((x.shape[0], wb.shape[0]), dtype=torch.float32)


@torch.library.custom_op("chi::bf16w_lin_dgrad", mutates_args=())
def _bw_dgrad(g: torch.Tensor, w: torch.Tensor, wb: torch.Tensor, tf: int, td: int) -> torch.Tensor:
    return _bw_gemm(g, wb, td, 1).contiguous()


@_bw_dgrad.register_fake
def _(g, w, wb, tf, td):
    return g.new_empty((g.shape[0], wb.shape[1]), dtype=torch.float32)


def _bw_setup(ctx, inputs, output) -> None:
    a, w, wb, tf, td = inputs
    ctx.terms, ctx.w_dtype = (tf, td), w.dtype
    # the activation is kept only for the weight gradient: a frozen master (inference) saves nothing extra
    ctx.save_for_backward(wb, w, a if w.requires_grad else None)


def _bw_fwd_backward(ctx, gy):
    # y = x W_b^T: dx = gy W_b (dgrad terms), dW = gy^T x (straight through the rounding to the master)
    wb, w, x = ctx.saved_tensors
    gx = _bw_dgrad(gy, w, wb, *ctx.terms) if ctx.needs_input_grad[0] else None
    gw = weight_gradient(gy, x).to(ctx.w_dtype) if ctx.needs_input_grad[1] else None
    return gx, gw, None, None, None


def _bw_dgrad_backward(ctx, gz):
    # z = g W_b: dg = gz W_b^T (forward terms), dW = g^T gz
    wb, w, g = ctx.saved_tensors
    gg = _bw_fwd(gz, w, wb, *ctx.terms) if ctx.needs_input_grad[0] else None
    gw = weight_gradient(g, gz).to(ctx.w_dtype) if ctx.needs_input_grad[1] else None
    return gg, gw, None, None, None


_bw_fwd.register_autograd(_bw_fwd_backward, setup_context=_bw_setup)
_bw_dgrad.register_autograd(_bw_dgrad_backward, setup_context=_bw_setup)


# ------------------------------------------------------------------------------------------ traced (compiled vjp) route
# The ``chi::bf16w_lin_*`` ops above carry ``register_autograd``: functorch (``torch.func.vjp`` inside the compiled
# gradient-force split) rejects the autograd function that generates. Under tracing / a functorch transform the layer
# linear therefore runs the SAME GEMMs as plain opaque ops (no autograd registration) inside ``setup_context``-form
# Functions registered with ``allow_in_graph`` (``opaque`` module docstring). Same math as the ops above (forward,
# activation gradient and its derivative), bitwise.
def _t_bw_fwd_launch(x: torch.Tensor, wb: torch.Tensor, tf: int) -> torch.Tensor:
    return _bw_gemm(x, wb, tf, 0).contiguous()


def _t_bw_fwd_fake(x, wb, tf):
    return x.new_empty((x.shape[0], wb.shape[0]), dtype=torch.float32)


def _t_bw_dgrad_launch(g: torch.Tensor, wb: torch.Tensor, td: int) -> torch.Tensor:
    return _bw_gemm(g, wb, td, 1).contiguous()


def _t_bw_dgrad_fake(g, wb, td):
    return g.new_empty((g.shape[0], wb.shape[1]), dtype=torch.float32)


def _t_weight_gradient_launch(g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return weight_gradient(g, x).contiguous()


def _t_weight_gradient_fake(g, x):
    return g.new_empty((g.shape[1], x.shape[1]), dtype=torch.float32)


_T_BW_FWD = OpaqueKernel("bw_t_fwd", _t_bw_fwd_launch, _t_bw_fwd_fake)
_T_BW_DGRAD = OpaqueKernel("bw_t_dgrad", _t_bw_dgrad_launch, _t_bw_dgrad_fake)
_T_WGRAD = OpaqueKernel("bw_t_wgrad", _t_weight_gradient_launch, _t_weight_gradient_fake)


class _TDgradFn(torch.autograd.Function):
    """z = g W_b (dgrad terms): the backward of the forward's backward (dg = dz W_b^T, dW = g^T dz)."""

    @staticmethod
    def forward(g, w, wb, tf, td):  # type: ignore[override]
        return _T_BW_DGRAD(g, wb, td)

    @staticmethod
    def setup_context(ctx, inputs, output):
        g, w, wb, tf, td = inputs
        ctx.tf, ctx.w_dtype = tf, w.dtype
        ctx.save_for_backward(wb, g if w.requires_grad else None)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gz):  # type: ignore[override]
        wb, g = ctx.saved_tensors
        gg = _T_BW_FWD(gz, wb, ctx.tf) if ctx.needs_input_grad[0] else None
        gw = _T_WGRAD(g, gz).to(ctx.w_dtype) if ctx.needs_input_grad[1] else None
        return gg, gw, None, None, None


class _TFwdFn(torch.autograd.Function):
    """y = x W_b^T (forward terms); dx = gy W_b (dgrad terms), dW = gy^T x."""

    @staticmethod
    def forward(x, w, wb, tf, td):  # type: ignore[override]
        return _T_BW_FWD(x, wb, tf)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, w, wb, tf, td = inputs
        ctx.terms, ctx.w_dtype = (tf, td), w.dtype
        ctx.save_for_backward(wb, w, x if w.requires_grad else None)

    @staticmethod
    def backward(ctx, gy):  # type: ignore[override]
        wb, w, x = ctx.saved_tensors
        gx = _TDgradFn.apply(gy, w, wb, *ctx.terms) if ctx.needs_input_grad[0] else None
        gw = _T_WGRAD(gy, x).to(ctx.w_dtype) if ctx.needs_input_grad[1] else None
        return gx, gw, None, None, None


allow_in_graph(_TDgradFn)
allow_in_graph(_TFwdFn)


def _traced_route(x: torch.Tensor) -> bool:
    """Inside ``torch.compile`` tracing or a ``torch.func`` transform (the compiled / eager vjp split)."""
    if tracing(x):
        return True
    try:
        return torch._C._functorch.peek_interpreter_stack() is not None
    except AttributeError:  # pragma: no cover - older torch
        return False


def bf16w_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """True when a layer linear should take :func:`bf16w_linear`: fp32 input, fp32 or bf16 2-D weight, no autocast."""
    if (
        x.dtype != torch.float32
        or weight.dtype not in (torch.float32, torch.bfloat16)
        or weight.dim() != 2
    ):
        return False
    return not torch.is_autocast_enabled("cuda" if x.is_cuda else "cpu")


def bf16w_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    terms: int = 3,
    terms_dgrad: int | None = None,
) -> torch.Tensor:
    """``F.linear(x, bf16(weight), bias)`` with the activation-split GEMMs (module docstring): forward ``sum_k x_k W_b^T`` over
    ``terms`` pieces, activation gradient ``sum_k dY_k W_b`` over ``terms_dgrad`` (default ``terms``) pieces. ``W_b`` is rounded
    once per call and saved for the backward (2 bytes / parameter). Differentiable in ``x`` (the activation gradient included),
    ``bias`` and, when the master takes a gradient, ``weight`` (:func:`weight_gradient`, straight through the rounding). Inputs outside :func:`bf16w_applies`: ``F.linear``."""
    if not bf16w_applies(x, weight):
        return torch.nn.functional.linear(x, weight, bias)
    tf = validate_act_terms(terms)
    td = tf if terms_dgrad is None else validate_act_terms(terms_dgrad)
    shape = x.shape
    a = x.reshape(-1, shape[-1])
    wb = bf16w_round_weight(weight)
    y = (_TFwdFn.apply if _traced_route(a) else _bw_fwd)(a, weight, wb, tf, td)
    y = y.reshape(*shape[:-1], weight.shape[0])
    if bias is not None:
        y = y + bias
    return y


# ------------------------------------------------------------------------------------------------- HF wiring

# the decoder-layer projections of the HF model (ChiAttention / ChiMLP)
LAYER_LINEAR_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "rad_q",
    "rad_k",
)


class Bf16wLayerLinear(torch.nn.Linear):
    """``nn.Linear`` whose forward runs :func:`bf16w_linear` when :func:`bf16w_applies` (else plain ``nn.Linear``), with the
    activation term counts of ``act_terms``. Built by :meth:`wrap` around an existing layer, SHARING its Parameters (same
    state-dict keys and checkpoints)."""

    @classmethod
    def wrap(cls, linear: torch.nn.Linear) -> Bf16wLayerLinear:
        m = cls.__new__(cls)
        torch.nn.Module.__init__(m)
        m.in_features, m.out_features = linear.in_features, linear.out_features
        m.weight = linear.weight
        m.bias = linear.bias
        m.__dict__.update(
            {
                k: v
                for k, v in linear.__dict__.items()
                if k not in m.__dict__ and not k.startswith("_")
            }
        )
        return m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if bf16w_applies(x, self.weight):
            tf, td = getattr(self, "act_terms", (3, 3))
            return bf16w_linear(x, self.weight, self.bias, terms=tf, terms_dgrad=td)
        return super().forward(x)


def resolve_act_terms(
    terms: Any = None, terms_dgrad: Any = None, config: Any = None
) -> tuple[int, int]:
    """``(forward terms, dgrad terms)``: explicit arguments first, else ``config.linear_act_terms`` /
    ``config.linear_act_terms_dgrad`` (an ``ChiSettings``), else 3; the dgrad count defaults to the forward one."""
    if terms is None:
        terms = getattr(config, "linear_act_terms", 3) if config is not None else 3
    if terms_dgrad is None and config is not None:
        terms_dgrad = getattr(config, "linear_act_terms_dgrad", None)
    tf = validate_act_terms(terms)
    td = validate_act_terms(terms_dgrad, allow_none=True)
    return tf, (tf if td is None else td)


def convert_layer_linears(
    model: torch.nn.Module,
    impl: str,
    names=LAYER_LINEAR_NAMES,
    *,
    act_terms: int | None = None,
    act_terms_dgrad: int | None = None,
) -> int:
    """``linear_gemm_impl`` on an HF ``ChiForAtomisticsBase`` / ``ChiBackbone``: ``torch`` is a no-op (returns 0); ``bf16w``
    makes every plain ``nn.Linear`` named in ``names`` under a decoder layer (``ChiDecoderLayer``) a :class:`Bf16wLayerLinear`
    sharing its Parameters. The term counts come from the arguments, else from ``model.config`` (``linear_act_terms`` /
    ``linear_act_terms_dgrad``, :func:`resolve_act_terms`). Re-running it on an already converted model re-targets the existing
    wrappers' terms. Returns the number of converted (or re-targeted) modules."""
    if validate_linear_gemm_impl(impl) == "torch":
        return 0
    terms = resolve_act_terms(act_terms, act_terms_dgrad, getattr(model, "config", None))
    n = 0
    for layer in model.modules():
        if type(layer).__name__ != "ChiDecoderLayer":
            continue
        for parent in layer.modules():
            for name, child in list(parent.named_children()):
                if name not in names:
                    continue
                if type(child) is torch.nn.Linear:
                    wrapped = Bf16wLayerLinear.wrap(child)
                    setattr(parent, name, wrapped)
                elif isinstance(child, Bf16wLayerLinear):
                    wrapped = child
                else:
                    continue
                wrapped.act_terms = terms
                n += 1
    return n


def restore_layer_linears(model: torch.nn.Module) -> int:
    """Undo :func:`convert_layer_linears` (plain ``nn.Linear`` modules sharing the same Parameters)."""
    n = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, Bf16wLayerLinear):
                lin = torch.nn.Linear.__new__(torch.nn.Linear)
                torch.nn.Module.__init__(lin)
                lin.in_features, lin.out_features = child.in_features, child.out_features
                lin.weight, lin.bias = child.weight, child.bias
                setattr(parent, name, lin)
                n += 1
    return n
