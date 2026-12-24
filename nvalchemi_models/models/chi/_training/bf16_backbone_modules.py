# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bf16-backbone training policy as a training route: :class:`Bf16Backbone`.

``Bf16Backbone().apply(model)`` makes the model compute the policy of :mod:`.bf16_backbone` by swapping the CLASS of the modules
that carry it (the ``Parameter``s are the same objects, so the state dict, the optimizer and the checkpoints are unchanged):

* the pre-attention and pre-MLP norms of every decoder layer (:class:`Bf16Norm`, ``kind="hidden"``): bf16 out of the fp32 stream;
* the attention's input projections: ONE bf16 GEMM per side over ``[q | rad_q]`` and ``[k | v | rad_k]``
  (:class:`Bf16FusedProjection`, in the slots the inference fusion uses), then bf16 q / k norms (:class:`Bf16Norm`,
  ``kind="head"``);
* the output projection (:class:`Bf16OutProjection`): bf16 GEMM of the rounded kernel output, cast to fp32;
* the MLP (:class:`Bf16Mlp`): ``[gate | up]`` in one bf16 GEMM, SwiGLU rounded once, the down GEMM's bf16 output cast to fp32.

The post-attention and post-MLP norms, the residual adds and the final norm stay fp32: the residual stream is fp32. The policy
applies in both modes once the route is applied (no ``training`` branch); a model without the route is unchanged. The weight
gradients are fp32 (``fp32_wgrad``) on a model with direct heads and the plain-cast, twice differentiable form on a model with
gradient heads (``direct_forces=False``).

LoRA (``nvalchemi_models.models.chi._layers.lora``) rides the route: a decoder linear may carry a :class:`LoRAWeight`
parametrization. Its ``weight`` is composed by the parametrization in fp32, ``W + scale * B @ A`` with ``W`` the frozen fp32 master
and the factors fp32 masters, and every GEMM of the route rounds that sum once to bf16, exactly as it rounds a plain master (one
bf16 rounding of the weight per GEMM, the policy's rounding point). The weight gradient (fp32, ``fp32_wgrad``) is taken with respect
to the composed weight and reaches ``A`` / ``B`` through the parametrization; ``W`` gets none (the parametrization detaches it).
:func:`round_weights_to_bf16_` rounds the frozen base (``parametrizations.weight.original``), never the factors.

A faster implementation of a norm or of the MLP activation attaches to one plain attribute: :attr:`Bf16Norm.fused` and
:attr:`Bf16Mlp.fused_swiglu` (``None`` = the torch operations here). They are set when the route that provides them is applied,
after this one, and never change per call.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils import parametrize

from nvalchemi_models.models.chi._layers.lora import LoRAWeight
from nvalchemi_models.models.chi._network import ChiAttention, ChiDecoderLayer, ChiMLP, ChiRMSNorm
from nvalchemi_models.models.chi._training.bf16_backbone import (
    BF16,
    linear_bf16,
    rms_norm_bf16,
    swiglu_bf16,
)

__all__ = [
    "Bf16Attention",
    "Bf16Backbone",
    "Bf16FusedProjection",
    "Bf16Mlp",
    "Bf16Norm",
    "Bf16OutProjection",
    "round_weights_to_bf16_",
]


class Bf16Norm(ChiRMSNorm):
    """An RMSNorm with a bf16 output (:func:`rms_norm_bf16`); the module keeps its gain ``Parameter``.

    ``kind`` is ``"hidden"`` (the fp32 residual stream, ``(P, N, D)``) or ``"head"`` (a bf16 strided view ``(P, N, H, DH)`` of the
    fused projection output). ``fused``, when set, is ``fused(x, weight, eps) -> y``: it replaces the torch operations and returns a
    fresh bf16 tensor of ``x``'s shape."""

    kind: str = "hidden"
    fused: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None = None

    @torch.autocast("cuda", enabled=False)
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.fused is not None:
            return self.fused(input, self.weight, self.eps)
        return rms_norm_bf16(input, self.weight, self.eps)


class Bf16FusedProjection(nn.Module):
    """One bf16 GEMM over the weights of the given linear layers, concatenated along the output rows (``(..., sum N_i)`` bf16 out).

    The layers are referenced, not registered: this module has no ``Parameter`` of its own, so the state dict does not change."""

    def __init__(self, linears: tuple[nn.Linear, ...], fp32_wgrad: bool) -> None:
        super().__init__()
        self._linears = tuple(linears)
        self.fp32_wgrad = bool(fp32_wgrad)

    def forward(self, x16: torch.Tensor) -> torch.Tensor:
        return linear_bf16(x16, [m.weight for m in self._linears], fp32_wgrad=self.fp32_wgrad)


class Bf16OutProjection(nn.Linear):
    """The attention output projection: the input rounded to bf16, a bf16 GEMM with the fp32 master, an fp32 result."""

    fp32_wgrad: bool = True

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return linear_bf16(input.to(BF16), self.weight, fp32_wgrad=self.fp32_wgrad).float()


class Bf16Mlp(ChiMLP):
    """``down(silu(gate) * up)`` with ``[gate | up]`` as one bf16 GEMM, SwiGLU rounded once, the down GEMM's output cast to fp32.

    ``fused_swiglu``, when set, is ``fused_swiglu(gate_up) -> hidden`` on the bf16 ``(..., 2I)`` buffer (bf16 ``(..., I)`` out)."""

    fp32_wgrad: bool = True
    fused_swiglu: Callable[[torch.Tensor], torch.Tensor] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = linear_bf16(
            x, [self.gate_proj.weight, self.up_proj.weight], fp32_wgrad=self.fp32_wgrad
        )
        if self.fused_swiglu is not None:
            hidden = self.fused_swiglu(gate_up)
        else:
            hidden = swiglu_bf16(*gate_up.chunk(2, dim=-1))
        return linear_bf16(hidden, self.down_proj.weight, fp32_wgrad=self.fp32_wgrad).float()


class Bf16Attention(ChiAttention):
    """:class:`ChiAttention` whose list-attention tail keeps the branch output fp32.

    The layer input of the policy is the bf16 pre-norm output, and the attention tail takes the branch dtype from its input
    (``res_dtype = hidden_states.dtype``): left alone it would round the fp32 output projection back to bf16. The fused list path
    reads only the dtype of ``hidden_states`` once the gate projections are given, so a zero-size fp32 carrier stands in.
    ``bf16_backbone`` makes the dir-value readout a bf16 GEMM (:func:`dir_value_readout_mode`)."""

    bf16_backbone = True

    def _list_group_attention_fused(
        self, hidden_states: torch.Tensor, *args, gate_proj: tuple | None = None, **kwargs
    ):
        if gate_proj is None:
            raise RuntimeError(
                "the bf16 backbone projects the radial gates in its fused input GEMM; none were given"
            )
        carrier = hidden_states.new_zeros((), dtype=torch.float32)
        return super()._list_group_attention_fused(carrier, *args, gate_proj=gate_proj, **kwargs)


def _plain_or_lora(m: nn.Module) -> bool:
    """A plain ``nn.Linear``, or one whose only parametrization is LoRA's on ``weight`` (torch's parametrized subclass of
    ``nn.Linear`` itself)."""
    if type(m) is nn.Linear:
        return True
    return (
        parametrize.is_parametrized(m)
        and type(m).__bases__ == (nn.Linear,)
        and set(m.parametrizations.keys()) == {"weight"}
        and all(isinstance(p, LoRAWeight) for p in m.parametrizations.weight)
    )


def _master(lin: nn.Module) -> torch.Tensor:
    """The fp32 master of a linear's weight: the Parameter itself, or the frozen original under a LoRA parametrization."""
    return (
        lin.parametrizations.weight.original
        if parametrize.is_parametrized(lin, "weight")
        else lin.weight
    )


def _swap_class(mod: nn.Module, cls: type) -> None:
    """``mod.__class__ = cls``, keeping a parametrization: a parametrized module's class is torch's subclass carrying the
    ``weight`` property; it is rebuilt on ``cls`` (so ``remove_parametrizations`` leaves a plain ``cls``)."""
    if not parametrize.is_parametrized(mod):
        mod.__class__ = cls
        return
    skip = ("__dict__", "__weakref__", "__module__", "__qualname__", "__doc__")
    ns = {k: v for k, v in vars(type(mod)).items() if k not in skip}
    mod.__class__ = type(f"Parametrized{cls.__name__}", (cls,), ns)


def _refusal(layer: ChiDecoderLayer) -> str | None:
    """Why ``layer`` cannot run the policy, or None."""
    attn, mlp = layer.self_attn, layer.mlp
    gate = [attn.rad_q, attn.rad_k] if getattr(attn, "radial_gate", 0) > 0 else []
    linears = [
        attn.q_proj,
        attn.k_proj,
        attn.v_proj,
        attn.o_proj,
        *gate,
        mlp.gate_proj,
        mlp.up_proj,
        mlp.down_proj,
    ]
    if not (getattr(attn, "head_groups", False) and getattr(attn, "fused_list_attn", False)):
        return (
            "the policy covers the fused list attention layout only (head cutoff groups, a radial gate, the v3 list layer); "
            "the dense torch attention does its core in the model dtype and takes no bf16 projections"
        )
    if getattr(attn, "radial_gate", 0) <= 0:
        return "the radial gate projections are required (they ride in the fused input GEMM)"
    if not all(_plain_or_lora(m) for m in linears):
        return "a decoder linear is not a plain nn.Linear or a LoRA-parametrized one (another route has replaced it)"
    if (
        getattr(attn, "fused_q_proj", None) is not None
        or getattr(attn, "fused_kv_proj", None) is not None
    ):
        return "the inference-fused input projections are present"
    if any(getattr(n, "out_dtype", None) is not None for n in (attn.q_norm, attn.k_norm)):
        return "a q / k norm emits a pinned dtype (serving fast path)"
    return None


@dataclass(frozen=True)
class Bf16Backbone:
    """The bf16-backbone policy as a :class:`TrainingRoute` (see the module docstring). No fields: the weight-gradient form follows
    the model (``direct_forces``)."""

    def apply(self, model: torch.nn.Module) -> str:
        layers = [m for m in model.modules() if isinstance(m, ChiDecoderLayer)]
        if not layers:
            return "bf16 backbone: no decoder layers found, nothing changed"
        if all(isinstance(layer.self_attn, Bf16Attention) for layer in layers):
            return (
                f"bf16 backbone: already applied to {len(layers)} decoder layers, nothing changed"
            )
        for layer in layers:
            reason = _refusal(layer)
            if reason is not None:
                raise NotImplementedError(
                    f"the bf16 backbone does not apply to layer {layer.self_attn.layer_idx}: {reason}"
                )
        direct = bool(getattr(layers[0].self_attn.config, "direct_forces", True))
        for layer in layers:
            attn, mlp = layer.self_attn, layer.mlp
            attn.__class__ = Bf16Attention
            for norm, kind in (
                (layer.input_layernorm, "hidden"),
                (layer.pre_feedforward_layernorm, "hidden"),
                (attn.q_norm, "head"),
                (attn.k_norm, "head"),
            ):
                norm.__class__ = Bf16Norm
                norm.kind = kind
            _swap_class(attn.o_proj, Bf16OutProjection)
            attn.o_proj.fp32_wgrad = direct
            gate = [attn.rad_q] if attn.radial_gate > 0 else []
            attn.fused_q_proj = Bf16FusedProjection((attn.q_proj, *gate), direct)
            attn.fused_kv_proj = Bf16FusedProjection(
                (attn.k_proj, attn.v_proj, *([attn.rad_k] if attn.radial_gate > 0 else [])), direct
            )
            mlp.__class__ = Bf16Mlp
            mlp.fp32_wgrad = direct
        form = "fp32 weight gradients" if direct else "plain-cast weight gradients (gradient heads)"
        return (
            f"bf16 backbone: {len(layers)} decoder layers (bf16 pre-norms, fused [q|rad_q] / [k|v|rad_k] input GEMMs, bf16 q / k "
            f"norms, bf16 output projection and MLP; {form}); the residual stream, the post-norms and the readout stay fp32"
        )


@torch.no_grad()
def round_weights_to_bf16_(model: torch.nn.Module) -> int:
    """Replace the fp32 master of every parameter the policy stores in bf16 by its bf16 rounding: the nine decoder GEMM weights
    (q, k, v, rad_q, rad_k, o, gate, up, down) and the gains of the pre-norms and the q / k norms. A bf16 model builds those
    weights in bf16 and takes ``clone().float()`` as the master, so a fresh run starts there; call this after building the model
    and after a warm start from fp32 weights, never on a full resume (its masters are exact). The post-norm gains, the final norm
    and the readout weight stay as they are. A LoRA-parametrized linear has its frozen base rounded, never the adapter factors.
    Returns the number of elements rounded."""
    done: set[int] = set()
    numel = 0

    def _round(p: torch.Tensor) -> None:
        nonlocal numel
        if id(p) not in done:
            done.add(id(p))
            p.copy_(p.to(BF16).to(p.dtype))
            numel += p.numel()

    for m in model.modules():
        if isinstance(m, Bf16Norm | Bf16OutProjection):
            _round(_master(m))
        elif isinstance(m, Bf16FusedProjection):
            for lin in m._linears:
                _round(_master(lin))
        elif isinstance(m, Bf16Mlp):
            for lin in (m.gate_proj, m.up_proj, m.down_proj):
                _round(_master(lin))
    return numel
