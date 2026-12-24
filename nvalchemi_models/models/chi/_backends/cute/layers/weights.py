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

"""Layer weights of the release layer bundle: the plain per-layer dict, the resident pack, the HF state-dict helper.

``prepare_layer_weights`` is a pure function from the per-layer dict of tensors (keys below, the HF module names) to the
phase layouts the kernels read: ONE resident bf16 pack of the GEMM weights (both precision classes read it; the class only
changes the activation split), fp32 norm gains, the two attention envelope parameter rows. No model type is involved.

Per-layer dict keys (relative to the layer prefix, e.g. ``model.layers.3.``)::

    input_layernorm.weight  post_attention_layernorm.weight  pre_feedforward_layernorm.weight
    post_feedforward_layernorm.weight                                   (D,) RMSNorm gains
    self_attn.q_proj.weight  self_attn.k_proj.weight  self_attn.v_proj.weight          (H*DH, D)
    self_attn.rad_q.weight   self_attn.rad_k.weight                                    (GW, D), GW = HL * 64 (radial gate)
    self_attn.o_proj.weight                                                            (D, H*DH)
    self_attn.q_norm.weight  self_attn.k_norm.weight                                   (DH,) per-head q / k norm gains
    self_attn.dir_value_proj_weight                                    (D, >= HL * 19) dir-value readout
    self_attn.envelope.cutoff                       (1,)  list-group cutoff (clamped to [1, caps[0]])
    self_attn.envelope.envelope.raw_alpha_cutoff    (1,)  softplus + clamp -> alpha
    self_attn.envelope.envelope.raw_beta_cutoff     (1,)
    self_attn.head_envelopes.cutoff                 (G,)  per-group cutoffs; the dense group is index 1 (clamped to caps[1])
    self_attn.head_envelopes.raw_alpha_cutoff       (G,)
    self_attn.head_envelopes.raw_beta_cutoff        (G,)
    mlp.gate_proj.weight  mlp.up_proj.weight        (I, D)
    mlp.down_proj.weight                            (D, I)

``next_norm``: the NEXT layer's ``input_layernorm.weight``, or the model's final ``norm.weight`` after the last layer
(the row phase that closes a layer emits the next norm, folded).

Imports only stdlib and torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from nvalchemi_models.models.chi._backends.cute.gemm.pack import WeightPack, prepare
from nvalchemi_models.models.chi._backends.cute.gemm.spec import BLK, CD, CH, NB, Precision
from nvalchemi_models.models.chi._backends.cute.planning.contracts import (
    BundleUnsupported,
    ModelSpec,
)

__all__ = [
    "LAYER_KEYS",
    "LayerConsts",
    "LayerPacks",
    "LayerWeights",
    "layer_packs",
    "layer_state_dict",
    "layer_weight_pack",
    "layer_weights_from_state_dict",
    "prepare_layer_weights",
]

LAYER_KEYS = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.rad_q.weight",
    "self_attn.rad_k.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "self_attn.dir_value_proj_weight",
    "self_attn.envelope.cutoff",
    "self_attn.envelope.envelope.raw_alpha_cutoff",
    "self_attn.envelope.envelope.raw_beta_cutoff",
    "self_attn.head_envelopes.cutoff",
    "self_attn.head_envelopes.raw_alpha_cutoff",
    "self_attn.head_envelopes.raw_beta_cutoff",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


@dataclass(frozen=True)
class LayerConsts:
    """Scalars of a layer that are config values, not weights (model side: ``ChiSettings``).

    Attributes:
        eps: RMSNorm epsilon (``rms_norm_eps``).
        bias_min_value: ``linear_bias_min_value`` (the ``m`` of the image-list bias; negative).
        dv_cubic_scale: ``attn_dir_value_cubic_scale``.
        alpha_beta_min / alpha_beta_max: The softplus clamp range of the envelope exponents (``LearnableEnvelope``: 3, 9).
    """

    eps: float = 1e-6
    bias_min_value: float = -23.0
    dv_cubic_scale: float = 1.0
    alpha_beta_min: float = 3.0
    alpha_beta_max: float = 9.0


@dataclass(frozen=True)
class LayerWeights:
    """One layer in the phase layouts (the resident pack). GEMM weights bf16, gains fp32, ``params`` ``(2, 4)`` fp32 =
    ``[cutoff, alpha, beta, m]`` of the (list group, dense group)."""

    w_qkv: Tensor  # (3 H DH + 2 GW, D) rows [Wq | Wrq | Wk | Wv | Wrk]
    w_qkv_live: Tensor | None  # (3 HL DH + 2 GW, D): the list heads only (dense-head skip)
    g_q: Tensor  # (DH,)
    g_k: Tensor  # (DH,)
    w_o: Tensor  # (D, H DH)
    w_o_live: Tensor | None  # (D, HL DH)
    w_dv: (
        Tensor  # (D, HL CD): the dir-value readout, zero on the CD - CH pad channels of every head
    )
    w_gu: Tensor  # (2 I, D): rows [256 j, 256 j + 128) gate block j, [256 j + 128, 256 j + 256) up block j
    w_d: Tensor  # (D, I)
    g_in: Tensor
    g_pa: Tensor
    g_pf: Tensor
    g_ff: Tensor
    g_next: Tensor
    params: Tensor
    scale: float
    list_cutoff: float
    dv_cubic_scale: float


@dataclass(frozen=True)
class LayerPacks:
    """The :class:`~..gemm.WeightPack` of every GEMM of one layer (views of :class:`LayerWeights`, no copies): ``qkv`` /
    ``qkv_live`` (S1 / qkv_bwd), ``o_dv`` / ``o_dv_live`` (``W_o | W_dv`` segments), ``gu`` (gate / up in 128 blocks), ``down``."""

    qkv: WeightPack
    qkv_live: WeightPack | None
    o_dv: WeightPack
    o_dv_live: WeightPack | None
    gu: WeightPack
    down: WeightPack


def layer_packs(w: LayerWeights) -> LayerPacks:
    """The packs of one :class:`LayerWeights` (built once, cached on it)."""
    hit = w.__dict__.get("_packs")
    if hit is None:
        b = Precision.BF16
        hit = LayerPacks(
            prepare(w.w_qkv, b, row_order="qkv"),
            None if w.w_qkv_live is None else prepare(w.w_qkv_live, b, row_order="qkv"),
            prepare([w.w_o, w.w_dv], b),
            None if w.w_o_live is None else prepare([w.w_o_live, w.w_dv], b),
            prepare(w.w_gu, b, row_order="gu128"),
            prepare(w.w_d, b),
        )
        object.__setattr__(w, "_packs", hit)
    return hit


def layer_state_dict(sd: Mapping[str, Tensor], prefix: str) -> dict[str, Tensor]:
    """The per-layer dict of :data:`LAYER_KEYS` out of a flat HF state dict (``prefix`` e.g. ``"model.layers.3."``).

    A pure function: nothing is copied. Raises ``KeyError`` naming every missing key."""
    out = {k: sd[prefix + k] for k in LAYER_KEYS if (prefix + k) in sd}
    missing = [prefix + k for k in LAYER_KEYS if k not in out]
    if missing:
        raise KeyError(f"state dict is missing layer keys {missing}")
    return out


def _find_layer_prefix(sd: Mapping[str, Tensor]) -> str:
    suffix = "layers.0.self_attn.q_proj.weight"
    for k in sd:
        if k.endswith(suffix):
            return k[: -len("0.self_attn.q_proj.weight")]
    raise KeyError(f"no key ending in {suffix!r}: pass layers_prefix explicitly")


def layer_weights_from_state_dict(
    sd: Mapping[str, Tensor],
    layer_idx: int,
    spec: ModelSpec,
    consts: LayerConsts,
    *,
    layers_prefix: str | None = None,
    final_norm_key: str | None = None,
    device: torch.device | str | None = None,
    live_heads: bool = True,
) -> LayerWeights:
    """:class:`LayerWeights` of layer ``layer_idx`` from an HF state dict (``layers_prefix`` default: autodetected, e.g.
    ``"model.layers."``; ``final_norm_key`` default: the sibling ``norm.weight`` of the layers' parent)."""
    prefix = _find_layer_prefix(sd) if layers_prefix is None else layers_prefix
    raw = layer_state_dict(sd, f"{prefix}{layer_idx}.")
    if layer_idx + 1 < spec.layers:
        nxt = sd[f"{prefix}{layer_idx + 1}.input_layernorm.weight"]
    else:
        key = final_norm_key or (prefix[: -len("layers.")] + "norm.weight")
        nxt = sd[key]
    return prepare_layer_weights(raw, nxt, spec, consts, device=device, live_heads=live_heads)


def layer_weight_pack(
    sd: Mapping[str, Tensor],
    spec: ModelSpec,
    consts: LayerConsts,
    *,
    layers_prefix: str | None = None,
    final_norm_key: str | None = None,
    device: torch.device | str | None = None,
    live_heads: bool = True,
) -> list[LayerWeights]:
    """The resident pack of every layer (what :class:`~.layer.LayerBundle` holds)."""
    return [
        layer_weights_from_state_dict(
            sd, i, spec, consts, layers_prefix=layers_prefix, final_norm_key=final_norm_key, device=device,
            live_heads=live_heads,
        )
        for i in range(spec.layers)
    ]  # fmt: skip


def _env_params(
    cutoff: Tensor, raw_a: Tensor, raw_b: Tensor, cap: float, consts: LayerConsts
) -> Tensor:
    """``[cutoff, alpha, beta, m]`` as the model's ``lattice_params``: cutoff clamped to ``[1, cap]``, softplus + clamp."""
    c = torch.minimum(
        cutoff.float().reshape(-1)[:1].clamp(min=1.0),
        torch.tensor([cap], dtype=torch.float32, device=cutoff.device),
    )
    a = F.softplus(raw_a.float().reshape(-1)[:1]).clamp(
        min=consts.alpha_beta_min, max=consts.alpha_beta_max
    )
    b = F.softplus(raw_b.float().reshape(-1)[:1]).clamp(
        min=consts.alpha_beta_min, max=consts.alpha_beta_max
    )
    m = torch.full((1,), float(consts.bias_min_value), dtype=torch.float32, device=cutoff.device)
    return torch.cat([c, a, b, m])


def prepare_layer_weights(
    raw: Mapping[str, Tensor],
    next_norm: Tensor,
    spec: ModelSpec,
    consts: LayerConsts,
    *,
    device: torch.device | str | None = None,
    live_heads: bool = True,
) -> LayerWeights:
    """Build the resident pack of ONE layer from the per-layer dict (:data:`LAYER_KEYS`) and the next norm gain.

    ``live_heads``: also build the list-heads-only ``w_qkv_live`` / ``w_o_live`` (the dense-head skip of crystals); costs
    the duplicate memory, so a pack for molecules only can drop it."""
    if spec.num_groups != 2:
        raise BundleUnsupported(
            f"the layer bundle needs two head groups (list + dense), got {spec.num_groups}",
            "groups",
        )
    h, dh, d, i, hl = spec.heads, spec.head_dim, spec.hidden, spec.mlp_dim, spec.group_heads[0]
    dev = torch.device(device) if device is not None else raw["self_attn.q_proj.weight"].device

    def bf(t: Tensor) -> Tensor:
        return t.detach().to(device=dev, dtype=torch.bfloat16).contiguous()

    def f32(t: Tensor) -> Tensor:
        return t.detach().to(device=dev, dtype=torch.float32).contiguous()

    a = "self_attn."
    gw = int(raw[a + "rad_q.weight"].shape[0])
    if gw != hl * NB:
        raise BundleUnsupported(
            f"radial gate width GW={gw}, the kernels take HL * {NB} = {hl * NB}", "gate"
        )
    if raw[a + "q_proj.weight"].shape != (h * dh, d):
        raise ValueError(f"q_proj {tuple(raw[a + 'q_proj.weight'].shape)}, expected {(h * dh, d)}")
    w_qkv = torch.cat(
        [bf(raw[a + n + ".weight"]) for n in ("q_proj", "rad_q", "k_proj", "v_proj", "rad_k")], 0
    ).contiguous()
    qd = h * dh
    w_live = None
    if live_heads:
        q, gq, k, v, gk = torch.split(w_qkv, [qd, gw, qd, qd, gw], 0)
        w_live = torch.cat([q[: hl * dh], gq, k[: hl * dh], v[: hl * dh], gk], 0).contiguous()
    w_o = bf(raw[a + "o_proj.weight"])
    dv = raw[a + "dir_value_proj_weight"].detach()[:, : hl * CH].reshape(d, hl, CH)
    w_dv = bf(F.pad(dv.float(), (0, CD - CH)).reshape(d, hl * CD))
    wg, wu = bf(raw["mlp.gate_proj.weight"]), bf(raw["mlp.up_proj.weight"])
    if i % BLK:
        raise BundleUnsupported(
            f"mlp_dim={i} is not a multiple of {BLK} (the gate / up interleave)", "mlp_dim"
        )
    w_gu = torch.stack([wg.view(-1, BLK, d), wu.view(-1, BLK, d)], 1).reshape(-1, d).contiguous()
    caps = spec.cutoff_caps
    p_list = _env_params(
        raw[a + "envelope.cutoff"], raw[a + "envelope.envelope.raw_alpha_cutoff"],
        raw[a + "envelope.envelope.raw_beta_cutoff"], caps[0], consts,
    )  # fmt: skip
    p_dense = _env_params(
        raw[a + "head_envelopes.cutoff"][1:2], raw[a + "head_envelopes.raw_alpha_cutoff"][1:2],
        raw[a + "head_envelopes.raw_beta_cutoff"][1:2], caps[1], consts,
    )  # fmt: skip
    return LayerWeights(
        w_qkv=w_qkv,
        w_qkv_live=w_live,
        g_q=f32(raw[a + "q_norm.weight"]),
        g_k=f32(raw[a + "k_norm.weight"]),
        w_o=w_o,
        w_o_live=w_o[:, : hl * dh].contiguous() if live_heads else None,
        w_dv=w_dv,
        w_gu=w_gu,
        w_d=bf(raw["mlp.down_proj.weight"]),
        g_in=f32(raw["input_layernorm.weight"]),
        g_pa=f32(raw["post_attention_layernorm.weight"]),
        g_pf=f32(raw["pre_feedforward_layernorm.weight"]),
        g_ff=f32(raw["post_feedforward_layernorm.weight"]),
        g_next=f32(next_norm),
        params=torch.stack([p_list, p_dense]).to(dev).contiguous(),
        scale=float(dh**-0.5),
        list_cutoff=float(caps[0]),
        dv_cubic_scale=float(consts.dv_cubic_scale),
    )
