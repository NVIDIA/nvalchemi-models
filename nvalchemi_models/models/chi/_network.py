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

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from nvalchemi_models.models.chi._geometry.disp_basis import DispBasisEmbedding
from nvalchemi_models.models.chi._geometry.lattice_geom import dir_value_channels
from nvalchemi_models.models.chi._geometry.preprocess import (
    ChiData,
    _lattice_list_cutoff,
    _record_function,
    data_preprocess,
)
from nvalchemi_models.models.chi._geometry.tiles.boxes import TILE as TILE_ATOMS
from nvalchemi_models.models.chi._geometry.tiles.csr import build_tile_csr
from nvalchemi_models.models.chi._heads.stacked import (
    DIRECT_STACKED_HEAD_KINDS,
    GRADIENT_STACKED_HEAD_KINDS,
    EnergyForceSlot,
    EnergyForceStressSlot,
    GradientStackedHeadGroup,
    StackedHeadGroup,
    build_gradient_stacked_head_group,
    build_stacked_head_group,
)
from nvalchemi_models.models.chi._inputs.adapters import (
    adapt_chi_input,
    dataset_id_to_name,
    max_atoms_in_batch,
    output_names,
    target_field_map,
)
from nvalchemi_models.models.chi._inputs.batch import ChiBatch
from nvalchemi_models.models.chi._inputs.packing import scatter_packed_nodes
from nvalchemi_models.models.chi._layers import rmsnorm
from nvalchemi_models.models.chi._layers._fairchem_charge_spin import (
    charge_spin_embedding,
    charge_spin_linear_embedding,
    init_atomic_embedding,
    linear_activation,
)
from nvalchemi_models.models.chi._layers._fairchem_envelope import (
    LearnableEnvelope,
    _inverse_softplus,
)
from nvalchemi_models.models.chi._layers.activations import activation
from nvalchemi_models.models.chi._layers.attention.cutoff import check_logit_cap
from nvalchemi_models.models.chi._layers.attention.features import (
    compute_list_features,
    dv_list_features,
    gate_basis,
    list_live_prefix,
    radial_gate_logits,
    smooth_attention_scores,
)
from nvalchemi_models.models.chi._layers.attention.list_attention import (
    fused_list_attention_reference,
)
from nvalchemi_models.models.chi._layers.attention.state import keyside_dtype
from nvalchemi_models.models.chi._layers.linear.dir_value_readout import (
    dir_value_readout,
    dir_value_readout_mode,
)
from nvalchemi_models.models.chi._layers.linear.layer_linear import convert_layer_linears
from nvalchemi_models.models.chi._layers.row_chunked_ckpt import (
    row_chunked_layer,
    row_chunked_reason,
)
from nvalchemi_models.models.chi._layers.weight_init import init_backbone_weights
from nvalchemi_models.models.chi._settings import ChiSettings  # noqa: TC001

# The model base of the Chi backbone and network: ``config`` on the module, the tied-weight declaration and ``device``.
#
# :class:`BaseModelOutput` is the backbone's return type (a dataclass registered as a torch pytree node);
# :func:`reset_nonpersistent_buffers` rebuilds a module's config-derived buffers (after a meta-device build).


@dataclass
class BaseModelOutput:
    """The backbone's output: the final hidden states ``(P, N, D)``."""

    last_hidden_state: torch.Tensor | None = None


try:  # a pytree node, so a compiled region may return it
    torch.utils._pytree.register_dataclass(BaseModelOutput)
except (AttributeError, ValueError):  # pragma: no cover -- older torch / already registered
    pass


def reset_nonpersistent_buffers(module: nn.Module) -> None:
    """Rewrite ``module``'s own (non-recursive) non-persistent buffers from its ``_nonpersistent_buffer_values()``.

    Non-persistent buffers are config, not state: no checkpoint carries them, so a module computes them in ``__init__``.
    A meta-device build (deferred materialisation) leaves them uninitialised, so every module that registers one defines
    ``_nonpersistent_buffer_values() -> {name: tensor}``, the one recipe ``__init__`` registers from and this function copies
    back in place (device and dtype of the live buffer). It runs on demand (e.g. after a meta-device build).
    A module with a non-persistent buffer and no recipe, or a recipe that misses a buffer, raises: a new buffer cannot
    silently load as garbage."""
    names = sorted(
        n for n in module._non_persistent_buffers_set if module._buffers.get(n) is not None
    )
    if not names:
        return
    recipe = getattr(module, "_nonpersistent_buffer_values", None)
    if recipe is None:
        raise RuntimeError(
            f"{type(module).__name__} registers non-persistent buffer(s) {names} but defines no "
            "_nonpersistent_buffer_values(): load would leave them uninitialised"
        )
    values = recipe()
    missing = [n for n in names if n not in values]
    if missing:
        raise RuntimeError(
            f"{type(module).__name__}._nonpersistent_buffer_values() does not rebuild {missing}"
        )
    with torch.no_grad():
        for name in names:
            buf, value = module._buffers[name], values[name]
            if tuple(value.shape) != tuple(buf.shape):
                raise RuntimeError(
                    f"{type(module).__name__}.{name}: rebuilt shape {tuple(value.shape)} != buffer {tuple(buf.shape)}"
                )
            buf.copy_(value.to(device=buf.device, dtype=buf.dtype))


def _split_last(x: torch.Tensor, widths: tuple[int, ...]) -> tuple[torch.Tensor | None, ...]:
    """The last dimension of ``x`` cut into blocks of ``widths`` plus the remainder (``None`` when empty), as views."""
    rest = x.shape[-1] - sum(widths)
    if rest:
        return tuple(torch.split(x, [*widths, rest], dim=-1))
    return (*torch.split(x, list(widths), dim=-1), None)


class ChiPreTrainedBase(nn.Module):
    """``nn.Module`` + ``config``: the base of the Chi backbone and network (each model initialises its own weights in
    ``__init__``)."""

    config_class: Any = None

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config

    def get_expanded_tied_weights_keys(self) -> dict[str, str]:
        """``{alias: source}`` of the tensors registered under two names (none here; the network overrides it)."""
        return {}

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


# Cutoff envelope: map a normalized pairwise
# distance to a smooth [0, 1] weight for the attention distance-bias and the
# displacement embedding. Torch-only, shared by the HF and mcore models.
#
# The envelope lives in :mod:`._fairchem_envelope` (FairChem-derived, MIT AND Apache-2.0);
# this module re-exports it so existing imports keep working.


if TYPE_CHECKING:
    from nvalchemi_models.models.chi._inputs.tensor_batch import TensorBatch

logger = logging.getLogger(__name__)


class ChiRMSNorm(nn.RMSNorm):
    """``nn.RMSNorm`` with an inference fast path (``rmsnorm.rms_norm``): cuDNN's rmsnorm on narrow rows (the per-head
    q / k norms, 7x off bandwidth in torch), else torch. ``out_dtype`` (set by the serving code) makes
    the norm emit its consumer's dtype -- the list kernels take bf16 q / k, so the q / k norms write bf16 straight from
    the fp32 projections, one fused pass instead of a norm plus a cast."""

    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__(normalized_shape=hidden_size, eps=eps, elementwise_affine=True)
        self.out_dtype: torch.dtype | None = None

    @torch.autocast("cuda", enabled=False)
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out_dtype = None if self.training else getattr(self, "out_dtype", None)
        if not self.training and input.is_cuda:
            return rmsnorm.rms_norm(input, self.weight, self.eps, out_dtype)
        y = super().forward(input)
        return y if out_dtype is None or out_dtype == y.dtype else y.to(out_dtype)


def _inference_param_key(*items):
    """Cache key for parameter-only tensors at inference: ``None`` whenever a gradient could be wanted (training, or any
    grad-enabled call), else the parameters' in-place version counters (an optimizer step bumps them) and device."""
    if torch.is_grad_enabled():
        return None
    key = []
    for it in items:
        if isinstance(it, torch.Tensor):
            if it.requires_grad:
                return None
            key.append((it._version, it.data_ptr(), str(it.device)))
        else:
            key.append(it)
    return tuple(key)


class EnvelopeWithCutoff(nn.Module):
    """Envelope + distance cutoff: 1.0 near 0, smoothly decaying to 0.0 at the cutoff."""

    def __init__(
        self,
        learnable_cutoff_init: float,
        envelope_alpha_init: float = 7.5,
        envelope_beta_init: float = 5.0,
        learnable_envelope: bool = True,
        cutoff_max: float = 30.0,
    ):
        super().__init__()
        # Upper clamp on the learnable cutoff (``envelope_cutoff_max``; was a hard-coded 30 A).
        # On the lattice-image list path it is what bounds the image count (r_c^3 / V_cell).
        self.cutoff_max = float(cutoff_max)
        # The learnable (1 - x^alpha)^beta envelope.
        self.envelope = LearnableEnvelope(
            alpha_init=envelope_alpha_init,
            beta_init=envelope_beta_init,
            learnable=learnable_envelope,
        )
        self.cutoff = nn.Parameter(torch.tensor([float(learnable_cutoff_init)]), requires_grad=True)

    @torch.autocast("cuda", enabled=False)
    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Envelope values in [0, 1], same shape as `distances`."""
        d_scaled = distances / self.cutoff.clamp(min=1.0, max=self.cutoff_max)
        return self.envelope(d_scaled)

    def lattice_params(self, min_value: float | None = None) -> torch.Tensor:
        """``[cutoff, alpha, beta]`` (plus ``m`` when ``min_value`` is given) exactly as
        :meth:`forward` uses them -- cutoff clamped, alpha/beta after softplus + clamp --
        for the fused kernels (list attention, disp moments), which evaluate the envelope
        per image in registers. Differentiable, so the kernels' parameter
        gradients reach the raw parameters through this graph. Learnable envelope only.
        """
        env = self.envelope
        # inference (no grad): the parameters do not change between forwards, so the softplus / clamp / stack chain
        # (~10 tiny launches per layer, launch-bound small systems) runs once per parameter version
        key = _inference_param_key(
            min_value, self.cutoff, env.raw_alpha_cutoff, env.raw_beta_cutoff
        )
        if key is not None:
            hit = getattr(self, "_lattice_params_cache", None)
            if hit is not None and hit[0] == key:
                return hit[1]
        cutoff = self.cutoff.to(torch.float32).clamp(min=1.0, max=self.cutoff_max).reshape(())
        alpha = (
            torch.nn.functional.softplus(env.raw_alpha_cutoff.to(torch.float32))
            .clamp(min=env.min_value, max=env.max_value)
            .reshape(())
        )
        beta = (
            torch.nn.functional.softplus(env.raw_beta_cutoff.to(torch.float32))
            .clamp(min=env.min_value, max=env.max_value)
            .reshape(())
        )
        parts = [cutoff, alpha, beta]
        if min_value is not None:
            parts.append(
                torch.full((), float(min_value), dtype=torch.float32, device=cutoff.device)
            )
        out = torch.stack(parts)
        if key is not None:
            self._lattice_params_cache = (key, out)
        return out


class HeadGroupEnvelopes(nn.Module):
    """Per-head-group learnable envelopes of ONE attention layer.

    Group ``g`` owns ``cutoff[g]`` (clamped to ``[1, cutoff_max[g]]`` A), ``raw_alpha_cutoff[g]``
    and ``raw_beta_cutoff[g]`` (softplus + clamp to ``[min_value, max_value]``, as
    :class:`LearnableEnvelope`). The parameter names match ``EnvelopeWithCutoff``'s so the
    envelope LR group (``*.cutoff`` / ``*.raw_alpha_cutoff`` / ``*.raw_beta_cutoff``) and the
    no-weight-decay rule (1-D params) pick them up unchanged; ``cutoff_max`` is a
    non-persistent buffer written from the config, so a checkpoint follows a cap change.
    :meth:`lattice_params` hands each group's ``[cutoff, alpha, beta, m]`` to the list kernels.
    """

    def __init__(
        self,
        caps,
        cutoff_init,
        alpha_init,
        beta_init,
        min_value: float = 3.0,
        max_value: float = 9.0,
        explicit_alpha_beta: bool = False,
        cap_margin: float = 1.0,
    ) -> None:
        super().__init__()
        # True when the config gave per-group alpha / beta inits: the envelope_init hook
        # (training.hooks.envelope_init) then leaves them alone and only seeds the cutoffs.
        self.explicit_alpha_beta = bool(explicit_alpha_beta)
        # The envelope_init hook seeds each group at min(seed, cap - cap_margin): a cutoff that
        # starts ON its cap has no clamp gradient once one step pushes the raw value past it.
        self.cap_margin = float(cap_margin)
        caps = [float(c) for c in caps]
        if not (len(caps) == len(cutoff_init) == len(alpha_init) == len(beta_init)):
            raise ValueError(
                "caps, cutoff_init, alpha_init and beta_init must have one entry per head group"
            )
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self._caps = caps
        self.register_buffer(
            "cutoff_max", self._nonpersistent_buffer_values()["cutoff_max"], persistent=False
        )
        self.cutoff = nn.Parameter(
            torch.tensor([min(float(c), cap) for c, cap in zip(cutoff_init, caps)])
        )
        self.raw_alpha_cutoff = nn.Parameter(
            torch.tensor([_inverse_softplus(float(a)) for a in alpha_init])
        )
        self.raw_beta_cutoff = nn.Parameter(
            torch.tensor([_inverse_softplus(float(b)) for b in beta_init])
        )

    def _nonpersistent_buffer_values(self) -> dict[str, torch.Tensor]:
        """The config-built ``cutoff_max`` (see ``pretrained.reset_nonpersistent_buffers``)."""
        return {"cutoff_max": torch.tensor(self._caps)}

    @property
    def num_groups(self) -> int:
        return int(self.cutoff.shape[0])

    def clamped_cutoffs(self) -> torch.Tensor:
        """``(G,)`` live cutoffs: ``clamp(cutoff, 1, cap_g)``."""
        return torch.minimum(
            self.cutoff.to(torch.float32).clamp(min=1.0), self.cutoff_max.to(torch.float32)
        )

    def alphas(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_alpha_cutoff.to(torch.float32)).clamp(
            min=self.min_value, max=self.max_value
        )

    def betas(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.raw_beta_cutoff.to(torch.float32)).clamp(
            min=self.min_value, max=self.max_value
        )

    def lattice_params(self, group: int, min_value: float) -> torch.Tensor:
        """Group ``group``'s ``[cutoff, alpha, beta, m]`` ``(4,)`` for the lattice kernels
        (differentiable in the three envelope parameters; ``m`` is a constant). At inference (no grad) the value is
        cached per parameter version: the softplus / clamp / stack chain is ~10 tiny launches per group per layer."""
        key = _inference_param_key(
            group,
            min_value,
            self.cutoff,
            self.cutoff_max,
            self.raw_alpha_cutoff,
            self.raw_beta_cutoff,
        )
        if key is not None:
            hit = getattr(self, "_lattice_params_cache", None)
            if hit is not None and hit[0] == key:
                return hit[1]
        cutoff = self.clamped_cutoffs()[group].reshape(())
        alpha = self.alphas()[group].reshape(())
        beta = self.betas()[group].reshape(())
        m = torch.full((), float(min_value), dtype=torch.float32, device=cutoff.device)
        out = torch.stack([cutoff, alpha, beta, m])
        if key is not None:
            self._lattice_params_cache = (key, out)
        return out

    def dense(self, group: int, distances: torch.Tensor) -> torch.Tensor:
        """Envelope values of group ``group`` at ``distances`` (min-image, dense), same shape; the
        (1 - (d / c)^alpha)^beta form of ``LearnableEnvelope`` with the group's clamped cutoff."""
        c = self.clamped_cutoffs()[group].to(distances.dtype)
        a = self.alphas()[group].to(distances.dtype)
        b = self.betas()[group].to(distances.dtype)
        d = distances / c
        inner = (1.0 - d.pow(a)).clamp(min=0.0)
        return torch.where(d < 1.0, inner.pow(b), torch.zeros_like(d))


class ChiMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = activation(config.hidden_act)

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        hidden = self.act_fn(gate) * up
        return self.down_proj(hidden)


def _dir_value_moments(
    query: torch.Tensor,  # (P, H, N, d), any float dtype
    key: torch.Tensor,  # (P, H, N, d)
    attention_mask: torch.Tensor,  # (P, 1|H, N, N) additive: packing mask + this layer's distance bias, fp32
    pair_values: torch.Tensor,  # (P, N, N, C) image-averaged pair monomials, or (P, H, N, N, C) per head
    scaling: float,
    num_channels: int
    | None = None,  # keep this many of pair_values' channels (the rest is zero padding)
    bf16: bool = False,  # contraction in bf16 with fp32 accumulation
    full_scores: bool = False,  # ``attention_mask`` already IS the full pre-softmax score (the smooth cutoff's scores)
) -> torch.Tensor:
    """Attention-weighted pair moments ``D_i[h] = sum_j a_ij[h] g_ij`` for ``attn_dir_value``.

    Recomputes this layer's softmax in fp32 from the un-cast logits (the fused
    attention kernel keeps its own bf16 copy for the value contraction), so the
    moment sees exactly the weights the bias defines. Returns ``D (P, N, H, C')``.

    """
    # fp32 in production (bf16 / fp32 inputs); a double() model stays fp64.
    dt = torch.float64 if query.dtype == torch.float64 else torch.float32
    q = query.to(dt)
    k = key.to(dt)
    if full_scores:
        scores = attention_mask.to(dt)
    else:
        scores = torch.matmul(q, k.transpose(2, 3)) * scaling + attention_mask.to(dt)
    probs = torch.softmax(scores, dim=-1)  # (P, H, N, N)
    c = pair_values.shape[-1] if num_channels is None else int(num_channels)
    if pair_values.dim() == 5:
        # Per-head pair values (each head averages the images with its own weights): ONE batched contraction over
        # (p, h, i), so the (P, H, N, N, C) tensor is read once and saved once for the backward.
        wts = probs.unsqueeze(3)  # (P, H, N_i, 1, N_j)
        kd = torch.bfloat16 if (bf16 and dt == torch.float32) else dt
        out = torch.einsum("phimj,phijc->pihmc", wts.to(kd), pair_values.to(kd))[..., :c].to(dt)
        p_, n_, h_ = out.shape[:3]
        return out.reshape(p_, n_, h_, -1)
    # Shared (P, N, N, C) pair value: broadcasts over heads.
    if bf16 and dt == torch.float32:
        pv = pair_values.to(torch.bfloat16)
        return torch.einsum("phij,pijc->pihc", probs.to(torch.bfloat16), pv)[..., :c].to(dt)
    pv = pair_values.to(dt)
    return torch.einsum("phij,pijc->pihc", probs, pv)[..., :c]


def dir_value_moments_heads(
    query: torch.Tensor,  # (P, H, N, d)
    key: torch.Tensor,  # (P, H, N, d)
    attention_mask: torch.Tensor,  # (P, 1|H, N, N)
    pair_values: torch.Tensor,  # (P, N, N, C) shared, or (P, H'|H, N, N, C) per head
    *,
    scaling: float,
    num_channels: int | None = None,
    bf16: bool = False,
    full_scores: bool = False,
) -> torch.Tensor:
    """:func:`_dir_value_moments` that also takes a per-head pair value on the FIRST ``H' < H`` heads (list head
    groups: the list heads carry a value, the dense heads none): the contraction runs on those heads and the dense
    heads' moments are zero-padded back to ``H``."""
    h_ = query.shape[1]
    if pair_values.dim() != 5 or pair_values.shape[1] == h_:
        return _dir_value_moments(
            query,
            key,
            attention_mask,
            pair_values,
            scaling=scaling,
            num_channels=num_channels,
            bf16=bf16,
            full_scores=full_scores,
        )
    hl = pair_values.shape[1]
    mask = attention_mask[:, :hl] if attention_mask.shape[1] > 1 else attention_mask
    moments = _dir_value_moments(
        query[:, :hl],
        key[:, :hl],
        mask,
        pair_values,
        scaling=scaling,
        num_channels=num_channels,
        bf16=bf16,
        full_scores=full_scores,
    )
    return torch.nn.functional.pad(moments, (0, 0, 0, h_ - hl))  # (P, N, H, C')


class ChiAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    # A training route may set a callable with ``fused_list_attention_reference``'s signature; None runs the torch reference.
    list_attention_fn = None

    def __init__(self, config: ChiSettings, layer_idx: int):
        # Inlined ``LlamaAttention.__init__`` (not inheriting, so projections
        # hardcode ``bias=False``: the projections carry no bias).
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        # No grouped-query attention: one k / v head per query head; no attention dropout, no sliding window.
        self.num_key_value_groups = 1
        self.scaling = self.head_dim**-0.5
        self.is_causal = False

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=False
        )
        self.q_norm = ChiRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = ChiRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # Per-head cutoff groups: one
        # capped learnable envelope per group of consecutive heads instead of the layer's
        # single shared one. The shared ``envelope`` is then not built (its consumers --
        self.head_groups = getattr(config, "head_cutoff_caps", None) is not None
        if self.head_groups:
            cut_init, alpha_init, beta_init = config.head_group_envelope_inits()
            self.head_envelopes = HeadGroupEnvelopes(
                config.head_cutoff_caps,
                cut_init,
                alpha_init,
                beta_init,
            )
            self.head_group_bounds = tuple(config.head_group_bounds)
            # List head groups (v3): group 0 runs the gated image list under THIS envelope (cap =
            # envelope_cutoff_max = head_cutoff_caps[0]); groups >= 1 are dense under head_envelopes.
            self.envelope = EnvelopeWithCutoff(
                learnable_cutoff_init=cut_init[0],
                envelope_alpha_init=alpha_init[0],
                envelope_beta_init=beta_init[0],
                cutoff_max=float(config.envelope_cutoff_max),
            )
            # Fused v3 LIST attention (``ChiSettings.uses_list_attention``; ``fused_list_attention_reference``): the
            # gated image list + dense group + exact per-head dir-value moments in one call.
            self.fused_list_attn = config.uses_list_attention()
        else:
            self.fused_list_attn = False
            self.envelope = EnvelopeWithCutoff(
                learnable_cutoff_init=config.learnable_cutoff_init,
                envelope_alpha_init=getattr(config, "envelope_alpha_init", 7.5),
                envelope_beta_init=getattr(config, "envelope_beta_init", 5.0),
                cutoff_max=float(config.envelope_cutoff_max),
            )
        # The lattice-image LIST: the bias is the torch-scatter
        # ``log sum_L exp(m (1 - env(d_L)) [+ s_ijL])`` over the compacted image list and
        # the dir-value pair value is the image average with the same weights.
        # Pair radial gate on the per-image logits (``attn_radial_gate``; list path only):
        # s_ijL[g] = f( sum_c q[i,g,c] k[j,g,c] beta_c(d_ijL, u_ijL) ),  f = radial_gate_clamp (hard / soft, +-clamp)
        # beta_(r,a) = exp(-((d - c_r) / sigma)^2 / 2) Y_a(u),  R shells x (lmax+1)^2 real SH
        # per head GROUP g. ``rad_q`` is ZERO-init (re-zeroed in init_weights) so step 0 is the
        # plain model; ``rad_k`` keeps a normal init so d s / d rad_q = k beta != 0.
        # Every layer is gated, one gate per list head (``attn_radial_gate_groups``, derived).
        # the smooth attention cutoff (list_attention.cutoff_taper, the only one): the capped content logit is tapered
        self.cutoff_delta = float(getattr(config, "attn_cutoff_delta", 0.5))
        # this model's precision line and list capacity C, passed on every list-attention call, so two models of different lines can share
        # a process
        self.kernel_precision = str(getattr(config, "kernel_precision", "bf16"))
        self.list_attn_capacity = int(getattr(config, "list_attn_capacity", 1024))
        self.logit_cap = getattr(config, "attn_logit_cap", 10.0)
        self.radial_gate = int(getattr(config, "attn_radial_gate", 0))
        if self.radial_gate > 0:
            self.rad_lmax = int(getattr(config, "attn_radial_gate_lmax", 0))
            self.rad_groups = int(config.attn_radial_gate_groups)
            n_basis = self.radial_gate * (self.rad_lmax + 1) ** 2
            self.rad_n_basis = n_basis
            self.rad_q = nn.Linear(config.hidden_size, self.rad_groups * n_basis, bias=False)
            self.rad_k = nn.Linear(config.hidden_size, self.rad_groups * n_basis, bias=False)
            nn.init.zeros_(self.rad_q.weight)
            r_max = float(getattr(config, "envelope_cutoff_max", 30.0))
            width = r_max / self.radial_gate
            self.rad_sigma = width / 2
            self.rad_r_max = r_max
            self.register_buffer(
                "rad_centres", self._nonpersistent_buffer_values()["rad_centres"], persistent=False
            )
            self.rad_clamp = float(getattr(config, "attn_radial_gate_clamp", 10.0))

        # Direction in the attention VALUE: every
        # head's attention-weighted image-averaged pair monomials, read out by a ZERO-init
        # linear map added to o_proj's output -- exactly the plain model at step 0 (the
        # gradient wrt the readout is the moment itself, so it learns). Bare Parameters so
        # the backbone init walk leaves the zero / small init alone (HF<->mcore bridge copies
        # them by name).
        self.attn_dir_value = bool(getattr(config, "attn_dir_value", False))
        if self.attn_dir_value:
            self.dir_value_lmax = int(config.attn_dir_value_lmax)
            self.dir_value_cubic_scale = float(config.attn_dir_value_cubic_scale)
            self.dir_value_channels = dir_value_channels(self.dir_value_lmax)
            # the torch contraction in bf16 exactly with the list kernels (``ChiSettings.attn_dir_value_bf16``, derived);
            # an instance attribute so the fp32 torch references can flip it
            self.dir_value_bf16 = bool(config.attn_dir_value_bf16)
            # the moments -> hidden readout GEMM's precision follows the precision class (dir_value_readout.py)
            self.dir_value_proj_weight = nn.Parameter(
                torch.zeros(config.hidden_size, config.dir_value_readout_in)
            )

    def _nonpersistent_buffer_values(self) -> dict[str, torch.Tensor]:
        """The radial gate's ``rad_centres`` grid (see ``pretrained.reset_nonpersistent_buffers``)."""
        if self.radial_gate <= 0:
            return {}
        width = self.rad_r_max / self.radial_gate
        return {
            "rad_centres": torch.linspace(width / 2, self.rad_r_max - width / 2, self.radial_gate)
        }

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        dist_pairwise: torch.Tensor | None = None,
        lattice=None,
        disp_pairwise: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,  # (P, N, H) per-atom head mask (head_group_datasets)
        nbr_disp: torch.Tensor | None = None,  # the lattice-image list
        nbr_dist: torch.Tensor | None = None,
        nbr_col: torch.Tensor | None = None,
        list_feats: dict
        | None = None,  # per-step shared list features (ChiBackbone._list_features)
        keyside_full: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | None = None,  # a precomputed key side (k, v, gk)
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # hidden_states: (batch_size, seq_len, hidden_dim)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # q, k, v: (batch_size, num_heads, seq_len, head_dim)
        gate_proj = None
        fused_q = getattr(self, "fused_q_proj", None)
        if fused_q is not None:
            # inference fusion (``fuse_input_projections``): [q | rad_q] in one GEMM, [k | v | rad_k] in another
            qg = fused_q(hidden_states)
            hd = self.config.num_attention_heads * self.head_dim
            # torch.split, not slices: each slice's backward is a zero-filled copy of the whole output plus an add; the split's is one cat
            q_lin, gq_lin = _split_last(qg, (hd,))
            query_states = self.q_norm(q_lin.reshape(hidden_shape)).transpose(1, 2)
            gk_lin = None
            if keyside_full is None:
                kvg = self.fused_kv_proj(hidden_states)
                kd = self.config.num_attention_heads * self.head_dim
                k_lin, v_lin, gk_lin = _split_last(kvg, (kd, kd))
                key_states = self.k_norm(k_lin.reshape(hidden_shape)).transpose(1, 2)
                value_states = v_lin.reshape(hidden_shape).transpose(1, 2)
            else:
                key_states, value_states = keyside_full[0], keyside_full[1]
            if gq_lin is not None:
                gate_proj = (gq_lin, gk_lin)
        else:
            query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(
                1, 2
            )
        if fused_q is not None:
            pass
        elif keyside_full is not None:
            # a precomputed key side (the row-chunked checkpoint's recompute, ``row_chunked_ckpt``): the FULL-column k / v / gk
            # of this layer are given; only the query side is computed here (``_list_group_attention_fused`` takes them as given).
            if not (self.head_groups and self.fused_list_attn):
                raise NotImplementedError(
                    "keyside_full is the fused list path's (row-chunked checkpoint)"
                )
            key_states, value_states = keyside_full[0], keyside_full[1]
        else:
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        if self.head_groups:
            # List head groups (v3): group 0 = gated image list, groups >= 1 = dense envelope bias.
            return self._list_group_attention(
                hidden_states,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dist_pairwise,
                head_mask,
                nbr_dist,
                nbr_disp,
                nbr_col,
                list_feats,
                lattice=lattice,
                gk_full=None if keyside_full is None else keyside_full[2],
                gate_proj=gate_proj,
                **kwargs,
            )
        # Pairwise distance bias (per-layer, shared across heads): the gated image-list bias.
        if nbr_dist is None:
            raise ValueError(
                "the attention needs the image list (nbr_dist / nbr_disp / nbr_col) at forward time"
            )
        # Per-image radial gate logits (P, N, C) or (P, N, C, G), None when off.
        lf = list_feats or {}
        rad = (
            self._radial_gate(
                hidden_states, nbr_dist, nbr_disp, nbr_col, basis=lf.get("gate_basis")
            )
            if self.radial_gate > 0
            else None
        )
        return self._attention_smooth(
            hidden_states, query_states, key_states, value_states, attention_mask, nbr_dist, nbr_disp, nbr_col, rad,
            None, None, lf,
        )  # fmt: skip

    def _list_group_attention(
        self,
        hidden_states: torch.Tensor,  # (P, N, hidden) normalised layer input
        query_states: torch.Tensor,  # (P, H, N, d) un-cast
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor,  # (P, 1, N, N) fp32 packing mask
        dist_pairwise: torch.Tensor,  # (P, N, N) min-image distances (dense groups)
        head_mask: torch.Tensor | None,  # (P, N, H) float, or None
        nbr_dist,
        nbr_disp,
        nbr_col,
        list_feats,
        lattice=None,  # per-atom periodic geometry (``lattice_geom.LatticeGeom``): the fused kernel's dense group
        gk_full: torch.Tensor | None = None,  # a precomputed key side: the gate keys (with k / v)
        gate_proj: tuple
        | None = None,  # inference fusion: (rad_q(x), rad_k(x) | None) already projected
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        """Head groups on the lattice-image list (the v3 recipe). Group 0 (heads ``[0, h0)``) is the
        gated image-list attention of the plain list path -- per-image gate, log-sum-exp bias, dir-value
        pair value -- under ``self.envelope`` (cap = ``head_cutoff_caps[0]``). Every further group is a
        DENSE group: plain min-image envelope bias under its own capped envelope (``head_envelopes``),
        no gate, no dir-value -- the long-range heads molecules keep (``head_group_slots`` masks them
        off for periodic datasets through ``head_mask``). One attention call over all heads with the
        per-head bias; outputs and dir-value moments are head-masked before their readouts.
        The fused list layer (``ChiSettings.uses_list_attention``) runs the whole layer in one call
        (:meth:`_list_group_attention_fused`)."""
        if nbr_dist is None:
            raise ValueError(
                "the attention needs the image list (nbr_dist / nbr_disp / nbr_col) at forward time"
            )
        lf = list_feats or {}
        # the torch smooth scores (below) where this call carries their inputs; the fused list reference route (the same
        # contract) otherwise (no mask)
        smooth_torch = (
            attention_mask is not None
            and dist_pairwise is not None
            and gk_full is None
            and lf.get("image_cols") is None
        )
        if self.fused_list_attn and not smooth_torch:
            return self._list_group_attention_fused(
                hidden_states,
                query_states,
                key_states,
                value_states,
                lattice,
                head_mask,
                nbr_dist,
                nbr_disp,
                nbr_col,
                lf,
                gk_full=gk_full,
                gate_proj=gate_proj,
            )
        if gk_full is not None:
            raise NotImplementedError(
                "a precomputed key side (keyside_full) runs the fused list layer only"
            )
        # (``gate_proj`` is only consumed by the fused list layer; the dense path recomputes the gates below)
        if dist_pairwise is None or attention_mask is None:
            raise NotImplementedError(
                "a step without the dense geometry (the fused list path) runs the fused list layer only (ChiSettings.uses_list_attention)"
            )
        rad = (
            self._radial_gate(
                hidden_states,
                nbr_dist,
                nbr_disp,
                nbr_col,
                basis=lf.get("gate_basis"),
            )
            if self.radial_gate > 0
            else None
        )
        return self._attention_smooth(
            hidden_states, query_states, key_states, value_states, attention_mask, nbr_dist, nbr_disp, nbr_col, rad,
            dist_pairwise, head_mask, lf,
        )  # fmt: skip

    def _attention_smooth(
        self,
        hidden_states,
        q,
        k,
        v,
        attention_mask,
        nbr_dist,
        nbr_disp,
        nbr_col,
        rad,
        dist_pairwise,
        head_mask,
        lf,
    ) -> tuple[torch.Tensor, None]:
        """The torch path of the smooth attention cutoff (list group, with or without dense groups): the capped content
        logit is tapered per pair (T list / t dense) and the gate per image, so the scores are ``T cap(q.k) + bias``
        (``list_attention.smooth_attention_scores``); softmax, value contraction, dir-value moments and the readouts on
        those scores. fp32 / fp64 throughout (no bf16 core cast)."""
        h0 = self.head_group_bounds[0][1] if self.head_groups else self.config.num_attention_heads
        scores, pair_values = smooth_attention_scores(
            self,
            q,
            k,
            attention_mask,
            nbr_dist,
            nbr_disp,
            nbr_col,
            rad,
            dist_pairwise,
            lf.get("dv_feats"),
            scaling=self.scaling,
            min_value=float(self.config.linear_bias_min_value),
            want_pair_values=self.attn_dir_value,
        )
        probs = torch.softmax(scores, dim=-1)  # scores are fp32 / fp64 already
        attn_output = (
            torch.matmul(probs, v.to(scores.dtype)).transpose(1, 2).contiguous().to(v.dtype)
        )  # (P, N, H, d)
        if head_mask is not None:
            attn_output = attn_output * head_mask.to(attn_output.dtype).unsqueeze(-1)
        p_, n_ = attn_output.shape[:2]
        attn_output = self.o_proj(attn_output.reshape(p_, n_, -1).contiguous())
        if self.attn_dir_value:
            head_weight = None
            if self.head_groups:  # dir-value on the list group's heads only
                hw = torch.zeros(
                    self.config.num_attention_heads,
                    dtype=attn_output.dtype,
                    device=attn_output.device,
                )
                hw[:h0] = 1.0
                head_weight = hw.view(1, 1, -1).expand(p_, n_, -1)
                if head_mask is not None:
                    head_weight = head_weight * head_mask.to(head_weight.dtype)
            dv = self._dir_value_impl(
                hidden_states, q, k, scores, pair_values, head_weight=head_weight, full_scores=True
            )
            attn_output = attn_output + dv.to(attn_output.dtype)
        return attn_output, None

    def fuse_input_projections(self) -> None:
        """Inference: concatenate the input projections into TWO GEMMs -- ``fused_q_proj = [q | rad_q]`` and
        ``fused_kv_proj = [k | v | rad_k]`` (the key side alone, so :meth:`keyside` uses it too) -- in place of five launches per layer. The fused layers are frozen copies (the originals stay for the state dict)."""
        if getattr(self, "fused_q_proj", None) is not None:
            return
        has_gate = getattr(self, "rad_q", None) is not None
        q_w = [self.q_proj.weight] + ([self.rad_q.weight] if has_gate else [])
        kv_w = [self.k_proj.weight, self.v_proj.weight] + ([self.rad_k.weight] if has_gate else [])
        for name, ws in (("fused_q_proj", q_w), ("fused_kv_proj", kv_w)):
            w = torch.cat([x.detach() for x in ws], dim=0)
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)
            with torch.no_grad():
                lin.weight.copy_(w)
            lin.requires_grad_(False)
            setattr(self, name, lin)

    def keyside_packed(self, normed: torch.Tensor) -> torch.Tensor:
        """``[k | v | gk]`` of the rows in ``normed`` (the input-normed stream) as ONE bf16 ``(P, n, 2 * H * d + G * B)``
        buffer -- k-normed, channel-clamped, exactly as :meth:`forward` projects them. The row-chunked checkpoint's key side:
        held as one tensor and consumed by the list kernels as strided views of the buffer
        (:meth:`split_keyside`; the kernels take unit last-dim stride, 8-element multiples elsewhere), so no per-
        operand cast / flatten / cat copies. List path only."""
        p_, n_ = normed.shape[:2]
        hidden_shape = (p_, n_, -1, self.head_dim)
        kd = self.config.num_attention_heads * self.head_dim
        fused_kv = getattr(self, "fused_kv_proj", None)
        if fused_kv is not None:
            kvg = fused_kv(normed)
            k_lin, rest = _split_last(kvg, (kd,))  # rest = [v | gk], already side by side
            if rest is None:  # the fused key side always holds v after k
                raise ValueError(
                    f"fused_kv_proj has {kvg.shape[-1]} columns, not more than the {kd} of k"
                )
            k = self.k_norm(k_lin.reshape(hidden_shape))
        else:
            k = self.k_norm(self.k_proj(normed).view(hidden_shape))
            rest = torch.cat(
                [self.v_proj(normed), self.rad_k(normed.to(self.rad_k.weight.dtype))], dim=-1
            )
        # (``list_attn_state.set_keyside_dtype``: wider than bf16 for tests)
        out = torch.empty(
            (p_, n_, kd + rest.shape[-1]),
            dtype=keyside_dtype(self.kernel_precision),
            device=normed.device,
        )
        out[..., :kd].copy_(k.reshape(p_, n_, kd))
        out[..., kd:].copy_(rest)
        return out

    def split_keyside(
        self, packed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(k (P, H, N, d), v (P, H, N, d), gk (P, N, G, B))`` as strided VIEWS of a :meth:`keyside_packed` buffer
        (or of its all-gather)."""
        p_, n_ = packed.shape[:2]
        kd = self.config.num_attention_heads * self.head_dim
        # torch.split, not three slices: the slices' backward materialises three ZERO-FILLED copies of the whole packed
        # buffer per layer; the
        # split's backward is one concatenation
        k, v, gk = torch.split(packed, [kd, kd, packed.shape[-1] - 2 * kd], dim=-1)
        k = k.view(p_, n_, -1, self.head_dim).transpose(1, 2)
        v = v.view(p_, n_, -1, self.head_dim).transpose(1, 2)
        gk = gk.view(p_, n_, self.rad_groups, -1)
        return k, v, gk

    def keyside(self, normed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(k, v, gk)`` of the rows in ``normed``, bf16 views of :meth:`keyside_packed`."""
        return self.split_keyside(self.keyside_packed(normed))

    def _list_group_attention_fused(
        self,
        hidden_states: torch.Tensor,  # (P, N, hidden) normalised layer input
        query_states: torch.Tensor,  # (P, H, N, d) un-cast, QK-normed
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        lattice,  # lattice_geom.LatticeGeom (per-atom pos / cell / inv / pbc / amask / sid)
        head_mask: torch.Tensor | None,  # (P, N, H) float, or None
        nbr_dist,
        nbr_disp,
        nbr_col,
        lf: dict,
        gk_full: torch.Tensor | None = None,
        gate_proj: tuple | None = None,
    ) -> tuple[torch.Tensor, None]:
        """:meth:`_list_group_attention` as the fused list layer (``fused_list_attention_reference``): gate projections + both
        groups' envelope parameters in,
        ``o`` (head-masked, all heads) and the EXACT per-head dir-value moments of the list heads out."""
        if lattice is None:
            raise ValueError(
                "the fused list layer needs the per-atom lattice geometry (data_preprocess builds it)"
            )
        if lf.get("lattice_local") is not None:
            lattice = lf[
                "lattice_local"
            ]  # the image columns' lattice (``model.dense_periodic: image_sum``): the kernel's columns are the home atoms + their copies
        p_, h_, n_, _ = query_states.shape
        h0 = self.head_group_bounds[0][1]
        if gate_proj is not None:  # the fused input GEMM already projected the gates
            gq = gate_proj[0].reshape(p_, n_, self.rad_groups, -1)
            gk = (
                gk_full
                if gk_full is not None
                else gate_proj[1].reshape(p_, n_, self.rad_groups, -1)
            )
        else:
            x = hidden_states.to(self.rad_q.weight.dtype)
            gq = self.rad_q(x).view(p_, n_, self.rad_groups, -1)  # (P, N, 12, 64)
            gk = gk_full if gk_full is not None else self.rad_k(x).view(p_, n_, self.rad_groups, -1)
        ic = lf.get("image_cols")
        if ic is not None and gk_full is None:
            # exact periodic dense groups: the columns are the home atoms + their image copies (``image_columns``); a
            # copy's key / value / gate key are its home atom's (the gather's backward folds their gradients back)
            p_i, n_ext = int(ic.shape[0]), int(ic.shape[1])
            key_states = torch.gather(
                key_states,
                2,
                ic.view(p_i, 1, n_ext, 1).expand(-1, key_states.shape[1], -1, key_states.shape[3]),
            )
            value_states = torch.gather(
                value_states,
                2,
                ic.view(p_i, 1, n_ext, 1).expand(
                    -1, value_states.shape[1], -1, value_states.shape[3]
                ),
            )
            gk = torch.gather(
                gk, 1, ic.view(p_i, n_ext, 1, 1).expand(-1, -1, gk.shape[2], gk.shape[3])
            )
        m = float(self.config.linear_bias_min_value)
        params = torch.stack(
            [self.envelope.lattice_params(m), self.head_envelopes.lattice_params(1, m)]
        )  # (2, 4)
        kl = lf.get("kernel_list")
        disp, dist, col = kl if kl is not None else (nbr_disp, nbr_dist, nbr_col)
        # a NARROW image list (``model.list_slots``, ``list_capacity``) under layer checkpointing goes in as is:
        # ``fused_list_attention_reference`` pads THIS call's rows to 1024 slots where a 1024-slot kernel runs (forward,
        # the backward) and hands the reach forward the list at its own capacity -- the padded copy lives for one
        # layer call, not the step
        if gk_full is not None:
            if int(dist.shape[1]) != n_:
                raise RuntimeError("keyside_full: the image list must already be the call's rows'")
        o, d_all, _lse = (self.list_attention_fn or fused_list_attention_reference)(
            query_states,
            key_states,
            value_states,
            disp,
            dist,
            col,
            gq,
            gk,
            lattice,
            params,
            head_mask,
            self.scaling,
            list_cutoff=float(self.rad_r_max),
            dv_cubic_scale=float(self.dir_value_cubic_scale),
            tile_csr=lf.get("tile_csr"),
            row0=int(lf.get("row0", 0)),
            list_own_row0=None,
            delta=self.cutoff_delta,
            kernel_precision=self.kernel_precision,
            list_capacity=self.list_attn_capacity,
        )
        # o_proj's input and the branch output take the layer input's dtype (the residual stream's)
        res_dtype = hidden_states.dtype
        attn_output = self.o_proj(o.to(res_dtype).reshape(p_, n_, -1)).to(res_dtype)
        if self.attn_dir_value:
            # The kernel's moments are already head-masked; pad the dense groups' heads with zeros so the
            # readout sees the torch path's (P, N, H * C') layout.
            # The readout's precision follows the precision class (the bf16w route with 3 activation terms on the
            # high-precision class; dir_value_readout.py)
            w = self.dir_value_proj_weight
            readout = dir_value_readout_mode(self, w)
            if readout == "bf16":
                w = w.to(torch.bfloat16)
            moments = d_all[..., : self.dir_value_channels].to(w.dtype)  # (P, N, h0, C')
            if h_ > h0:
                # the dense groups' heads carry no moments: use the weight's first h0 * C' columns (exact; the zero
                # padding + full-width GEMM it replaces was half the readout at every size,
                w = w[:, : h0 * moments.shape[-1]]
            dv = dir_value_readout(self, moments.reshape(p_, n_, -1), w, readout)
            attn_output = attn_output + dv.to(attn_output.dtype)
        return attn_output, None

    @torch.autocast("cuda", enabled=False)
    def _dir_value_impl(
        self,
        hidden_states,
        query_states,
        key_states,
        attention_mask,
        pair_values,
        head_weight=None,
        full_scores=False,
    ) -> torch.Tensor:
        w = self.dir_value_proj_weight  # fp32 in production; fp64 under a double() model
        moments = dir_value_moments_heads(
            query_states,
            key_states,
            attention_mask,
            pair_values,
            scaling=self.scaling,
            num_channels=self.dir_value_channels,
            # the bf16 pair value is the bf16 line's contract only: the high-precision (six_term) line's kernels and their reference run it in fp32,
            # so this torch contraction (the path a CPU-only process takes) follows the model's CURRENT line, not the build-time flag alone
            bf16=self.dir_value_bf16 and self.kernel_precision != "six_term",
            full_scores=full_scores,
        )
        p_, n_ = hidden_states.shape[:2]
        if head_weight is not None:
            moments = moments * head_weight.to(moments.dtype).unsqueeze(-1)  # (P, N, H, C')
        feats = moments.reshape(p_, n_, -1)  # (P, N, H * C')
        readout = dir_value_readout_mode(
            self, w
        )  # the rule of the fused site (dir_value_readout.py)
        if readout == "bf16":
            w = w.to(torch.bfloat16)
        return dir_value_readout(self, feats.to(w.dtype), w, readout)

    # ------------------------------------------------------------------ lattice-image LIST path
    # Torch scatters over the compacted (P, N, C) image list from
    # ``list_images``; the per-image gate is the eager torch gather (``list_attention.radial_gate_logits``).

    def _list_live_prefix(self, nbr_dist: torch.Tensor, far: float) -> int:
        """Length of the batch's longest LIVE prefix of the image list (``list_attention.list_live_prefix``)."""
        return list_live_prefix(nbr_dist, far, direct_forces=bool(self.config.direct_forces))

    def _radial_gate(
        self,
        hidden_states: torch.Tensor,
        nbr_dist: torch.Tensor,
        nbr_disp: torch.Tensor,
        nbr_col: torch.Tensor,
        basis: torch.Tensor
        | None = None,  # (P, N, C, R*S) shared per-image basis (ChiBackbone.list_features)
    ) -> torch.Tensor:
        """Per-image radial gate logit ``s_ijL`` ``(P, N, C)`` / ``(P, N, C, G)``
        (``list_attention.radial_gate_logits``; shared with the mcore twin)."""
        return radial_gate_logits(
            self,
            hidden_states,
            nbr_dist,
            nbr_disp,
            nbr_col,
            basis=basis,
            direct_forces=bool(self.config.direct_forces),
        )

    def _gate_basis(self, ndist: torch.Tensor, ndisp: torch.Tensor) -> torch.Tensor:
        """Per-image gate basis ``(P, N, C, R*S)`` (``list_attention.gate_basis``)."""
        return gate_basis(self, ndist, ndisp)

    def _dv_list_features(self, ndisp: torch.Tensor) -> torch.Tensor:
        """Dir-value monomials of the i -> j image displacement (``list_attention.dv_list_features``)."""
        return dv_list_features(self, ndisp)


class ChiDecoderLayer(nn.Module):
    def __init__(self, config: ChiSettings, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = ChiAttention(config=config, layer_idx=layer_idx)

        self.mlp = ChiMLP(config)
        self.input_layernorm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        normed_input = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=normed_input,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )
        tail = getattr(self, "_tail_compiled", None)
        return (
            tail(residual, hidden_states)
            if tail is not None
            else self._tail(residual, hidden_states)
        )

    def _tail(self, residual: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        """Post-attention norm + residual, the MLP block with its norms + residual."""
        hidden_states = self.post_attention_layernorm(attn_out)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

    def compile_inference_glue(self, on: bool = True) -> None:
        """Inference, small systems: compile the layer's tail (:meth:`_tail`) so Inductor fuses the
        elementwise glue around the three MLP GEMMs -- the traced forward spends ~35 of its ~63 launches per layer on
        casts, masks, residual adds, silu * up and fills, each at the 2-3 us launch floor under a CUDA graph. The
        attention block (kernels) stays eager. Static shapes; call before the warm-up / capture."""
        self._tail_compiled = (
            torch.compile(self._tail, dynamic=False, fullgraph=False) if on else None
        )


class ChiPreTrainedModel(ChiPreTrainedBase):
    config: ChiSettings
    config_class = ChiSettings


def build_dataset_group_mask(config, num_groups: int, mapping) -> torch.Tensor:
    """``(D, G)`` float table indexed by ``dataset_id``: 1 on the cutoff groups dataset ``d``
    may use, 0 elsewhere; unlisted datasets use every group. The group-level twin of
    :func:`build_dataset_head_mask` (embedding cutoff groups, the ``head_group_datasets`` rule)."""
    names = sorted(str(n) for n in getattr(config, "dataset_list", []) or [])
    mask = torch.ones(max(len(names), 1), int(num_groups))
    for ds, groups in (mapping or {}).items():
        if ds not in names:
            raise KeyError(
                f"the embedding-group rule names dataset {ds!r}, which is not in the model's dataset_list"
            )
        row = torch.zeros(int(num_groups))
        for g in groups:
            row[int(g)] = 1.0
        mask[names.index(ds)] = row
    return mask


class ChiEmbedding(nn.Module):
    def __init__(self, config: ChiSettings):
        super().__init__()
        self.config = (
            config  # the non-persistent buffers' source (``_nonpersistent_buffer_values``)
        )

        self.atomic_embedding = nn.Embedding(config.max_num_elements, config.hidden_size)
        self.atomic_norm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        init_atomic_embedding(self.atomic_embedding)

        self.list_cutoff = _lattice_list_cutoff(config)  # the image list's radius
        # The moment displacement embedding. Without embedding
        # cutoff groups its single envelope starts at ``embedding_learnable_cutoff_init`` (else the attention layers'
        # shared init) with the shared alpha / beta inits, clamped to ``envelope_cutoff_max``.
        disp_envelope_learnable_cutoff_init = (
            getattr(config, "embedding_learnable_cutoff_init", None) or config.learnable_cutoff_init
        )
        # Layer-0 cutoff groups (``embed_cutoff_caps``): the disp embedding gets one capped
        # learnable envelope per group (the same ``HeadGroupEnvelopes`` the attention layers
        # use, so the envelope LR group / no-decay rule / cutoff logging pick them up) and
        # the single ``disp_envelope`` is not built. Datasets select their groups through
        # ``head_group_datasets`` (the head-group rule) -- see DispBasisEmbedding.
        self.embed_groups = getattr(config, "embed_cutoff_caps", None) is not None
        if self.embed_groups:
            cut_init, alpha_init, beta_init = config.embed_group_envelope_inits()
            self.disp_envelope = None
            self.embed_group_envelopes = HeadGroupEnvelopes(
                config.embed_cutoff_caps,
                cut_init,
                alpha_init,
                beta_init,
            )
            self.disp_basis = DispBasisEmbedding(
                config, None, group_envelopes=self.embed_group_envelopes
            )
            self.register_buffer(
                "dataset_embed_group_mask",
                self._nonpersistent_buffer_values()["dataset_embed_group_mask"],
                persistent=False,
            )
        else:
            self.embed_group_envelopes = None
            self.dataset_embed_group_mask = None
            self.disp_envelope = EnvelopeWithCutoff(
                learnable_cutoff_init=disp_envelope_learnable_cutoff_init,
                envelope_alpha_init=config.envelope_alpha_init,
                envelope_beta_init=config.envelope_beta_init,
                cutoff_max=float(config.envelope_cutoff_max),
            )
            # Shares `disp_envelope` so the smooth cutoff lives in exactly one place.
            self.disp_basis = DispBasisEmbedding(config, self.disp_envelope)
        self.disp_norm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Atomic-number and charge / spin embedding modules: FairChem-derived builders
        # (``_layers/_fairchem_charge_spin.py``); names and construction order set the state-dict keys.
        self.node_linear = linear_activation(
            config.hidden_size * 2, config.hidden_size, config.hidden_act
        )
        self.node_linear_norm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.charge_embedding = charge_spin_linear_embedding(config.hidden_size)

        self.dataset_embedding = None
        if has_dataset_embedding(config):
            self.dataset_embedding = nn.Embedding(config.num_embedding_groups, config.hidden_size)
            # dataset_id -> embedding-group row: grouped datasets share a row while
            # dataset_id stays per-dataset for norm/refs/metrics. Non-persistent
            # (rebuilt from config, never round-tripped through the checkpoint).
            self.register_buffer(
                "dataset_to_group",
                self._nonpersistent_buffer_values()["dataset_to_group"],
                persistent=False,
            )

        self.charge_norm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.spin_embedding = charge_spin_linear_embedding(config.hidden_size)
        self.spin_norm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.charge_spin_linear = linear_activation(
            config.hidden_size * 2, config.hidden_size, config.hidden_act
        )
        self.charge_spin_norm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _compute_node_embeddings(
        self, data: ChiData, step_feats: dict | None = None
    ) -> torch.Tensor:
        """Initial node embeddings (P, max_atoms, hidden) from atomic numbers + disp. ``step_feats``: the backbone's per-step image-sum
        inputs (``ChiBackbone.forward``, ``model.dense_periodic: image_sum``; :meth:`DispBasisEmbedding.moments_groups`)."""
        node_embeddings = self.atomic_embedding(data.atomic_numbers)
        node_embeddings = self.atomic_norm(node_embeddings)

        if getattr(data, "nbr_disp", None) is None:
            raise RuntimeError("the displacement embedding needs the image list (data.nbr_disp)")
        if self.embed_groups:
            # Embedding cutoff groups (v3c): the layer-0 embedding is v2's -- moments with one capped envelope per
            # group (6 A / 30 A), datasets masked per group: groups inside the image list's radius sum over the list,
            # wider live groups over the per-atom lattice geometry the preprocess builds (``data.lattice``).
            disp_embedding = self._compute_disp_embedding(data, step_feats)
        else:
            # The single envelope: the moments reduce over the compacted (j, image) list, which already excludes
            # padding / cross-sample pairs and zeroes its own tail through the 2 r_c sentinel -- so no mask.
            agg, occ = self.disp_basis.moments(data.nbr_disp, data.nbr_dist, None)
            disp_embedding = self.disp_basis._readout(agg, occ)
        disp_embedding = self.disp_norm(disp_embedding)
        node_embeddings = torch.cat([node_embeddings, disp_embedding], dim=-1)

        node_embeddings = node_embeddings * data.atom_mask.unsqueeze(-1)

        return node_embeddings

    def _compute_disp_embedding(
        self, data: ChiData, step_feats: dict | None = None
    ) -> torch.Tensor:
        """The embedding cutoff groups' node embeddings (P, max_atoms, hidden):
        :meth:`DispBasisEmbedding.moments_groups` over the image list and the per-atom lattice geometry
        (``data.lattice``), each group masked per sample's dataset. ``step_feats``: see
        :meth:`_compute_node_embeddings`."""
        if getattr(data, "lattice", None) is None:
            raise RuntimeError(
                "embed_cutoff_caps needs the per-atom lattice geometry (data.lattice)"
            )
        group_mask = None
        if (
            self.dataset_embed_group_mask is not None
            and getattr(data, "dataset_id", None) is not None
        ):
            group_mask = self.dataset_embed_group_mask[data.dataset_id.long()]  # (P, N, G)
        # cutoff groups inside the image list's radius sum over the list (O(rows x slots)), wider live groups over the lattice; dead groups are skipped
        agg, occ = self.disp_basis.moments_groups(
            data.lattice,
            group_mask,
            data.nbr_disp,
            data.nbr_dist,
            float(self.list_cutoff),
            step_feats=step_feats,
        )
        return self.disp_basis._readout(agg, occ)

    def _nonpersistent_buffer_values(self) -> dict[str, torch.Tensor]:
        """The config-built dataset tables (see ``pretrained.reset_nonpersistent_buffers``): ``dataset_embed_group_mask``
        (embedding cutoff groups) and ``dataset_to_group`` (dataset -> embedding row; identity without a map)."""
        config, out = self.config, {}
        if getattr(config, "embed_cutoff_caps", None) is not None:
            out["dataset_embed_group_mask"] = build_dataset_group_mask(
                config,
                len(config.embed_cutoff_caps),
                getattr(config, "embed_group_datasets_resolved", None),
            )
        if has_dataset_embedding(config):
            group_idx = config.dataset_to_embedding_group
            if group_idx is None:
                group_idx = list(range(config.num_embedding_groups))  # identity
            out["dataset_to_group"] = torch.tensor(group_idx, dtype=torch.long)
        return out

    def forward(self, data: ChiData, step_feats: dict | None = None) -> torch.Tensor:
        """Node embeddings (P, max_atoms, hidden). Charge/spin already per-atom. ``step_feats``: see
        :meth:`_compute_node_embeddings` (None = build everything here)."""
        node_embeddings = self._compute_node_embeddings(data, step_feats)
        node_embeddings = self.node_linear(node_embeddings)
        node_embeddings = self.node_linear_norm(node_embeddings)

        # Charge/spin embeddings (already per-atom from preprocessing), masked by atom_mask.
        charge_spin = charge_spin_embedding(self, data.charge, data.spin, data.atom_mask)

        if self.dataset_embedding is not None:
            group_id = self.dataset_to_group[data.dataset_id]
            dataset_embedding = self.dataset_embedding(group_id) * data.atom_mask.unsqueeze(-1)
            node_embeddings = node_embeddings + dataset_embedding

        node_embeddings = node_embeddings + charge_spin

        node_embeddings = node_embeddings * data.atom_mask.unsqueeze(-1)

        return node_embeddings


def has_dataset_embedding(config) -> bool:
    """Whether the model carries a dataset-embedding table: more than one embedding group, or one group with
    ``dataset_embedding_single_group`` (a model cut to one head slot keeps that group's trained row)."""
    n = config.num_embedding_groups
    return n is not None and (
        n > 1 or (n == 1 and bool(getattr(config, "dataset_embedding_single_group", False)))
    )


def build_dataset_head_mask(config) -> torch.Tensor:
    """``(D, H)`` float head mask table indexed by ``dataset_id`` (``head_group_datasets``).

    Row ``d`` is 1 on the heads of the groups dataset ``d`` may use, 0 elsewhere; datasets
    the config does not list use every head. ``D`` follows the model's dataset-id
    namespace (``sorted(dataset_list)``), like the stacked heads' ``(K, D)`` tables.
    """
    names = sorted(str(n) for n in getattr(config, "dataset_list", []) or [])
    num_heads = int(config.num_attention_heads)
    mask = torch.ones(max(len(names), 1), num_heads)
    head_to_group = torch.tensor(config.head_to_group)
    for ds, groups in (getattr(config, "head_group_datasets", None) or {}).items():
        if ds not in names:
            raise KeyError(
                f"head_group_datasets names dataset {ds!r}, which is not in the model's dataset_list"
            )
        allowed = torch.zeros(num_heads, dtype=torch.bool)
        for g in groups:
            allowed |= head_to_group == int(g)
        mask[names.index(ds)] = allowed.to(mask.dtype)
    return mask


class ChiBackbone(ChiPreTrainedModel):
    def __init__(self, config: ChiSettings):
        super().__init__(config)
        self.embed_tokens = ChiEmbedding(config)
        self.layers = nn.ModuleList(
            [ChiDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = ChiRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Per-dataset head masks (``head_group_datasets``): ``(D, H)`` table indexed by the
        # per-atom ``dataset_id``, published to every layer as ``head_mask (P, N, H)``.
        if getattr(config, "head_cutoff_caps", None) is not None:
            self.register_buffer(
                "dataset_head_mask",
                self._nonpersistent_buffer_values()["dataset_head_mask"],
                persistent=False,
            )
        else:
            self.dataset_head_mask = None
        # the fused list kernels read the dense group's per-step tile CSR (``ChiBackbone.forward`` builds it)
        self._fused_list_attn = config.uses_list_attention()

    def init_weights(self):
        pass

    def _nonpersistent_buffer_values(self) -> dict[str, torch.Tensor]:
        """The per-dataset head mask (see ``pretrained.reset_nonpersistent_buffers``)."""
        if getattr(self.config, "head_cutoff_caps", None) is None:
            return {}
        return {"dataset_head_mask": build_dataset_head_mask(self.config)}

    def list_features(self, nbr_dist, nbr_disp, nbr_col=None, pad: bool = True) -> dict | None:
        """Per-step list features shared by every layer: the gate basis and the dir-value monomials
        (``list_attention.compute_list_features``). Also called by a registered force-vjp split
        (:meth:`ChiForAtomisticsBase.set_force_vjp`) on its primals. ``pad=False``: a narrow kernel list stays
        narrow (layer checkpointing pads per call, ``model.list_slots``)."""
        if nbr_dist is None:
            return None
        return compute_list_features(
            self.config,
            self.layers[0].self_attn,
            nbr_dist,
            nbr_disp,
            nbr_col,
            pad=pad,
        )

    def enable_layer_checkpointing(self, on: bool = True, row_chunks: int = 1) -> None:
        """Gradient-force INFERENCE: recompute each decoder layer in backward instead of keeping 20 layers of saved
        activations (plain layer loop). No effect without a gradient.
        ``row_chunks > 1``: the recompute + backward of each layer run per ROW CHUNK (``row_chunked_ckpt``: the
        attention state and the kernels' backward workspace scale with a chunk, not the whole system's rows); 1 = the plain
        ``torch.utils.checkpoint`` path, unchanged."""
        if int(row_chunks) < 1:
            raise ValueError(f"row_chunks must be >= 1, got {row_chunks}")
        self._ckpt_layers = bool(on)
        self._ckpt_row_chunks = int(row_chunks)

    def compile_inference_glue(self, on: bool = True) -> int:
        """Inference: :meth:`ChiDecoderLayer.compile_inference_glue` on every layer; returns the count."""
        n = 0
        for layer in self.layers:
            if hasattr(layer, "compile_inference_glue"):
                layer.compile_inference_glue(on)
                n += 1
        return n

    def fuse_input_projections(self) -> int:
        """Inference fusion of every list-attention layer's input projections (:meth:`ChiAttention.fuse_input_projections`)."""
        n = 0
        for layer in self.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "fuse_input_projections"):
                attn.fuse_input_projections()
                n += int(getattr(attn, "fused_q_proj", None) is not None)
        return n

    def dense_tile_csr(self, input_ids, head_mask_global: torch.Tensor | None) -> tuple | None:
        """The fused list kernels' dense-group tile-pair CSR ``(tile_rowptr, tile_cols)``, once per step, or None (no
        fused list kernels / no lattice geometry). Built over the GLOBAL dense-live atoms (every atom stays a valid
        column) under the group's cutoff cap. Above ``tile_csr.HASH_MIN_TILES`` tiles the square builder runs on the spatial
        hash (same pairs). Integer outputs (no gradient); shared by :meth:`forward` and a registered force-vjp split
        (:meth:`ChiForAtomisticsBase.set_force_vjp`), which hands it to every layer as a constant."""
        if not self._fused_list_attn or input_ids.lattice is None:
            return None
        lat = input_ids.lattice
        hl = self.config.head_group_sizes_resolved[0]
        dense_live = (
            (head_mask_global[..., hl:] > 0).any(-1).to(torch.int32)
            if head_mask_global is not None
            else lat.amask.to(torch.int32)
        )
        return build_tile_csr(
            lat.pos, lat.amask, lat.sid, dense_live, float(self.config.head_cutoff_caps[-1])
        )

    def _dense_live(self, lat, head_mask_global: torch.Tensor | None) -> torch.Tensor:
        """``(P, N)`` int32: the atoms with a dense head live (every live atom without a head-group table)."""
        hl = self.config.head_group_sizes_resolved[0]
        if head_mask_global is not None:
            return (head_mask_global[..., hl:] > 0).any(-1).to(torch.int32)
        return lat.amask.to(torch.int32)

    def image_columns_for(self, input_ids, head_mask_global: torch.Tensor | None):
        """The exact periodic dense groups' column set (:func:`~nvalchemi_models.models.chi._geometry.image_columns.image_columns`),
        or None: ``model.dense_periodic != "image_sum"``, no fused list kernels / lattice geometry, or no periodic sample with a
        dense head live (a HOST decision)."""
        if getattr(self.config, "dense_periodic", "plain") != "image_sum":
            return None
        if (
            not self._fused_list_attn
            or input_ids is None
            or getattr(input_ids, "lattice", None) is None
        ):
            return None
        lat = input_ids.lattice
        live = self._dense_live(lat, head_mask_global)
        periodic = (lat.pbc > 0.5).any(-1) & (lat.sid >= 0)
        if not bool((periodic & (live > 0)).any()):
            return None
        from nvalchemi_models.models.chi._geometry.image_columns import (
            check_image_sum_memory,
            image_columns,
        )

        cols = image_columns(lat, live, float(self.config.head_cutoff_caps[-1]))
        if lat.pos.is_cuda:
            dense_heads = int(sum(self.config.head_group_sizes_resolved[1:]))
            check_image_sum_memory(
                int(lat.amask.shape[0]) * cols.n_home,
                int(cols.lattice.amask.shape[1]),
                dense_heads,
                torch.cuda.mem_get_info(lat.pos.device)[0],
            )
        return cols

    def image_tile_csr(self, image_cols, head_mask_global: torch.Tensor | None) -> tuple:
        """The rectangular dense-group tile CSR of the home rows over the image columns (integer, no gradient)."""
        from nvalchemi_models.models.chi._geometry.tiles.csr import build_tile_csr_rect
        from nvalchemi_models.models.chi._layers.attention.state import (
            tile_cols_rect as _tile_cols_rect,
        )

        lat = image_cols.lattice
        live = self._dense_live(lat, None) if head_mask_global is None else None
        if live is None:
            hl = self.config.head_group_sizes_resolved[0]
            home = (head_mask_global[..., hl:] > 0).any(-1).to(torch.int32)
            live = torch.gather(home, 1, image_cols.col_idx) * lat.amask
        n, n_ext = image_cols.n_home, int(lat.amask.shape[1])
        with torch.no_grad():
            rp, cols = build_tile_csr_rect(
                lat.pos.detach(),
                lat.amask,
                lat.sid,
                live,
                float(self.config.head_cutoff_caps[-1]),
                0,
                n,
                tile=TILE_ATOMS,
            )
        return rp, _tile_cols_rect(cols, n, n_ext, TILE_ATOMS)

    def head_mask_for(self, input_ids) -> torch.Tensor | None:
        """``(P, N, H)`` per-atom head-group mask of the batch (``head_group_datasets``), or None.

        Shared by :meth:`forward` and a registered force-vjp split
        (:meth:`ChiForAtomisticsBase.set_force_vjp`), which runs the layer loop outside this method.
        """
        if (
            self.dataset_head_mask is not None
            and getattr(input_ids, "dataset_id", None) is not None
        ):
            return self.dataset_head_mask[input_ids.dataset_id.long()]
        return None

    def forward(
        self,
        input_ids: ChiData | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> BaseModelOutput:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        head_mask = self.head_mask_for(input_ids)
        head_mask_global = head_mask

        # layer checkpointing (gradient-force inference) keeps a narrow image list narrow for the step and pads it per
        # kernel call (``model.list_slots``); without it the padded copy is made once and shared by every layer's
        # autograd context (identical lists at the default 1024 slots: the pad is a no-op)
        ckpt = (
            bool(getattr(self, "_ckpt_layers", False))
            and torch.is_grad_enabled()
            and not self.training
        )
        list_feats = self.list_features(
            input_ids.nbr_dist, input_ids.nbr_disp, input_ids.nbr_col, pad=not ckpt
        )
        image_cols = self.image_columns_for(input_ids, head_mask_global)
        if image_cols is not None:
            # exact periodic dense groups (``model.dense_periodic: image_sum``): every layer's dense group reads the home atoms
            # plus their image copies (rows = the home atoms); the embedding's wide groups run over the image list when
            # their cutoffs fit inside it (exact: the list holds every image), else over the copies (``moments_groups``)
            dense_csr = None
        else:
            dense_csr = self.dense_tile_csr(input_ids, head_mask_global)

        if inputs_embeds is None:
            step_feats = (
                None
                if image_cols is None
                else {"image_sum": True, "image_lattice": image_cols.lattice}
            )
            inputs_embeds = self.embed_tokens(input_ids, step_feats=step_feats)

        hidden_states = inputs_embeds

        if image_cols is not None:
            list_feats = dict(list_feats or {})
            list_feats["tile_csr"] = self.image_tile_csr(image_cols, head_mask_global)
            list_feats["row0"] = 0
            list_feats["lattice_local"] = image_cols.lattice
            list_feats["image_cols"] = image_cols.col_idx
        elif dense_csr is not None:
            list_feats = dict(list_feats or {})
            list_feats["tile_csr"] = dense_csr

        layer_kwargs = dict(
            attention_mask=attention_mask,
            head_mask=head_mask,
            position_ids=position_ids,
            dist_pairwise=input_ids.dist_pairwise,
            lattice=input_ids.lattice,
            disp_pairwise=input_ids.disp_pairwise,
            nbr_disp=input_ids.nbr_disp,
            nbr_dist=input_ids.nbr_dist,
            nbr_col=input_ids.nbr_col,
            list_feats=list_feats,
            **kwargs,
        )
        row_chunks = int(getattr(self, "_ckpt_row_chunks", 1)) if ckpt else 1
        if ckpt:
            # gradient-force INFERENCE at large N: autograd's saved activations are ~0.8 MB per atom per 20 layers
            # ; recompute each layer in backward instead (one extra
            # forward, O(one layer) of activations). Capture-safe.
            from torch.utils.checkpoint import checkpoint

            if (
                row_chunks > 1
                and row_chunked_reason(self.layers[0], hidden_states, layer_kwargs) is not None
            ):
                row_chunks = 1  # a configuration the row-chunked recompute does not cover: the plain checkpoint
        for decoder_layer in self.layers:
            if row_chunks > 1:
                # ... and with ``row_chunks`` the recompute + backward of the layer run per ROW CHUNK
                # (``row_chunked_ckpt``): the attention state and the kernels' backward workspace scale with a chunk
                hidden_states = row_chunked_layer(
                    decoder_layer, hidden_states, row_chunks, layer_kwargs
                )
            elif ckpt:
                hidden_states = checkpoint(
                    decoder_layer, hidden_states, use_reentrant=False, **layer_kwargs
                )
            else:
                hidden_states = decoder_layer(hidden_states, **layer_kwargs)

        hidden_states = self.norm(hidden_states)

        return BaseModelOutput(
            last_hidden_state=hidden_states,
        )


class ChiForAtomisticsBase(ChiPreTrainedModel):
    """The Chi network: the backbone transformer + the stacked heads, the torch reference of every kernel.
    ``ChiModel`` holds one as its ``potential`` (the base weights; a LoRA preset serves from a copy with its adapter folded in).
    A training or simulation layer extends it by subclassing (``_run_backbone`` / ``forward``)."""

    def __init__(self, config: ChiSettings):
        super().__init__(config)

        # The fused list layer is built for kappa = 10 (``attn_logit_cap``); its taper width, precision line and list capacity are this
        # model's, bound on the attention modules from the config.
        if config.uses_list_attention():
            check_logit_cap(config.attn_logit_cap)

        # Global dataset-id namespace that stacked transforms index into.
        self.dataset_list = list(config.dataset_list)

        self.data_preprocess = lambda data: data_preprocess(data, cfg=config)

        self.model = ChiBackbone(config)

        # Heads. Stacked head kinds emit ``StackedPredictions`` and consume per-slot
        # batched transforms / losses read inline from each slot YAML entry.
        self.heads = nn.ModuleDict()
        # task name -> owning ``StackedHeadGroup``, for predict / denormalize_predictions dispatch.
        self._stacked_task_to_group: dict[str, StackedHeadGroup] = {}
        # Global dataset namespace (sorted-unique base names) shared with the
        # collater's ``batch.dataset_id``; stacked transforms index (K, D) tables.
        self._dataset_key_to_id: dict[str, int] = {
            name: i for i, name in enumerate(sorted(self.dataset_list))
        }
        if config.heads:
            for name in sorted(config.heads):
                spec = dict(config.heads[name])
                kind = spec.pop("kind")
                if kind in DIRECT_STACKED_HEAD_KINDS + GRADIENT_STACKED_HEAD_KINDS:
                    group = self._build_stacked_ef_group(
                        name,
                        config,
                        spec,
                        with_stress=kind.endswith("_stress"),
                        gradient=kind in GRADIENT_STACKED_HEAD_KINDS,
                    )
                    self.heads[name] = group
                    for slot in group.slot_specs:
                        if getattr(slot, "energy_task", None):
                            self._stacked_task_to_group[slot.energy_task] = group
                        if getattr(slot, "forces_task", None):
                            self._stacked_task_to_group[slot.forces_task] = group
                        if getattr(slot, "stress_task", None):
                            self._stacked_task_to_group[slot.stress_task] = group
                else:
                    raise ValueError(
                        f"head {name!r}: unknown kind {kind!r}; supported: "
                        f"{DIRECT_STACKED_HEAD_KINDS + GRADIENT_STACKED_HEAD_KINDS}"
                    )

        # Gradient (autograd EFS) groups: derive the preprocessing flags that ``data_preprocess`` reads from the head kind.
        gradient_groups = [
            h for h in self.heads.values() if isinstance(h, GradientStackedHeadGroup)
        ]
        self._has_gradient_head = bool(gradient_groups)
        # a training route's force vjp (``set_force_vjp``)
        self._force_vjp = None
        if gradient_groups:
            derived_stress = any(g.has_stress for g in gradient_groups)
            config.direct_forces = False
            config.regress_forces = True
            config.regress_stress = derived_stress
        config.use_compile = (
            False  # an inference model never compiles (the kernel runtime captures its own graphs)
        )

        # The state-dict aliases (the shared embedding-group envelope): ``save`` writes the second name once, ``load``
        # fills it back.
        self.init_weights()

        # ``model.linear_gemm_impl: bf16w``: the decoder layers' nn.Linear GEMMs on bf16 weights x the fp32 activation split
        # exactly into 3 bf16 terms (``bf16_linear.Bf16wLayerLinear``, sharing the Parameters: state-dict keys unchanged);
        # ``torch`` (default) leaves every module untouched.
        convert_layer_linears(self, getattr(config, "linear_gemm_impl", "torch"))

    def get_expanded_tied_weights_keys(self) -> dict:
        """The ``{alias: source}`` map of every parameter / buffer the model registers under more than one name. The embedding's cutoff groups share ONE envelope module between
        ``embed_group_envelopes`` and ``disp_basis.group_envelopes`` (one learned cutoff per group, read by both), so its
        ``cutoff`` / ``raw_alpha_cutoff`` / ``raw_beta_cutoff`` parameters appear twice in the state dict. Declaring the second name
        an alias of the first lets ``save`` write it once and ``load`` re-tie it. Computed from the module tree,
        never from a config flag."""
        first: dict[int, str] = {}
        aliases: dict[str, str] = {}
        # parameters only: the shared envelope's buffer (``cutoff_max``) is
        # non-persistent, so it is never saved and needs no tie
        for name, tensor in self.named_parameters(remove_duplicate=False):
            key = id(tensor)
            if key in first:
                aliases[name] = first[key]
            else:
                first[key] = name
        return aliases

    def init_weights(self):
        """Initialize backbone Linear/Embedding modules (heads init themselves)."""
        init_backbone_weights(self.model, self.config)
        # Zero-init contract of the per-image radial gate (step 0 == plain model): re-zero the query side.
        for layer in self.model.layers:
            if getattr(layer.self_attn, "radial_gate", 0) > 0:
                nn.init.zeros_(layer.self_attn.rad_q.weight)

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "node_embeddings": (self.config.hidden_size,),
            "graph_embeddings": (self.config.hidden_size,),
        }

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    def _target_field_map(self) -> dict[str, str]:
        return target_field_map(heads=self.heads)

    def _output_names(self) -> set[str]:
        return output_names(heads=self.heads)

    def _dataset_id_to_name(self) -> dict[int, str]:
        return dataset_id_to_name(self._dataset_key_to_id)

    @staticmethod
    def _max_atoms_in_batch(batch: TensorBatch) -> int:
        return max_atoms_in_batch(batch)

    def adapt_input(self, data: TensorBatch | ChiBatch, **kwargs: Any) -> ChiBatch:
        """Convert a ``TensorBatch`` into private ``ChiBatch`` input."""
        return adapt_chi_input(
            data,
            config=self.config,
            heads=self.heads,
            dataset_key_to_id=self._dataset_key_to_id,
            model_name=type(self).__name__,
            **kwargs,
        )

    def compute_embeddings(
        self,
        data: TensorBatch | ChiBatch,
        **kwargs: Any,
    ) -> TensorBatch | ChiBatch:
        packed = self.adapt_input(data, **kwargs)
        emb = self._run_backbone(packed)
        node_reps = emb["node_reps"]
        graph_reps = self._mean_graph_embeddings(node_reps, packed)
        node_embeddings = scatter_packed_nodes(
            node_reps,
            packed.packed_to_flat_index,
            atom_mask=packed.atom_mask,
            num_nodes=packed.num_nodes,
        )
        if not isinstance(data, ChiBatch):  # a TensorBatch (adapt_input accepts only the two)
            data.node_embeddings = node_embeddings
            data.graph_embeddings = graph_reps[: data.num_graphs]
            return data
        data.node_embeddings = node_embeddings
        data.graph_embeddings = graph_reps
        return data

    @staticmethod
    def _mean_graph_embeddings(
        node_reps: torch.Tensor,
        batch: ChiBatch,
    ) -> torch.Tensor:
        graph_reps = node_reps.new_zeros((batch.num_samples, node_reps.shape[-1]))
        if bool(batch.atom_mask.any()):
            sample_index = batch.sample_id[batch.atom_mask].long()
            flat_reps = node_reps[batch.atom_mask]
            graph_reps.scatter_add_(
                0,
                sample_index[:, None].expand(-1, node_reps.shape[-1]),
                flat_reps,
            )
        return graph_reps / batch.natoms.clamp(min=1).to(node_reps.dtype).unsqueeze(-1)

    def _run_backbone(self, data) -> dict:
        """Preprocess + backbone -> the dict every head consumes (``node_reps``, ``displacement``, ``orig_cell``). A subclass may
        override it (e.g. a training split of the backbone's backward); the heads read only these keys."""
        with torch.autocast("cuda", enabled=False), _record_function("data_preprocess"):
            input_ids, attn_mask, displacement, orig_cell = self.data_preprocess(data)

        if self._force_vjp is not None:
            with _record_function("force_vjp_backbone"):
                return self._force_vjp.run_backbone(
                    self, input_ids, attn_mask, displacement, orig_cell
                )

        with _record_function("backbone"):
            output = self.model(input_ids=input_ids, attention_mask=attn_mask)

        emb = {
            "node_reps": output.last_hidden_state,
            "displacement": displacement,
            "orig_cell": orig_cell,
        }
        return emb

    @property
    def force_vjp(self):
        """The registered force vjp (a training route), or None: the plain monolithic ``autograd.grad`` of the head."""
        return self._force_vjp

    def set_force_vjp(self, impl) -> None:
        """Register (or, with None, remove) the force vjp: ``impl.run_backbone(model, input_ids, attn_mask, displacement,
        orig_cell)`` replaces the plain backbone run and its ``emb["force_vjp"]`` entry carries the gradient head's force leg."""
        self._force_vjp = impl

    def forward(self, data) -> dict:
        """Run backbone + every head: flat task-keyed predictions ``{task_name: {prop: tensor}, ...}``; stacked groups also stash
        the raw stacked tensors under ``out["__stacks__"]``. Physical units through :meth:`predict`."""
        return self._forward_predictions(data)

    def _forward_predictions(self, data) -> dict:
        """Backbone + heads body -> flat task-keyed predictions.

        Called by ``forward``.

        With a gradient EFS head the whole body runs under ``enable_grad`` —
        the head's ``autograd.grad`` needs the pos→energy graph even when the
        caller evaluates under ``torch.no_grad()``. ``inference_mode`` cannot be
        re-enabled from inside, so it's rejected loudly.
        """
        if self._has_gradient_head:
            if torch.is_inference_mode_enabled():
                raise RuntimeError(
                    "Gradient EFS heads need autograd to compute forces/stress; "
                    "run inference under torch.no_grad() instead of torch.inference_mode()."
                )
            with torch.enable_grad():
                return self._forward_predictions_body(data)
        return self._forward_predictions_body(data)

    def _forward_predictions_body(self, data) -> dict:
        data = self.adapt_input(data)
        emb = self._run_backbone(data)

        out: dict = {}
        head_outputs: dict[str, dict] = {}
        stacks: dict = {}  # {head_name: StackedPredictions}
        # Single autocast(enabled=False) for all heads — a per-head context would
        # fragment the compile graph.
        with torch.autocast(device_type="cuda", enabled=False):
            for name, head in self.heads.items():
                if isinstance(head, StackedHeadGroup):
                    stacked_out = head.stacked_forward(emb, data)
                    routed = head.route_predictions(stacked_out)
                    stacks[name] = stacked_out
                    head_outputs[name] = routed
                    out.update(routed)
                    continue
                head_out = head(data, emb)
                head_outputs[name] = head_out
                # Routed-EF heads return {task: {prop: tensor}} -> flatten into out;
                # plain heads return {prop: tensor}, keyed by head name.
                if head_out and isinstance(next(iter(head_out.values())), dict):
                    out.update(head_out)
                else:
                    out[name] = head_out

        out["head_outputs"] = head_outputs
        out["__stacks__"] = stacks
        node_reps = emb["node_reps"]
        if node_reps is not None and node_reps.requires_grad and not self.training:
            # grad is enabled for the force autograd, with no backward after it: ``out`` must not keep the decoder's
            # parameter-connected graph alive
            node_reps = node_reps.detach()
        out["node_reps"] = node_reps
        return out

    @staticmethod
    def _normalize_normalizer_spec(spec) -> dict | None:
        """Coerce an inline slot-YAML normalizer entry to the ``_stack_dataset_normalizer`` dict form.

        ``None`` or ``{dataset_stats, transform [, default_dataset]}``;
        ``target_kind`` is hardcoded per branch by the caller (no ``per_atom``).
        Returns ``None`` when empty / missing.
        """
        if spec is None:
            return None
        spec = dict(spec)
        if not spec.get("dataset_stats"):
            return None
        return {
            "dataset_stats": {
                str(ds): {
                    "mean": float(s["mean"]),
                    "std": float(s["std"]),
                }
                for ds, s in spec["dataset_stats"].items()
            },
            "transform": str(spec.get("transform", "linear")),
            "default_dataset": spec.get("default_dataset"),
        }

    @staticmethod
    def _normalize_refs_spec(spec) -> dict | None:
        """Coerce an inline slot-YAML element-references entry for ``_stack_dataset_refs``.

        ``None`` or ``{dataset_element_references, default_dataset?}`` with
        per-dataset reference vectors (any ``torch.as_tensor``-able sequence).
        """
        if spec is None:
            return None
        spec = dict(spec)
        per_ds = spec.get("dataset_element_references") or {}
        if not per_ds:
            return None
        return {
            "dataset_element_references": dict(per_ds),
            "default_dataset": spec.get("default_dataset"),
        }

    def _build_stacked_ef_group(
        self,
        head_name: str,
        config: ChiSettings,
        spec: dict,
        with_stress: bool = False,
        gradient: bool = False,
    ):
        """Build a ``StackedHeadGroup`` for routed EF (or EFS when ``with_stress``,
        output_dim=10), or a ``GradientStackedHeadGroup`` when ``gradient``.

        Reads the slot list + inline per-slot transform specs from ``spec`` (YAML
        head block, or the dict from ``derive_heads_spec`` — the authoritative mcore
        supervision contract). The spec's training fields (loss kinds, per-slot coefficients) are read by the
        training layer, not here.

        Gradient kinds predict forces/stress in physical units (autograd of the
        denormalized energy); their forces/stress normalizer specs only decide which datasets a slot owns. Forces
        element references are rejected.
        """
        slots_yaml = list(spec.get("slots", []))
        if not slots_yaml:
            raise ValueError(f"Stacked head {head_name!r}: no slots configured")

        slot_specs: list = []
        energy_norm_specs: list = []
        forces_norm_specs: list = []
        stress_norm_specs: list = []
        energy_refs_specs: list = []
        forces_refs_specs: list = []
        for slot_idx, slot_yaml in enumerate(slots_yaml):
            slot_yaml = dict(slot_yaml)
            energy_task = slot_yaml.get("energy_task")
            forces_task = slot_yaml.get("forces_task")
            stress_task = slot_yaml.get("stress_task")
            if not (energy_task and forces_task):
                raise ValueError(
                    f"Stacked head {head_name!r} slot {slot_idx}: requires both energy_task and forces_task"
                )
            if with_stress and not stress_task:
                raise ValueError(
                    f"Stacked head {head_name!r} slot {slot_idx}: requires stress_task for a *_stress head kind"
                )
            slot_datasets = tuple(str(ds) for ds in slot_yaml.get("datasets", ()) or ())
            if with_stress:
                slot_specs.append(
                    EnergyForceStressSlot(
                        energy_task=energy_task,
                        forces_task=forces_task,
                        stress_task=stress_task,
                        datasets=slot_datasets,
                    )
                )
            else:
                slot_specs.append(
                    EnergyForceSlot(
                        energy_task=energy_task, forces_task=forces_task, datasets=slot_datasets
                    )
                )
            energy_norm_specs.append(
                self._normalize_normalizer_spec(slot_yaml.get("energy_normalizer"))
            )
            forces_norm_specs.append(
                self._normalize_normalizer_spec(slot_yaml.get("forces_normalizer"))
            )
            energy_refs_specs.append(
                self._normalize_refs_spec(slot_yaml.get("energy_element_references"))
            )
            forces_refs_specs.append(
                self._normalize_refs_spec(slot_yaml.get("forces_element_references"))
            )
            if gradient and forces_refs_specs[-1] is not None:
                raise ValueError(
                    f"Gradient head {head_name!r} slot {slot_idx}: forces element "
                    "references are not supported (refs are energy-only offsets)."
                )
            if with_stress:
                stress_norm_specs.append(
                    self._normalize_normalizer_spec(slot_yaml.get("stress_normalizer"))
                )

        if gradient:
            return build_gradient_stacked_head_group(
                cfg=config,
                head_name=head_name,
                slot_specs=tuple(slot_specs),
                with_stress=with_stress,
                energy_transform_specs=energy_norm_specs,
                energy_refs_specs=energy_refs_specs,
                forces_transform_specs=forces_norm_specs,
                stress_transform_specs=stress_norm_specs if with_stress else None,
                dataset_key_to_id=self._dataset_key_to_id,
                num_elements=config.max_num_elements,
            )

        return build_stacked_head_group(
            cfg=config,
            slot_specs=tuple(slot_specs),
            output_dim=10 if with_stress else 4,
            energy_transform_specs=energy_norm_specs,
            forces_transform_specs=forces_norm_specs,
            energy_refs_specs=energy_refs_specs,
            forces_refs_specs=forces_refs_specs,
            dataset_key_to_id=self._dataset_key_to_id,
            num_elements=config.max_num_elements,
            stress_transform_specs=stress_norm_specs if with_stress else None,
        )

    def denormalize_predictions(self, predictions: dict, batch) -> dict:
        """Walk stacked head groups and undo refs + normalizer.

        Each group's ``denormalize`` runs the inverse ``BatchedTransform`` and the
        router rewrites per-task entries in place. Non-stacked heads (e.g. test
        pass-throughs) are returned untouched.
        """
        batch = self.adapt_input(batch)
        out = dict(predictions)
        stacks = predictions.get("__stacks__", {}) or {}
        for head_name, stacked in stacks.items():
            head = self.heads[head_name]
            if not isinstance(head, StackedHeadGroup):
                raise TypeError(
                    f"denormalize_predictions: head {head_name!r} is a {type(head).__name__}, not a StackedHeadGroup"
                )
            denorm_stacked = head.denormalize(stacked, batch)
            out.update(head.route_predictions(denorm_stacked))
        return out

    def predict(self, batch) -> dict:
        """HF-style inference entry: forward + denormalize to physical units.

        Call ``model.eval()`` first. A gradient (autograd) head
        passes ``create_graph=self.training`` to the force/stress
        ``autograd.grad``, so predicting with a TRAIN-mode model would build and
        return a double-backward graph. The caller's own ``torch.no_grad()``
        cannot prevent that: ``_forward_predictions`` re-enables grad internally
        because the forces ARE a derivative. Hence the explicit mode check, and
        the ``no_grad`` here so the returned physical tensors never carry a graph
        on the direct path either.

        ``torch.inference_mode()`` is NOT supported (the internal
        ``enable_grad`` cannot lift it) and raises — use ``no_grad`` or nothing.
        """
        if self.training:
            raise RuntimeError(
                "ChiForAtomisticsBase.predict() is an inference entry point, but the model "
                "is in TRAIN mode — call model.eval() first. A train-mode gradient head "
                "builds a double-backward graph for forces/stress and would return it here."
            )
        batch = self.adapt_input(batch)
        with torch.no_grad():
            out = self.forward(batch)
            return self.denormalize_predictions(out, batch)


__all__ = [
    "_inverse_softplus",
    "BaseModelOutput",
    "ChiAttention",
    "ChiBackbone",
    "ChiData",
    "ChiDecoderLayer",
    "ChiEmbedding",
    "ChiForAtomisticsBase",
    "ChiMLP",
    "ChiPreTrainedBase",
    "ChiPreTrainedModel",
    "ChiRMSNorm",
    "EnvelopeWithCutoff",
    "LearnableEnvelope",
    "reset_nonpersistent_buffers",
]
