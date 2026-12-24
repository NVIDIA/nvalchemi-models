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

"""The embedding bundles' weight pack: a PLAIN ``dict[str, Tensor]`` and a model-side-free mapper from an HF state dict.

:func:`embedding_weights_from_state_dict` is a pure function on a dict of tensors (no model class, no module walk):
it picks the embedding's tensors under a prefix, derives the small resident tables the kernels read (RBF grids,
envelope parameters) with the SAME elementwise ops the model's ``DispBasisEmbedding`` (``GaussianRBF.widths``, the group envelopes) uses, and returns
the pack. Weights are NOT cast: the embedding is fp32-class in both precision classes (design doc, 1.1).

Weight keys (``G`` = embedding cutoff groups, ``NB`` = Gaussians per group, ``HD`` = readout hidden, ``D`` = hidden):

    atomic_embedding.weight (E, D) atomic_norm.weight (D)
    disp_basis.moment_linears.{g}.weight (HD, NB) disp_basis.occ_linears.{g}.weight (HD, 4 G HD) disp_basis.post.0.bias (2 HD) disp_basis.post.2.weight (D, 2 HD)
    disp_norm.weight (D)
    node_linear.0.weight (D, 2 D) node_linear_norm.weight (D)
    charge_embedding.weight (D, 1) charge_embedding.bias (D) charge_norm.weight (D)
    spin_embedding.weight (D, 1) spin_embedding.bias (D) spin_norm.weight (D)
    charge_spin_linear.0.weight (D, 2 D) charge_spin_norm.weight (D)
    dataset_embedding.weight (R, D) [optional: only with a per-dataset embedding]
    dataset_to_group (num_datasets) long [with dataset_embedding.weight: dataset id -> embedding row]
    input_norm.weight (D) layer 0's input RMSNorm gain (the first norm: xn0)

Derived tables (built here, resident):

    rbf_centers (G, NB) fp32 rbf_widths (G, NB) fp32 = max(exp(log_width), min_width)
    env_params (G, 3) fp32 [clamped cutoff, alpha, beta] of each group's envelope
    dataset_head_mask (num_datasets, H) fp32 1 on the heads of the groups a dataset may use
    dataset_embed_group_mask (num_datasets, G) fp32 1 on the embedding groups a dataset may use
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from nvalchemi_models.models.chi._backends.cute.planning.contracts import ModelSpec

__all__ = [
    "EMBEDDING_STATE_KEYS",
    "embedding_weight_keys",
    "embedding_weights_from_state_dict",
    "validate_embedding_weights",
]

# relative state-dict names that are copied as they are (the per-group ones are expanded by embedding_weight_keys)
EMBEDDING_STATE_KEYS = (
    "atomic_embedding.weight",
    "atomic_norm.weight",
    "disp_basis.post.0.weight",
    "disp_basis.post.0.bias",
    "disp_basis.post.2.weight",
    "disp_norm.weight",
    "node_linear.0.weight",
    "node_linear_norm.weight",
    "charge_embedding.weight",
    "charge_embedding.bias",
    "charge_norm.weight",
    "spin_embedding.weight",
    "spin_embedding.bias",
    "spin_norm.weight",
    "charge_spin_linear.0.weight",
    "charge_spin_norm.weight",
)
_ENV_ROOTS = (
    "embed_group_envelopes",
    "disp_basis.group_envelopes",
)  # the shared envelope is stored under either name


def embedding_weight_keys(groups: int) -> tuple[str, ...]:
    """Every key of the (derived) pack for ``groups`` embedding cutoff groups, optional keys last."""
    per_group = tuple(
        f"disp_basis.{k}.{g}.weight"
        for g in range(groups)
        for k in ("moment_linears", "occ_linears")
    )
    derived = (
        "input_norm.weight",
        "rbf_centers",
        "rbf_widths",
        "env_params",
        "dataset_head_mask",
        "dataset_embed_group_mask",
    )
    return (
        EMBEDDING_STATE_KEYS
        + per_group
        + derived
        + ("dataset_embedding.weight", "dataset_to_group")
    )


def _pick(state: Mapping[str, torch.Tensor], name: str) -> torch.Tensor:
    try:
        return state[name]
    except KeyError:
        raise KeyError(f"embedding weights: the state dict has no {name!r}") from None


def embedding_weights_from_state_dict(
    state: Mapping[str, torch.Tensor],
    spec: ModelSpec,
    *,
    embed_caps: Sequence[float],
    prefix: str = "model.embed_tokens.",
    input_norm_key: str = "model.layers.0.input_layernorm.weight",
    rbf_radius_scale: float = 0.8,
    rbf_width_floor: tuple[float, ...] = (),
    envelope_min: float = 3.0,
    envelope_max: float = 9.0,
    dataset_head_mask: torch.Tensor | None = None,
    dataset_embed_group_mask: torch.Tensor | None = None,
    dataset_to_group: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """The embedding weight pack from an HF state dict (a plain mapping of tensors: pure, no model import).

    Args:
        state: The state dict (``ChiForAtomisticsBase`` naming: embedding under ``prefix``, layer 0's input norm at
            ``input_norm_key``). Either name of the tied embedding envelope (``embed_group_envelopes.*`` /
            ``disp_basis.group_envelopes.*``) is accepted.
        spec: The model (``hidden``, ``heads``, ``num_datasets`` size the tables and are checked against the tensors).
        embed_caps: The embedding cutoff groups' caps in angstrom (config ``embed_cutoff_caps``; the model keeps them as
            non-persistent buffers, so they are not in the state dict).
        prefix: State-dict prefix of the embedding module.
        input_norm_key: State-dict key of layer 0's ``input_layernorm.weight``.
        rbf_radius_scale: Config ``embed_group_rbf_radius_scale`` (the grid of group g spans ``[0, scale * cap_g]``).
        rbf_width_floor: Config ``disp_rbf_width_floor`` per group (A; empty = none): the width floor beside the grid-spacing floor.
        envelope_min / envelope_max: The envelope alpha / beta clamp (``HeadGroupEnvelopes`` defaults 3 / 9).
        dataset_head_mask: ``(num_datasets, H)`` table (config-derived, non-persistent in the model); default all ones.
        dataset_embed_group_mask: ``(num_datasets, G)`` table (same); default all ones.
        dataset_to_group: ``(num_datasets,)`` dataset-id -> embedding-row map; default identity when the model has a
            per-dataset embedding.
        device: Move the pack here (default: where the tensors are).

    Returns:
        The pack (module docstring), contiguous tensors; raises ``KeyError`` for a missing tensor and ``ValueError`` for
        a shape that disagrees with ``spec``.
    """
    groups = len(embed_caps)
    w: dict[str, torch.Tensor] = {}
    names = list(EMBEDDING_STATE_KEYS) + [
        f"disp_basis.{k}.{g}.weight"
        for g in range(groups)
        for k in ("moment_linears", "occ_linears")
    ]
    for name in names:
        w[name] = _pick(state, prefix + name).detach().contiguous()
    w["input_norm.weight"] = _pick(state, input_norm_key).detach().contiguous()
    if prefix + "dataset_embedding.weight" in state:
        w["dataset_embedding.weight"] = (
            state[prefix + "dataset_embedding.weight"].detach().contiguous()
        )
    # the RBF grids: centers / log_width are buffers of rbfs.{g}; the width floor is 0.25 * the grid spacing
    nb = int(w["disp_basis.moment_linears.0.weight"].shape[1])
    centers, widths = [], []
    for g, cap in enumerate(embed_caps):
        c = _pick(state, f"{prefix}disp_basis.rbfs.{g}.centers").detach()
        lw = _pick(state, f"{prefix}disp_basis.rbfs.{g}.log_width").detach()
        floor = (
            float(rbf_width_floor[g]) if rbf_width_floor else 0.0
        )  # config ``disp_rbf_width_floor`` (the checkpoint's buffer must not win)
        min_width = torch.tensor(
            max(0.25 * (float(rbf_radius_scale * cap) / (nb - 1)), floor), device=c.device
        )
        centers.append(c.to(torch.float32))
        widths.append(torch.maximum(lw.exp(), min_width).to(torch.float32))
    w["rbf_centers"] = torch.stack(centers).contiguous()
    w["rbf_widths"] = torch.stack(widths).contiguous()
    # the envelope parameters: [clamped cutoff, alpha, beta] per group (HeadGroupEnvelopes.clamped_cutoffs / alphas / betas)
    root = next((r for r in _ENV_ROOTS if f"{prefix}{r}.cutoff" in state), None)
    if root is None:
        raise KeyError(
            f"embedding weights: no embedding envelope ({prefix}{{{','.join(_ENV_ROOTS)}}}.cutoff)"
        )
    cutoff = state[f"{prefix}{root}.cutoff"].detach().to(torch.float32)
    cutoff_max = torch.tensor(
        [float(c) for c in embed_caps], dtype=torch.float32, device=cutoff.device
    )
    alpha = torch.nn.functional.softplus(
        state[f"{prefix}{root}.raw_alpha_cutoff"].detach().to(torch.float32)
    )
    beta = torch.nn.functional.softplus(
        state[f"{prefix}{root}.raw_beta_cutoff"].detach().to(torch.float32)
    )
    env = torch.stack(
        [
            torch.minimum(cutoff.clamp(min=1.0), cutoff_max),
            alpha.clamp(min=envelope_min, max=envelope_max),
            beta.clamp(min=envelope_min, max=envelope_max),
        ],
        dim=1,
    )
    w["env_params"] = env.to(torch.float32).contiguous()
    dev = w["atomic_embedding.weight"].device
    nd = int(spec.num_datasets)
    w["dataset_head_mask"] = (
        torch.ones(nd, spec.heads, device=dev)
        if dataset_head_mask is None
        else dataset_head_mask.to(dev, torch.float32)
    ).contiguous()
    w["dataset_embed_group_mask"] = (
        torch.ones(nd, groups, device=dev)
        if dataset_embed_group_mask is None
        else dataset_embed_group_mask.to(dev, torch.float32)
    ).contiguous()
    if "dataset_embedding.weight" in w:
        rows = int(w["dataset_embedding.weight"].shape[0])
        m = (
            torch.arange(rows, device=dev)
            if dataset_to_group is None
            else dataset_to_group.to(dev, torch.long)
        )
        w["dataset_to_group"] = m.contiguous()
    if device is not None:
        w = {k: v.to(device).contiguous() for k, v in w.items()}
    validate_embedding_weights(w, spec)
    return w


def validate_embedding_weights(
    w: Mapping[str, torch.Tensor], spec: ModelSpec
) -> tuple[int, int, int]:
    """Check a pack against ``spec``; returns ``(groups G, gaussians NB, readout hidden HD)``. Raises ``ValueError``."""
    d = spec.hidden
    try:
        groups = int(w["rbf_centers"].shape[0])
        nb = int(w["rbf_centers"].shape[1])
        hd = int(w["disp_basis.occ_linears.0.weight"].shape[0])
    except KeyError as e:
        raise ValueError(f"embedding weights: missing {e}") from None
    want = {
        "atomic_embedding.weight": (spec.num_elements, d),
        "atomic_norm.weight": (d,),
        "disp_basis.post.0.weight": (2 * hd, 4 * groups * hd),
        "disp_basis.post.0.bias": (2 * hd,),
        "disp_basis.post.2.weight": (d, 2 * hd),
        "disp_norm.weight": (d,),
        "node_linear.0.weight": (d, 2 * d),
        "node_linear_norm.weight": (d,),
        "charge_embedding.weight": (d, 1),
        "charge_embedding.bias": (d,),
        "charge_norm.weight": (d,),
        "spin_embedding.weight": (d, 1),
        "spin_embedding.bias": (d,),
        "spin_norm.weight": (d,),
        "charge_spin_linear.0.weight": (d, 2 * d),
        "charge_spin_norm.weight": (d,),
        "input_norm.weight": (d,),
        "rbf_widths": (groups, nb),
        "env_params": (groups, 3),
        "dataset_head_mask": (spec.num_datasets, spec.heads),
        "dataset_embed_group_mask": (spec.num_datasets, groups),
    }
    for g in range(groups):
        for k in ("moment_linears", "occ_linears"):
            want[f"disp_basis.{k}.{g}.weight"] = (hd, nb)
    for name, shape in want.items():
        if name not in w:
            raise ValueError(f"embedding weights: missing {name!r}")
        if tuple(w[name].shape) != shape:
            raise ValueError(
                f"embedding weights: {name} has shape {tuple(w[name].shape)}, expected {shape}"
            )
    return groups, nb, hd
