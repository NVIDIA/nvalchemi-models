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

"""The Chi model configuration: :class:`ChiConfig`, the frozen record of everything that decides a model's parameters and the
function it computes (the architecture, the attention / embedding layout, the cutoff contract, the datasets and the heads spec,
the init values, and the release metadata: presets / variants / isolated-atom references). A checkpoint stores it; two models with
the same record and the same weights compute the same function.

A record built from a plain dict is validated and normalised by the network's settings (``ChiSettings``), the single source of the
model's checks; the dict must use the current field names (an older checkpoint is refused).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_serializer, model_validator

__all__ = ("ChiConfig",)

CONSTRUCTION_VERSION = 1

# keys the release format adds to a config (``release_format``): part of the record, written only when set
RELEASE_KEYS = (
    "format_version",
    "variants",
    "presets",
    "model_name",
    "model_version",
    "model_id",
    "iso_atom_refs",
)


def _from_config(cls, data: Any, info) -> Any:
    """A plain dict goes through ``ChiSettings`` (the normalisation and every check; default run-time options)
    unless the caller is ``ChiSettings`` itself, which passes normalised values (context ``{"normalised": True}``)."""
    if not isinstance(data, dict) or (info.context or {}).get("normalised"):
        return data
    from nvalchemi_models.models.chi._settings import ChiSettings

    data = dict(data)
    version = data.pop("construction_version", CONSTRUCTION_VERSION)
    if version != CONSTRUCTION_VERSION:
        raise ValueError(
            f"construction_version {version!r}: this code reads version {CONSTRUCTION_VERSION}"
        )
    cfg = ChiSettings(**data)
    return cfg.construction.model_dump(exclude_unset=True)


class ChiConfig(BaseModel):
    """The frozen construction record of a Chi model (the module docs). ``construction_version`` names its schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    @model_serializer(mode="wrap")
    def _written_only_when_set(self, handler):
        out = handler(self)
        if not out.get("dataset_embedding_single_group"):
            out.pop("dataset_embedding_single_group", None)
        return out

    construction_version: Literal[1] = CONSTRUCTION_VERSION
    # architecture
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    max_num_elements: int = 110
    head_intermediate_scale: float = 2.0
    head_down_mult: float | None = None
    head_down_mult_ref_fan_in: int = 4096
    # list attention, the cutoff contract and the radial gate
    linear_bias_min_value: float = -23.0
    envelope_cutoff_max: float = 6.0
    attn_cutoff_delta: float = 0.5
    attn_logit_cap: float = 10.0
    attn_radial_gate: int = 0
    attn_radial_gate_lmax: int = 0
    attn_radial_gate_clamp: float = 10.0
    attn_dir_value: bool = False
    attn_dir_value_lmax: int = 3
    attn_dir_value_cubic_scale: float = 1.0
    # per-head cutoff groups and the dense heads on periodic samples
    head_cutoff_caps: tuple[float, ...] | None = None
    head_group_sizes: tuple[int, ...] | None = None
    head_group_cutoff_init: tuple[float, ...] | None = None
    head_group_datasets: dict[str, tuple[int, ...]] | None = None
    dense_periodic: Literal["plain", "image_sum"] = "plain"
    # the layer-0 displacement embedding
    embed_cutoff_caps: tuple[float, ...] | None = None
    embed_group_rbf_radius_scale: float = 0.8
    pairwise_disp_hidden_size: int = 128
    disp_rbf_count: int = 32
    disp_rbf_width_floor: float | list[float] | None = None
    # envelope inits
    learnable_cutoff_init: float | None = 5.0
    embedding_learnable_cutoff_init: float | None = None
    envelope_alpha_init: float = 7.5
    envelope_beta_init: float = 5.0
    # datasets and heads
    dataset_list: list[str] = []
    num_datasets_for_embedding: int | None = None
    dataset_embedding_groups: dict[str, Any] | None = None
    # one embedding group still builds the dataset-embedding table: a model cut to one head slot keeps that group's trained row
    # (written only when set, so every other record stays byte-identical)
    dataset_embedding_single_group: bool = False
    pbc_canonical_cell: bool = False
    gradient_force_sigma_floor: Any = None
    gradient_stress_sigma_floor: Any = None
    heads: dict[str, Any] | None = None
    # release metadata (``release_format``; written only when set)
    format_version: Literal[2] | None = None
    variants: Any = None
    presets: Any = None
    model_name: str | None = None
    model_version: str | None = None
    model_id: str | None = None
    iso_atom_refs: Any = (
        None  # isolated-atom reference energies (``nvalchemi_models.models.chi._iso_atoms``)
    )

    from_plain_dict = model_validator(mode="before")(classmethod(_from_config))


CONSTRUCTION_FIELDS = tuple(n for n in ChiConfig.model_fields if n != "construction_version")
