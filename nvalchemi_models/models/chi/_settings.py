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

import copy
import logging
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from nvalchemi_models.models.chi._layers.attention.features import (
    SOFT_GATE_CLAMP_WIDTH,
    SOFT_LOGIT_CAP_WIDTH,
)
from nvalchemi_models.models.chi.config import (
    CONSTRUCTION_FIELDS,
    CONSTRUCTION_VERSION,
    RELEASE_KEYS,
    ChiConfig,
)

# The run-time record of a :class:`~nvalchemi_models.models.chi._settings.ChiSettings` (the construction record is the public
# :class:`~nvalchemi_models.models.chi.config.ChiConfig`, re-exported here for the settings).
#
# * :class:`ChiConfig`: FROZEN (pydantic, ``frozen=True, extra="forbid"``). Everything that decides the model's parameters and the
#   function it computes: the architecture, the attention / embedding layout, the cutoff contract, the datasets and the heads spec (slots,
#   normalisers, element references), the init values, and the release metadata (presets / variants). A checkpoint stores it; two models
#   with the same record and the same weights compute the same function.
# * :class:`ChiRuntimeOptions`: MUTABLE, every assignment validated (field choices, the list-capacity rules) (``validate_assignment=True``, ``extra="forbid"``). How this process
#   runs the model: the list-attention precision line, the GEMM routes, list capacities and slots, compile / cudagraph switches, the
#   trainers' data-time options, and the force / stress toggles the model derives from its heads at build.
#
# The construction's validation and normalisation are single-sourced in ``ChiSettings.__init__``: a construction record built from a plain dict goes through it (``ChiConfig.model_validate(d)`` == ``ChiSettings(**d).construction``),
# and ``ChiSettings`` builds both records from its normalised values (validation context ``{"normalised": True}``). The run-time record
# validates itself (its field and cross checks), on construction and on every assignment; the checks that read both (the list kernels'
# layout) run when an ``ChiSettings`` is constructed. The defaults here equal the constructor's (``test_construction_record.py``).


class ChiRuntimeOptions(BaseModel):
    """The mutable run-time options of a Chi model (the module docs). Every assignment is validated by this record; the checks that also
    read the construction (the list kernels' layout) run when an ``ChiSettings`` is constructed."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    # the list-attention precision line
    kernel_precision: str = "bf16"
    # the decoder linears' GEMM
    linear_gemm_impl: str = "torch"
    # image lists
    lattice_max_neighbors: int = 256
    list_slots: int | Literal["auto"] | None = None
    list_attn_capacity: int = 1024
    lattice_overflow_check: Literal["sync", "deferred"] = "sync"
    # compile and cudagraphs
    use_compile: bool = True
    # what the heads ask of the data path (the model derives them from its heads at build)
    regress_forces: bool = True
    regress_stress: bool = False
    direct_forces: bool = True
    # the trainers' data-time options
    max_atoms_per_pack: int | None = None
    fixed_num_packs: int | None = None
    max_num_samples_per_batch: int | None = None
    fmax_filter: dict[str, float] | None = None
    spin_override: dict[str, float] | None = None

    @field_validator("kernel_precision", mode="before")
    @classmethod
    def check_kernel_precision(cls, value, info):
        return _choice(info.field_name, value, KERNEL_PRECISIONS)

    @field_validator("linear_gemm_impl", mode="before")
    @classmethod
    def check_linear_gemm(cls, value):
        return _validate_linear_gemm_impl(value)

    @model_validator(mode="after")
    def check_cross(self):
        from nvalchemi_models.models.chi._layers.attention.capacity import check_kernel_capacity

        if self.lattice_max_neighbors < 1:
            raise ValueError(
                f"lattice_max_neighbors must be >= 1, got {self.lattice_max_neighbors}"
            )
        # assigned through __dict__: a validated assignment here would re-enter this validator
        self.__dict__["list_slots"] = _check_list_slots(self.list_slots, self.lattice_max_neighbors)
        self.__dict__["list_attn_capacity"] = check_kernel_capacity(self.list_attn_capacity)
        if self.list_attn_capacity < 1024 and not (
            isinstance(self.list_slots, int) and self.list_slots <= self.list_attn_capacity
        ):
            raise ValueError(
                f"list_attn_capacity={self.list_attn_capacity} needs list_slots set to an int <= {self.list_attn_capacity} "
                f"(the image-list builder's width), got list_slots={self.list_slots!r}"
            )
        return self


RUNTIME_FIELDS = tuple(ChiRuntimeOptions.model_fields)


logger = logging.getLogger(__name__)


def _validate_list_head_groups(cfg) -> None:
    """``head_cutoff_caps`` on the lattice-image list path: group 0 = the list group, the rest dense."""
    if getattr(cfg, "head_cutoff_caps", None) is None:
        return
    caps = tuple(float(c) for c in cfg.head_cutoff_caps)
    if abs(caps[0] - float(cfg.envelope_cutoff_max)) > 1e-6:
        raise ValueError(
            f"head_cutoff_caps: group 0 is the image-list group, so head_cutoff_caps[0] "
            f"({caps[0]}) must equal envelope_cutoff_max ({cfg.envelope_cutoff_max})"
        )


# A capped group cutoff that starts ON its cap gets no gradient once the first step pushes the raw parameter past the
# clamp, so the default (unseeded) group inits and the envelope_init seed both start this far (A) below the cap:
# min(init, cap - margin).
GROUP_CUTOFF_CAP_MARGIN = 1.0


KERNEL_PRECISIONS = ("bf16", "six_term")


def _choice(name: str, value, allowed: tuple[str, ...]) -> str:
    v = str(value).strip().lower()
    if v not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return v


def _validate_linear_gemm_impl(impl) -> str:
    """``model.linear_gemm_impl``: ``torch`` (the layer linears' torch fp32 GEMMs) or ``bf16w`` (bf16 weights x the exactly
    split fp32 activation), :mod:`nvalchemi_models.models.chi._layers.linear.layer_linear`. The ONE
    vocabulary is ``bf16_linear.LINEAR_GEMM_IMPLS`` (a new linear route adds its value there, and only there). Independent of
    ``kernel_precision``: neither implies the other."""
    from nvalchemi_models.models.chi._layers.linear.layer_linear import validate_linear_gemm_impl

    return validate_linear_gemm_impl(impl)


def _validate_head_down_mult(mult, ref_fan_in) -> tuple[float | None, int]:
    """``model.head_down_mult`` (> 0 or None) and ``head_down_mult_ref_fan_in`` (> 0)."""
    mult_f = None if mult is None else float(mult)
    ref = int(ref_fan_in)
    if mult_f is not None and mult_f <= 0:
        raise ValueError(f"head_down_mult must be > 0 or null, got {mult!r}")
    if ref <= 0:
        raise ValueError(f"head_down_mult_ref_fan_in must be > 0, got {ref_fan_in!r}")
    return mult_f, ref


def _check_list_slots(list_slots, ceiling: int):
    """``list_slots``: None, ``"auto"`` or a positive int <= ``lattice_max_neighbors`` (``list_capacity``)."""
    if list_slots is None:
        return None
    if list_slots == "auto":
        return "auto"
    if isinstance(list_slots, (str, bool)) or not isinstance(list_slots, int):
        raise ValueError(
            f"list_slots must be None, 'auto' or an int in [1, lattice_max_neighbors={ceiling}], got {list_slots!r}"
        )
    n = int(list_slots)
    if n < 1 or n > int(ceiling):
        raise ValueError(
            f"list_slots must be 'auto' or an int in [1, lattice_max_neighbors={ceiling}], got {n}"
        )
    return n


# The head counts the list-attention kernels take (the varhead envelope: H = 2 x HL, HL % 4 == 0, head_dim 128;
#  The kernels gate each count on their side; the release pipeline checks the mega bundles at plan time.
# H = 2 HL, HL % 4 == 0, 4 <= HL <= 16: the MINIMUM over the list kernels (forward <= 24, first-order and double backward
# <= 16; ``cute_kernels.list_fused_attention.LIST_ATTN_MAX_LIST_HEADS``, pinned equal by test_variable_heads.py).
LIST_ATTN_MIN_LIST_HEADS = 4
LIST_ATTN_MAX_LIST_HEADS = 16
LIST_ATTN_LIST_HEAD_STEP = 4
LIST_ATTN_KERNEL_HEADS = frozenset(
    2 * hl
    for hl in range(
        LIST_ATTN_MIN_LIST_HEADS, LIST_ATTN_MAX_LIST_HEADS + 1, LIST_ATTN_LIST_HEAD_STEP
    )
)


class UnknownConfigKeys(ValueError):
    """A serialised config (``config.json``, a checkpoint's embedded config) carries keys this code does not know: refused, never
    dropped (a field from another model loads silently otherwise and the model computes a different function). ``keys``: the unknown
    keys."""

    def __init__(self, keys, where: str = "config"):
        self.keys = sorted(keys)
        super().__init__(
            f"{where}: unknown config key(s) {self.keys}: this code's ChiSettings does not know them; load the "
            "checkpoint with the package version that wrote it"
        )


# keys a serialised config carries besides ChiSettings's own fields: ``model_type`` (``to_dict`` writes it) and the release format's
CONFIG_BOOKKEEPING_KEYS = frozenset({"model_type"})
CONFIG_RELEASE_KEYS = frozenset(
    {
        "format_version",
        "variants",
        "presets",
        "model_name",
        "model_version",
        "model_id",
        "iso_atom_refs",
    }
)


def _init_parameters() -> frozenset[str]:
    import inspect

    init = getattr(ChiSettings.__init__, "__wrapped__", ChiSettings.__init__)
    return frozenset(
        n
        for n, p in inspect.signature(init).parameters.items()
        if p.kind is p.POSITIONAL_OR_KEYWORD and n != "self"
    )


def _jsonable(value):
    if (
        type(value).__module__ == "torch" and type(value).__name__ == "dtype"
    ):  # no torch import here
        return str(value).removeprefix("torch.")
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class _SettingsBase:
    """Attribute bag with ``to_dict`` / ``from_dict`` (the network reads its settings as attributes)."""

    model_type: str = ""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.pop("model_type", None)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self) -> dict[str, Any]:
        out = {k: copy.deepcopy(v) for k, v in self.__dict__.items() if not k.startswith("_")}
        out["model_type"] = type(self).model_type
        return {k: _jsonable(v) for k, v in out.items()}

    def __eq__(self, other) -> bool:
        return isinstance(other, _SettingsBase) and self.to_dict() == other.to_dict()

    __hash__ = None  # mutable

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.to_dict()!r})"


def unknown_config_keys(cfg: dict) -> list[str]:
    """The keys of a config dict ChiSettings does not accept: not a constructor parameter, not a field ChiSettings writes itself
    (derived counts), not a release-format key."""
    cand = set(cfg) - _init_parameters() - CONFIG_BOOKKEEPING_KEYS - CONFIG_RELEASE_KEYS
    if not cand:
        return []
    # only constructor parameters: the strict ChiSettings refuses the bookkeeping / release keys
    params = _init_parameters()
    written = set(ChiSettings(**{k: v for k, v in cfg.items() if k in params}).to_dict())
    return sorted(cand - written)


def check_config_keys(cfg: dict, where: str = "config") -> None:
    """Refuse a serialised config with unknown keys (:class:`UnknownConfigKeys`)."""
    bad = unknown_config_keys(cfg)
    if bad:
        raise UnknownConfigKeys(bad, where)


# fields ``__init__`` derives from the construction (written by ``to_dict``, accepted back by the constructor)
CONFIG_DERIVED_FIELDS = ("num_embedding_groups", "dataset_to_embedding_group")


class ChiSettings(_SettingsBase):
    """The Chi model config: a FROZEN construction record (:class:`~nvalchemi_models.models.chi._settings.ChiConfig`: what the weights
    and the function are) plus MUTABLE run-time options (:class:`~nvalchemi_models.models.chi._settings.ChiRuntimeOptions`: how this process
    runs it). Every field reads as an attribute (``config.hidden_size``, ``config.kernel_precision``); assigning a run-time option is validated
    by its record (the checks that read both records, the list kernels' layout, run at construction), assigning a construction field raises (build a new config:
    :meth:`replace`). Private attributes (``_x``: the model's caches) are free. ``to_dict`` / ``config.json`` are the flat union."""

    model_type = "chi"

    # The MLP / readout activation is SiLU, the
    # transformers-inherited MLP and the heads still read ``config.hidden_act``). Not serialised.
    hidden_act = "silu"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        """``from_dict``: a config dict with unknown keys is refused (:class:`UnknownConfigKeys`); ``kwargs``
        override fields BEFORE construction (validated like the rest)."""
        check_config_keys(dict(config_dict), where="from_dict")
        return cls(**{**dict(config_dict), **kwargs})

    @classmethod
    def from_construction(
        cls, construction: ChiConfig, runtime: ChiRuntimeOptions | None = None
    ) -> ChiSettings:
        """The config of a construction record, with ``runtime`` options (default: the defaults)."""
        fields = construction.model_dump(
            exclude={
                "construction_version",
                *(k for k in RELEASE_KEYS if k not in construction.model_fields_set),
            }
        )
        if runtime is not None:
            fields.update(runtime.model_dump())
        return cls(**fields)

    def replace(self, **changes) -> ChiSettings:
        """A new config with ``changes`` applied (construction fields included), validated from scratch."""
        d = self.to_dict()
        d.pop("model_type", None)
        for k in CONFIG_DERIVED_FIELDS:
            d.pop(k, None)
        return type(self)(**{**d, **changes})

    def _replace_construction_in_place(self, **changes) -> None:
        """TESTS AND DEV TOOLS ONLY: make this config object say ``changes`` (validated like :meth:`replace`), keeping its identity so
        a live model's modules see it. The weights are NOT rebuilt: only fields a forward reads at run time are meaningful here."""
        new = self.replace(**changes)
        d = self.__dict__
        for k in (
            *CONSTRUCTION_FIELDS,
            *RUNTIME_FIELDS,
            *CONFIG_DERIVED_FIELDS,
            "_construction",
            "_runtime",
        ):
            d[k] = new.__dict__[k]

    @property
    def construction(self) -> ChiConfig:
        """The frozen construction record."""
        return self.__dict__["_construction"]

    @property
    def runtime(self) -> ChiRuntimeOptions:
        """A COPY of the run-time options (change them on the config: ``config.list_slots = 256``)."""
        return self.__dict__["_runtime"].model_copy(deep=True)

    def to_dict(self):
        """The flat union of the two records (the release keys only when given) plus the derived fields and ``model_type``. The
        model's private caches on its config (``_dense_head_table``: a tensor) are never written."""
        if not self.__dict__.get("_frozen"):
            d = super().to_dict()
            d.pop("_dense_head_table", None)
            if not d.get("dataset_embedding_single_group"):  # written only when set
                d.pop("dataset_embedding_single_group", None)
            return d
        c, r = self.__dict__["_construction"], self.__dict__["_runtime"]
        # the release keys exactly when given (an explicit null included: the files carry them so)
        out = {
            k: getattr(c, k)
            for k in CONSTRUCTION_FIELDS
            if k not in RELEASE_KEYS or k in c.model_fields_set
        }
        out.update({k: getattr(r, k) for k in RUNTIME_FIELDS})
        out.update({k: self.__dict__[k] for k in CONFIG_DERIVED_FIELDS})
        if not out.get("dataset_embedding_single_group"):  # written only when set
            out.pop("dataset_embedding_single_group", None)
        out = {k: copy.deepcopy(v) for k, v in out.items()}
        out["model_type"] = type(self).model_type
        return {k: _jsonable(v) for k, v in out.items()}

    def __setattr__(self, name: str, value) -> None:
        d = self.__dict__
        if (
            not d.get("_frozen")
            or name.startswith("_")
            or isinstance(getattr(type(self), name, None), property)
        ):
            object.__setattr__(self, name, value)
            return
        if name in RUNTIME_FIELDS:
            old = d["_runtime"]
            new = old.model_copy(deep=True)
            setattr(
                new, name, value
            )  # validated (the field + the record's own cross checks); a failure leaves the config as it was
            d["_runtime"] = new
            d.update({k: getattr(new, k) for k in RUNTIME_FIELDS})
            return
        if name in CONSTRUCTION_FIELDS or name in CONFIG_DERIVED_FIELDS:
            raise AttributeError(
                f"ChiSettings.{name} is part of the frozen construction record: build a new config (config.replace({name}=...))"
            )
        raise AttributeError(
            f"ChiSettings has no field {name!r} (unknown fields are refused; private caches use a leading '_')"
        )

    def _freeze(self) -> None:
        """End of ``__init__``: move the normalised fields into the two records (field types checked) and keep them readable as
        attributes; from here on a construction field is read-only and a run-time option is validated on assignment."""
        d = self.__dict__
        ctx = {"normalised": True}
        c = ChiConfig.model_validate(
            {k: d.pop(k) for k in CONSTRUCTION_FIELDS if k in d}, context=ctx
        )
        r = ChiRuntimeOptions.model_validate(
            {k: d.pop(k) for k in RUNTIME_FIELDS if k in d}, context=ctx
        )
        unknown = sorted(k for k in d if not k.startswith("_") and k not in CONFIG_DERIVED_FIELDS)
        if unknown:
            raise UnknownConfigKeys(unknown, where="ChiSettings")
        d["_construction"], d["_runtime"] = c, r
        d.update({k: getattr(c, k) for k in CONSTRUCTION_FIELDS})
        d.update({k: getattr(r, k) for k in RUNTIME_FIELDS})
        d["_frozen"] = True

    # The current field names only: another key is refused (an older checkpoint is refused).
    def __init__(
        self,
        max_num_elements=110,
        linear_bias_min_value=-23.0,
        # The list-attention precision line:
        # fp32-class pair, Independent of ``linear_gemm_impl``.
        kernel_precision="bf16",
        # Direction in the attention value: the attention-weighted, image-averaged pair
        # monomials of every list head, in raw A (cubic block x attn_dir_value_cubic_scale), each head averaging the
        # images with its OWN gate weights (exact), no content gates, no lse readout, a zero-init readout. Those were
        #  the torch
        # contraction's bf16 is the derived ``attn_dir_value_bf16``).
        attn_dir_value=False,
        attn_dir_value_lmax=3,  # monomial degree: 1 -> 3, 2 -> 9, 3 -> 19, 4 -> 34 channels per head (4: list path only)
        attn_dir_value_cubic_scale=1.0,
        # The dir-value OUTPUT projection's (moments -> hidden, ``dir_value_proj_weight``) GEMM precision is not a field:
        # the precision class decides it (``dir_value_readout.py``).
        # Per-head CUTOFF GROUPS. The heads of every attention
        # layer are split into G consecutive groups; group g has its own learnable envelope
        # (cutoff, alpha, beta) whose cutoff is CLAMPED to head_cutoff_caps[g] (A), so one
        # layer holds a short-, a mid- and a long-range population of heads at once. Each
        # group gets its own lattice-summed bias and (with attn_dir_value) its own image-
        # averaged pair value. None = the shipped single shared envelope per layer.
        head_cutoff_caps=None,  # e.g. (6.0, 12.0, 30.0)
        head_group_sizes=None,  # heads per group; None = even split, remainder to the FIRST groups (16 -> 6/5/5)
        head_group_cutoff_init=None,  # per-group cutoff init (A); None = min(learnable_cutoff_init, cap - margin)
        # Per-DATASET head masks: dataset name -> the group indices its samples may use.
        # A sample of a listed dataset attends (and reads dir-value moments) with those
        # groups' heads only; the other heads' outputs are zeroed for its atoms before
        # o_proj. Unlisted datasets use every group. Run configs write this from the
        # supervision slots (`model.head_group_slots: {pbe: [0], rpbe: [0, 1], ...}`).
        head_group_datasets=None,
        # The dense (wide) groups on a PERIODIC sample: "plain" = same-sample pairs at the plain distance of the wrapped
        # positions (no images; the preprocess refuses a periodic sample of a dataset with a dense head on); "image_sum" =
        # the exact periodic image sum over shift-carrying column copies (``geometry/image_columns.py``), forces and stress
        # included. Single rank, fused list kernels only.
        dense_periodic="plain",
        # Layer-0 (displacement embedding) cutoff groups, the embedding twin of head_cutoff_caps:
        # one capped learnable envelope + its own RBF grid + readout per group; a sample's
        # dataset selects the groups it contributes through head_group_datasets (the same rule as the
        # attention). None = the single shared disp envelope.
        embed_cutoff_caps=None,
        embed_group_rbf_radius_scale=0.8,  # group g's RBF grid spans [0, scale * cap_g]
        pairwise_disp_hidden_size=128,
        # Layer-0 displacement embedding: the moment basis. 32 is the measured arm and the M the fused kernel's cost
        # model is written for.
        disp_rbf_count=32,
        # Absolute floor (A) on the Gaussian RBF widths of the layer-0 embedding: None (the trained v3 checkpoints: widths = grid
        # spacing, 0.038 A for the 4.8 A group), a float for every group, or one float per embedding group. Read from the config,
        # never the checkpoint (the width buffers are persistent): 0.1 removes the soft core of the force constant at high-symmetry
        # sites.
        disp_rbf_width_floor=None,
        # Without embedding cutoff groups the grid spans [0, envelope_cutoff_max].
        # Training-time sample filter: dataset name -> max free-atom |F| (eV/A). Samples
        # above it are dropped before packing (never take pack capacity, never enter the
        # loss); counted in meta["num_samples_dropped_fmax"]. Applied by the TRAIN collate
        # only; validated against data.dataset_order by nvalchemi_models.models.chi._common.runconfig.
        fmax_filter=None,
        # data.spin_override: {dataset name: spin multiplicity}. A store that wrote 0 for closed-shell records (MAD-1.6 r2SCAN) is fed the
        # multiplicity instead, at every collate (train AND val); the stores on disk are never rewritten. None = off.
        spin_override=None,
        # Compacted lattice-IMAGE list path: ``list_images`` enumerates every (column atom, periodic shift) inside
        # ``envelope_cutoff_max`` per row atom into ``(P, N, C)`` tensors; the attention bias is ``log sum_L exp(m (1 -
        # env(d_L)) + s_ijL)`` over that list (torch scatter), the dir-value pair value is the image average with the
        # same weights, and the layer-0 moments reduce over the list. What the list buys over the minimum image is the
        # per-image content gate ``attn_radial_gate`` below.
        lattice_max_neighbors=256,  # list capacity C per row atom; raises on overflow
        # the image-list BUILDER's per-call capacity (``list_capacity``; gradient-force inference memory): None =
        # lattice_max_neighbors, "auto" = the batch's maximum row count + 10 % rounded up to 32 (rebuilt once on an
        # overflow), or an int <= lattice_max_neighbors. Every live image is kept; the kernels still
        # take lattice_max_neighbors (1024) slots per call (padded per call)
        list_slots=None,
        list_attn_capacity=1024,
        # "sync" reads the overflow count on the host right after the list kernel (one stream drain per
        # step); "deferred" (CUDA) ships it to pinned memory and raises a step late -- the sync-free form
        # for the async step boundary / CUDA graphs (list_images._DeferredOverflowCheck).
        lattice_overflow_check="sync",
        # Upper clamp of every learnable envelope cutoff. Bounds the
        # image count (r_c^3 / V_cell) and is what makes the list affordable.
        envelope_cutoff_max=6.0,
        # Pair radial gate on the per-image logits (list path only): R Gaussian shells over
        # [0, envelope_cutoff_max] times real spherical harmonics of the i->j image direction
        # up to ``attn_radial_gate_lmax``, one bilinear q.k coefficient per basis channel and
        # per LIST head (``attn_radial_gate_groups``, derived: one gate per head of the list group). ``rad_q`` is
        # zero-init, so step 0 is exactly the plain model. 0 = off.
        attn_radial_gate=0,
        attn_radial_gate_lmax=0,
        # per-image logit clamp (+-), keeps exp finite with m = -23: the soft clamp (``list_attention.radial_gate_clamp``),
        # identity up to the knee clamp - SOFT_GATE_CLAMP_WIDTH, a C1 tanh onto +-clamp beyond
        attn_radial_gate_clamp=10.0,
        # The attention cutoff is the SMOOTH one (``list_attention.cutoff_taper``): the soft-capped content logit is
        # tapered, T cap(x) + b (list) / t cap(x) + m (1 - env) (dense), the gate tapered per image; t = 1 - smoothstep
        # over the last ``attn_cutoff_delta`` A before the cutoff. ``attn_logit_cap`` kappa: C1 tanh knee onto
        # +-kappa from kappa - 2 (every head; the kernels are built for 10).
        attn_cutoff_delta=0.5,
        attn_logit_cap=10.0,
        # The data path Niggli-reduced fully periodic cells (data.canonical_cell), so
        # inference must too -- recorded here for the ASE calculator / exports.
        pbc_canonical_cell=False,
        learnable_cutoff_init=5.0,
        # Cutoff INIT for the learnable disp envelope, independent of the attention
        # layers' shared `learnable_cutoff_init`. Unset -> the shared value.
        embedding_learnable_cutoff_init=None,
        envelope_alpha_init=7.5,
        envelope_beta_init=5.0,
        hidden_size=1024,
        intermediate_size=3072,
        num_hidden_layers=28,
        num_attention_heads=16,
        head_dim=128,
        rms_norm_eps=1e-6,
        num_datasets_for_embedding=None,
        dataset_embedding_groups=None,
        # one embedding group still builds the dataset-embedding table (a model cut to one head slot keeps that group's row)
        dataset_embedding_single_group=False,
        # Trainer-facing toggles
        regress_forces=True,
        regress_stress=False,
        direct_forces=True,
        dataset_list=None,
        max_atoms_per_pack=None,
        fixed_num_packs=None,
        max_num_samples_per_batch=None,
        # Head sizing
        head_intermediate_scale=2.0,
        # Implementation of the decoder layers' linear GEMMs (q/k/v/o, gate/up/down, radial gates; mcore:
        # linear_qkv / linear_proj / linear_fc1 / linear_fc2) for fp32 inputs and weights: "torch" = torch's fp32 GEMMs,
        # "bf16w" = bf16 weights x the fp32 activation split exactly into 3 bf16 terms, exact bf16 products with fp32
        # accumulation (nvalchemi_models.models.chi._layers.linear.layer_linear).
        linear_gemm_impl="torch",
        # Output-multiplier (muP-style readout) parametrisation of the stacked head's down
        # projection: ``y = s * (mid @ down_W) + b`` with ``s = head_down_mult * ref_fan_in / I``
        # (I = the head intermediate = fan-in of the down projection). ``down_W`` is then stored
        # and trained at ordinary matrix scale (its init std is divided by ``s``), so an
        # Adam step of ~lr is the same RELATIVE move as on a backbone matrix instead of the
        # 5-13 %/step the bare 5e-3-rms output weights took (the omega head runaway,
        #  and the ratio stays fixed when the hidden size changes. ``None`` = off
        # (s = 1, today's parametrisation). Converting a checkpoint: down_W_new = down_W / s.
        head_down_mult=None,
        head_down_mult_ref_fan_in=4096,
        # Runtime knobs (consumed by data_preprocess / wrapper logic)
        use_compile=True,
        # Gradient heads only: σ floors for the magnitude-arcsinh force/stress
        # loss. Each dataset's σ is clamped UP to the floor before the arcsinh, so
        # tiny-σ datasets don't put the knee far below their forces (which
        # over-weights them and steals energy accuracy). ``None`` → no floor.
        # BUILD-TIME ONLY: the floor is baked into the normalizer's ``rmsd_table``,
        # a PERSISTENT buffer — a checkpoint carries the floored σ, so changing
        # this knob (or the supervision σ stats) on RESUME has no effect: the
        # loaded table wins. Set it for the run that starts from scratch. Making
        # it live would need a load_state_dict post-hook on the head group (see
        # the note in nvalchemi_models.models.chi._heads.stacked.GradientStackedHeadGroup).
        gradient_force_sigma_floor=None,
        gradient_stress_sigma_floor=None,
        # Heads spec driving ChiForAtomisticsBase.add_head() at construction:
        # {"<head_name>": {"kind": ..., **kwargs}}. Stacked kinds carry per-slot
        # transform specs inline (see _build_stacked_ef_group).
        heads=None,
        **kwargs,
    ):
        self.__dict__["_frozen"] = False
        version = kwargs.pop("construction_version", CONSTRUCTION_VERSION)
        if version != CONSTRUCTION_VERSION:
            raise ValueError(
                f"construction_version {version!r}: this code reads version {CONSTRUCTION_VERSION}"
            )
        self.max_num_elements = max_num_elements

        self.learnable_cutoff_init = learnable_cutoff_init
        self.embedding_learnable_cutoff_init = embedding_learnable_cutoff_init
        self.envelope_alpha_init = envelope_alpha_init
        self.envelope_beta_init = envelope_beta_init
        # The per-image logit floor m of the list bias (required: the list path is the only path).
        if linear_bias_min_value is None or float(linear_bias_min_value) >= 0:
            raise ValueError(
                f"linear_bias_min_value must be a negative float, got {linear_bias_min_value!r}"
            )
        self.linear_bias_min_value = float(linear_bias_min_value)
        self.pairwise_disp_hidden_size = pairwise_disp_hidden_size
        self.disp_rbf_count = disp_rbf_count
        self.disp_rbf_width_floor = (
            None
            if disp_rbf_width_floor is None
            else float(disp_rbf_width_floor)
            if isinstance(disp_rbf_width_floor, (int, float))
            else [float(v) for v in disp_rbf_width_floor]
        )
        self.fmax_filter = (
            None
            if fmax_filter is None
            else {str(k): float(v) for k, v in dict(fmax_filter).items()}
        )
        self.spin_override = (
            None
            if spin_override is None
            else {str(k): float(v) for k, v in dict(spin_override).items()}
        )
        self.pbc_canonical_cell = bool(pbc_canonical_cell)
        self.lattice_max_neighbors = int(lattice_max_neighbors)
        self.list_slots = _check_list_slots(list_slots, self.lattice_max_neighbors)
        # the six_term list kernels' capacity C (a parameter of the forward / first-order / double-backward bundles together):
        # a multiple of 256 in [256, 1024]; a list wider than C raises (no fallback route at a narrower C)
        from nvalchemi_models.models.chi._layers.attention.capacity import check_kernel_capacity

        self.list_attn_capacity = check_kernel_capacity(list_attn_capacity)
        if self.list_attn_capacity < 1024 and not (
            isinstance(self.list_slots, int) and self.list_slots <= self.list_attn_capacity
        ):
            # the builder's width must fit C: the builder's own overflow check raises when a row has more live images than
            # list_slots, and the kernel call raises when the list is wider than C (no truncation, no fallback route)
            raise ValueError(
                f"list_attn_capacity={self.list_attn_capacity} needs list_slots set to an int <= {self.list_attn_capacity} "
                f"(the image-list builder's width), got list_slots={self.list_slots!r}"
            )
        self.lattice_overflow_check = str(lattice_overflow_check)
        if self.lattice_overflow_check not in ("sync", "deferred"):
            raise ValueError(
                f"lattice_overflow_check must be 'sync' or 'deferred', got {lattice_overflow_check!r}"
            )
        self.envelope_cutoff_max = float(envelope_cutoff_max)
        self.attn_radial_gate = int(attn_radial_gate)
        self.attn_radial_gate_lmax = int(attn_radial_gate_lmax)
        self.attn_radial_gate_clamp = float(attn_radial_gate_clamp)
        self.attn_cutoff_delta = float(attn_cutoff_delta)
        if not (self.attn_cutoff_delta > 0.0 and math.isfinite(self.attn_cutoff_delta)):
            raise ValueError(
                f"attn_cutoff_delta must be a finite value > 0, got {attn_cutoff_delta}"
            )
        self.attn_logit_cap = float(attn_logit_cap)
        if not (self.attn_logit_cap > SOFT_LOGIT_CAP_WIDTH and math.isfinite(self.attn_logit_cap)):
            raise ValueError(
                f"attn_logit_cap must be a finite value > {SOFT_LOGIT_CAP_WIDTH} (the knee width), got {attn_logit_cap}"
            )
        if self.lattice_max_neighbors < 1:
            raise ValueError(
                f"lattice_max_neighbors must be >= 1, got {self.lattice_max_neighbors}"
            )
        if self.envelope_cutoff_max <= 1.0:
            raise ValueError(
                f"envelope_cutoff_max must be > 1.0 (the clamp floor), got {self.envelope_cutoff_max}"
            )
        # Gradient heads run on the list path too: preprocess rebuilds the live slots' displacements
        # differentiably (``lattice_pair_images``), the per-image gate takes its eager (torch,
        # twice-differentiable) form and the live-prefix truncation is skipped (no host sync inside
        # the compiled vjp regions). See ChiAttention._radial_gate / _list_live_prefix.
        # head_cutoff_caps on the list: group 0 is the gated
        # image LIST group (its cap must equal envelope_cutoff_max); every further group is a DENSE
        # group -- plain min-image envelope bias under its own capped envelope, no gate, no
        # dir-value -- masked per dataset like any head group (molecules keep a 30 A group).
        # Validated in _validate_list_head_groups once the group fields exist.
        if self.envelope_cutoff_max > 12.0:
            raise ValueError(
                f"envelope_cutoff_max={self.envelope_cutoff_max}: the image-list count grows as "
                "r_c^3 / V_cell; set a physical ceiling (6 A in the OMat24 recipes)"
            )
        if self.attn_radial_gate < 0:
            raise ValueError(f"attn_radial_gate must be >= 0, got {self.attn_radial_gate}")
        if self.attn_radial_gate > 0:
            if not 0 <= self.attn_radial_gate_lmax <= 4:
                raise ValueError("attn_radial_gate_lmax must be 0, 1, 2, 3 or 4")
            if self.attn_radial_gate * (self.attn_radial_gate_lmax + 1) ** 2 > 128:
                raise ValueError(
                    "attn_radial_gate x (lmax + 1)^2 must be <= 128 (the fused gate kernel's maximum)"
                )
            if self.attn_radial_gate_clamp <= SOFT_GATE_CLAMP_WIDTH:
                raise ValueError(
                    f"attn_radial_gate_clamp must be > {SOFT_GATE_CLAMP_WIDTH} (the soft clamp's knee is clamp - "
                    f"{SOFT_GATE_CLAMP_WIDTH}), got {self.attn_radial_gate_clamp}"
                )

        # The list-attention precision line, bound per model by the modules at build.
        self.kernel_precision = _choice("kernel_precision", kernel_precision, KERNEL_PRECISIONS)

        self.attn_dir_value = bool(attn_dir_value)
        self.attn_dir_value_lmax = int(attn_dir_value_lmax)
        self.attn_dir_value_cubic_scale = float(attn_dir_value_cubic_scale)
        if self.attn_dir_value:
            if self.attn_dir_value_lmax not in (1, 2, 3, 4):
                raise ValueError(
                    f"attn_dir_value_lmax must be 1, 2, 3 or 4; got {self.attn_dir_value_lmax}"
                )
        _validate_list_head_groups(self)

        # Per-head cutoff groups (validated against the head count below, after it is set).
        self.head_cutoff_caps = (
            None if head_cutoff_caps is None else tuple(float(c) for c in head_cutoff_caps)
        )
        self.head_group_sizes = (
            None if head_group_sizes is None else tuple(int(n) for n in head_group_sizes)
        )
        self.head_group_cutoff_init = (
            None
            if head_group_cutoff_init is None
            else tuple(float(c) for c in head_group_cutoff_init)
        )
        self.head_group_datasets = (
            None
            if head_group_datasets is None
            else {str(k): tuple(int(g) for g in v) for k, v in dict(head_group_datasets).items()}
        )
        self.embed_cutoff_caps = (
            None if embed_cutoff_caps is None else tuple(float(c) for c in embed_cutoff_caps)
        )
        if str(dense_periodic) not in ("plain", "image_sum"):
            raise ValueError(
                f"dense_periodic must be 'plain' or 'image_sum', got {dense_periodic!r}"
            )
        self.dense_periodic = str(dense_periodic)
        self.embed_group_rbf_radius_scale = float(embed_group_rbf_radius_scale)
        if self.embed_cutoff_caps is not None:
            caps = self.embed_cutoff_caps
            if len(caps) < 1 or any(c <= 0 for c in caps) or list(caps) != sorted(caps):
                raise ValueError(f"embed_cutoff_caps must be positive and ascending, got {caps}")
            if not (0 < self.embed_group_rbf_radius_scale <= 1.0):
                raise ValueError("embed_group_rbf_radius_scale must be in (0, 1]")
            mapping = self.head_group_datasets
            for ds, groups in (mapping or {}).items():
                if any(g < 0 or g >= len(caps) for g in groups):
                    raise ValueError(
                        f"embedding groups for dataset {ds!r} are {groups} (head_group_datasets), but embed_cutoff_caps "
                        f"has {len(caps)} groups"
                    )

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        if self.head_cutoff_caps is not None:
            self._validate_head_cutoff_groups()
        self.rms_norm_eps = rms_norm_eps
        self.num_datasets_for_embedding = num_datasets_for_embedding

        self.regress_forces = regress_forces
        self.regress_stress = regress_stress
        self.direct_forces = direct_forces
        self.dataset_list = list(dataset_list) if dataset_list is not None else []
        # Without this, multi-dataset configs that don't set the count silently
        # skip the per-dataset embedding (ChiEmbedding gates on >1).
        if self.num_datasets_for_embedding is None and self.dataset_list:
            self.num_datasets_for_embedding = len(self.dataset_list)
        # Dataset-embedding GROUPING: map each dataset -> group name so a group
        # shares ONE embedding row, while ``dataset_id`` stays per-dataset for
        # norm/refs/metrics. ``dataset_to_embedding_group[i]`` = group index for
        # dataset_id i (aligned to sorted(dataset_list)). Built from config.
        self.dataset_embedding_groups = (
            dict(dataset_embedding_groups) if dataset_embedding_groups else None
        )
        self.dataset_embedding_single_group = bool(dataset_embedding_single_group)
        if self.dataset_list:
            group_of = {
                d: (self.dataset_embedding_groups or {}).get(d, d) for d in self.dataset_list
            }
            groups_sorted = sorted(set(group_of.values()))
            gidx = {g: i for i, g in enumerate(groups_sorted)}
            self.num_embedding_groups = len(groups_sorted)
            self.dataset_to_embedding_group = [gidx[group_of[d]] for d in sorted(self.dataset_list)]
        else:
            self.num_embedding_groups = self.num_datasets_for_embedding
            self.dataset_to_embedding_group = None
        self.max_atoms_per_pack = max_atoms_per_pack
        self.fixed_num_packs = fixed_num_packs
        self.max_num_samples_per_batch = max_num_samples_per_batch
        self.head_intermediate_scale = head_intermediate_scale
        self.linear_gemm_impl = _validate_linear_gemm_impl(linear_gemm_impl)
        self.head_down_mult, self.head_down_mult_ref_fan_in = _validate_head_down_mult(
            head_down_mult, head_down_mult_ref_fan_in
        )
        self.use_compile = use_compile
        self.gradient_force_sigma_floor = gradient_force_sigma_floor
        self.gradient_stress_sigma_floor = gradient_stress_sigma_floor
        self.heads = dict(heads) if heads is not None else None
        # a serialised config names its model_type ("chi", ``_release_meta.RELEASE_MODEL_TYPE``); anything else is refused.
        # ``to_dict`` writes the class attribute back.
        from nvalchemi_models.models.chi._presets import check_model_type

        check_model_type(kwargs.pop("model_type", None))

        super().__init__(
            **kwargs,
        )
        self._freeze()

    @property
    def dir_value_pair_channels(self) -> int:
        """Channels of the pair value per head: ``C(lmax)`` (the monomials up to ``attn_dir_value_lmax``); 0 when
        off."""
        if not getattr(self, "attn_dir_value", False):
            return 0
        from nvalchemi_models.models.chi._geometry.lattice_geom import dir_value_channels

        return dir_value_channels(self.attn_dir_value_lmax)

    @property
    def dir_value_readout_in(self) -> int:
        """Width of the per-layer dir-value readout input: ``H * pair_channels``."""
        if not getattr(self, "attn_dir_value", False):
            return 0
        return self.num_attention_heads * self.dir_value_pair_channels

    @property
    def attn_radial_gate_groups(self) -> int:
        """Gate groups of the per-image radial gate, DERIVED: one gate per LIST head --
        ``head_group_sizes_resolved[0]`` with head cutoff groups, every head without."""
        return int(self.head_group_sizes_resolved[0])

    @property
    def attn_dir_value_bf16(self) -> bool:
        """Whether the TORCH dir-value contraction runs in bf16 (fp32 accumulate), DERIVED:
        on exactly with the fused list layer (:meth:`uses_list_attention`, whose contract IS the bf16 pair value), fp32 off it
        (where bf16 put autograd forces ~4e-2 eV/A off a central FD on the phase2 218k gradient export)."""
        return self.uses_list_attention()

    # -- per-head cutoff groups -------------------------------------------------

    @property
    def num_head_groups(self) -> int:
        """Number of per-head cutoff groups (1 = the single shared envelope per layer)."""
        caps = getattr(self, "head_cutoff_caps", None)
        return len(caps) if caps else 1

    @property
    def head_group_sizes_resolved(self) -> tuple[int, ...]:
        """Heads per cutoff group. Even split with the remainder on the FIRST groups when
        ``head_group_sizes`` is unset (16 heads / 3 groups -> 6, 5, 5)."""
        g = self.num_head_groups
        if getattr(self, "head_group_sizes", None):
            return tuple(self.head_group_sizes)
        h = int(self.num_attention_heads)
        base, rem = divmod(h, g)
        return tuple(base + (1 if i < rem else 0) for i in range(g))

    @property
    def head_group_bounds(self) -> tuple[tuple[int, int], ...]:
        """``(start, end)`` head index of every group (consecutive heads)."""
        out, start = [], 0
        for n in self.head_group_sizes_resolved:
            out.append((start, start + n))
            start += n
        return tuple(out)

    @property
    def head_to_group(self) -> tuple[int, ...]:
        """Group index of every head, ``(H,)``."""
        return tuple(g for g, n in enumerate(self.head_group_sizes_resolved) for _ in range(n))

    def head_group_envelope_inits(
        self,
    ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """Per-group ``(cutoff, alpha, beta)`` inits: cutoff ``head_group_cutoff_init``, else ``min(learnable_cutoff_init,
        cap - GROUP_CUTOFF_CAP_MARGIN)`` (a group starting on its cap has no clamp gradient), alpha / beta the layer
        defaults."""
        g = self.num_head_groups
        caps = self.head_cutoff_caps
        shared_cut = float(
            self.learnable_cutoff_init if self.learnable_cutoff_init is not None else 6.0
        )
        cut = self.head_group_cutoff_init or tuple(
            self.capped_group_cutoff_init(shared_cut, c) for c in caps
        )
        alpha = (float(self.envelope_alpha_init),) * g
        beta = (float(self.envelope_beta_init),) * g
        return tuple(cut), tuple(alpha), tuple(beta)

    @property
    def num_embed_groups(self) -> int:
        """Embedding cutoff groups (``embed_cutoff_caps``); 1 when unset (the single disp envelope)."""
        return len(self.embed_cutoff_caps) if self.embed_cutoff_caps is not None else 1

    @property
    def embed_group_datasets_resolved(self) -> dict[str, tuple[int, ...]] | None:
        """The embedding groups' dataset rule: ``head_group_datasets``."""
        if self.embed_cutoff_caps is None:
            return None
        return self.head_group_datasets

    def embed_group_envelope_inits(
        self,
    ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """Per-embedding-group ``(cutoff, alpha, beta)`` inits: cutoff ``min(disp cutoff init, cap - margin)``,
        alpha / beta the shared ``envelope_*`` inits."""
        caps = self.embed_cutoff_caps or ()
        shared_cut = self.embedding_learnable_cutoff_init
        if shared_cut is None:
            shared_cut = (
                self.learnable_cutoff_init if self.learnable_cutoff_init is not None else 6.0
            )
        alpha = self.envelope_alpha_init
        beta = self.envelope_beta_init
        g = len(caps)
        return (
            tuple(self.capped_group_cutoff_init(float(shared_cut), c) for c in caps),
            (float(alpha),) * g,
            (float(beta),) * g,
        )

    def capped_group_cutoff_init(self, init: float, cap: float) -> float:
        """``min(init, cap - GROUP_CUTOFF_CAP_MARGIN)`` floored at the 1 A clamp: where a capped
        group cutoff starts so the clamp still passes a gradient (the envelope_init seed applies
        the same rule to the seeded layer cutoffs)."""
        return min(float(init), max(float(cap) - GROUP_CUTOFF_CAP_MARGIN, 1.0))

    def list_attn_contract_violation(self) -> str | None:
        """The first way this configuration falls outside the fused list layer's contract, or ``None`` when it holds
        (:meth:`uses_list_attention`). The fused list layer (``list_attention_reference.fused_list_attention_reference``) is the Chi
        layer: H heads x 128 in two equal groups, one 4-shell x l<=3 gate per list head, l<=3 dir-value monomials in raw A (cubic 1/36),
        bf16 pair value, EXACT per-head image averaging, hard mask, list capacity 1024."""
        want = {
            "attn_dir_value": True,
            "attn_dir_value_lmax": 3,
            "attn_radial_gate": 4,
            "attn_radial_gate_lmax": 3,
            "head_dim": 128,
            "lattice_max_neighbors": 1024,
        }
        for key, value in want.items():
            got = getattr(self, key, None)
            if got != value:
                return (
                    f"the fused list layer needs {key}={value!r} (the Chi list layer); got {got!r}"
                )
        heads = int(self.num_attention_heads)
        if heads not in LIST_ATTN_KERNEL_HEADS:
            return (
                f"the fused list layer: num_attention_heads={heads} is outside its head contract: "
                f"H = 2 x HL (dense heads == list heads), HL a multiple of {LIST_ATTN_LIST_HEAD_STEP} with "
                f"{LIST_ATTN_MIN_LIST_HEADS} <= HL <= {LIST_ATTN_MAX_LIST_HEADS} (the backward / double-backward limit; "
                f"the forward alone takes HL <= 24), i.e. num_attention_heads in {sorted(LIST_ATTN_KERNEL_HEADS)}"
            )
        if self.head_cutoff_caps is None or tuple(self.head_group_sizes_resolved) != (
            heads // 2,
            heads // 2,
        ):
            return (
                f"the fused list layer needs head_cutoff_caps with head_group_sizes [{heads // 2}, {heads // 2}] "
                f"(gated list heads + dense heads, 1:1: dense heads == list heads == num_attention_heads / 2); "
                f"got {self.head_cutoff_caps} / {getattr(self, 'head_group_sizes', None)}"
            )
        if abs(float(self.attn_radial_gate_clamp) - 10.0) > 1e-9:
            return "the fused list layer clamps the gate logit at +-10 (attn_radial_gate_clamp)"
        if abs(float(self.envelope_cutoff_max) - 6.0) > 1e-9:
            return "the fused list layer lays the gate shells out over a 6 A list (envelope_cutoff_max)"
        if abs(float(self.attn_dir_value_cubic_scale) - 1.0 / 36.0) > 1e-9:
            return (
                "the fused list layer scales the cubic block by 1/36 (attn_dir_value_cubic_scale)"
            )
        if self.linear_bias_min_value is None:
            return "the fused list layer needs linear_bias_min_value (the per-image floor m)"
        return None

    def uses_list_attention(self) -> bool:
        """Whether the list head groups run the fused list layer (``ChiAttention._list_group_attention_fused``): head cutoff groups on
        and :meth:`list_attn_contract_violation` ``None``. Otherwise the layer takes the dense torch attention (a layout outside the
        fused layer's contract: a small or older layer)."""
        return self.head_cutoff_caps is not None and self.list_attn_contract_violation() is None

    def _validate_head_cutoff_groups(self) -> None:
        caps = self.head_cutoff_caps
        g = len(caps)
        if g < 1:
            raise ValueError("head_cutoff_caps must list at least one group cap")
        if any(not (1.0 <= c <= 30.0) for c in caps):
            raise ValueError(
                f"head_cutoff_caps must lie in [1, 30] A (the envelope clamp range), got {caps}"
            )
        sizes = self.head_group_sizes_resolved
        if (
            len(sizes) != g
            or any(n < 1 for n in sizes)
            or sum(sizes) != int(self.num_attention_heads)
        ):
            raise ValueError(
                f"head_group_sizes must be {g} positive counts summing to num_attention_heads="
                f"{self.num_attention_heads}, got {sizes}"
            )
        for name, t in (("head_group_cutoff_init", self.head_group_cutoff_init),):
            if t is not None and len(t) != g:
                raise ValueError(f"{name} must have one entry per group ({g}), got {len(t)}")
        if self.head_group_cutoff_init is not None and any(
            c > cap for c, cap in zip(self.head_group_cutoff_init, caps)
        ):
            raise ValueError(
                f"head_group_cutoff_init {self.head_group_cutoff_init} exceeds its group cap {caps}"
            )
        if self.head_group_datasets:
            for ds, groups in self.head_group_datasets.items():
                if not groups or any(not (0 <= gi < g) for gi in groups):
                    raise ValueError(
                        f"head_group_datasets[{ds!r}] must list group indices in [0, {g}), got {groups}"
                    )


__all__ = [
    "ChiConfig",
    "ChiRuntimeOptions",
    "ChiSettings",
    "CONSTRUCTION_FIELDS",
    "CONSTRUCTION_VERSION",
    "RELEASE_KEYS",
    "RUNTIME_FIELDS",
]
