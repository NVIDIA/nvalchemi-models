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

"""Contracts of the release inference bundles.

Plain tensors plus a frozen :class:`ModelSpec`: no model-side type (``ChiBatch``, ``ChiSettings``) appears in a bundle
API, because this package ships from the kernel repository. An adapter that builds a :class:`ModelSpec` from the model
config lives model-side.

Contents:

* :class:`PrecisionClass`, :class:`ModelSpec`, :class:`Bundle`;
* the error types: :class:`BundleUnsupported` (plan-time refusal), :class:`MemoryBudgetExceeded`,
  :class:`CapacityOverflow` (per-sample overflow bitmask, read after a replay);
* :class:`Plan` / :class:`StagePlan` and :func:`route_plan`, the shared host-only routing every bundle's ``plan`` calls
  (arch, class, shape facts -> one internal per stage; out-of-table shapes fall to the torch reference WITH a reason,
  never silently);
* the typed I/O of the six bundles (destination passing: ``run`` writes into caller-owned buffers, nothing allocates).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import torch

from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import (
    BUNDLE_INTERNALS,
    Arch,
    Bundle,
    Internal,
    internal_spec,
)

__all__ = [
    "ATTN_TERMS_DEFAULT",
    "ATTN_TERMS_RESERVED",
    "Bundle",
    "BundleUnsupported",
    "CapacityOverflow",
    "EmbeddingBwdInputs",
    "EmbeddingBwdOutputs",
    "EmbeddingFwdInputs",
    "EmbeddingFwdOutputs",
    "EmbeddingSaved",
    "GEOM_BASE_KEYS",
    "HeadFwdInputs",
    "HeadFwdOutputs",
    "LayerBwdInputs",
    "LayerBwdOutputs",
    "LayerFwdInputs",
    "LayerPending",
    "LayerFwdOutputs",
    "LayerSaved",
    "MAX_ROWS",
    "MAX_SLOTS",
    "RELEASE_MAX_SLOTS",
    "RELEASE_MIN_ROWS",
    "ENVELOPE_CODES",
    "REFUSAL_CODES",
    "check_release_envelope",
    "MemoryBudgetExceeded",
    "ArenaCapacityError",
    "DeviceOutOfMemory",
    "MIN_ROWS",
    "ModelSpec",
    "Plan",
    "PrecisionClass",
    "SUPPORTED_HEADS",
    "SLOT_GRANULE",
    "SLOT_HEADROOM",
    "SLOT_MARGIN",
    "SaveMode",
    "StagePlan",
    "overflow_mask_words",
    "route_plan",
    "slots_for_live",
    "validate_geom",
]

# Kernel scope (section 0): rows M = P * N padded atoms, M % 16 == 0, 16 <= M <= 131072 (the mid-size cap); the RELEASE envelope below narrows it to M >= 64, slots <= 1024.
MIN_ROWS = 16
MAX_ROWS = 131072
MAX_SLOTS = 8192  # reach attention slot capacity ceiling (multiple of 32): the KERNEL scope (graph-parallel, training), not the release envelope
RELEASE_MIN_ROWS = 64  # release inference envelope (pack-64 granule): a bucket below it is refused, never padded here
RELEASE_MAX_SLOTS = 1024  # release inference envelope on EVERY arch: list slots above it are refused (typed ``slots_above_max``)
ENVELOPE_CODES = (
    "rows_below_min",
    "rows_above_max",
    "slots_above_max",
)  # stable BundleUnsupported.code of the envelope-edge refusals
REFUSAL_CODES = (
    *ENVELOPE_CODES,
    "dense_periodic_plain",
)  # + a periodic sample on a dataset with the dense head group live under dense_periodic: plain (the molecular-only min-image group; canonical execution
# refuses it too, so it is raised in every mode)
SLOT_GRANULE = 32
SLOT_MARGIN = 1.25  # capacity = live max x margin ...
SLOT_HEADROOM = 32  # ... but at least this many slots above it (MD drift: atoms move in and out of the cutoff sphere)
SUPPORTED_HEADS = (8, 16, 24, 32)  # attention head counts of the kernel shape table
ATTN_TERMS_DEFAULT = 6  # high_precision attention: six-term six_term
ATTN_TERMS_RESERVED = 3  # reserved: a three-term high_precision attention, not implemented


# --------------------------------------------------------------------------------------------------------------------
# precision, model spec
# --------------------------------------------------------------------------------------------------------------------


class PrecisionClass(StrEnum):
    """The precision class: a constexpr of the bundle, fixed at plan time, never switched per call (section 0).

    ``DEFAULT`` (``default``): the bf16 line. ``HIGH_PRECISION`` (``high_precision``): three_term linears (bf16 weight x 3-term
    activation split), six_term activation-side kernels (attention: ``attention_terms`` = 6 by default; 3 is reserved).
    Both read one resident bf16 weight pack; the head and the embedding readouts are six_term in both classes.
    """

    DEFAULT = "default"
    HIGH_PRECISION = "high_precision"

    @property
    def linear_mode(self) -> str:
        """``gemm_core`` precision of the layer linears."""
        return "bf16" if self is PrecisionClass.DEFAULT else "three_term"

    @property
    def attention_mode(self) -> str:
        """Attention product precision: ``bf16`` (default) or ``six_term`` (high_precision)."""
        return "bf16" if self is PrecisionClass.DEFAULT else "six_term"

    @property
    def head_mode(self) -> str:
        """The head and the embedding readouts are six_term in both classes (open question 2b, decided)."""
        return "six_term"


CUTOFF_CAP_MAX = (
    30.0  # the per-group cutoff caps' upper bound (ChiSettings: head_cutoff_caps in [1, 30] A)
)


@dataclass(frozen=True)
class ModelSpec:
    """The architecture facts a bundle needs, as plain numbers (built model-side from the model config).

    Attributes:
        hidden: Hidden size ``D``.
        heads: Attention heads ``H``.
        head_dim: Head dimension ``DH``.
        layers: Decoder layer count ``L``.
        mlp_dim: SwiGLU intermediate size ``I``.
        cutoff_caps: Per-head-group cutoff caps in angstrom, ascending (one entry per group).
        group_heads: Heads per cutoff group, consecutive, summing to ``heads``.
        head_slots: Stacked head slot count ``K``.
        head_kind: ``"direct"`` (forces / stress from the head) or ``"gradient"`` (forces / stress by backward).
        with_stress: The head carries Voigt-6 stress (direct) / a virial is wanted (gradient).
        energy_transform: ``"linear"``, ``"arcsinh"`` or ``"arcsinh_atom"``.
        num_elements: Element table size of the embedding / element references.
        num_datasets: Dataset id range of the per-dataset tables.
    """

    hidden: int
    heads: int
    head_dim: int
    layers: int
    mlp_dim: int
    cutoff_caps: tuple[float, ...] = (6.0,)
    group_heads: tuple[int, ...] = ()
    head_slots: int = 1
    head_kind: str = "direct"
    with_stress: bool = False
    energy_transform: str = "linear"
    num_elements: int = 128
    num_datasets: int = 1

    def __post_init__(self) -> None:
        for name in (
            "hidden",
            "heads",
            "head_dim",
            "layers",
            "mlp_dim",
            "head_slots",
            "num_elements",
            "num_datasets",
        ):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"ModelSpec.{name} must be a positive int, got {v!r}")
        caps = tuple(float(c) for c in self.cutoff_caps)
        if not caps or any(c <= 0 for c in caps) or list(caps) != sorted(set(caps)):
            raise ValueError(
                f"ModelSpec.cutoff_caps must be non-empty, positive and strictly ascending: {caps!r}"
            )
        if caps[-1] > CUTOFF_CAP_MAX:
            # ChiSettings's envelope clamp range; the default list forward's dense-key scan list (list_fwd_general DC_C1MAX = 64 A) relies on it
            raise ValueError(
                f"ModelSpec.cutoff_caps must lie in (0, {CUTOFF_CAP_MAX}] A (the envelope clamp range): {caps!r}"
            )
        object.__setattr__(self, "cutoff_caps", caps)
        gh = tuple(int(g) for g in self.group_heads) or (self.heads,) + (0,) * (len(caps) - 1)
        if len(gh) != len(caps):
            raise ValueError(
                f"ModelSpec.group_heads ({len(gh)}) must match cutoff_caps ({len(caps)})"
            )
        if any(g < 0 for g in gh) or sum(gh) != self.heads:
            raise ValueError(
                f"ModelSpec.group_heads {gh!r} must be >= 0 and sum to heads={self.heads}"
            )
        object.__setattr__(self, "group_heads", gh)
        if self.head_kind not in ("direct", "gradient"):
            raise ValueError(
                f"ModelSpec.head_kind must be 'direct' or 'gradient', got {self.head_kind!r}"
            )
        if self.energy_transform not in ("linear", "arcsinh", "arcsinh_atom"):
            raise ValueError(f"ModelSpec.energy_transform: unknown {self.energy_transform!r}")

    @property
    def num_groups(self) -> int:
        return len(self.cutoff_caps)

    @property
    def head_outputs(self) -> int:
        """Per-slot head output width of the direct stacks: 4 (E + 3 F) or 10 (+ 6 Voigt stress); 1 for gradient."""
        if self.head_kind == "gradient":
            return 1
        return 10 if self.with_stress else 4

    def shape_table_reason(self) -> str | None:
        """Why this model is outside the kernels' shape table (``None`` = inside). Such a model runs the reference."""
        if self.hidden % 128:
            return f"hidden={self.hidden} is not a multiple of 128"
        if self.heads not in SUPPORTED_HEADS:
            return f"heads={self.heads} not in {SUPPORTED_HEADS}"
        return None


# --------------------------------------------------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------------------------------------------------


class BundleUnsupported(Exception):
    """Plan-time refusal (host only): the request is outside the bundle contract and no route exists.

    ``reason`` is the one-line explanation; ``code`` a stable short tag (``rows``, ``slots``, ``attention_terms``, ...).
    """

    def __init__(self, reason: str, code: str = "unsupported") -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


class MemoryBudgetExceeded(BundleUnsupported):
    """Saved state + workspace exceed the plan's workspace budget (host, at plan)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason, "memory_budget")


class ArenaCapacityError(BundleUnsupported):
    """The plan's workspace arena (one allocation) does not fit the free device memory (host, before the allocation): ``code``
    ``arena_capacity``. ``needed`` / ``available`` are bytes, ``largest`` the biggest ``(slice name, bytes)`` requests."""

    def __init__(
        self, reason: str, needed: int = 0, available: int = 0, largest: tuple = ()
    ) -> None:
        super().__init__(reason, "arena_capacity")
        self.needed, self.available, self.largest = needed, available, tuple(largest)


class DeviceOutOfMemory(ArenaCapacityError):
    """A device out-of-memory INSIDE a stage (a kernel's own per-call workspace, outside the plan's arena): code ``stage_oom``, not the planned-capacity
    ``arena_capacity``. ``stage`` is the failing DAG node, ``rows`` the plan's padded rows. The failed bucket's session is dropped before this is raised."""

    def __init__(
        self,
        reason: str,
        stage: str = "?",
        rows: int = 0,
        needed: int = 0,
        available: int = 0,
        largest: tuple = (),
    ) -> None:
        super().__init__(reason, needed, available, largest)
        self.code, self.stage, self.rows = "stage_oom", stage, rows


def check_release_envelope(rows: int, slots: int | None = None) -> None:
    """Typed refusal of the release inference envelope edges (host only): ``rows`` (the padded ``M = P * N``) below ``RELEASE_MIN_ROWS`` ->
    ``rows_below_min``, above ``MAX_ROWS`` -> ``rows_above_max``; list ``slots`` above ``RELEASE_MAX_SLOTS`` -> ``slots_above_max`` (every arch).
    ``route_plan`` and ``OptimizedPipeline.plan`` call it; the multiple-of-16 / granule checks stay with their own codes."""
    if rows < RELEASE_MIN_ROWS:
        raise BundleUnsupported(
            f"rows={rows}: below the release envelope minimum of {RELEASE_MIN_ROWS} rows (pack-64 granule)",
            "rows_below_min",
        )
    if rows > MAX_ROWS:
        raise BundleUnsupported(
            f"rows={rows}: above the release envelope maximum of {MAX_ROWS} rows", "rows_above_max"
        )
    if slots is not None and slots > RELEASE_MAX_SLOTS:
        raise BundleUnsupported(
            f"slots={slots}: above the release envelope maximum of {RELEASE_MAX_SLOTS} list slots",
            "slots_above_max",
        )


def slots_for_live(
    max_live: int, *, margin: float = SLOT_MARGIN, headroom: int = SLOT_HEADROOM
) -> int:
    """List capacity for a measured live maximum: ``round_up(max(ceil(max_live x margin), max_live + headroom), 32)``
    clamped to ``[32, MAX_SLOTS]``. The list capacity is a PARAMETER of the attention kernels, so this is the only place that
    turns a measurement into a capacity (the pipeline's ``plan(slots=)`` takes the result). A ``max_live`` above ``MAX_SLOTS``
    saturates at ``MAX_SLOTS``: the caller compares ``max_live`` with ``MAX_SLOTS`` itself to refuse the system."""
    live = max(int(max_live), 0)
    want = max(math.ceil(live * float(margin)), live + int(headroom))
    want = -(-want // SLOT_GRANULE) * SLOT_GRANULE
    return min(max(want, SLOT_GRANULE), MAX_SLOTS)


def overflow_mask_words(max_samples: int) -> int:
    """Number of int32 words of the device-resident per-sample overflow bitmask (bit ``s`` = sample ``s``)."""
    return (int(max_samples) + 31) // 32


class CapacityOverflow(Exception):
    """One or more samples overflowed the list's slot capacity (device bitmask, read after a replay).

    ``mask`` is the bitmask as a Python int (bit ``s`` set = sample ``s``); the other samples' results are valid. The
    caller bumps the list-capacity bucket and re-runs the named samples (graphs: recapture at the next bucket).
    """

    def __init__(self, mask: int, max_samples: int) -> None:
        self.mask = int(mask)
        self.max_samples = int(max_samples)
        super().__init__(f"slot capacity exceeded for samples {self.samples}")

    @property
    def samples(self) -> tuple[int, ...]:
        return tuple(s for s in range(self.max_samples) if (self.mask >> s) & 1)

    @classmethod
    def check(cls, words: torch.Tensor | None, max_samples: int) -> None:
        """Raise if any bit of the int32 bitmask ``words`` (``overflow_mask_words(S)`` entries) is set. Syncs."""
        if words is None:
            return
        mask = 0
        for i, w in enumerate(words.detach().cpu().to(torch.int64).tolist()):
            mask |= (int(w) & 0xFFFFFFFF) << (32 * i)
        mask &= (1 << max_samples) - 1
        if mask:
            raise cls(mask, max_samples)


# --------------------------------------------------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------------------------------------------------


class SaveMode(StrEnum):
    """Layer saved-state policy of a grad step (section 1.3): ``AUTO`` resolves at plan against the budget."""

    AUTO = "auto"
    FULL = "full"
    RECOMPUTE = "recompute"


@dataclass(frozen=True)
class StagePlan:
    """One stage of a bundle: the internal chosen and how it runs (``native`` kernel or the torch ``reference``)."""

    internal: Internal
    impl: str  # "native" | "native-partial" (per-op rows: some ops run a kernel, the rest the torch twin; ``reason`` lists them) | "reference"
    reason: str | None = None  # why a reference was chosen / which ops are torch (None for native)


@dataclass(frozen=True)
class Plan:
    """Plan-time immutable description of one bundle instance (shapes are static buckets; fixed for a graph's life).

    ``stages`` is the chosen internal per stage in execution order; ``notes`` records routing decisions that were NOT
    refusals (a fast path skipped, a stage on the reference), each with its reason. ``workspace`` is the arena layout
    (empty until the bundle wrappers of steps 2-4 size it).
    """

    bundle: Bundle
    arch: Arch | None
    precision: PrecisionClass
    spec: ModelSpec
    max_rows: int
    max_packs: int
    max_samples: int
    slots: int | None
    want_saved: bool
    attention_terms: int
    save_mode: SaveMode
    stages: tuple[StagePlan, ...]
    notes: tuple[str, ...] = ()
    workspace: Mapping[str, int] = field(
        default_factory=dict
    )  # slice name -> bytes (see ``arena.ArenaLayout``)
    # bundle-specific plan-time facts the wrapper fixed (list cutoff, group counts, chosen impl names, ...): host
    # numbers / strings only, never tensors; ``route_plan`` leaves it empty, the bundle's ``*_plan`` fills it
    options: Mapping[str, Any] = field(default_factory=dict)

    @property
    def internals(self) -> tuple[Internal, ...]:
        return tuple(s.internal for s in self.stages)

    @property
    def native(self) -> bool:
        """True iff every stage runs a native kernel."""
        return all(s.impl == "native" for s in self.stages)

    @property
    def skip_reason(self) -> str | None:
        """First reason a stage fell to the reference (the ``last_layer_skip_reason`` pattern), or ``None``."""
        for s in self.stages:
            if s.reason:
                return s.reason
        return None

    @property
    def rows_per_pack(self) -> int:
        return self.max_rows // self.max_packs


def partial_ops_reason(internal: Internal, arch: Arch | None) -> str | None:
    """Per-op truth of a PER-OP row (``native_ops`` set, e.g. ``Internal.ROWS`` on sm_90 / sm_80): which entries run a kernel and which take the torch twin; ``None`` for an all-native row."""
    spec = internal_spec(internal, arch) if arch is not None else None
    if spec is None or not spec.available or spec.native_ops is None:
        return None
    from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import ROWS_OPS

    torch_ops = [o for o in ROWS_OPS if o not in spec.native_ops]
    if not torch_ops:  # every entry has its kernel: the row is plainly native (not a partial row with an empty torch twin)
        return None
    return (
        f"{internal.value}: native {list(spec.native_ops)}; torch twin {torch_ops} "
        f"(no sm_{arch[0]}{arch[1]} kernel for those entries yet)"
    )


def _stage(
    internal: Internal,
    arch: Arch | None,
    plan_facts: dict[str, int | None],
    bundle: Bundle | None = None,
) -> StagePlan:
    """Native when the (internal, arch) row is usable and every limit holds, else the reference with the reason."""
    spec = internal_spec(internal, arch) if arch is not None else None
    if spec is None or not spec.available:
        what = "no device" if arch is None else f"sm_{arch[0]}{arch[1]}"
        return StagePlan(internal, "reference", f"{internal.value}: no native kernel for {what}")
    if spec.bundles is not None and bundle is not None and bundle not in spec.bundles:
        what = f"sm_{arch[0]}{arch[1]}"
        return StagePlan(
            internal,
            "reference",
            f"{internal.value}: {what} native only for {[b.value for b in spec.bundles]}",
        )
    for key, limit in (
        ("rows", spec.max_rows),
        ("packs", spec.max_packs),
        ("samples", spec.max_samples),
        ("slots", spec.max_slots),
        ("pack_rows", spec.max_pack_rows),
    ):
        v = plan_facts.get(key)
        if limit is not None and v is not None and v > limit:
            return StagePlan(
                internal,
                "reference",
                f"{internal.value}: {key}={v} exceeds the kernel limit {limit}",
            )
    partial = partial_ops_reason(internal, arch)
    if partial is not None:
        return StagePlan(internal, "native-partial", partial)
    return StagePlan(internal, "native")


def route_plan(
    bundle: Bundle,
    spec: ModelSpec,
    precision: PrecisionClass,
    arch: Arch | None,
    *,
    rows: int,
    packs: int = 1,
    samples: int = 1,
    slots: int | None = None,
    want_saved: bool = False,
    attention_terms: int | None = None,
    save: SaveMode | str = SaveMode.AUTO,
    require_native: bool = False,
) -> Plan:
    """Host-only routing shared by every bundle's ``plan``: facts in, one internal per stage out.

    Refuses (raises :class:`BundleUnsupported`): rows outside ``[16, 131072]`` or ``% 16``; ``packs`` / ``samples`` < 1
    or ``rows % packs``; ``slots`` outside ``[32, 8192]`` or not a multiple of 32 (attention bundles; kernel scope: the release envelope,
    :func:`check_release_envelope`, narrows these to rows >= 64 and slots <= 1024); reserved
    ``attention_terms=3``; ``want_saved`` on a direct head;
    and, with ``require_native``, any stage that would run the reference.
    Routes to the torch reference WITH a reason: an arch without a native row, a model outside the shape table
    (``D % 128``, ``H`` not in 8 / 16 / 24 / 32), a shape above one internal's limit.

    Args:
        bundle: Which bundle.
        spec: The model.
        precision: default or high_precision.
        arch: ``(major, minor)`` compute capability, ``None`` = no GPU (everything on the reference).
        rows: Padded atoms ``M = P * N`` of the bucket.
        packs: ``P``.
        samples: ``S_max`` output slots.
        slots: List slot capacity ``C`` (attention / geometry bundles; ``None`` for the head).
        want_saved: Grad step: write the saved state (``head_fwd``: the seed ``dEdh``).
        attention_terms: 6 (default; high_precision) / 3 (reserved, refused); default attention is always 1 term.
        save: Layer saved-state policy (resolved against the budget by the layer wrapper, step 4).
        require_native: Refuse instead of routing a stage to the reference.
    """
    if not isinstance(bundle, Bundle):
        raise TypeError(f"bundle must be a Bundle, got {bundle!r}")
    precision = PrecisionClass(precision)
    save = SaveMode(save)
    if packs < 1 or samples < 1:
        raise BundleUnsupported(f"packs={packs}, samples={samples} must be >= 1", "packs")
    check_release_envelope(rows, slots if bundle.value.startswith(("layer", "embedding")) else None)
    if rows % 16 or not MIN_ROWS <= rows <= MAX_ROWS:
        raise BundleUnsupported(
            f"rows={rows}: release scope is rows % 16 == 0 and {MIN_ROWS} <= rows <= {MAX_ROWS}",
            "rows",
        )
    if rows % packs:
        raise BundleUnsupported(f"rows={rows} is not a multiple of packs={packs}", "packs")
    uses_attention = bundle in (Bundle.LAYER_FWD, Bundle.LAYER_BWD)
    uses_list = uses_attention or bundle.value.startswith("embedding")
    if uses_list:
        if slots is None or slots % SLOT_GRANULE or not SLOT_GRANULE <= slots <= MAX_SLOTS:
            raise BundleUnsupported(
                f"slots={slots}: list capacity must be a multiple of {SLOT_GRANULE} in [{SLOT_GRANULE}, {MAX_SLOTS}]",
                "slots",
            )
    elif slots is not None:
        raise BundleUnsupported(f"{bundle.value} takes no list capacity (slots={slots})", "slots")
    if attention_terms is None:
        attention_terms = 1 if precision is PrecisionClass.DEFAULT else ATTN_TERMS_DEFAULT
    if precision is PrecisionClass.HIGH_PRECISION and attention_terms != ATTN_TERMS_DEFAULT:
        raise BundleUnsupported(
            f"attention_terms={attention_terms}: only {ATTN_TERMS_DEFAULT} is implemented ({ATTN_TERMS_RESERVED} reserved)",
            "attention_terms",
        )
    if precision is PrecisionClass.DEFAULT and attention_terms != 1:
        raise BundleUnsupported(
            "the default class has a one-term bf16 attention", "attention_terms"
        )
    gradient = spec.head_kind == "gradient"
    if bundle is Bundle.HEAD_FWD and want_saved and not gradient:
        raise BundleUnsupported("want_saved (the dEdh seed) needs a gradient head", "head_kind")
    if bundle in (Bundle.EMBEDDING_BWD, Bundle.LAYER_BWD):
        want_saved = False  # the backward consumes saved state; it has none of its own to write

    facts: dict[str, int | None] = {
        "rows": rows,
        "packs": packs,
        "samples": samples,
        "slots": slots,
        "pack_rows": rows // packs,
    }
    notes: list[str] = []

    chain = [i for i in BUNDLE_INTERNALS[bundle] if not internal_spec_optional(i)]
    # attention internals of the other class are not part of this plan
    chain = [i for i in chain if not _other_class(i, precision)]
    stage_ids = chain
    stages = tuple(_stage(i, arch, facts, bundle) for i in stage_ids)
    if require_native:
        bad = [s for s in stages if s.impl != "native"]
        if bad:
            raise BundleUnsupported(bad[0].reason or "no native kernel", "native")
    shape_reason = spec.shape_table_reason()
    if shape_reason is not None:
        if require_native:
            raise BundleUnsupported(
                f"outside the kernel shape table: {shape_reason}", "shape_table"
            )
        stages = tuple(
            StagePlan(s.internal, "reference", f"outside the kernel shape table: {shape_reason}")
            for s in stages
        )
    return Plan(
        bundle=bundle,
        arch=arch,
        precision=precision,
        spec=spec,
        max_rows=rows,
        max_packs=packs,
        max_samples=samples,
        slots=slots,
        want_saved=bool(want_saved),
        attention_terms=attention_terms,
        save_mode=save,
        stages=stages,
        notes=tuple(notes),
    )


def internal_spec_optional(internal: Internal) -> bool:
    """Internals that are only ever a fast-path ALTERNATIVE to the chain (never a chain member)."""
    return internal in (
        Internal.FUSED_EMBEDDING_EMBED_FWD,
        Internal.FUSED_EMBEDDING_EMBED_BWD,
        Internal.POSTLAYER_MID,
    )


def _other_class(internal: Internal, precision: PrecisionClass) -> bool:
    name = internal.value
    if name.startswith("attn_"):
        # the high-precision attention internals carry the class suffix, the default ones none
        high = name.endswith("_" + PrecisionClass.HIGH_PRECISION.value)
        return high != (precision is PrecisionClass.HIGH_PRECISION)
    return False


# --------------------------------------------------------------------------------------------------------------------
# geometry dict
# --------------------------------------------------------------------------------------------------------------------

GEOM_BASE_KEYS = (
    "nbr_disp",  # (P, N, C, 3) fp32 image displacement per list slot
    "nbr_dist",  # (P, N, C) fp32
    "nbr_col",  # (P, N, C) int32 column of each slot (dead slots P*N)
    "amask",  # (P, N) bool atom mask
    "head_mask",  # per-sample dataset head-group mask
    "tile_rowptr",  # dense-group tile CSR (row pointers)
    "tile_cols",  # dense-group tile CSR (column tiles)
)


def validate_geom(geom: Mapping[str, torch.Tensor]) -> None:
    """Check the geometry dict carries every key of the contract (names only; layouts are pinned by the gates)."""
    need = GEOM_BASE_KEYS
    missing = [k for k in need if k not in geom]
    if missing:
        raise KeyError(f"geometry dict is missing {missing}")


# --------------------------------------------------------------------------------------------------------------------
# typed I/O (destination passing: every output tensor is allocated by the caller / the plan's arena)
# --------------------------------------------------------------------------------------------------------------------

Tensor = torch.Tensor
Geom = dict[str, Tensor]


@dataclass(frozen=True)
class EmbeddingFwdInputs:
    """Plain batch tensors. P packs of N atoms, S_max samples. fp32 geometry; ids int."""

    pos: Tensor  # (P, N, 3)
    cell: Tensor  # (S, 3, 3)
    pbc: Tensor  # (S, 3) bool
    atomic_numbers: Tensor  # (P, N)
    sample_id: Tensor  # (P, N) int, -1 = padding, raw (non-monotone) ids allowed
    dataset_id: Tensor  # (S,)
    charge: Tensor  # (S,)
    spin: Tensor  # (S,)
    # MD glue fold (optional, ChiModel's MD binding): the geometry glue kernel gathers ``pos`` from the caller's own positions
    # ``src_pos`` (T, 3) fp32 through ``src_map`` (P * N,) int32 (packed row -> caller row, -1 = padding) -- writing ``pos`` too -- instead
    # of a host-side scatter + copy; ``ovf_acc`` (>= overflow words,) int32 receives the overflow bits OR-ed in the same launch
    src_pos: Tensor | None = None
    src_map: Tensor | None = None
    # MD cell fold: ``cell_geometry`` reads the caller's cell ``src_cell`` (B, 9) fp32 (B <= S) and writes it, regularised as the wrapper
    # did per call (``src_cell_mode`` 1 = copy, 2 = fill + cell * mask by ``pbc``), into ``cell`` (rows < B), the static input
    src_cell: Tensor | None = None
    src_cell_mode: int = 0
    ovf_acc: Tensor | None = None


@dataclass(frozen=True)
class EmbeddingSaved:
    """Saved state of ``embedding_fwd`` for ``embedding_bwd`` (grad steps)."""

    occ: Tensor  # (P, N, 2, 128) fp32 occupancy moments (exact 0 on padding)
    h_pre: Tensor  # (M, 2 HD) fp32 readout hidden pre-activation
    p2_pre: Tensor  # (M, D) fp32 readout output pre-activation
    node_pre: Tensor  # (M, D) fp32 node_linear pre-activation


@dataclass(frozen=True)
class EmbeddingFwdOutputs:
    x0: Tensor  # (M, D) fp32 residual stream
    xn0: Tensor  # (M, D) default bf16 / high_precision fp32: norm of x0 (the first layer's input norm)
    geom: Geom
    overflow: Tensor  # int32 (overflow_mask_words(S),): per-sample slot-capacity overflow bitmask, read after replay
    saved: EmbeddingSaved | None = None  # when want_saved
    lattice: bool = True  # the lattice-sum path flag


@dataclass(frozen=True)
class EmbeddingBwdInputs:
    dx0: Tensor  # (M, D) fp32
    d_nbr_disp_acc: (
        Tensor  # (P, N, C, 3) fp32: summed layer geometry cotangents (+= the moments' own)
    )
    saved: EmbeddingSaved
    geom: Geom
    # position cotangent of consumers that read ``pos`` directly rather than through the image list (the dense head
    # group's layers: `layer_bwd`'s `dpos_acc`); added to `dpos` and, as `pos (x) dpos_acc`, to the virial. None = 0.
    dpos_acc: Tensor | None = None  # (P, N, 3) fp32
    # the forward's residual stream x0 (M, D): read by the FUSED_EMBEDDING backward (``fused.bwd_run`` refuses ``None``)
    x0: Tensor | None = None
    cell: Tensor | None = (
        None  # (S, 3, 3) fp32: read by the small fast path (strain chain rule) and the FUSED_EMBEDDING row
    )
    # the cotangent of layer 0's input-norm OUTPUT ``xn0`` (layer 0's ``dxn``). Set ONLY for the fused FUSED_EMBEDDING backward, which folds
    # layer 0's input-norm backward in: then ``dx0`` is the residual-branch cotangent alone (``dx_res``), NOT the total.
    # Every other route takes the TOTAL ``dx0`` (the pipeline's ``norm0_bwd`` stage already applied the norm backward).
    dxn0: Tensor | None = None  # (M, D) fp32
    # the forward's int32 atom mask (P, N) written by the geometry glue kernel: the FUSED_EMBEDDING backward reads it directly instead of casting ``geom["amask"]``
    am32: Tensor | None = None


@dataclass(frozen=True)
class EmbeddingBwdOutputs:
    dpos: Tensor  # (P, N, 3) fp32
    virial: Tensor  # (S, 3, 3) fp32: per-sample strain cotangent by sample_id (padding ids dropped)
    # owned-row call (plan option ``n_cols``): the cotangent the lists put on the LOCAL COLUMNS (``-`` the column sum, (n_cols, 3) fp32); the caller's
    # total position cotangent is ``dpos`` on the owned rows plus this on all columns
    dpos_col: Tensor | None = None
    # the release step's finish folded into the FUSED_EMBEDDING backward (the pipeline passes its own buffers): ``forces = -dpos`` (P, N, 3) and the Voigt
    # ``stress = virial / |det cell|`` (S, 6), 0 for a singular cell; None = the FUSED_EMBEDDING bundle writes them to arena scratch (standalone use)
    forces: Tensor | None = None
    stress: Tensor | None = None


@dataclass(frozen=True)
class LayerSaved:
    """One layer's saved state. ``mode == FULL``: every field; ``RECOMPUTE``: only ``x`` (the layer input)."""

    mode: SaveMode
    x: Tensor | None = None  # (M, D) fp32 layer input (recompute)
    x_out: Tensor | None = (
        None  # (M, D) fp32 layer output: a REFERENCE to the caller's ``x_out`` (must stay intact to the bwd)
    )
    x1: Tensor | None = None  # (M, D) fp32
    y_attn: Tensor | None = None  # (M, D) fp32
    y_mlp: Tensor | None = None  # (M, D) fp32
    qkv: Tensor | None = None  # (M, W) default bf16 / high_precision fp32
    qk: Tensor | None = None  # (M, 2 * hq * DH) fp32
    o32: Tensor | None = None
    lse: Tensor | None = None
    gu: Tensor | None = None  # (M, 2I) default bf16 / high_precision fp32
    kvg: Tensor | None = (
        None  # (NC, 2 H DH + HL 64) default bf16 / high_precision fp32: the exchanged key side (graph parallelism; None when square)
    )
    gen: int | None = (
        None  # the producing session's forward generation (``LayerSession``): its backward refuses state a later forward overwrote
    )


@dataclass(frozen=True)
class LayerPending:
    """The residual stream between two layers, UNRESOLVED: ``x_next = x1 + rms(y_mlp) g_ff`` is formed by the NEXT layer's
    fused qkv_norm prologue (P2), which also writes ``x_next`` and the input norm. ``x1`` / ``y_mlp`` are the producing layer's
    saved-set (or scratch) tensors: they stay intact until the next layer's first stage has run."""

    x1: Tensor  # (M, D) fp32
    y_mlp: Tensor  # (M, D) fp32


@dataclass(frozen=True)
class LayerFwdInputs:
    layer_idx: int
    x: Tensor  # (M, D) fp32: the layer input; with ``prev`` it is the DESTINATION the layer's fused prologue writes
    geom: Geom
    save_slot: LayerSaved | None = (
        None  # destination of the saved state (None = the shared scratch set / no save)
    )
    prev: LayerPending | None = (
        None  # the previous layer's pending residual (None: ``x`` is given, normed by PRO 1)
    )


@dataclass(frozen=True)
class LayerFwdOutputs:
    """``x_out`` / ``xn_next`` (the final rows stage: ``x_out = x1 + rms(y_mlp) g_ff`` and the NEXT norm, default bf16 / high_precision fp32, the
    last layer's final-norm input fp32) are written only when given (the last layer, a standalone layer); otherwise the next
    layer's prologue forms them. ``x_next``: the buffer that will hold ``x_out`` (recorded as the saved set's ``x_out`` reference)."""

    x_out: Tensor | None = None
    xn_next: Tensor | None = None
    saved: LayerSaved | None = None
    x_next: Tensor | None = None


@dataclass(frozen=True)
class LayerBwdInputs:
    layer_idx: int
    dx_out: Tensor  # (M, D) fp32
    dn: Tensor  # (M, D) fp32 cotangent of the folded next-norm output
    saved: LayerSaved  # FULL set, or RECOMPUTE (the bundle re-runs the layer forward into scratch)
    geom: Geom
    d_nbr_disp_acc: Tensor  # (P, N, C, 3) fp32 accumulator, += across layers (beta = 1)
    dpos_acc: Tensor  # (P, N, 3) fp32 accumulator, +=
    # read-only INPUT accumulators of an accumulating backward when the output buffers above hold no live data yet (the step's first
    # backward layer reads a never-written zero buffer: no memset of the outputs); ``None``: the outputs are their own accumulators
    d_nbr_disp_acc_in: Tensor | None = None
    dpos_acc_in: Tensor | None = None
    # ``dn`` is the previous backward layer's DEFERRED ``dxn`` (``LayerBwdOutputs.defer_dxn``): this layer's mlp_down_backward sums the split-K
    # partials that layer left in the plan's ``b.dxn_ws`` (and reads ``dn`` only for the rows written directly)
    dn_deferred: bool = False


@dataclass(frozen=True)
class LayerBwdOutputs:
    dx: Tensor  # (M, D) fp32
    dxn: Tensor  # (M, D) fp32
    # leave ``dxn``'s split-K partials in ``b.dxn_ws`` for the next backward layer (``LayerBwdInputs.dn_deferred``) instead of
    # reducing them into ``dxn`` (needs ``"attention_qkv_backward" in plan.defer``); never for the last backward layer (layer 0: its ``dxn`` feeds
    # the embedding backward)
    defer_dxn: bool = False


@dataclass(frozen=True)
class HeadFwdInputs:
    x_last: Tensor  # (M, D) fp32
    sample_id: Tensor  # (P, N) int
    atomic_numbers: Tensor  # (P, N)
    dataset_id: Tensor  # (S,)


@dataclass(frozen=True)
class HeadFwdOutputs:
    energy: Tensor  # (S, K) fp64 (extensive sum + element references)
    forces: Tensor | None = None  # direct: (1, M, K, 3)
    stress: Tensor | None = None  # direct with stress: (K, S, 6)
    d_energy_d_h: Tensor | None = (
        None  # gradient + want_saved: (M, D) fp32, the layer_bwd seed (the fused UNIT seed)
    )
