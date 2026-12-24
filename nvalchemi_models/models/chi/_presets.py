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

"""Presets: the one user-facing selector of a release file (the checkpoint / preset contract).

A preset = ONE group of training datasets the model cannot tell apart at inference (same head slot, embedding row, element references
and normalisers), frozen in the file's ``config["presets"]`` at packaging (``release_format``). Front ends take ``preset=`` and never
re-derive the grouping:

* :func:`resolve_preset` -- a preset name OR any member dataset name of a base preset (case-insensitive; a replacing LoRA preset is selected by its own name only) -> :class:`Preset`; ``None`` on a file with presets
  is REFUSED with the preset list (there is no default preset); an unknown name raises with the list.
* :func:`check_system` -- the call-time refusals: a non-default charge / spin on a ``charge_spin: false`` preset; a molecule on a
  ``periodic`` preset is allowed with a one-time out-of-domain warning. Periodic input on a ``molecule`` preset (liquids run on the OMol
  head) is the runtime's to serve or refuse: the periodic dense route serves it under ``dense_periodic: image_sum`` and refuses it with
  its own typed message (``dense_periodic_plain``) where the route does not cover it; the preset adds no blanket rule.
* A preset whose variant carries a LoRA adapter is EXCLUSIVE (contract step 4a): its adapters are folded into the weights at load
  (``ChiModel`` folds them into a serving copy when the preset is selected), and that copy serves only that variant's presets
  (:func:`check_loaded_variant`); the other presets need the file loaded again (no live swap).

* An auto-routed preset serves each structure with
  the +U head when it holds one of Co, Cr, Fe, Mn, Mo, Ni, V, W AND O or F (the training split's rule, carried in the file's ``route``),
  and with the plain ``omat-pbe`` / ``salex-pbe`` head otherwise (:func:`route_dataset_ids`). The plain presets never route (trained
  WITHOUT the +U samples). The routing is the preset's NAME: there is no knob forcing one head; the expert ``dataset_id`` /
  ``default_dataset`` override selects any head for every structure.

A file without presets (format 1) keeps the expert knobs (``dataset_id`` / ``default_dataset`` / tasks); ``preset=`` on it is an error.
"""

from __future__ import annotations

import hashlib
import logging
import re
import warnings
from dataclasses import dataclass

# The release checkpoint format (``format_version`` 2): ONE safetensors file per model holding the base model, every fine-tune
# variant's head slot / dataset / embedding rows (stacked into the base tensors) and the LoRA variants' adapters (namespaced
# ``variants.<name>.``), plus the config (embedded in the file's metadata and mirrored to ``config.json``).
#
# The contract:
#
# * ``config["format_version"]``: 2, required.
# * ``config["variants"]``: ``{name: {"lora": {"rank", "alpha", "targets"} | None, "slot", "datasets", "embedding_group", "sha256",
#   "trained", "eval"}}``. ``lora`` None = a head-only variant (no tensors of its own beyond its rows). ``slot`` names a head slot
#   (:func:`slot_names`), ``datasets`` are ``dataset_list`` entries the variant adds, ``embedding_group`` its embedding group (or None).
#   Optional ``owns_slot`` (default true): a variant owns its slot (the slot's rows are the variant's, not the base's). A LoRA variant
#   may instead RIDE a base slot (``owns_slot: false``): its datasets are appended to that slot,
#   it owns only its (slot, dataset) cells, its embedding row (if its group is its own) and its adapters, and K is unchanged.
#   A LoRA variant with ``owns_slot: false`` and ``datasets: []`` is a REPLACING variant (:func:`variant_replaces`; no new key): the
#   adapter was trained on datasets a base slot already serves (a whole-layer adapter on the OMol datasets), so it adds no rows,
#   no dataset and no embedding group, only its adapters (``variants.<name>.``); its presets re-serve base datasets with the adapter folded.
#   Every preset of a LoRA variant is EXCLUSIVE: the adapters are folded into the weights at load time
#   (``ChiModel.select_preset``), so the served copy serves only that variant's presets.
# * ``config["presets"]``: ``{name: {"slot", "datasets", "embedding_group", "domain", "charge_spin", "theory", "dispersion", "variant"}}``:
#   one preset per distinct physical target; every dataset belongs to exactly one BASE preset (variant None, or a non-replacing
#   variant's preset); a preset of a REPLACING variant may re-serve datasets of its slot that a base preset already serves (it lists at
#   least one, all owned by the variant's slot, each also in a base preset; it does not count in the one-preset-per-dataset rule). A
#   dataset name resolves only to its base preset; a replacing preset is selected by its own name only. ``dispersion`` is ``"none"``
#   in this release (the field stays for D3 / D4 later); ``variant`` None = a base preset.
# * ``config["iso_atom_refs"]`` (optional): isolated-atom reference energies, ``{"tables": {name: {"source": str, "energies": {Z: {charge:
#   eV}}}}, "datasets": {dataset: table name}}`` (:func:`check_iso_atom_refs`). Keyed by DATASET (presets sharing a slot differ in their
#   DFT settings); every member of a preset maps to the same table or none; an absent ``(Z, charge)`` is a missing entry; spin is not a
#   key (the free atom's ground state). Inference answers a lone non-periodic atom of a mapped dataset from it (``nvalchemi_models.models.chi._iso_atoms``).
# * Identity: ``model_name`` (``"chi"``), ``model_version`` (``"0"``) and ``model_id``
#   (``chi-0-<size>-<direct|cons>``) in the config AND the metadata; ``model_type`` ``"chi"`` (:data:`RELEASE_MODEL_TYPE`; a loader
#   refuses anything else); no ``architectures``.
# * the per-slot statistics live in the TENSORS only (the config does not duplicate them): a checkpoint stores each
#   slot's ``energy_element_references.dataset_element_references`` and ``{energy,forces,stress}_normalizer.dataset_stats`` as the list
#   of its dataset NAMES (what registers the cells and decides slot ownership); the reader refills the values from the
#   file's own ``refs_table`` / ``mean_table`` / ``rmsd_table`` before anything is built (:func:`fill_slot_values`), so every reader
#   sees the numbers the model serves.
# * safetensors ``__metadata__``: ``format_version``, ``config`` (the JSON), the identity fields, ``sha256.base`` and ``sha256.variant.<name>`` over canonical
#   byte streams (:func:`group_hashes`). The base hash covers every non-adapter tensor restricted to the BASE slots / datasets /
#   embedding groups, so "the base is unchanged" stays checkable after variants grow the stacked tensors.
#
# The growth rules (which tensors carry a slot axis, a (slot, dataset) pair of axes, an embedding-group axis) are those the training
# side applies when it adds a slot; this module only reads them. Stdlib + torch + safetensors.


FORMAT_VERSION = 2
VARIANT_PREFIX = "variants."
CONFIG_KEYS = ("format_version", "variants", "presets", "iso_atom_refs")
VARIANT_FIELDS = ("lora", "slot", "datasets", "embedding_group", "sha256", "trained", "eval")
LORA_FIELDS = ("rank", "alpha", "targets")
PRESET_FIELDS = (
    "slot",
    "datasets",
    "embedding_group",
    "domain",
    "charge_spin",
    "theory",
    "dispersion",
    "variant",
)
DOMAINS = ("molecule", "periodic")
DISPERSIONS = ("none",)  # this release; d3:* / d4rev come back later (the field stays)
RELEASE_MODEL_TYPE = "chi"
IDENTITY_FIELDS = ("model_name", "model_version", "model_id")
MODEL_KINDS = {
    "cons": "gradient",
    "direct": "direct",
}  # the model_id kind -> the stacked head's force kind
_MODEL_ID = re.compile(r"^([a-z][a-z0-9]*)-([0-9]+)-([0-9]+(?:\.[0-9]+)?[kmb])-(cons|direct)$")

# the growth rules: which stacked tensors carry which axis (named here, read only)
_SLOT_STACK = ("gate_W", "up_W", "down_W", "down_b")  # dim 0 = slot
_SLOT_VECTORS = ("coefficients",)  # (K,)
_SLOT_DATASET_TABLES = ("mean_table", "rmsd_table", "refs_table")  # (K, D, ...)
_EMBEDDING = "dataset_embedding.weight"  # (G, hidden), rows = sorted embedding-group names

# the per-slot statistic fields whose VALUES the file keeps in tensors only: (slot field, per-dataset key, tensor stem)
_SLOT_VALUE_FIELDS = (
    (
        "energy_element_references",
        "dataset_element_references",
        "energy_transform.element_references.",
    ),
    ("energy_normalizer", "dataset_stats", "energy_transform.normalizer."),
    ("forces_normalizer", "dataset_stats", "forces_transform.normalizer."),
    ("stress_normalizer", "dataset_stats", "stress_transform.normalizer."),
)


class ReleaseFormatError(ValueError):
    """A release checkpoint or config that breaks the format contract (the message names the field and the rule)."""


# ------------------------------------------------------------------------------------------------ the config side


def check_model_type(value) -> None:
    """Refuse a ``model_type`` other than :data:`RELEASE_MODEL_TYPE` (absent = fine: a constructor call)."""
    if value is not None and value != RELEASE_MODEL_TYPE:
        raise ReleaseFormatError(f"model_type {value!r}: this reader loads {RELEASE_MODEL_TYPE!r}")


def model_identity(model_id: str) -> dict[str, str]:
    """``{model_name, model_version, model_id}`` of a release id ``<name>-<version>-<size>-<cons|direct>`` (``chi-0-50m-cons``)."""
    m = _MODEL_ID.match(str(model_id))
    if not m:
        raise ReleaseFormatError(
            f"model_id {model_id!r}: expected <name>-<version>-<size>-<cons|direct>, e.g. chi-0-50m-cons (lower case)"
        )
    return {"model_name": m.group(1), "model_version": m.group(2), "model_id": str(model_id)}


def _check_identity(cfg: dict) -> None:
    """A format-2 config: the three identity fields consistent (``model_id`` parses to the other two) and the kind matching the heads."""
    missing = [f for f in IDENTITY_FIELDS if not cfg.get(f)]
    if missing:
        raise ReleaseFormatError(
            f"format_version {FORMAT_VERSION}: identity fields missing {missing}"
        )
    ident = model_identity(cfg["model_id"])
    if (str(cfg["model_name"]), str(cfg["model_version"])) != (
        ident["model_name"],
        ident["model_version"],
    ):
        raise ReleaseFormatError(
            f"model_name / model_version {cfg['model_name']!r} / {cfg['model_version']!r} disagree with model_id {cfg['model_id']!r}"
        )
    kinds = {str((spec or {}).get("kind", "")) for spec in (cfg.get("heads") or {}).values()}
    want = MODEL_KINDS[cfg["model_id"].rsplit("-", 1)[-1]]
    if kinds and not any(want in k for k in kinds):
        raise ReleaseFormatError(
            f"model_id {cfg['model_id']!r} names {want} heads but the heads are {sorted(kinds)}"
        )


def format_version(cfg: dict) -> int:
    """The config's ``format_version``: :data:`FORMAT_VERSION`, else a :class:`ReleaseFormatError` (another format is refused)."""
    v = cfg.get("format_version")
    if v != FORMAT_VERSION:
        raise ReleaseFormatError(f"format_version {v!r}: this reader loads {FORMAT_VERSION}")
    return FORMAT_VERSION


def slot_names(cfg: dict) -> list[str]:
    """The head slots of the stacked head, in slot order: each slot's ``energy_task`` without ``_energy`` (``pbe``,
    ``omega_b97m_v``, ...). The stacked kinds carry ``slots``; a config with no stacked head has none."""
    out: list[str] = []
    for spec in (cfg.get("heads") or {}).values():
        for s in (spec or {}).get("slots") or []:
            task = str(s.get("energy_task", ""))
            out.append(task.removesuffix("_energy"))
    return out


def dataset_names(cfg: dict) -> list[str]:
    """The dataset namespace: ``sorted(unique(dataset_list))`` (the id of a dataset; adding one can shift later ids)."""
    return sorted({str(d) for d in cfg.get("dataset_list") or []})


def group_names(cfg: dict) -> list[str]:
    """Sorted embedding-group names (a dataset without a group is its own group): the rows of ``dataset_embedding``."""
    groups = cfg.get("dataset_embedding_groups") or {}
    return sorted({str(groups.get(d, d)) for d in dataset_names(cfg)})


def variant_owns_slot(spec: dict) -> bool:
    """A variant owns its slot (head-only variants, LoRA + new slot) unless it rides a base slot (``owns_slot: false``)."""
    return bool(spec.get("owns_slot", True))


def variant_replaces(spec: dict) -> bool:
    """A REPLACING LoRA variant: an adapter on datasets a base slot already serves (``lora`` set, ``owns_slot`` false, no datasets)."""
    return spec.get("lora") is not None and not variant_owns_slot(spec) and not spec.get("datasets")


def preset_replaces(cfg: dict, preset_spec: dict) -> bool:
    """Whether a preset table entry belongs to a replacing variant (such a preset is selected by its own name only)."""
    v = preset_spec.get("variant")
    return v is not None and variant_replaces((cfg.get("variants") or {}).get(v) or {})


def preset_variant(cfg: dict, name: str) -> str | None:
    """The variant behind preset ``name`` (a preset name, else a member dataset of a BASE preset; case-insensitive; None = a base
    preset). An exact preset name wins; a dataset name never resolves to a replacing preset. Unknown names raise; the front ends
    (``nvalchemi_models.models.chi._presets.resolve_preset``) give the full message."""
    presets = cfg.get("presets") or {}
    key = str(name).lower()
    for pname, spec in presets.items():
        if pname.lower() == key:
            return spec.get("variant")
    for spec in presets.values():
        if not preset_replaces(cfg, spec) and key in {
            str(d).lower() for d in spec.get("datasets") or []
        }:
            return spec.get("variant")
    raise ReleaseFormatError(f"unknown preset {name!r}; presets: {sorted(presets)}")


def lora_variants(cfg: dict) -> list[str]:
    """The variants carrying a LoRA adapter (their presets are exclusive: folded at load)."""
    return sorted(n for n, v in (cfg.get("variants") or {}).items() if v.get("lora") is not None)


def _slot_of_datasets(cfg: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    names = slot_names(cfg)
    k = 0
    for spec in (cfg.get("heads") or {}).values():
        for s in (spec or {}).get("slots") or []:
            for d in s.get("datasets") or []:
                out[str(d)] = names[k]
            k += 1
    return out


def validate_release_config(cfg: dict) -> int:
    """Check ``cfg`` against the contract; returns its format version."""
    v = format_version(cfg)
    check_model_type(cfg.get("model_type"))
    if any(cfg.get(f) for f in IDENTITY_FIELDS):
        _check_identity(cfg)
    slots, datasets, groups = slot_names(cfg), set(dataset_names(cfg)), set(group_names(cfg))
    owner = _slot_of_datasets(cfg)
    variants = cfg.get("variants") or {}
    if not isinstance(variants, dict):
        raise ReleaseFormatError("variants: a {name: spec} mapping")
    for name, spec in variants.items():
        missing = [f for f in VARIANT_FIELDS if f not in spec]
        if missing:
            raise ReleaseFormatError(f"variant {name!r}: missing {missing}")
        lora = spec["lora"]
        if lora is not None and [f for f in LORA_FIELDS if f not in lora]:
            raise ReleaseFormatError(
                f"variant {name!r}: lora needs {list(LORA_FIELDS)} (or null for a head-only variant)"
            )
        if spec["slot"] not in slots:
            raise ReleaseFormatError(
                f"variant {name!r}: slot {spec['slot']!r} is not a head slot {slots}"
            )
        bad = [d for d in spec["datasets"] if d not in datasets]
        if bad:
            raise ReleaseFormatError(f"variant {name!r}: datasets {bad} are not in dataset_list")
        wrong = [d for d in spec["datasets"] if owner.get(d) != spec["slot"]]
        if wrong:
            raise ReleaseFormatError(
                f"variant {name!r}: datasets {wrong} are not owned by its slot {spec['slot']!r}"
            )
        if spec["embedding_group"] is not None and spec["embedding_group"] not in groups:
            raise ReleaseFormatError(
                f"variant {name!r}: embedding_group {spec['embedding_group']!r} is not a group"
            )
        if not isinstance(spec.get("owns_slot", True), bool):
            raise ReleaseFormatError(f"variant {name!r}: owns_slot must be true or false")
        if not variant_owns_slot(spec) and lora is None:
            raise ReleaseFormatError(
                f"variant {name!r}: only a LoRA variant may ride a base slot (owns_slot false); a head-only variant owns its slot"
            )
    taken = [s["slot"] for s in variants.values() if variant_owns_slot(s)]
    if len(taken) != len(set(taken)):
        raise ReleaseFormatError(f"variants share a slot: {taken}")
    for name, spec in variants.items():
        if not variant_owns_slot(spec) and spec["slot"] in taken:
            raise ReleaseFormatError(
                f"variant {name!r} rides slot {spec['slot']!r}, which another variant owns: a riding variant rides a BASE slot"
            )
    presets = cfg.get("presets") or {}
    if not isinstance(presets, dict) or not presets:
        raise ReleaseFormatError(
            f"format_version {FORMAT_VERSION}: presets must be a non-empty {{name: spec}} mapping"
        )
    seen: dict[str, str] = {}
    replacing: dict[str, dict] = {}
    for name, spec in presets.items():
        missing = [f for f in PRESET_FIELDS if f not in spec]
        if missing:
            raise ReleaseFormatError(f"preset {name!r}: missing {missing}")
        if spec["slot"] not in slots:
            raise ReleaseFormatError(
                f"preset {name!r}: slot {spec['slot']!r} is not a head slot {slots}"
            )
        if spec["domain"] not in DOMAINS:
            raise ReleaseFormatError(f"preset {name!r}: domain {spec['domain']!r} not in {DOMAINS}")
        if spec["dispersion"] not in DISPERSIONS:
            raise ReleaseFormatError(
                f"preset {name!r}: dispersion {spec['dispersion']!r} is not available in this release"
            )
        if spec["variant"] is not None and spec["variant"] not in variants:
            raise ReleaseFormatError(
                f"preset {name!r}: variant {spec['variant']!r} is not in variants"
            )
        if spec["variant"] is not None and variants[spec["variant"]]["slot"] != spec["slot"]:
            raise ReleaseFormatError(f"preset {name!r}: its slot is not its variant's")
        rep = preset_replaces(cfg, spec)
        if rep:
            replacing[name] = spec
            if not spec["datasets"]:
                raise ReleaseFormatError(
                    f"preset {name!r}: a replacing variant's preset needs at least one dataset"
                )
        for d in spec["datasets"]:
            if d not in datasets:
                raise ReleaseFormatError(f"preset {name!r}: dataset {d!r} is not in dataset_list")
            if owner.get(d) != spec["slot"]:
                raise ReleaseFormatError(
                    f"preset {name!r}: dataset {d!r} belongs to slot {owner.get(d)!r}"
                )
            if rep:
                continue  # checked below against the base presets
            if d in seen:
                raise ReleaseFormatError(f"dataset {d!r} is in presets {seen[d]!r} and {name!r}")
            seen[d] = name
    for name, spec in replacing.items():
        unserved = [d for d in spec["datasets"] if d not in seen]
        if unserved:
            raise ReleaseFormatError(
                f"preset {name!r}: a replacing preset re-serves datasets a base preset serves; {unserved} are in no base preset"
            )
    orphans = sorted(datasets - set(seen))
    if orphans:
        raise ReleaseFormatError(f"datasets in no preset: {orphans}")
    clash = sorted(set(presets) & (datasets - {d for d, p in seen.items() if p == d}))
    if clash:
        raise ReleaseFormatError(f"preset names {clash} are datasets of another preset")
    for name, spec in presets.items():
        _validate_route(name, spec, presets, seen)
    if cfg.get("iso_atom_refs") is not None:
        check_iso_atom_refs(cfg["iso_atom_refs"], dataset_names(cfg), presets)
    return v


ISO_MAX_Z = 118


def check_iso_atom_refs(
    refs, datasets, presets: dict | None = None
) -> dict[str, dict[tuple[int, int], float]]:
    """Validate an ``iso_atom_refs`` mapping (the module docs) against ``datasets`` (the ``dataset_list`` names) and, when given, the
    presets (every member of a preset maps to the same table or none). Returns ``{dataset: {(Z, charge): eV}}`` for the mapped datasets."""
    import math

    if not isinstance(refs, dict) or set(refs) != {"tables", "datasets"}:
        raise ReleaseFormatError('iso_atom_refs: a {"tables": {...}, "datasets": {...}} mapping')
    tables, dmap = refs["tables"], refs["datasets"]
    if not isinstance(tables, dict) or not tables or not isinstance(dmap, dict):
        raise ReleaseFormatError(
            "iso_atom_refs: tables must be a non-empty {name: table} mapping, datasets a {dataset: table} mapping"
        )
    parsed: dict[str, dict[tuple[int, int], float]] = {}
    for name, tab in tables.items():
        if (
            not isinstance(tab, dict)
            or set(tab) != {"source", "energies"}
            or not isinstance(tab["source"], str)
        ):
            raise ReleaseFormatError(
                f'iso_atom_refs table {name!r}: {{"source": str, "energies": {{Z: {{charge: eV}}}}}}'
            )
        rows: dict[tuple[int, int], float] = {}
        for z, by_q in (tab["energies"] or {}).items():
            try:
                zi = int(z)
            except (TypeError, ValueError):
                zi = -1
            if (
                str(zi) != str(z).strip()
                or not 1 <= zi <= ISO_MAX_Z
                or not isinstance(by_q, dict)
                or not by_q
            ):
                raise ReleaseFormatError(
                    f"iso_atom_refs table {name!r}: element key {z!r} is not an atomic number 1..{ISO_MAX_Z}"
                )
            for q, e in by_q.items():
                try:
                    qi = int(q)
                except (TypeError, ValueError):
                    qi = None
                if qi is None or str(qi) != str(q).strip():
                    raise ReleaseFormatError(
                        f"iso_atom_refs table {name!r}: Z={zi} charge key {q!r} is not an integer"
                    )
                if (
                    isinstance(e, bool)
                    or not isinstance(e, (int, float))
                    or not math.isfinite(float(e))
                ):
                    raise ReleaseFormatError(
                        f"iso_atom_refs table {name!r}: Z={zi} charge {qi}: {e!r} is not a finite energy"
                    )
                rows[(zi, qi)] = float(e)
        if not rows:
            raise ReleaseFormatError(f"iso_atom_refs table {name!r}: no entries")
        parsed[name] = rows
    known = set(datasets)
    bad = sorted(d for d in dmap if d not in known)
    if bad:
        raise ReleaseFormatError(f"iso_atom_refs: datasets {bad} are not in dataset_list")
    unknown = sorted({t for t in dmap.values() if t not in tables})
    if unknown:
        raise ReleaseFormatError(f"iso_atom_refs: tables {unknown} are mapped but not defined")
    for pname, spec in (presets or {}).items():
        got = {dmap.get(d) for d in spec.get("datasets", ())}
        if len(got) > 1:
            raise ReleaseFormatError(
                f"iso_atom_refs: preset {pname!r} members map to different tables {sorted(map(str, got))}: one table or none per preset"
            )
    return {d: parsed[t] for d, t in dmap.items()}


ROUTE_FIELDS = ("plus_u", "plain", "u_metals", "anions")


def _validate_route(name: str, spec: dict, presets: dict, seen: dict[str, str]) -> None:
    """An auto-routed preset (``route``: ``omat-pbe-u`` serves +U structures with the +U head and the rest with the plain head):
    ``plus_u`` is one of the preset's own datasets, ``plain`` a dataset of a BASE preset (variant None), ``u_metals`` / ``anions``
    lists of atomic numbers (a structure is +U iff it holds a U metal AND an anion: the rule of the training split, carried as data)."""
    route = spec.get("route")
    if route is None:
        return
    missing = [f for f in ROUTE_FIELDS if f not in route]
    if missing:
        raise ReleaseFormatError(f"preset {name!r}: route missing {missing}")
    if route["plus_u"] not in spec["datasets"]:
        raise ReleaseFormatError(
            f"preset {name!r}: route.plus_u {route['plus_u']!r} is not one of its datasets"
        )
    owner = seen.get(route["plain"])
    if route["plain"] in spec["datasets"]:
        raise ReleaseFormatError(
            f"preset {name!r}: route.plain {route['plain']!r} is one of its own datasets, not a plain head"
        )
    if owner is None or presets[owner].get("variant") is not None:
        raise ReleaseFormatError(
            f"preset {name!r}: route.plain {route['plain']!r} must be a dataset of a base preset"
        )
    for k in ("u_metals", "anions"):
        if not route[k] or not all(
            isinstance(z, int) and not isinstance(z, bool) and 1 <= z <= 118 for z in route[k]
        ):
            raise ReleaseFormatError(
                f"preset {name!r}: route.{k} must be a non-empty list of atomic numbers"
            )


# ------------------------------------------------------------------------------------------------ the tensor side


def split_variant_tensors(state: dict) -> tuple[dict, dict[str, dict]]:
    """``(base_state, {variant: {key without the prefix: tensor}})``: the adapters are not part of the model's state dict."""
    base, var = {}, {}
    for k, t in state.items():
        if k.startswith(VARIANT_PREFIX):
            name, _, rest = k[len(VARIANT_PREFIX) :].partition(".")
            var.setdefault(name, {})[rest] = t
        else:
            base[k] = t
    return base, var


def _feed(h, key: str, t) -> None:
    import torch

    t = t.detach().contiguous().cpu()
    h.update(
        key.encode() + b"\0" + str(t.dtype).encode() + b"\0" + str(tuple(t.shape)).encode() + b"\0"
    )
    h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")


def _rows(cfg: dict, variant: str | None) -> tuple[list[int], list[int], list[int]]:
    """(slot ids, dataset ids, embedding-group ids) of the base (``variant`` None) or of one variant. A variant's slot id is the slot
    its (slot, dataset) cells sit in; whether it also owns that slot's rows is :func:`variant_owns_slot`."""
    variants = cfg.get("variants") or {}
    slots, datasets, groups = slot_names(cfg), dataset_names(cfg), group_names(cfg)
    if variant is None:
        vs = {v["slot"] for v in variants.values() if variant_owns_slot(v)}
        vd = {d for v in variants.values() for d in v["datasets"]}
        vg = _variant_groups(cfg)
        return (
            [i for i, s in enumerate(slots) if s not in vs],
            [i for i, d in enumerate(datasets) if d not in vd],
            [i for i, g in enumerate(groups) if g not in vg],
        )
    v = variants[variant]
    own = v["embedding_group"] if v["embedding_group"] in _variant_groups(cfg) else None
    return (
        [slots.index(v["slot"])],
        [datasets.index(d) for d in v["datasets"]],
        [groups.index(own)] if own else [],
    )


def _variant_groups(cfg: dict) -> set[str]:
    """The embedding groups the variants ADD: every member dataset belongs to a variant. A variant that reuses a base group
    (the +U slot shares the OMat row) owns no embedding row: that row stays in the base hash."""
    groups = cfg.get("dataset_embedding_groups") or {}
    vd = {d for v in (cfg.get("variants") or {}).values() for d in v["datasets"]}
    members: dict[str, set[str]] = {}
    for d in dataset_names(cfg):
        members.setdefault(str(groups.get(d, d)), set()).add(d)
    return {g for g, ds in members.items() if ds <= vd}


def group_hashes(state: dict, cfg: dict) -> dict[str, str]:
    """``{"sha256.base": ..., "sha256.variant.<name>": ...}`` over canonical streams (tensor name order; name, dtype, shape, raw
    bytes). Base: every non-adapter tensor restricted to the base slots / datasets / embedding groups. Variant: its adapter tensors
    whole plus its slot rows (if it owns its slot), its (slot, dataset) cells and its embedding row."""
    import torch

    base, adapters = split_variant_tensors(state)

    def restrict(key: str, t, slots: list[int], ds: list[int], grs: list[int]):
        leaf = key.rsplit(".", 1)[-1]
        if leaf in _SLOT_STACK or leaf in _SLOT_VECTORS:
            return t[torch.tensor(slots, dtype=torch.long)] if t.ndim else t
        if leaf in _SLOT_DATASET_TABLES:
            return t[torch.tensor(slots, dtype=torch.long)][:, torch.tensor(ds, dtype=torch.long)]
        if key.endswith(_EMBEDDING):
            return t[torch.tensor(grs, dtype=torch.long)]
        return t

    out = {}
    s0, d0, g0 = _rows(cfg, None)
    h = hashlib.sha256()
    for k in sorted(base):
        _feed(h, k, restrict(k, base[k], s0, d0, g0))
    out["sha256.base"] = h.hexdigest()
    for name in sorted(cfg.get("variants") or {}):
        s1, d1, g1 = _rows(cfg, name)
        h = hashlib.sha256()
        owns = variant_owns_slot(cfg["variants"][name])
        for k in sorted(base):
            leaf = k.rsplit(".", 1)[-1]
            if (leaf in _SLOT_STACK or leaf in _SLOT_VECTORS) and not owns:
                continue  # a riding variant: the slot's rows are the base's (sha256.base)
            if (
                leaf in _SLOT_STACK
                or leaf in _SLOT_VECTORS
                or leaf in _SLOT_DATASET_TABLES
                or k.endswith(_EMBEDDING)
            ):
                if k.endswith(_EMBEDDING) and not g1:
                    continue
                _feed(h, k, restrict(k, base[k], s1, d1, g1))
        for k in sorted(adapters.get(name, {})):
            _feed(h, VARIANT_PREFIX + name + "." + k, adapters[name][k])
        out[f"sha256.variant.{name}"] = h.hexdigest()
    return out


def _stacked_slots(cfg: dict):
    """``(stack name, slot index in its stack, slot spec)`` of every stacked head slot."""
    for stack, spec in (cfg.get("heads") or {}).items():
        for k, slot in enumerate((spec or {}).get("slots") or []):
            yield stack, k, slot


def strip_slot_values(cfg: dict) -> dict:
    """``cfg`` with each slot's element-reference vectors and normaliser (mean, std) replaced by the list of their dataset names
    (the tensors are the one source of the numbers). Idempotent; the input is not modified."""
    import copy

    out = {**cfg, "heads": copy.deepcopy(cfg.get("heads") or {})}
    for _stack, _k, slot in _stacked_slots(out):
        for field, sub, _stem in _SLOT_VALUE_FIELDS:
            spec = slot.get(field)
            if isinstance(spec, dict) and isinstance(spec.get(sub), dict):
                spec[sub] = [str(d) for d in spec[sub]]
    return out


def fill_slot_values(cfg: dict, state: dict) -> dict:
    """``cfg`` with every names-only per-slot statistic (:func:`strip_slot_values`) refilled from ``state``'s tables: the element
    references from ``refs_table[slot, dataset]``, the normaliser (mean, std) from ``mean_table`` / ``rmsd_table`` (the sigma floor
    is already in ``rmsd_table``). A spec that carries values is left as it is. The input is not modified."""
    import copy

    names = sorted({str(d) for d in cfg.get("dataset_list") or []})
    out = None
    for stack, k, slot in _stacked_slots(cfg):
        for field, sub, stem in _SLOT_VALUE_FIELDS:
            spec = slot.get(field)
            if not (isinstance(spec, dict) and isinstance(spec.get(sub), list)):
                continue
            if out is None:
                out = {**cfg, "heads": copy.deepcopy(cfg["heads"])}
            prefix = f"heads.{stack}.{stem}"
            keys = (
                ("refs_table",)
                if sub == "dataset_element_references"
                else ("mean_table", "rmsd_table")
            )
            missing = [prefix + t for t in keys if prefix + t not in state]
            if missing:
                raise ReleaseFormatError(
                    f"slot {k} of {stack!r}: {field} lists its datasets but the file has no {missing}"
                )
            vals = {}
            for d in spec[sub]:
                if str(d) not in names:
                    raise ReleaseFormatError(
                        f"slot {k} of {stack!r}: {field} names {d!r}, not in dataset_list"
                    )
                i = names.index(str(d))
                if sub == "dataset_element_references":
                    vals[str(d)] = state[prefix + "refs_table"][k, i].double().tolist()
                else:
                    vals[str(d)] = {
                        "mean": float(state[prefix + "mean_table"][k, i]),
                        "std": float(state[prefix + "rmsd_table"][k, i]),
                    }
            out["heads"][stack]["slots"][k][field][sub] = vals
    return cfg if out is None else out


__all__ = [
    "check_iso_atom_refs",
    "check_loaded_variant",
    "check_model_type",
    "check_system",
    "dataset_names",
    "fill_slot_values",
    "FORMAT_VERSION",
    "group_hashes",
    "group_names",
    "IDENTITY_FIELDS",
    "is_plus_u",
    "lora_variants",
    "model_identity",
    "Preset",
    "preset_names",
    "preset_replaces",
    "preset_variant",
    "PresetError",
    "presets_of",
    "RELEASE_MODEL_TYPE",
    "require_named_dataset",
    "ReleaseFormatError",
    "resolve_preset",
    "route_dataset_ids",
    "slot_names",
    "split_variant_tensors",
    "strip_slot_values",
    "validate_release_config",
    "variant_owns_slot",
    "VARIANT_PREFIX",
    "variant_replaces",
]

_LOG = logging.getLogger(__name__)
_WARNED: set[str] = set()


class PresetError(ValueError):
    """A preset that cannot be selected or does not admit the system (the message names the reason and the available presets)."""


@dataclass(frozen=True)
class Preset:
    name: str
    slot: str
    datasets: tuple[str, ...]
    dataset: str  # the representative member (members are identical by construction): the dataset id the model runs as
    dataset_id: int  # in the model's namespace, sorted(dataset_list)
    embedding_group: str | None
    domain: str  # molecule | periodic
    charge_spin: bool
    theory: str
    dispersion: str
    variant: str | None
    energy_task: str
    forces_task: str
    stress_task: str | None
    # an auto-routed preset: per structure, +U -> ``dataset_id`` (the +U head), else ``plain_dataset_id`` (the plain head of
    # the base preset)
    plain_dataset: str | None = None
    plain_dataset_id: int | None = None
    u_metals: frozenset = frozenset()
    anions: frozenset = frozenset()
    exclusive: bool = (
        False  # a LoRA variant's preset: served only by a model loaded for that variant
    )


def _cfg(obj) -> dict:
    if isinstance(obj, dict):
        return obj
    to_dict = getattr(obj, "to_dict", None)
    return to_dict() if callable(to_dict) else dict(vars(obj))


def presets_of(config) -> dict[str, dict]:
    """The presets table of a config (dict or ChiSettings); empty for a format-1 export."""
    return dict(_cfg(config).get("presets") or {})


def preset_names(config) -> list[str]:
    return sorted(presets_of(config))


def _listing(table: dict) -> str:
    return ", ".join(f"{n} ({t.get('theory') or t.get('slot')})" for n, t in sorted(table.items()))


def _slot_tasks(cfg: dict, slot: str) -> tuple[str, str, str | None]:
    for spec in (cfg.get("heads") or {}).values():
        for s in (spec or {}).get("slots") or []:
            if str(s.get("energy_task", "")).removesuffix("_energy") == slot:
                return s["energy_task"], s.get("forces_task"), s.get("stress_task")
    raise PresetError(f"preset slot {slot!r} is not a head slot of this model")


def require_named_dataset(dataset_names) -> None:
    """A file without presets (format 1) serving more than one dataset has no default: a structure that names no dataset would
    run as ``dataset_names[0]`` (another dataset's embedding row, normaliser and element references). Raises :class:`PresetError`
    naming the datasets; a single-dataset file passes."""
    names = list(dataset_names)
    if len(names) > 1:
        raise PresetError(
            f"this checkpoint has no presets and serves {len(names)} datasets ({', '.join(names)}): name the dataset of every "
            "structure (the per-system dataset_index, in sorted(dataset_list) order)"
        )


def resolve_preset(config, name: str | None) -> Preset:
    """The :class:`Preset` called ``name`` (a preset name or any member dataset name, case-insensitive)."""
    cfg = _cfg(config)
    table = presets_of(cfg)
    if not table:
        raise PresetError(
            "this checkpoint has no presets (format 1 export): select the dataset with dataset_id / default_dataset instead"
        )
    if name is None:
        raise PresetError(
            f"preset is required (there is no default preset). Available presets: {_listing(table)}"
        )
    key = str(name).strip().lower()
    hit = next((n for n in table if n.lower() == key), None)
    if hit is None:
        # a dataset name resolves to its BASE preset only: a replacing LoRA preset is selected by its own name
        hit = next(
            (
                n
                for n, t in table.items()
                if not preset_replaces(cfg, t)
                and key in {d.lower() for d in t.get("datasets") or []}
            ),
            None,
        )
    if hit is None:
        raise PresetError(f"unknown preset {name!r}. Available presets: {_listing(table)}")
    t = table[hit]
    if t.get("dispersion", "none") not in ("none", None):
        raise PresetError(
            f"preset {hit!r}: dispersion {t['dispersion']!r} is not available in this release"
        )
    variant = t.get("variant")
    exclusive = (
        variant is not None and (cfg.get("variants") or {}).get(variant, {}).get("lora") is not None
    )
    names = sorted({str(d) for d in cfg.get("dataset_list") or []})
    route = t.get("route")
    rep = str(route["plus_u"]) if route else str(t["datasets"][0])
    e, f, s = _slot_tasks(cfg, t["slot"])
    return Preset(name=hit, slot=t["slot"], datasets=tuple(t["datasets"]), dataset=rep, dataset_id=names.index(rep),
                  embedding_group=t.get("embedding_group"), domain=t["domain"], charge_spin=bool(t.get("charge_spin")),
                  theory=t.get("theory", ""), dispersion=t.get("dispersion", "none"), variant=variant, energy_task=e,
                  forces_task=f, stress_task=s, plain_dataset=None if route is None else str(route["plain"]),
                  plain_dataset_id=None if route is None else names.index(str(route["plain"])),
                  u_metals=frozenset(route["u_metals"]) if route else frozenset(),
                  anions=frozenset(route["anions"]) if route else frozenset(), exclusive=exclusive)  # fmt: skip


def _variant_presets(cfg: dict, variant: str) -> list[str]:
    return sorted(n for n, t in presets_of(cfg).items() if t.get("variant") == variant)


def check_loaded_variant(
    config, loaded_variant: str | None, preset: Preset | None, *, dataset: str | None = None
) -> None:
    """Refuse a preset (or an expert dataset) the loaded model does not serve. ``loaded_variant``: the LoRA variant folded into the
    model at load (``model.release_variant``; None = the base weights). A LoRA preset needs a model loaded for it; a model loaded for a
    LoRA variant serves only that variant's presets / datasets."""
    cfg = _cfg(config)
    need = preset.variant if preset is not None and preset.exclusive else None
    if preset is not None and need == loaded_variant:
        return
    if preset is None:
        if loaded_variant is None:
            return
        own = {
            str(d)
            for d in ((cfg.get("variants") or {}).get(loaded_variant) or {}).get("datasets") or []
        }
        own |= {
            str(d)
            for n in _variant_presets(cfg, loaded_variant)
            for d in presets_of(cfg)[n].get("datasets") or []
        }
        if dataset is not None and str(dataset) in own:
            return
        raise PresetError(
            f"this model was loaded for the exclusive preset(s) {_variant_presets(cfg, loaded_variant)} (LoRA variant "
            f"{loaded_variant!r} folded into the weights); dataset {dataset!r} is not one of them: load the file again without it"
        )
    if loaded_variant is None:
        raise PresetError(
            f"preset {preset.name!r} is the LoRA variant {need!r}: its adapters are folded into the weights at load; load the file "
            f"with preset={preset.name!r} (ChiModel.from_checkpoint(preset=) / select_preset)"
        )
    raise PresetError(
        f"this model was loaded for the exclusive preset(s) {_variant_presets(cfg, loaded_variant)} (LoRA variant "
        f"{loaded_variant!r}); load the file again (preset={preset.name!r}) for preset {preset.name!r}"
    )


def check_system(preset: Preset, *, periodic: bool, charge: float = 0.0, spin: float = 1.0) -> None:
    """Refuse a system the preset does not admit (charge / spin); warn once for a molecule on a periodic preset. ``spin`` is the
    multiplicity. Periodic input on a molecule preset is admitted here: the runtime's periodic dense route decides (see the module docs)."""
    if not preset.charge_spin and (float(charge) != 0.0 or float(spin) != 1.0):
        raise PresetError(
            f"preset {preset.name!r} takes no charge / spin (trained on neutral singlets): got charge {charge}, spin multiplicity {spin}"
        )
    if not periodic and preset.domain == "periodic" and preset.name not in _WARNED:
        _WARNED.add(preset.name)
        warnings.warn(
            f"preset {preset.name!r} is a periodic preset: a molecule is outside its training domain",
            stacklevel=2,
        )


def is_plus_u(preset: Preset, atomic_numbers) -> bool:
    """The training split's rule for ONE structure (carried in the file): it holds a U metal AND an anion."""
    zs = {int(z) for z in atomic_numbers}
    return bool(zs & preset.u_metals) and bool(zs & preset.anions)


def route_dataset_ids(preset: Preset, atomic_numbers, batch_idx, n_systems: int) -> list[int]:
    """Per structure of a batch (host lists / tensors), the dataset id that serves it: the preset's own id, or for an auto-routed
    preset the +U head's id when :func:`is_plus_u` and the plain head's otherwise."""
    if preset.plain_dataset_id is None:
        return [preset.dataset_id] * n_systems
    zs: list[set[int]] = [set() for _ in range(n_systems)]
    for z, b in zip(list(atomic_numbers), list(batch_idx), strict=True):
        zs[int(b)].add(int(z))
    return [
        preset.dataset_id
        if (s & preset.u_metals and s & preset.anions)
        else preset.plain_dataset_id
        for s in zs
    ]
