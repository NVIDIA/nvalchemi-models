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

"""Single input adapter from flat/numeric batch (``TensorBatch``) to the dense
packed ``ChiBatch`` layout Chi's transformer and stacked loss path consume.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from nvalchemi_models.models.chi._inputs.batch import ChiBatch
from nvalchemi_models.models.chi._inputs.tensor_batch import TensorBatch

__all__ = [
    "pack_batch",
    "scatter_packed_nodes",
]

_REQUIRED_BATCH_TENSORS: tuple[str, ...] = (
    "positions",
    "atomic_numbers",
)
_DEFAULT_TARGET_FIELDS: tuple[str, ...] = ("energy", "forces", "stress")
# Dispatch canonical fields by name so all-1-atom batches (num_nodes ==
# num_graphs) can't misroute through the shape heuristic below.
_NODE_LEVEL_TARGET_FIELDS: frozenset[str] = frozenset({"forces", "teacher_forces"})
_GRAPH_LEVEL_TARGET_FIELDS: frozenset[str] = frozenset(
    {"energy", "stress", "teacher_energy", "teacher_stress"}
)


_SPIN_OVERRIDE_LOGGED = False


class SpinZeroWarning(UserWarning):
    """A sample reached the model with spin 0."""


# Datasets already warned about, per warning scope (a model config's id, or "global"): ONE warning per dataset per model.
_SPIN_ZERO_WARNED: dict[object, set[str]] = {}


def warn_spin_zero(
    spin: torch.Tensor,
    dataset_id: torch.Tensor,
    *,
    num_real_samples: int,
    dataset_id_to_name: Mapping[int, str] | None = None,
    scope: object = "global",
    where: str = "pack",
) -> None:
    """Warn ONCE per dataset (per ``scope``) when real samples carry spin 0.

    The spin field is the MULTIPLICITY (1 = singlet / closed shell); 0 hits the spin embedding's unknown-spin sentinel, so the
    result is not what the model was trained for. Callers run this where spin is already resolved at pack / plan time (one
    ``any()`` per call there), never per MD step. A dataset with ``data.spin_override`` is fed the multiplicity before this
    check, so it stays silent."""
    real = spin.reshape(-1)[:num_real_samples]
    zero = real == 0
    if not bool(zero.any()):
        return
    warned = _SPIN_ZERO_WARNED.setdefault(scope, set())
    ds = dataset_id.reshape(-1)[:num_real_samples]
    for d in torch.unique(ds[zero]).tolist():
        name = (dataset_id_to_name or {}).get(int(d), f"dataset_id {int(d)}")
        if name in warned:
            continue
        warned.add(name)
        in_ds = ds == d
        frac = float(zero[in_ds].float().mean())
        warnings.warn(
            f"chi ({where}): {frac:.0%} of the samples of {name!r} in this batch have spin = 0. The spin field is the "
            "spin MULTIPLICITY (1 = singlet / closed shell); 0 is the embedding's unknown-spin sentinel, so these results are not "
            "what the model was trained for. Fix: pass spin = 1 for closed-shell systems (the true multiplicity otherwise); for "
            "training data stored with spin 0, set data.spin_override for that dataset.",
            SpinZeroWarning,
            stacklevel=3,
        )


def pack_batch(
    batch: TensorBatch,
    *,
    max_atoms_per_pack: int,
    fixed_num_packs: int | None = None,
    max_num_samples: int | None = None,
    pad_value: float = 0.0,
    target_field_map: Mapping[str, str] | None = None,
    target_routing: Mapping[str, Mapping[int, str]] | None = None,
    dataset_id_to_name: Mapping[int, str] | None = None,
    eval_group_id_to_name: Mapping[int, str] | None = None,
    fmax_filter: Mapping[int, float] | None = None,
    spin_override: Mapping[int, float] | None = None,
    spin_warn_scope: object | None = "global",
    target_source_prefix: str = "",
) -> ChiBatch:
    """Pack a batch into Chi's canonical private batch.

    ``fmax_filter`` (dataset id -> max free-atom |F| in eV/A) drops samples above their
    dataset's threshold BEFORE bin-packing: their atoms are never placed, their
    per-sample targets are NaN'd, and they are counted in
    ``meta["num_samples_dropped_fmax"]`` (train collate only; see
    ``nvalchemi_models.models.chi._inputs.adapters.adapt_chi_input``).

    ``target_field_map`` maps Chi task names to physical label fields.
    """

    if max_atoms_per_pack <= 0:
        raise ValueError(
            f"max_atoms_per_pack must be a positive integer; got {max_atoms_per_pack}."
        )
    if fixed_num_packs is not None and fixed_num_packs <= 0:
        raise ValueError(
            f"fixed_num_packs must be a positive integer when provided; got {fixed_num_packs}."
        )
    if max_num_samples is not None and max_num_samples <= 0:
        raise ValueError(
            f"max_num_samples must be a positive integer when provided; got {max_num_samples}."
        )

    positions, atomic_numbers, batch_ptr, batch_idx, natoms = _preflight_batch(batch)
    _reject_string_fields(batch)

    num_real_samples = int(batch.num_graphs)
    if max_num_samples is not None and num_real_samples > max_num_samples:
        raise ValueError(
            f"Batch has {num_real_samples} samples, but max_num_samples="
            f"{max_num_samples}. Increase the sampler/collation limit; "
            "samples are not dropped."
        )
    num_samples = max_num_samples or num_real_samples

    natoms_list = [int(count.item()) for count in natoms]
    for sample_idx, n_atoms in enumerate(natoms_list):
        if n_atoms > max_atoms_per_pack:
            raise ValueError(
                f"Graph {sample_idx} has {n_atoms} atoms, which exceeds "
                f"max_atoms_per_pack={max_atoms_per_pack}. Increase "
                "max_atoms_per_pack or filter large samples before packing."
            )

    # Force-max filter: excluded from bin-packing altogether (no pack capacity spent).
    fmax_dropped = (
        _fmax_filtered_samples(batch, batch_idx, num_real_samples, fmax_filter)
        if fmax_filter
        else []
    )
    fmax_dropped_set = set(fmax_dropped)
    kept_for_packing = [i for i in range(num_real_samples) if i not in fmax_dropped_set]
    local_packs = _first_fit_decreasing_binpack(
        [natoms_list[i] for i in kept_for_packing], max_atoms_per_pack
    )
    packs = [[kept_for_packing[j] for j in pack] for pack in local_packs]
    overflow_dropped: list[int] = []
    if fixed_num_packs is not None:
        if len(packs) > fixed_num_packs:
            # Fail-soft: drop overflow packs rather than abort. Dropped samples
            # leave the loss (atoms never placed, per-sample targets NaN'd below).
            overflow_packs = packs[fixed_num_packs:]
            overflow_dropped = sorted({idx for pack in overflow_packs for idx in pack})
            logging.warning(
                "Packing overflow: FFD produced %d packs but fixed_num_packs=%d; "
                "dropping %d packs (%d samples). Lower data.packing.max_atoms_per_rank "
                "or raise fixed_num_packs (= training.batch.micro_batch_size) to avoid.",
                len(packs),
                fixed_num_packs,
                len(packs) - fixed_num_packs,
                len(overflow_dropped),
            )
            packs = packs[:fixed_num_packs]
        packs = packs + [[] for _ in range(fixed_num_packs - len(packs))]
    # Every dropped sample (either reason) is masked / NaN'd below; the two counts stay
    # separate for logging (overflow is a capacity problem, fmax a data filter).
    dropped_sample_indices: list[int] = sorted(fmax_dropped_set | set(overflow_dropped))
    num_samples_dropped = len(overflow_dropped)
    num_samples_dropped_fmax = len(fmax_dropped)

    num_packs = len(packs)
    num_nodes = int(positions.shape[0])
    device = positions.device

    packed_atomic_numbers = atomic_numbers.new_zeros((num_packs, max_atoms_per_pack))
    pos = positions.new_full((num_packs, max_atoms_per_pack, 3), pad_value)
    atom_mask = torch.zeros((num_packs, max_atoms_per_pack), dtype=torch.bool, device=device)
    sample_id = torch.full((num_packs, max_atoms_per_pack), -1, dtype=torch.long, device=device)
    packed_to_flat_index = torch.full(
        (num_packs, max_atoms_per_pack), -1, dtype=torch.long, device=device
    )
    flat_to_packed_index = torch.full((num_nodes,), -1, dtype=torch.long, device=device)
    batch_index = (
        torch.arange(num_packs, dtype=torch.long, device=device)
        .unsqueeze(1)
        .expand(num_packs, max_atoms_per_pack)
        .clone()
    )
    fixed = torch.zeros((num_packs, max_atoms_per_pack), dtype=torch.bool, device=device)
    sample_mask = torch.zeros((num_samples,), dtype=torch.bool, device=device)
    sample_mask[:num_real_samples] = True
    if dropped_sample_indices:
        sample_mask[torch.tensor(dropped_sample_indices, device=device, dtype=torch.long)] = False
    natoms_out = natoms.new_zeros((num_samples,))
    natoms_out[:num_real_samples] = natoms

    packed_node_fields = _pack_optional_node_fields(
        batch,
        num_packs=num_packs,
        max_atoms_per_pack=max_atoms_per_pack,
        pad_value=pad_value,
    )

    for pack_idx, pack in enumerate(packs):
        offset = 0
        for sample_idx in pack:
            n_atoms = natoms_list[sample_idx]
            node_start = int(batch_ptr[sample_idx].item())
            node_stop = node_start + n_atoms
            pack_slice = slice(offset, offset + n_atoms)
            flat_slice = slice(node_start, node_stop)

            sample_id[pack_idx, pack_slice] = sample_idx
            atom_mask[pack_idx, pack_slice] = True

            flat_indices = torch.arange(node_start, node_stop, dtype=torch.long, device=device)
            packed_offsets = torch.arange(offset, offset + n_atoms, dtype=torch.long, device=device)
            packed_to_flat_index[pack_idx, pack_slice] = flat_indices
            flat_to_packed_index[flat_slice] = pack_idx * max_atoms_per_pack + packed_offsets

            packed_atomic_numbers[pack_idx, pack_slice] = atomic_numbers[flat_slice]
            pos[pack_idx, pack_slice] = positions[flat_slice]
            for name, packed_value in packed_node_fields.items():
                packed_value[pack_idx, pack_slice] = batch[name][flat_slice]
            if "fixed" in packed_node_fields:
                fixed[pack_idx, pack_slice] = packed_node_fields["fixed"][pack_idx, pack_slice].to(
                    torch.bool
                )

            offset += n_atoms

    cell = _graph_field_or_default(
        batch,
        "cell",
        num_real_samples=num_real_samples,
        num_samples=num_samples,
        device=device,
        dtype=positions.dtype,
    )
    pbc = _graph_field_or_default(
        batch,
        "pbc",
        num_real_samples=num_real_samples,
        num_samples=num_samples,
        device=device,
        dtype=torch.bool,
    )
    charge = _graph_field_or_default(
        batch,
        "charge",
        num_real_samples=num_real_samples,
        num_samples=num_samples,
        device=device,
        dtype=positions.dtype,
    )
    spin = _graph_field_or_default(
        batch,
        "spin",
        num_real_samples=num_real_samples,
        num_samples=num_samples,
        device=device,
        dtype=positions.dtype,
    )
    dataset_id = _graph_field_or_default(
        batch,
        "dataset_id",
        num_real_samples=num_real_samples,
        num_samples=num_samples,
        device=device,
        dtype=torch.long,
    )
    if spin_override:
        # data.spin_override: stores that wrote spin 0 for closed-shell records are fed the multiplicity (train and val collate alike)
        spin = spin.clone()
        for ds_id, val in spin_override.items():
            spin = torch.where(dataset_id == int(ds_id), torch.full_like(spin, float(val)), spin)
        global _SPIN_OVERRIDE_LOGGED
        if not _SPIN_OVERRIDE_LOGGED:
            _SPIN_OVERRIDE_LOGGED = True
            real = spin[:num_real_samples]
            fed = {float(v): int((real == v).sum()) for v in torch.unique(real)}
            src = (
                {
                    float(v): int((batch["spin"].reshape(-1) == v).sum())
                    for v in torch.unique(batch["spin"])
                }
                if "spin" in batch
                else "absent"
            )
            # print: dataloader workers have no logging handlers
            print(
                f"[chi] spin_override active {dict(spin_override)}: spin fed to the model in this batch (value: count) {fed}; store spin {src}",
                flush=True,
            )
    if spin_warn_scope is not None:  # None: the caller checks the finished pack itself (ChiModel)
        warn_spin_zero(
            spin,
            dataset_id,
            num_real_samples=num_real_samples,
            dataset_id_to_name=dataset_id_to_name,
            scope=spin_warn_scope,
        )
    # Reporting-only per-sample eval-group id (distinct from dataset_id); only
    # resolves meta["eval_group"], never an ChiBatch field. Zeros if unstamped.
    eval_group_id = None
    sample_uid = (
        _graph_field_or_default(
            batch,
            "sample_uid",
            num_real_samples=num_real_samples,
            num_samples=num_samples,
            device=device,
            dtype=torch.long,
        )
        if "sample_uid" in batch
        else None
    )
    if eval_group_id_to_name is not None:
        eval_group_id = _graph_field_or_default(
            batch,
            "eval_group_id",
            num_real_samples=num_real_samples,
            num_samples=num_samples,
            device=device,
            dtype=torch.long,
        )

    if target_routing:
        # Route each sample's physical energy/forces to its dataset's LoT task;
        # non-matching tasks are NaN (masked by the head).
        targets = _build_routed_targets(
            batch,
            target_routing=target_routing,
            source_prefix=target_source_prefix,
            dataset_id=dataset_id,
            sample_id=sample_id,
            num_real_samples=num_real_samples,
            num_samples=num_samples,
            num_packs=num_packs,
            max_atoms_per_pack=max_atoms_per_pack,
            packed_to_flat_index=packed_to_flat_index,
            atom_mask=atom_mask,
            pad_value=pad_value,
        )
    else:
        targets = _build_targets(
            batch,
            target_field_map=target_field_map,
            num_real_samples=num_real_samples,
            num_samples=num_samples,
            num_packs=num_packs,
            max_atoms_per_pack=max_atoms_per_pack,
            packed_to_flat_index=packed_to_flat_index,
            atom_mask=atom_mask,
            pad_value=pad_value,
        )

    if dropped_sample_indices:
        # NaN overflow samples' per-sample (system-level) targets so ``isfinite``
        # masks them; per-atom forces are already excluded via ``atom_mask``.
        dropped_idx = torch.tensor(dropped_sample_indices, device=device, dtype=torch.long)
        for value in targets.values():
            if value.is_floating_point() and value.ndim <= 2 and value.shape[0] == num_samples:
                value[dropped_idx] = float("nan")

    meta: dict[str, Any] = {
        "num_nodes": num_nodes,
        "max_atoms_per_pack": max_atoms_per_pack,
        "packed_to_flat_index": packed_to_flat_index,
        "flat_to_packed_index": flat_to_packed_index,
        "batch_idx": batch_idx,
        "num_samples_dropped": num_samples_dropped,
        "num_samples_dropped_fmax": num_samples_dropped_fmax,
    }
    # Host-side (natoms, dataset_id) of the REAL, kept samples, aligned. The routed head
    # sizes its per-slot row groups from these instead of reading the device counts back
    # (``StackedHeadGroup._routed_slot_row_counts``): the same numbers the device would
    # produce, known here for free. Dropped samples are excluded -- their atoms were never
    # placed, so their rows are padding.
    dropped_set = set(dropped_sample_indices)
    kept = [i for i in range(num_real_samples) if i not in dropped_set]
    dataset_id_real = dataset_id[:num_real_samples].tolist()
    meta["natoms_list"] = [natoms_list[i] for i in kept]
    meta["dataset_id_list"] = [int(dataset_id_real[i]) for i in kept]
    if dataset_id_to_name is not None:
        meta["dataset_name"] = [
            dataset_id_to_name.get(int(ds_id.item()), str(int(ds_id.item())))
            for ds_id in dataset_id[:num_real_samples]
        ]
    if sample_uid is not None:
        # Per-real-sample host identity, parallel to dataset_name (dropped samples included): the input of the shared
        # batch digest (trainers.shared.jsonl.batch_digest).
        meta["sid"] = [int(u) for u in sample_uid[:num_real_samples].tolist()]
    if eval_group_id is not None:
        # Per-real-sample "{dataset}_{split}" reporting label, parallel to
        # dataset_name (which stays the base dataset).
        meta["eval_group"] = [
            eval_group_id_to_name.get(int(g.item()), str(int(g.item())))
            for g in eval_group_id[:num_real_samples]
        ]

    return ChiBatch(
        atomic_numbers=packed_atomic_numbers.long(),
        pos=pos,
        atom_mask=atom_mask,
        sample_id=sample_id,
        fixed=fixed,
        atom_charge=_float_node(packed_node_fields.get("atom_charge"), positions.dtype),
        atom_spin=_atom_spin_with_override(
            _float_node(packed_node_fields.get("atom_spin"), positions.dtype),
            spin_override,
            dataset_id,
            sample_id,
        ),
        batch=batch_index,
        natoms=natoms_out.long(),
        sample_mask=sample_mask,
        cell=cell,
        pbc=pbc,
        charge=charge,
        spin=spin,
        dataset_id=dataset_id.long(),
        targets=targets,
        num_packs=num_packs,
        num_samples=num_samples,
        meta=meta,
    )


def scatter_packed_nodes(
    packed_values: torch.Tensor,
    packed_to_flat_index: torch.Tensor,
    *,
    atom_mask: torch.Tensor | None = None,
    num_nodes: int | None = None,
    fill_value: float | int | bool = 0,
) -> torch.Tensor:
    """Scatter packed node tensors back to flat atom order.

    ``packed_values`` leads with ``[num_packs, max_atoms_per_pack]``; trailing
    dims are preserved.
    """

    if packed_to_flat_index.ndim != 2:
        raise ValueError("packed_to_flat_index must have shape [num_packs, max_atoms_per_pack].")
    if packed_values.shape[:2] != packed_to_flat_index.shape:
        raise ValueError(
            "packed_values leading dimensions must match packed_to_flat_index; "
            f"got {tuple(packed_values.shape[:2])} and "
            f"{tuple(packed_to_flat_index.shape)}."
        )
    if packed_values.device != packed_to_flat_index.device:
        raise ValueError("packed_values and packed_to_flat_index must be on the same device.")
    if packed_to_flat_index.dtype != torch.long:
        raise ValueError("packed_to_flat_index must have dtype torch.long.")
    if atom_mask is not None:
        if atom_mask.shape != packed_to_flat_index.shape:
            raise ValueError("atom_mask shape must match packed_to_flat_index.")
        if atom_mask.dtype != torch.bool:
            raise ValueError("atom_mask must have dtype torch.bool.")
        if atom_mask.device != packed_values.device:
            raise ValueError("atom_mask must be on the same device as packed_values.")
        valid_mask = atom_mask
    else:
        valid_mask = packed_to_flat_index >= 0

    if num_nodes is None:
        if bool(valid_mask.any()):
            num_nodes = int(packed_to_flat_index[valid_mask].max().item()) + 1
        else:
            num_nodes = 0
    if num_nodes < 0:
        raise ValueError(f"num_nodes must be non-negative; got {num_nodes}.")

    out_shape = (num_nodes, *packed_values.shape[2:])
    if fill_value == 0:
        flat_values = packed_values.new_zeros(out_shape)
    else:
        flat_values = packed_values.new_full(out_shape, fill_value)

    flat_indices = packed_to_flat_index[valid_mask]
    flat_values[flat_indices] = packed_values[valid_mask]
    return flat_values


def _preflight_batch(
    batch: TensorBatch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(batch, TensorBatch):
        raise TypeError(f"pack_batch requires a TensorBatch; got {type(batch).__name__}.")

    missing = [name for name in _REQUIRED_BATCH_TENSORS if name not in batch]
    if missing:
        missing_list = ", ".join(missing)
        raise ValueError(f"Batch is missing required field(s) for Chi packing: {missing_list}.")

    positions = batch.positions
    atomic_numbers = batch.atomic_numbers
    batch_ptr = batch.batch_ptr
    batch_idx = batch.batch_idx
    natoms = batch.num_nodes_per_graph
    num_graphs = batch.num_graphs

    _require_tensor("positions", positions)
    _require_tensor("atomic_numbers", atomic_numbers)
    _require_tensor("batch_ptr", batch_ptr)
    _require_tensor("batch_idx", batch_idx)
    _require_tensor("num_nodes_per_graph", natoms)

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(
            f"Batch.positions must have shape [N, 3] for Chi packing; got {tuple(positions.shape)}."
        )
    if atomic_numbers.ndim != 1:
        raise ValueError(
            f"Batch.atomic_numbers must have shape [N] for Chi packing; got {tuple(atomic_numbers.shape)}."
        )
    if batch_idx.ndim != 1:
        raise ValueError(
            f"Batch.batch_idx must have shape [N] for Chi packing; got {tuple(batch_idx.shape)}."
        )
    if batch_ptr.ndim != 1 or batch_ptr.shape[0] != num_graphs + 1:
        raise ValueError(
            "Batch.batch_ptr must have shape [B + 1] for Chi packing; "
            f"got {tuple(batch_ptr.shape)} for B={num_graphs}."
        )
    if natoms.ndim != 1 or natoms.shape[0] != num_graphs:
        raise ValueError(
            "Batch.num_nodes_per_graph must have shape [B] for Chi packing; "
            f"got {tuple(natoms.shape)} for B={num_graphs}."
        )
    if positions.shape[0] != atomic_numbers.shape[0]:
        raise ValueError(
            "Batch.positions and Batch.atomic_numbers must describe the same "
            f"number of atoms; got {positions.shape[0]} and "
            f"{atomic_numbers.shape[0]}."
        )
    if batch_idx.shape[0] != positions.shape[0]:
        raise ValueError(
            "Batch.batch_idx must have one entry per atom; got "
            f"{batch_idx.shape[0]} entries for {positions.shape[0]} atoms."
        )

    expected_num_nodes = int(batch_ptr[-1].item()) if batch_ptr.numel() else 0
    if expected_num_nodes != positions.shape[0]:
        raise ValueError(
            "Batch.batch_ptr[-1] must equal the number of atoms for Chi "
            f"packing; got {expected_num_nodes} and {positions.shape[0]}."
        )
    if int(natoms.sum().item()) != positions.shape[0]:
        raise ValueError(
            "Batch.num_nodes_per_graph must sum to the number of atoms for "
            f"Chi packing; got {int(natoms.sum().item())} and "
            f"{positions.shape[0]}."
        )

    for name, value in (
        ("atomic_numbers", atomic_numbers),
        ("batch_ptr", batch_ptr),
        ("batch_idx", batch_idx),
        ("num_nodes_per_graph", natoms),
    ):
        if value.device != positions.device:
            raise ValueError(
                f"Batch.{name} must be on the same device as Batch.positions; "
                f"got {value.device} and {positions.device}."
            )

    return positions, atomic_numbers, batch_ptr, batch_idx, natoms


def _require_tensor(name: str, value: Any) -> None:
    if not isinstance(value, torch.Tensor):
        raise ValueError(
            f"Batch.{name} must be a torch.Tensor for Chi packing; got {type(value).__name__}."
        )


def _reject_string_fields(batch: TensorBatch) -> None:
    for name, value in batch:
        if isinstance(value, str):
            raise ValueError(
                f"Batch field {name!r} is a string. Chi expects numeric ids, such as an integer dataset_id."
            )
        if isinstance(value, Sequence) and not isinstance(value, (torch.Tensor, bytes, bytearray)):
            if any(isinstance(item, str) for item in value):
                raise ValueError(
                    f"Batch field {name!r} contains strings. Chi expects numeric ids, such as an integer dataset_id."
                )


# The per-atom columns of a batch the Chi batch keeps beyond positions / atomic numbers: only ``fixed`` is ever read
# downstream (the production reader emits positions, forces, atomic_numbers and fixed; velocities / masses of MD batches are
# read from the batch itself).
# ``atom_charge`` / ``atom_spin``: the optional per-atom charge / spin inputs (each atom's fragment total; ChiBatch)
_PACKED_NODE_FIELDS = frozenset({"fixed", "atom_charge", "atom_spin"})


def _atom_spin_with_override(
    atom_spin: torch.Tensor | None,
    spin_override: Mapping[int, float] | None,
    dataset_id: torch.Tensor,
    sample_id: torch.Tensor,
) -> torch.Tensor | None:
    """``data.spin_override`` applied to the per-atom spin input as to the per-sample spin (every atom of an overridden
    dataset's samples is fed the override value)."""
    if atom_spin is None or not spin_override:
        return atom_spin
    ds_atom = dataset_id[sample_id.clamp(min=0)]
    for ds_id, val in spin_override.items():
        atom_spin = torch.where(
            ds_atom == int(ds_id), torch.full_like(atom_spin, float(val)), atom_spin
        )
    return atom_spin


def _float_node(value: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    """A packed per-atom charge / spin input as (P, N) float (a trailing size-1 dim dropped); None stays None."""
    if value is None:
        return None
    if value.ndim == 3 and value.shape[-1] == 1:
        value = value[..., 0]
    return value.to(dtype)


def _pack_optional_node_fields(
    batch: TensorBatch,
    *,
    num_packs: int,
    max_atoms_per_pack: int,
    pad_value: float,
) -> dict[str, torch.Tensor]:
    packed: dict[str, torch.Tensor] = {}
    for name, value in batch:
        if not isinstance(value, torch.Tensor):
            continue
        if value.ndim == 0 or value.shape[0] != batch.num_nodes:
            continue
        if name not in _PACKED_NODE_FIELDS:
            continue
        packed[name] = _new_padded_node_tensor(
            value,
            num_packs=num_packs,
            max_atoms_per_pack=max_atoms_per_pack,
            pad_value=pad_value,
        )
    return packed


def _new_padded_node_tensor(
    value: torch.Tensor,
    *,
    num_packs: int,
    max_atoms_per_pack: int,
    pad_value: float,
) -> torch.Tensor:
    shape = (num_packs, max_atoms_per_pack, *value.shape[1:])
    if value.dtype == torch.bool:
        return torch.zeros(shape, dtype=value.dtype, device=value.device)
    if torch.is_floating_point(value):
        return value.new_full(shape, pad_value)
    return value.new_zeros(shape)


def _graph_field_or_default(
    batch: TensorBatch,
    name: str,
    *,
    num_real_samples: int,
    num_samples: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if name in batch:
        value = batch[name]
        _require_tensor(name, value)
        value = _normalize_graph_tensor(name, value, num_real_samples)
        if value.device != device:
            raise ValueError(
                f"Batch.{name} must be on the same device as Batch.positions; got {value.device} and {device}."
            )
        value = value.to(dtype=dtype)
        if num_samples == num_real_samples:
            return value
        out = _default_graph_tensor(name, num_samples, device=device, dtype=dtype)
        out[:num_real_samples] = value
        return out

    return _default_graph_tensor(name, num_samples, device=device, dtype=dtype)


def _normalize_graph_tensor(
    name: str,
    value: torch.Tensor,
    num_real_samples: int,
) -> torch.Tensor:
    if name == "cell":
        if value.shape == (num_real_samples, 1, 3, 3):
            value = value[:, 0]
        if value.shape != (num_real_samples, 3, 3):
            raise ValueError(f"Batch.cell must have shape [B, 3, 3]; got {tuple(value.shape)}.")
        return value
    if name == "pbc":
        if value.shape == (num_real_samples, 1, 3):
            value = value[:, 0]
        if value.shape != (num_real_samples, 3):
            raise ValueError(f"Batch.pbc must have shape [B, 3]; got {tuple(value.shape)}.")
        return value
    if name in {"charge", "spin", "dataset_id", "eval_group_id", "sample_uid"}:
        if value.shape == (num_real_samples, 1):
            value = value[:, 0]
        if value.shape != (num_real_samples,):
            raise ValueError(
                f"Batch.{name} must have shape [B] or [B, 1]; got {tuple(value.shape)}."
            )
        return value
    raise KeyError(name)


def _default_graph_tensor(
    name: str,
    num_samples: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if name == "cell":
        return torch.eye(3, dtype=dtype, device=device).expand(num_samples, 3, 3).clone()
    if name == "pbc":
        return torch.zeros((num_samples, 3), dtype=dtype, device=device)
    if name == "charge":
        return torch.zeros((num_samples,), dtype=dtype, device=device)
    if (
        name == "spin"
    ):  # the spin MULTIPLICITY: a batch without the field is closed shell (1), never the unknown sentinel 0
        return torch.ones((num_samples,), dtype=dtype, device=device)
    if name in {"dataset_id", "eval_group_id", "sample_uid"}:
        return torch.zeros((num_samples,), dtype=torch.long, device=device)
    raise KeyError(name)


_ENERGY_SOURCES = (
    "energy",
    "teacher_energy",
)  # teacher_energy: distillation labels


def _physical_energy(batch: TensorBatch, name: str = "energy") -> torch.Tensor:
    """Physical energy: fp64 bitcast back from an int64 ``energy_bits`` field when a batch carries one (a data path that casts
    float fields to fp32 keeps the fp64 label that way), else the ``energy`` field."""
    if f"{name}_bits" in batch:
        bits = batch[f"{name}_bits"]
        _require_tensor(f"{name}_bits", bits)
        return bits.contiguous().view(torch.float64).reshape(bits.shape)
    return batch[name]


def _build_routed_targets(
    batch: TensorBatch,
    *,
    target_routing: Mapping[str, Mapping[int, str]],
    source_prefix: str = "",
    dataset_id: torch.Tensor,
    sample_id: torch.Tensor,
    num_real_samples: int,
    num_samples: int,
    num_packs: int,
    max_atoms_per_pack: int,
    packed_to_flat_index: torch.Tensor,
    atom_mask: torch.Tensor,
    pad_value: float,
) -> dict[str, torch.Tensor]:
    """Route homogeneous physical energy/forces/stress to per-dataset LoT tasks.

    ``target_routing`` maps ``property -> {dataset_id: task_name}``; each sample
    feeds only its dataset's task, others NaN (dropped by the head's ``isfinite``
    mask) — how K>1 LoT slots get per-LoT targets from one physical column.
    """
    device = packed_to_flat_index.device
    targets: dict[str, torch.Tensor] = {}
    ds_real = dataset_id[:num_real_samples].to(torch.long)

    def _ids_for(task: str, routing: Mapping[int, str]) -> torch.Tensor:
        return torch.tensor(
            [int(i) for i, t in routing.items() if t == task], device=device, dtype=torch.long
        )

    # Per-sample (system-level) routing: energy + stress.
    for source in ("energy", "stress"):
        routing = target_routing.get(source)
        src = f"{source_prefix}{source}"
        if not routing:
            continue
        if src not in batch:
            if (
                source_prefix
            ):  # distillation: a signal the teacher did not label is a masked (NaN) target
                shape = (
                    (num_samples, 1) if source == "energy" else (num_samples, 6)
                )  # stress: Voigt
                dtype = torch.float64 if source == "energy" else torch.float32
                for task in sorted(set(routing.values())):
                    targets[str(task)] = torch.full(shape, float("nan"), dtype=dtype, device=device)
            continue
        raw = _physical_energy(batch, src) if src in _ENERGY_SOURCES else batch[src]
        value = _normalize_target_tensor(raw, source, num_real_samples)
        comp = value.shape[1:]
        for task in sorted(set(routing.values())):
            keep = torch.isin(ds_real, _ids_for(task, routing))
            keep = keep.view(num_real_samples, *([1] * len(comp)))
            out = value.new_full((num_samples, *comp), float("nan"))
            out[:num_real_samples] = torch.where(keep, value, value.new_full((1,), float("nan")))
            targets[str(task)] = out

    # Per-atom (node-level) routing: forces.
    f_routing = target_routing.get("forces")
    if f_routing and source_prefix and f"{source_prefix}forces" not in batch:
        for task in sorted(set(f_routing.values())):
            targets[str(task)] = torch.full(
                (num_packs, max_atoms_per_pack, 3), float("nan"), dtype=torch.float32, device=device
            )
    elif f_routing and f"{source_prefix}forces" in batch:
        forces_packed = _pack_node_target(
            batch[f"{source_prefix}forces"],
            num_packs=num_packs,
            max_atoms_per_pack=max_atoms_per_pack,
            packed_to_flat_index=packed_to_flat_index,
            atom_mask=atom_mask,
            pad_value=pad_value,
        )
        # Per packed-atom dataset id (-1 padding clamped, gated by atom_mask).
        per_atom_ds = ds_real[sample_id.clamp(min=0)]
        for task in sorted(set(f_routing.values())):
            keep = atom_mask & torch.isin(per_atom_ds, _ids_for(task, f_routing))
            out = forces_packed.new_full(forces_packed.shape, float("nan"))
            out[keep] = forces_packed[keep]
            targets[str(task)] = out

    return targets


def _build_targets(
    batch: TensorBatch,
    *,
    target_field_map: Mapping[str, str] | None,
    num_real_samples: int,
    num_samples: int,
    num_packs: int,
    max_atoms_per_pack: int,
    packed_to_flat_index: torch.Tensor,
    atom_mask: torch.Tensor,
    pad_value: float,
) -> dict[str, torch.Tensor]:
    if target_field_map is None:
        target_field_map = {name: name for name in _DEFAULT_TARGET_FIELDS if name in batch}

    targets: dict[str, torch.Tensor] = {}
    for task_name, source_name in target_field_map.items():
        if source_name not in batch:
            continue
        value = (
            _physical_energy(batch, source_name)
            if source_name in _ENERGY_SOURCES
            else batch[source_name]
        )
        _require_tensor(source_name, value)
        if value.device != packed_to_flat_index.device:
            raise ValueError(
                f"Batch.{source_name} must be on the same device as "
                "Batch.positions; got "
                f"{value.device} and {packed_to_flat_index.device}."
            )
        if _is_node_level(value, batch, source_name=source_name, num_graphs=num_real_samples):
            targets[str(task_name)] = _pack_node_target(
                value,
                num_packs=num_packs,
                max_atoms_per_pack=max_atoms_per_pack,
                packed_to_flat_index=packed_to_flat_index,
                atom_mask=atom_mask,
                pad_value=pad_value,
            )
        else:
            targets[str(task_name)] = _graph_target(
                value,
                source_name=source_name,
                num_real_samples=num_real_samples,
                num_samples=num_samples,
            )
    return targets


def _is_node_level(
    value: torch.Tensor,
    batch: TensorBatch,
    *,
    source_name: str,
    num_graphs: int,
) -> bool:
    """Decide node- vs graph-level for a target field.

    Canonical fields dispatch by name; unknown fields use the leading-dim
    heuristic, which raises (rather than silently corrupt) when every sample has
    one atom (``num_nodes == num_graphs``) and the leading dim is ambiguous.
    """
    if source_name in _NODE_LEVEL_TARGET_FIELDS:
        return True
    if source_name in _GRAPH_LEVEL_TARGET_FIELDS:
        return False
    if value.ndim == 0:
        return False
    num_nodes = int(batch.num_nodes)
    if value.shape[0] == num_nodes and num_nodes == int(num_graphs):
        raise ValueError(
            f"Cannot infer whether Batch.{source_name} is node-level or "
            f"graph-level: every sample in this batch has exactly one atom "
            f"(num_nodes == num_graphs == {num_nodes}), so the leading "
            f"dimension is ambiguous. Use a canonical field name "
            f"({sorted(_NODE_LEVEL_TARGET_FIELDS | _GRAPH_LEVEL_TARGET_FIELDS)}) "
            f"or route it via target_routing."
        )
    return value.shape[0] == num_nodes


def _pack_node_target(
    value: torch.Tensor,
    *,
    num_packs: int,
    max_atoms_per_pack: int,
    packed_to_flat_index: torch.Tensor,
    atom_mask: torch.Tensor,
    pad_value: float,
) -> torch.Tensor:
    packed = _new_padded_node_tensor(
        value,
        num_packs=num_packs,
        max_atoms_per_pack=max_atoms_per_pack,
        pad_value=pad_value,
    )
    if bool(atom_mask.any()):
        packed[atom_mask] = value[packed_to_flat_index[atom_mask]]
    return packed


def _graph_target(
    value: torch.Tensor,
    *,
    source_name: str,
    num_real_samples: int,
    num_samples: int,
) -> torch.Tensor:
    value = _normalize_target_tensor(value, source_name, num_real_samples)
    if num_samples == num_real_samples:
        return value
    out_shape = (num_samples, *value.shape[1:])
    if torch.is_floating_point(value):
        out = value.new_full(out_shape, torch.nan)
    else:
        out = value.new_zeros(out_shape)
    out[:num_real_samples] = value
    return out


def _normalize_target_tensor(
    value: torch.Tensor,
    source_name: str,
    num_real_samples: int,
) -> torch.Tensor:
    if not (value.ndim >= 1 and value.shape[0] == num_real_samples):
        raise ValueError(
            f"Batch.{source_name} target must have leading graph dimension "
            f"{num_real_samples}; got {tuple(value.shape)}."
        )
    if source_name == "energy" and value.shape == (num_real_samples, 1):
        return value[:, 0]
    if source_name == "stress":
        if value.shape == (num_real_samples, 1, 3, 3):
            value = value[:, 0]
        if value.shape == (num_real_samples, 3, 3):
            return _full_3x3_to_voigt_6(value)
        if value.shape == (num_real_samples, 9):
            return _full_3x3_to_voigt_6(value.reshape(num_real_samples, 3, 3))
        if value.shape == (num_real_samples, 6):
            return value
        raise ValueError(
            f"Batch.stress target must have shape [B, 3, 3], [B, 9], or [B, 6]; got {tuple(value.shape)}."
        )
    return value


def _full_3x3_to_voigt_6(stress: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            stress[:, 0, 0],
            stress[:, 1, 1],
            stress[:, 2, 2],
            stress[:, 1, 2],
            stress[:, 0, 2],
            stress[:, 0, 1],
        ),
        dim=-1,
    )


def _fmax_filtered_samples(
    batch: TensorBatch,
    batch_idx: torch.Tensor,
    num_real_samples: int,
    fmax_filter: Mapping[int, float],
) -> list[int]:
    """Indices of samples whose max FREE-atom |F| exceeds their dataset's threshold.

    Samples without a forces field, with non-finite forces, or whose dataset has no
    threshold are never dropped. Fixed atoms (``fixed`` node field) do not count: they
    are excluded from the force loss too, so a huge force on a frozen substrate atom is
    not what the filter is after.
    """
    if "forces" not in batch:
        return []
    forces = batch["forces"]
    if not torch.is_tensor(forces) or forces.ndim != 2 or forces.shape[0] != batch_idx.shape[0]:
        return []
    norms = torch.linalg.vector_norm(forces.to(torch.float32), ord=2, dim=-1)
    norms = torch.nan_to_num(norms, nan=0.0, posinf=0.0, neginf=0.0)
    fixed = batch["fixed"] if "fixed" in batch else getattr(batch, "fixed", None)
    if torch.is_tensor(fixed) and fixed.shape[0] == norms.shape[0]:
        norms = norms.masked_fill(fixed.to(torch.bool), 0.0)
    fmax = torch.zeros((num_real_samples,), dtype=torch.float32, device=norms.device)
    fmax.scatter_reduce_(0, batch_idx.to(torch.long), norms, reduce="amax", include_self=True)
    dataset_id = _graph_field_or_default(
        batch,
        "dataset_id",
        num_real_samples=num_real_samples,
        num_samples=num_real_samples,
        device=norms.device,
        dtype=torch.long,
    )
    threshold = torch.full(
        (num_real_samples,), float("inf"), dtype=torch.float32, device=norms.device
    )
    for ds_id, thr in fmax_filter.items():
        threshold = torch.where(
            dataset_id == int(ds_id), torch.full_like(threshold, float(thr)), threshold
        )
    return torch.nonzero(fmax > threshold, as_tuple=False).flatten().tolist()


def _first_fit_decreasing_binpack(
    sizes: Sequence[int],
    max_bin_size: int,
) -> list[list[int]]:
    sorted_indices = sorted(range(len(sizes)), key=lambda idx: (-sizes[idx], idx))
    bins: list[list[int]] = []
    bin_remaining: list[int] = []

    for sample_idx in sorted_indices:
        size = sizes[sample_idx]
        for bin_idx, remaining in enumerate(bin_remaining):
            if remaining >= size:
                bins[bin_idx].append(sample_idx)
                bin_remaining[bin_idx] -= size
                break
        else:
            bins.append([sample_idx])
            bin_remaining.append(max_bin_size - size)

    return bins
