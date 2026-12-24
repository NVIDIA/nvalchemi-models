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

"""
Chi heads — production stacked-only pipeline.

Every active head goes through ``StackedHeadGroup`` (one batched head +
paired ``BatchedTransform``s + ``BatchedLoss`` per ``(input_kind,
output_dim)`` group); per-slot transforms live inline on the slot YAML,
nothing is dispatched per-task at runtime. All stack components batch
along a leading ``K = num_slots`` axis.

Placeholder heads live in ``nvalchemi_models.models.chi.placeholder_heads``; init
helpers in ``nvalchemi_models.models.chi.utils``.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from nvalchemi_models.models.chi._geometry.preprocess import cell_is_singular
from nvalchemi_models.models.chi._heads.kinds import (
    DIRECT_STACKED_HEAD_KINDS,
    GRADIENT_STACKED_HEAD_KINDS,
    STACKED_HEAD_KINDS,
    slot_owned_dataset_names,
)
from nvalchemi_models.models.chi._layers.activations import activation
from nvalchemi_models.models.chi._layers.linear.six_term_matmul import six_term_slot_matmul
from nvalchemi_models.models.chi._layers.weight_init import init_stacked_head_weights

logger = logging.getLogger(__name__)


# Slot-routed stacked head: where it runs.
#
# The routed head (each atom through its OWNING slot only, ``BatchedHeadStack._routed_forward``) does 1/K the head
# FLOPs of the dense form, but runs K small per-slot GEMMs instead of three large ones. It was MEASURED faster on
# Blackwell (4.16x fwd+bwd, B300, K=7) and never on Hopper, so the gate is the measured architecture, not a
# capability inference. Routed and dense are the same function (different fp32 rounding), so this is pure performance.
ROUTED_HEAD_MEASURED_MAJOR = 10


@functools.lru_cache(maxsize=16)
def routed_head_device_supported(device_index: int) -> bool:
    """Whether the routed head is known-faster than the dense path on this GPU (sm100+)."""
    try:
        major, _minor = torch.cuda.get_device_capability(device_index)
    except Exception:  # noqa: BLE001 - no CUDA / driver problem: just stay dense
        return False
    return major >= ROUTED_HEAD_MEASURED_MAJOR


# ``transform: arcsinh_atom``: |e_i| <= this before the per-atom sinh, so one atom's activation contributes at most
# sigma * sinh(6) (~200 sigma).
ENERGY_ARCSINH_ATOM_CLAMP = 6.0


# Slot specs


@dataclass(frozen=True)
class EnergyForceSlot:
    """Routed-EF slot: ``output_dim=4`` — dim 0 per-atom energy (scatter-summed
    to per-sample), dims 1-3 per-atom forces."""

    energy_task: str
    forces_task: str
    # Datasets routed to this slot, independent of normalizer coverage (no-stats
    # datasets still train via identity norm). Empty -> falls back to dataset_stats.
    datasets: tuple[str, ...] = ()


@dataclass(frozen=True)
class EnergyForceStressSlot:
    """Routed-EFS slot: ``output_dim=10`` — dim 0 per-atom energy, dims 1-3
    forces, dims 4-10 per-atom Voigt-stress (each scatter-summed to per-sample).

    Partial-coverage: each slot routes its own ``stress_task``; samples whose
    dataset has no stress label get NaN target → masked by ``isfinite``, so one
    stack can mix stress and no-stress datasets.
    """

    energy_task: str
    forces_task: str
    stress_task: str
    # See EnergyForceSlot.datasets.
    datasets: tuple[str, ...] = ()


SlotSpec = EnergyForceSlot | EnergyForceStressSlot


# BatchedHeadStack


def head_down_scale(cfg, intermediate_size: int) -> float:
    """Output multiplier ``s`` of the stacked head's down projection (``ChiSettings.head_down_mult``).

    ``s = head_down_mult * head_down_mult_ref_fan_in / intermediate_size``; 1.0 when the knob is
    ``None``. The GLOBAL intermediate (not the TP-local slice) so the function is TP-invariant.
    Shared by the HF and mcore stacks so a checkpoint means the same thing on both."""
    mult = getattr(cfg, "head_down_mult", None)
    if mult is None:
        return 1.0
    ref = int(getattr(cfg, "head_down_mult_ref_fan_in", 4096))
    return float(mult) * ref / float(intermediate_size)


class BatchedHeadStack(nn.Module):
    """K stacked SwiGLU MLPs as one module: per-slot weights stacked along dim 0
    (``gate_W/up_W (K, H, I)``, ``down_W (K, I, out)``, ``down_b (K, out)``).

    Forward ``node_reps (P, N, H) -> (P, N, K, out)``; one Dynamo cache entry
    regardless of K. Per-slot init mirrors ``HeadMLP`` (same RNG sequence) for
    parity with an unstacked K-head config. Two implementations of the SAME
    output tensor, every GEMM the six_term product (``bf16_gemm.six_term_slot_matmul``):

    - **dense** (``slot_per_atom=None``): the three GEMMs of every slot over all
      atoms. Every atom belongs to exactly one slot, so ~/K of that is
      discarded downstream — but it is the only form that fills every channel,
      which is what multi-level-of-theory inference wants.
    - **routed** (``slot_per_atom`` given): sort atoms by owning slot and run
      each slot's three GEMMs over its own rows, then scatter into the same
      ``(P, N, K, out)`` layout with off-slot channels left at ZERO. K× less head FLOPs and K× less
      activation memory (the ``(P, N, K, I)`` gate/up/mid intermediates collapse
      to ``(P*N, I)``); measured 4.16× fwd+bwd at K=7, H=2048, I=4096, out=10.

    The caller decides which (see ``StackedHeadGroup._routed_slot_per_atom``);
    this module only executes.
    """

    def __init__(
        self,
        num_slots: int,
        hidden_size: int,
        intermediate_size: int,
        output_dim: int,
        hidden_act: str,
        down_mult: float = 1.0,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.output_dim = output_dim
        self.act_fn = activation(hidden_act)
        # Output multiplier ``s`` (``head_down_scale(cfg, I)``, 1.0 = off): the stored ``down_W``
        # is the trained matrix at ordinary scale and the forward scales the down GEMM's output by ``s``
        # (ChiSettings.head_down_mult).
        self.down_scale = float(down_mult)

        # Kept as ``(K, in, out)`` (not nn.Linear's ``(out, in)``): ``x @ W[k]`` per slot.
        # Bare ``torch.empty`` — filled by ``init_stacked_head_weights``.
        self.gate_W = nn.Parameter(torch.empty(num_slots, hidden_size, intermediate_size))
        self.up_W = nn.Parameter(torch.empty(num_slots, hidden_size, intermediate_size))
        self.down_W = nn.Parameter(torch.empty(num_slots, intermediate_size, output_dim))
        self.down_b = nn.Parameter(torch.zeros(num_slots, output_dim))

    @property
    def output_dtype(self) -> torch.dtype:
        """dtype of :meth:`forward`'s output: the weights' (the input is cast to ``gate_W``'s, the bias added)."""
        return torch.promote_types(self.gate_W.dtype, self.down_b.dtype)

    @torch.autocast(device_type="cuda", enabled=False)
    def forward(
        self,
        node_reps: torch.Tensor,
        slot_per_atom: torch.Tensor | None = None,
        slot_row_counts: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """``node_reps (P, N, H) -> (P, N, K, out)``. Autocast disabled so the
        head MLP runs in fp32.

        ``slot_per_atom (P, N)`` long, ``-1`` at padding / unowned atoms, selects
        the routed implementation; ``None`` the dense one. ``slot_row_counts`` (K
        host ints, rows per slot group in the routed sort order, padding counted in
        the last group) lets the routed path slice per slot without reading the
        device counts back (a device->host sync per call, see ``_routed_forward``).
        """
        node_reps = node_reps.to(self.gate_W.dtype)  # arrives bf16 under autocast
        if slot_per_atom is None:
            return self._dense_forward(node_reps)
        return self._routed_forward(node_reps, slot_per_atom, slot_row_counts)

    def _dense_forward(self, node_reps: torch.Tensor) -> torch.Tensor:
        # the scale rides the OUTPUT of the down GEMM, so every GEMM weight is the Parameter itself
        return (
            _dense_slot_mlp(
                node_reps,
                self.gate_W,
                self.up_W,
                self.down_W,
                self.act_fn,
                down_scale=self.down_scale,
            )
            + self.down_b
        )

    def _routed_forward(
        self,
        node_reps: torch.Tensor,
        slot_per_atom: torch.Tensor,
        slot_row_counts: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Each atom through its OWNING slot only; off-slot channels stay zero.

        The rows are sorted by owning slot and sliced per slot on HOST counts; each
        slot runs three plain ``mm``s over its rows. ``slot_row_counts`` (host ints
        from the collate, see ``StackedHeadGroup._routed_slot_row_counts``) avoids all
        device->host traffic; without them the counts are read back from the device
        once (``_device_slot_row_counts``, a sync: the production collate always hands
        them).

         Their outputs are sent to a trash row that is sliced off, whose upstream
        gradient is exactly zero.
        """
        num_slots = self.num_slots
        out_dim = self.output_dim
        packs, atoms, hidden = node_reps.shape
        rows = packs * atoms
        flat = node_reps.reshape(rows, hidden)

        flat_slot = slot_per_atom.reshape(rows).to(torch.long)
        valid = flat_slot >= 0
        keys = torch.where(valid, flat_slot, torch.full_like(flat_slot, num_slots - 1))
        perm = torch.argsort(keys, stable=True)
        row_slot = keys[perm]
        row_valid = valid[perm]
        xs = flat.index_select(0, perm)  # (rows, H), sorted by owning slot
        if slot_row_counts is None:
            # One device->host read; the production collate hands ``slot_row_counts``.
            slot_row_counts = _device_slot_row_counts(keys, num_slots)
        _check_slot_row_counts(keys, slot_row_counts, rows)
        ys = _sliced_slot_mlp(  # scale on the down GEMM's output, see _dense_forward
            xs,
            slot_row_counts,
            self.gate_W,
            self.up_W,
            self.down_W,
            self.act_fn,
            down_scale=self.down_scale,
        )
        # Bias from each row's own slot; padding rows take an appended ZERO row so
        # nothing they touch can contribute a gradient to a real slot's bias.
        bias = torch.cat([self.down_b, self.down_b.new_zeros(1, out_dim)], 0)
        ys = ys + bias[torch.where(row_valid, row_slot, torch.full_like(row_slot, num_slots))]

        # Scatter back to the dense layout: sorted row i is atom ``perm[i]`` in slot
        # ``row_slot[i]``. Padding rows go to the trash row that the slice drops.
        trash = rows * num_slots
        target = torch.where(row_valid, perm * num_slots + row_slot, torch.full_like(perm, trash))
        dense = ys.new_zeros(trash + 1, out_dim).index_copy(0, target, ys)
        return dense[:trash].view(packs, atoms, num_slots, out_dim)


def routed_slot_row_counts(
    natoms: Sequence[int],
    dataset_ids: Sequence[int],
    dataset_to_slot: Sequence[int],
    num_slots: int,
    rows: int,
) -> list[int]:
    """Rows per slot group for the routed head, from host-side per-sample data.

    ``natoms[i]`` real atoms of kept sample ``i`` with dataset ``dataset_ids[i]``;
    ``dataset_to_slot[d]`` its owning slot (``-1`` unowned). Unowned samples and the
    ``rows - sum(natoms)`` padding rows join group ``num_slots - 1`` (the routed
    forward's trash group). Shared by the HF and mcore stacked groups.
    """
    counts = [0] * num_slots
    placed = 0
    table_len = len(dataset_to_slot)
    for n, d in zip(natoms, dataset_ids, strict=True):
        n = int(n)
        d = int(d)
        slot = dataset_to_slot[d] if 0 <= d < table_len else -1
        counts[slot if slot >= 0 else num_slots - 1] += n
        placed += n
    if placed > rows:
        raise RuntimeError(f"natoms_list places {placed} atoms but the head has only {rows} rows.")
    counts[num_slots - 1] += rows - placed
    return counts


def _sliced_slot_mlp(
    xs: torch.Tensor,
    slot_row_counts: Sequence[int],
    gate_W: torch.Tensor,
    up_W: torch.Tensor,
    down_W: torch.Tensor,
    act_fn,
    down_scale: float = 1.0,
) -> torch.Tensor:
    """K per-slot SwiGLU MLPs over slot-sorted rows, sliced by HOST counts.

    ``xs (rows, H)`` sorted by owning slot, ``slot_row_counts[k]`` rows in group k
    (``sum == rows``). Empty groups cost nothing. Shared by the HF and mcore stacks; the
    mcore twin all-reduces the (TP-partial) result and adds the bias after. Every GEMM is the six_term product
    (``bf16_gemm.six_term_slot_matmul``).
    """
    outs: list[torch.Tensor] = []
    start = 0
    for k, n in enumerate(slot_row_counts):
        n = int(n)
        if n <= 0:
            continue
        x = xs[start : start + n]
        start += n
        gate = six_term_slot_matmul(x, gate_W, k)
        up = six_term_slot_matmul(x, up_W, k)
        y = six_term_slot_matmul(act_fn(gate) * up, down_W, k)
        outs.append(y if down_scale == 1.0 else y * down_scale)
    if start != xs.shape[0]:
        raise RuntimeError(f"slot_row_counts sum to {start}, but the head has {xs.shape[0]} rows.")
    return outs[0] if len(outs) == 1 else torch.cat(outs, 0)


def _dense_slot_mlp(
    node_reps: torch.Tensor,
    gate_W: torch.Tensor,
    up_W: torch.Tensor,
    down_W: torch.Tensor,
    act_fn,
    down_scale: float = 1.0,
) -> torch.Tensor:
    """The dense ``(P, N, H) -> (P, N, K, out)`` stacked MLP as K per-slot six_term GEMMs
    (``bf16_gemm.six_term_slot_matmul``; no bias). Shared by the HF and mcore stacks.
    """
    packs, atoms, hidden = node_reps.shape
    flat = node_reps.reshape(packs * atoms, hidden)
    outs = []
    for k in range(gate_W.shape[0]):
        mid = act_fn(six_term_slot_matmul(flat, gate_W, k)) * six_term_slot_matmul(flat, up_W, k)
        y = six_term_slot_matmul(mid, down_W, k)
        outs.append(y if down_scale == 1.0 else y * down_scale)
    return torch.stack(outs, 1).view(packs, atoms, gate_W.shape[0], down_W.shape[-1])


def _device_slot_row_counts(keys: torch.Tensor, num_slots: int) -> list[int]:
    """Host rows-per-slot from the device sort keys (a device->host sync)."""
    counts = torch.zeros(num_slots, device=keys.device, dtype=torch.long)
    counts.scatter_add_(0, keys, torch.ones_like(keys))
    return [int(n) for n in counts.tolist()]


def _check_slot_row_counts(keys: torch.Tensor, slot_row_counts: Sequence[int], rows: int) -> None:
    """Host-count sanity (cheap host arithmetic): the counts must cover the head rows. A mismatch would silently route
    atoms through the wrong slot's weights, so the check raises rather than warns."""
    if len(slot_row_counts) == 0 or sum(int(n) for n in slot_row_counts) != rows:
        raise RuntimeError(
            f"slot_row_counts {list(slot_row_counts)} do not cover the {rows} head rows."
        )


def extensive_energy_sum(
    energy_per_atom: torch.Tensor, atom_mask: torch.Tensor, flat_sid: torch.Tensor, num_samples: int
) -> torch.Tensor:
    """Per-atom energies ``(P, N, K)`` -> per-sample sums ``(S, K)`` in fp64 (padding atoms masked out).

    The extensive energy is summed in fp64 whatever the head's working dtype (the extensive
    energy is fp64 end to end). The fp32 scatter this replaced is a sequential fp32 accumulation per sample: with per-atom terms of
    one sign its rounding errors do not cancel and grow like ``N * ulp(E)``. At 100k atoms it moved a trained model's
    energy by 8.6e-5 per atom between the graph-parallel tray (four 25k-row fp32 partials, all-reduced in fp32) and
    one GPU; both sides carried such an error (65k atoms: one process 2.2e-2 per atom from the
    exact sum, the 2-rank tray 2.7e-4). In fp64 both agree with the exact sum to ~1e-13 per atom, and a multi-rank
    run all-reduces the fp64 partials in fp64. The fp64 cast is exact
    and its backward hands every atom ``fp32(dL/dE_s)``, exactly what the fp32 scatter's backward did, so training
    gradients are unchanged.
    """
    k = energy_per_atom.shape[-1]
    e = energy_per_atom.to(torch.float64) * atom_mask.unsqueeze(-1)
    out = torch.zeros(num_samples, k, device=e.device, dtype=torch.float64)
    return out.scatter_add_(0, flat_sid.unsqueeze(-1).expand(-1, k), e.reshape(-1, k))


# BatchedDatasetNormalizer


class BatchedDatasetNormalizer(nn.Module):
    """Stacked ``DatasetNormalizer`` for K slots over a global D-dataset namespace.

    Per-(slot, sample) mean/std come from ``mean_table[slot, dataset_id[s]]`` /
    ``rmsd_table``; unregistered (slot, dataset) cells are identity ``(0, 1)`` so
    normalisation is a no-op there.

    ``target_kind`` selects the gather/scaling math:
    - ``"energy"``: per-sample, scaled by ``natoms`` — shape ``(K, S)``.
    - ``"atom"``: per-atom — shape ``(K, P, N, *)``; gathered via ``sample_id``.
    - ``"system"``: per-sample with trailing component dim, *not* natoms-scaled
      — shape ``(K, S, C)`` (e.g. Voigt-stress C=6), broadcast over C.

    All slots in a stack must share ``(target_kind, transform)`` — split mixed
    signatures into multiple stacks.

    Energy transforms:
    - ``"linear"``: ``norm(E) = (E - N mu) / sigma``; extensive by construction.
    - ``"arcsinh_atom"`` (extensive): the nonlinearity acts PER ATOM before the sum
      (``atom_energy_physical``: ``e_i^phys = sigma sinh(clamp(e_i)) + mu`` with the
      atom's dataset stats, clamp ``ENERGY_ARCSINH_ATOM_CLAMP``; ``E = sum_i e_i^phys``),
      so the prediction the head group carries is already the physical
      (ref-subtracted) energy and ``denorm`` is the identity. The LOSS keeps the
      compression: ``norm`` is ``N asinh((E/N - mu)/sigma)``, applied to BOTH the
      prediction and the target, so ``per_atom_mae`` sees
      ``|asinh(z_pred) - asinh(z_tgt)|`` per sample and the gradient on an atom is
      ``cosh(e_i) / (N sqrt(1 + z_pred^2))``; the clamp bounds it for heterogeneous
      atoms.

    Forces / stress (``"atom"`` / ``"system"``) also take ``"arcsinh"`` (per
    component) and ``"arcsinh_norm"`` (the vector length).
    """

    def __init__(
        self,
        num_slots: int,
        num_datasets: int,
        target_kind: Literal["energy", "atom", "system"],
        transform: Literal["linear", "arcsinh", "arcsinh_norm", "arcsinh_atom"],
    ):
        super().__init__()
        if target_kind not in ("energy", "atom", "system"):
            raise ValueError(f"Unknown target_kind: {target_kind!r}")
        if transform not in ("linear", "arcsinh", "arcsinh_norm", "arcsinh_atom"):
            raise ValueError(
                f"Unknown normalizer transform: {transform!r} (linear | arcsinh | arcsinh_norm | arcsinh_atom)"
            )
        if transform == "arcsinh_norm" and target_kind == "energy":
            raise ValueError(
                "transform='arcsinh_norm' compresses a vector's length; it is undefined for energies."
            )
        if transform == "arcsinh_atom" and target_kind != "energy":
            raise ValueError(
                "transform='arcsinh_atom' is the per-atom extensive energy transform; energy kind only."
            )
        if transform == "arcsinh" and target_kind == "energy":
            raise ValueError(
                "energy transform='arcsinh' (the summed-energy arcsinh) is not additive over sub-systems; "
                "use 'arcsinh_atom' (extensive) or 'linear'."
            )
        self.num_slots = num_slots
        self.num_datasets = num_datasets
        self.target_kind = target_kind
        self.transform = transform
        # Identity defaults; ``set_slot_stats`` writes registered cells. fp64
        # tables: extensive energy (~1e4-1e5 eV) needs fp64; forces/stress
        # (intensive) downcast to fp32 at use.
        self.register_buffer(
            "mean_table", torch.zeros(num_slots, num_datasets, dtype=torch.float64)
        )
        self.register_buffer("rmsd_table", torch.ones(num_slots, num_datasets, dtype=torch.float64))
        # (K, D) "this cell carries real stats" flags. The identity cell (0, 1)
        # IS a passthrough for norm/denorm, so those don't need this — but it is
        # NOT one for ``magnitude_asinh`` (σ=1 just moves the arcsinh knee to
        # 1.0), which therefore gates on this table per (slot, DATASET) rather
        # than per slot. Non-persistent: rebuilt from the head spec at
        # construction, so checkpoints keep exactly the tensors they had.
        # The registered cells as host ints too: the source ``_nonpersistent_buffer_values`` rebuilds the table from.
        self._registered_cells: set[tuple[int, int]] = set()
        self.register_buffer(
            "registered_table",
            self._nonpersistent_buffer_values()["registered_table"],
            persistent=False,
        )

    def _nonpersistent_buffer_values(self) -> dict[str, torch.Tensor]:
        """``registered_table`` from the cells ``set_slot_stats`` registered (``pretrained.reset_nonpersistent_buffers``:
        transformers' ``load`` materialises non-persistent buffers uninitialised, so they are rebuilt from
        this)."""
        table = torch.zeros(self.num_slots, self.num_datasets, dtype=torch.bool)
        for slot, ds_id in self._registered_cells:
            table[slot, ds_id] = True
        return {"registered_table": table}

    def set_slot_stats(self, slot: int, dataset_id_to_stats: dict[int, dict]) -> None:
        """Populate slot ``k``'s registered (mean, rmsd) cells."""
        for ds_id, stats in dataset_id_to_stats.items():
            if self.transform == "arcsinh_norm" and float(stats["mean"]) != 0.0:
                raise ValueError(
                    "transform='arcsinh_norm' scales the vector LENGTH by sigma and has no mean; "
                    f"slot {slot} dataset {ds_id} carries mean={stats['mean']!r} (forces/stress means are 0)."
                )
            self.mean_table[slot, ds_id] = float(stats["mean"])
            self.rmsd_table[slot, ds_id] = float(stats["std"])
            self.registered_table[slot, ds_id] = True
            self._registered_cells.add((int(slot), int(ds_id)))

    def clamp_registered_sigma(self, floor: float) -> None:
        """Clamp σ UP to ``floor`` on REGISTERED cells only.

        Unregistered cells stay at the documented identity 1.0: they are
        passthrough for ``magnitude_asinh`` (see ``registered_table``), and a
        floor above 1.0 would otherwise silently rewrite the identity into an
        arbitrary knee.

        The floor lands in the same denominator as the stats, so it carries the
        same rule as ``validate_gradient_loss_weight_spec``'s σ check: finite and
        strictly positive.
        """
        if not (float(floor) > 0.0 and math.isfinite(float(floor))):
            raise ValueError(
                f"σ floor must be finite and strictly positive (it clamps the σ that "
                f"divides inside asinh(‖v‖/σ)); got {floor!r}."
            )
        self.rmsd_table = torch.where(
            self.registered_table,
            self.rmsd_table.clamp(min=float(floor)),
            self.rmsd_table,
        )

    def _gather_per_sample(
        self, dataset_id: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``means / stds`` per (slot, sample) — shape ``(K, S)``."""
        means = self.mean_table.to(dtype)[:, dataset_id]
        stds = self.rmsd_table.to(dtype)[:, dataset_id]
        return means, stds

    def _gather_per_atom(
        self,
        sample_id: torch.Tensor,
        dataset_id: torch.Tensor,
        atom_mask: torch.Tensor,
        dtype: torch.dtype,
        ndim_target: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``means / stds`` per (slot, P, N), broadcast via sample_id. Padding
        atoms get std=1 (no div-by-zero); masked downstream by the loss path."""
        sid = sample_id.clamp(min=0)
        means_ks = self.mean_table.to(dtype)[:, dataset_id]  # (K, S)
        stds_ks = self.rmsd_table.to(dtype)[:, dataset_id]  # (K, S)
        means_kpn = means_ks[:, sid]  # (K, P, N)
        stds_kpn = stds_ks[:, sid]
        stds_kpn = torch.where(atom_mask.unsqueeze(0), stds_kpn, torch.ones_like(stds_kpn))
        # Broadcast trailing dims (e.g. force component = 3).
        view_shape = means_kpn.shape + (1,) * (ndim_target - means_kpn.dim())
        return means_kpn.view(view_shape), stds_kpn.view(view_shape)

    def _gather_atom_or_system(self, x: torch.Tensor, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-broadcast ``(means, stds)`` to ``x``'s shape for the ``"atom"`` /
        ``"system"`` kinds (energy uses ``_gather_per_sample``, natoms-aware)."""
        if self.target_kind == "atom":
            return self._gather_per_atom(
                batch.sample_id,
                batch.dataset_id,
                batch.atom_mask,
                x.dtype,
                x.dim(),
            )
        # ``system``: gather per-sample, broadcast over trailing dims.
        means, stds = self._gather_per_sample(batch.dataset_id, x.dtype)
        view_shape = means.shape + (1,) * (x.dim() - means.dim())
        return means.view(view_shape), stds.view(view_shape)

    def _gather_registered(self, x: torch.Tensor, batch) -> torch.Tensor:
        """``registered_table`` broadcast to ``x``'s shape, same indexing as
        ``_gather_atom_or_system`` (bool, so no dtype/padding handling)."""
        flags = self.registered_table[:, batch.dataset_id]  # (K, S)
        if self.target_kind == "atom":
            flags = flags[:, batch.sample_id.clamp(min=0)]  # (K, P, N)
        return flags.view(flags.shape + (1,) * (x.dim() - flags.dim()))

    @torch.autocast(device_type="cuda", enabled=False)
    def norm(self, target: torch.Tensor, batch) -> torch.Tensor:
        """Normalize a stacked target. See class docstring for shapes."""
        if self.target_kind == "energy":
            target = target.to(torch.float64)  # extensive energy in fp64
            means, stds = self._gather_per_sample(batch.dataset_id, target.dtype)
            # clamp(>=1): padded slots have natoms=0; mult_mask zeros them
            # downstream, so the clamp is a no-op for real samples.
            natoms = batch.natoms.clamp(min=1).to(target.dtype).unsqueeze(0)
            if self.transform == "linear":
                return (target - natoms * means) / stds
            # ``arcsinh_atom``: the loss-side compression, applied to the PHYSICAL
            # prediction too (see the class docstring).
            return natoms * torch.asinh((target / natoms - means) / stds)
        means, stds = self._gather_atom_or_system(target, batch)
        if self.transform == "arcsinh_norm":
            # Rotation-equivariant: the LENGTH is arcsinh-compressed by sigma, the
            # direction kept (means are 0 by construction; see set_slot_stats).
            return magnitude_asinh_compress(target, stds)
        z = (target - means) / stds
        return torch.asinh(z) if self.transform == "arcsinh" else z

    @torch.autocast(device_type="cuda", enabled=False)
    def denorm(self, normed: torch.Tensor, batch) -> torch.Tensor:
        """Inverse of ``norm``. Used by ``predict()`` and metrics paths."""
        if self.target_kind == "energy":
            normed = normed.to(torch.float64)  # reconstruct energy in fp64
            means, stds = self._gather_per_sample(batch.dataset_id, normed.dtype)
            if self.transform == "arcsinh_atom":
                # The head's energy stack is already physical (per-atom sinh before
                # the sum): nothing to invert here; refs are added back by the caller.
                return normed
            natoms = batch.natoms.clamp(min=1).to(normed.dtype).unsqueeze(0)
            return normed * stds + natoms * means  # linear
        means, stds = self._gather_atom_or_system(normed, batch)
        if self.transform == "arcsinh_norm":
            return magnitude_sinh_expand(normed, stds)
        inner = torch.sinh(normed) if self.transform == "arcsinh" else normed
        return inner * stds + means

    @torch.autocast(device_type="cuda", enabled=False)
    def atom_energy_physical(self, e_kpn: torch.Tensor, batch) -> torch.Tensor:
        """``arcsinh_atom``: per-atom head output ``(K, P, N)`` -> per-atom PHYSICAL
        (ref-subtracted) energy ``sigma_d sinh(clamp(e)) + mu_d`` with the atom's
        dataset stats, fp64. Padding atoms carry (0, 1) stats here and are zeroed by
        the caller's atom mask; the sum over a sample's atoms is its energy."""
        if not (self.transform == "arcsinh_atom" and self.target_kind == "energy"):
            raise ValueError(
                f"expected transform arcsinh_atom on an energy target, got {self.transform!r} / {self.target_kind!r}"
            )
        e = e_kpn.to(torch.float64)
        means, stds = self._gather_per_atom(
            batch.sample_id, batch.dataset_id, batch.atom_mask, e.dtype, e.dim()
        )
        return (
            stds * torch.sinh(e.clamp(-ENERGY_ARCSINH_ATOM_CLAMP, ENERGY_ARCSINH_ATOM_CLAMP))
            + means
        )


class BatchedDatasetElementReferences(nn.Module):
    """Stacked ``DatasetElementReferences`` for K slots × D datasets ×
    ``num_elements`` per-element offset.

    Forward: fancy-index ``refs_table[:, ds_per_atom, atomic_numbers]`` -> per-atom
    ``(K, P, N)``, mask, scatter-add over P*N -> ``(K, S)``. Unregistered
    (slot, dataset) cells are zero, so their contribution is exactly 0.
    """

    def __init__(
        self,
        num_slots: int,
        num_datasets: int,
        num_elements: int = 120,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.num_datasets = num_datasets
        self.num_elements = num_elements
        self.register_buffer(
            "refs_table",
            torch.zeros(num_slots, num_datasets, num_elements, dtype=torch.float64),
        )

    def set_slot_refs(self, slot: int, dataset_id_to_refs: dict[int, torch.Tensor]) -> None:
        """Populate slot ``k``'s registered (dataset_id -> refs vector) cells."""
        for ds_id, refs in dataset_id_to_refs.items():
            refs = torch.as_tensor(refs, dtype=self.refs_table.dtype)
            if not (refs.shape == (self.num_elements,) or refs.shape == (self.num_elements, 1)):
                raise ValueError(
                    f"slot {slot} dataset {ds_id}: refs shape {refs.shape} != ({self.num_elements},)"
                )
            self.refs_table[slot, ds_id] = refs.view(self.num_elements)

    def _per_sample_refs(self, batch) -> torch.Tensor:
        """``(K, S)`` per-sample reference contributions (shared by
        ``apply_refs`` subtract and ``undo_refs`` add)."""
        sid_clamped = batch.sample_id.clamp(min=0)
        atomic_numbers = batch.atomic_numbers
        atom_mask = batch.atom_mask
        ds_per_atom = batch.dataset_id[sid_clamped]  # (P, N) long
        # contrib (K, P, N): refs_table[:, ds, Z] indexes axes 1,2 with (P, N)
        # broadcasting tensors; axis 0 stays K.
        contrib = self.refs_table.to(atomic_numbers.device)[:, ds_per_atom, atomic_numbers]
        contrib = contrib * atom_mask.unsqueeze(0).to(contrib.dtype)
        # Scatter-add per slot to (K, S) over a flattened (P, N).
        K = self.num_slots
        S = batch.natoms.shape[0]
        flat_sid = sid_clamped.view(-1)
        flat_contrib = contrib.view(K, -1)
        out = torch.zeros(K, S, dtype=contrib.dtype, device=contrib.device)
        out.scatter_add_(1, flat_sid.unsqueeze(0).expand(K, -1), flat_contrib)
        return out

    @torch.autocast(device_type="cuda", enabled=False)
    def apply_refs(self, target: torch.Tensor, batch) -> torch.Tensor:
        """Subtract per-sample refs from a ``(K, S)`` energy target.

        Refs are summed isolated-atom energies (~1e4-1e5 eV) in fp64; downcasting
        before the subtract quantizes the residual, so keep the target fp64.
        """
        if target.dim() != 2:
            raise ValueError(f"apply_refs expects (K, S) per-sample target; got {target.shape}")
        refs = self._per_sample_refs(batch)  # (K, S) float64
        return target.to(refs.dtype) - refs

    @torch.autocast(device_type="cuda", enabled=False)
    def undo_refs(self, target: torch.Tensor, batch) -> torch.Tensor:
        """Inverse of ``apply_refs`` — add refs back, in fp64 (see ``apply_refs``)."""
        if target.dim() != 2:
            raise ValueError(f"undo_refs expects (K, S) per-sample target; got {target.shape}")
        refs = self._per_sample_refs(batch)  # (K, S) float64
        return target.to(refs.dtype) + refs


# BatchedTransform — normalizer + optional refs


class BatchedTransform(nn.Module):
    """``BatchedDatasetNormalizer`` + optional ``BatchedDatasetElementReferences``
    over stacked ``(K, …)`` tensors. ``normalize_targets`` is loss-side (subtract refs, then
    normalize the targets); ``undo`` is predict/metrics-side (denormalize, then add refs)."""

    def __init__(
        self,
        normalizer: BatchedDatasetNormalizer,
        element_references: BatchedDatasetElementReferences | None = None,
    ):
        super().__init__()
        self.normalizer = normalizer
        self.element_references = element_references

    def normalize_targets(self, target: torch.Tensor, batch) -> torch.Tensor:
        if self.element_references is not None:
            target = self.element_references.apply_refs(target, batch)
        return self.normalizer.norm(target, batch)

    def undo(self, prediction: torch.Tensor, batch) -> torch.Tensor:
        prediction = self.normalizer.denorm(prediction, batch)
        if self.element_references is not None:
            prediction = self.element_references.undo_refs(prediction, batch)
        return prediction


# BatchedLoss


@dataclass
class StackedPredictions:
    """Stacked head outputs for one ``StackedHeadGroup``; tensors stay stacked
    through the loss path, the eager router slices them per slot."""

    # (K, S) for routed-EF / energy-only (post scatter-sum reduction).
    energy_stack: torch.Tensor | None
    # (P, N, K, 3) for routed-EF / force-only.
    forces_stack: torch.Tensor | None
    # Per-slot specs; routing uses these at the eager boundary.
    slot_specs: tuple[SlotSpec, ...]
    # (K, S, 6) Voigt-stress, post per-component scatter-sum. ``None`` for
    # stress-less stacks; last + defaulted so existing callers don't update.
    stress_stack: torch.Tensor | None = None


# StackedHeadGroup — head + transforms + losses + slot routes


class StackedHeadGroup(nn.Module):
    """One stacked head + paired ``BatchedTransform``s + ``BatchedLoss``es, plus a
    ``SlotSpec`` tuple mapping slots to task names.

    Production routed-EF layout: ``BatchedHeadStack(output_dim=4)``, energy
    transform (normalizer + refs), forces transform (normalizer only), and
    per_atom_mae / l2_norm losses. Forward emits stacked tensors only; the eager
    router produces the per-task dict for predict / metrics paths.
    """

    use_amp = False

    def __init__(
        self,
        cfg,
        slot_specs: tuple[SlotSpec, ...],
        head: BatchedHeadStack,
        energy_transform: BatchedTransform | None = None,
        forces_transform: BatchedTransform | None = None,
        stress_transform: BatchedTransform | None = None,
        dataset_to_slot: torch.Tensor | None = None,
        routed_slots: bool = False,
    ):
        super().__init__()
        self.cfg = cfg
        self.slot_specs = slot_specs
        self.head = head
        # ``(D,)`` dataset_id -> owning slot (-1 unowned), from
        # ``build_dataset_to_slot``. Non-persistent: pure config, rebuilt at
        # construction. Shared by the routed head stack here and (on the gradient
        # subclass) the routed force/stress backward, so the slot that computes a
        # sample cannot disagree with the slot its targets were routed to.
        if dataset_to_slot is None:
            dataset_to_slot = torch.empty(0, dtype=torch.long)
        self.register_buffer("dataset_to_slot", dataset_to_slot.to(torch.long), persistent=False)
        # The same table as host ints, for ``_routed_slot_row_counts`` (per-step host
        # arithmetic over the collate's per-sample lists; never read from the device).
        self._dataset_to_slot_list = [int(v) for v in dataset_to_slot.reshape(-1).tolist()]
        self._dataset_to_slot_shape = tuple(dataset_to_slot.shape)
        # Intent, resolved at build (``resolve_stacked_head_routing``); the actual
        # per-batch decision adds train-mode / device / compile gates.
        self.routed_slots = bool(routed_slots)
        self.energy_transform = energy_transform
        self.forces_transform = forces_transform
        self.stress_transform = stress_transform
        # ``transform: arcsinh_atom``: the per-atom sinh runs BEFORE the energy sum
        # (extensive energy; see BatchedDatasetNormalizer) and the loss re-applies
        # the asinh compression to the physical prediction. A construction-time
        # Python bool, so the branch is a trace-time constant.
        self.energy_atom_transform = bool(
            energy_transform is not None and energy_transform.normalizer.transform == "arcsinh_atom"
        )

        # Trace-time-constant slot routing extracted from slot_specs.
        self.energy_tasks: tuple[str | None, ...] = tuple(
            getattr(s, "energy_task", None) for s in slot_specs
        )
        self.forces_tasks: tuple[str | None, ...] = tuple(
            getattr(s, "forces_task", None) for s in slot_specs
        )
        self.stress_tasks: tuple[str | None, ...] = tuple(
            getattr(s, "stress_task", None) for s in slot_specs
        )
        self.has_energy = any(t is not None for t in self.energy_tasks)
        self.has_forces = any(t is not None for t in self.forces_tasks)
        self.has_stress = any(t is not None for t in self.stress_tasks)

    def _nonpersistent_buffer_values(self) -> dict[str, torch.Tensor]:
        """``dataset_to_slot`` from its host copy (``pretrained.reset_nonpersistent_buffers``: transformers'
        ``load`` materialises non-persistent buffers uninitialised, so they are rebuilt from this)."""
        table = torch.tensor(self._dataset_to_slot_list, dtype=torch.long)
        return {"dataset_to_slot": table.reshape(self._dataset_to_slot_shape)}

    def _routed_slot_per_atom(self, batch, node_reps: torch.Tensor) -> torch.Tensor | None:
        """``(P, N)`` owning slot per atom (``-1`` = padding / unowned), or ``None``
        to take the dense head.

        TRAIN MODE ONLY. Routing yields only the owning slot's prediction, so
        anything that wants all K levels of theory for one structure — export,
        multi-LoT inference, ``predict`` — must see the dense stack. Eval cost is
        irrelevant. Training is exact either way: the datapath routes a dataset's TARGETS with
        the same ownership rule (``core.head_kinds.slot_owned_dataset_names``), so
        every zeroed off-slot channel faces a NaN target and is dropped by the
        ``isfinite`` mask in both the loss and the metrics.

        Also dense whenever the routed head is not known to be faster: on CPU, on
        architectures below ``ROUTED_HEAD_MEASURED_MAJOR``, and inside a Dynamo
        trace (the per-slot slicing runs on host row counts).
        """
        if not self.routed_slots or not self.training or torch.compiler.is_compiling():
            return None
        device = node_reps.device
        if device.type != "cuda" or not routed_head_device_supported(
            device.index if device.index is not None else 0
        ):
            return None
        # A meta table carries no values to route by (HF ``load``
        # constructs under a meta default device). Such a model is an INFERENCE
        # artefact, which is dense anyway, but a train-mode forward on one must
        # not route by garbage.
        if self.dataset_to_slot.device.type == "meta":
            return None
        # (S,) -> (P, N); padding atoms carry sample_id < 0 and are masked to -1
        # along with any sample whose dataset no slot owns (its targets are NaN
        # everywhere, so a zero prediction is exact).
        slot_of_sample = self.dataset_to_slot.to(batch.dataset_id.device)[batch.dataset_id]
        slot = slot_of_sample[batch.sample_id.clamp(min=0)]
        return torch.where(batch.atom_mask, slot, torch.full_like(slot, -1))

    def _routed_slot_row_counts(self, batch, rows: int) -> list[int] | None:
        """Rows per routed slot group as HOST ints, or ``None`` if the batch lacks them.

        Mirrors ``BatchedHeadStack._routed_forward``'s key rule from the collate's
        ``meta["natoms_list"]`` / ``meta["dataset_id_list"]`` (real, kept samples): a
        sample's atoms go to its dataset's owning slot, Same numbers the device
        ``scatter_add`` would give, computed without reading the device.
        """
        meta = getattr(batch, "meta", None)
        if not meta:
            return None
        natoms = meta.get("natoms_list")
        dataset_ids = meta.get("dataset_id_list")
        if natoms is None or dataset_ids is None or len(natoms) != len(dataset_ids):
            return None
        return routed_slot_row_counts(
            natoms, dataset_ids, self._dataset_to_slot_list, self.head.num_slots, rows
        )

    @torch.autocast(device_type="cuda", enabled=False)
    def stacked_forward(self, emb, batch) -> StackedPredictions:
        """Run the stacked head, reduce to (K, S) energy / (P, N, K, 3) forces /
        (K, S, 6) stress. Autocast disabled so head MLP + scatter run in fp32; the
        extensive energy is summed in fp64 (``extensive_energy_sum``)."""
        node_reps = emb["node_reps"]
        slot = self._routed_slot_per_atom(batch, node_reps)
        counts = (
            self._routed_slot_row_counts(batch, node_reps.shape[0] * node_reps.shape[1])
            if slot is not None
            else None
        )
        out = self.head(node_reps, slot, counts)  # (P, N, K, output_dim)
        K = self.head.num_slots
        S = batch.natoms.shape[0]
        atom_mask = batch.atom_mask
        sample_id = batch.sample_id

        energy_stack: torch.Tensor | None = None
        forces_stack: torch.Tensor | None = None
        stress_stack: torch.Tensor | None = None

        flat_sid = sample_id.view(-1).clamp(min=0)

        if self.has_energy:
            # (P, N, K): dim 0 = per-atom energy, promoted to fp64 so the extensive sum below runs in fp64 for EVERY
            # transform (see ``extensive_energy_sum``).
            energy_per_atom = out[..., 0].to(torch.float64)
            if self.energy_atom_transform:
                # Extensive arcsinh: sigma_d sinh(clamp(e_i)) + mu_d per atom (fp64),
                # so the sum below is already the physical ref-subtracted energy.
                if self.energy_transform is None:
                    raise RuntimeError("energy_transform is not set")
                energy_per_atom = self.energy_transform.normalizer.atom_energy_physical(
                    energy_per_atom.permute(2, 0, 1), batch
                ).permute(1, 2, 0)
            energy_stack = extensive_energy_sum(
                energy_per_atom, atom_mask, flat_sid, S
            )  # (S, K) fp64
            # (K, S): K leading, consistent with BatchedTransform / BatchedLoss.
            energy_stack = energy_stack.t().contiguous()

        if self.has_forces:
            # output_dim: 3 → force-only (full output); 4/10 → forces at dims 1..4.
            if self.head.output_dim == 3:
                forces_stack = out  # already (P, N, K, 3)
            else:
                if self.head.output_dim not in (4, 10):
                    raise ValueError(
                        f"Force stack expected output_dim 3, 4, or 10, got {self.head.output_dim}"
                    )
                forces_stack = out[..., 1:4]  # (P, N, K, 3)

        if self.has_stress:
            # Routed-EFS only: dims 4..10 are per-atom Voigt-stress, scatter-summed
            # then transposed to (K, S, 6).
            if self.head.output_dim != 10:
                raise ValueError(f"Stress stack expected output_dim 10, got {self.head.output_dim}")
            stress_per_atom = out[..., 4:10] * atom_mask[..., None, None]  # (P, N, K, 6)
            flat_stress = stress_per_atom.view(-1, K, 6)
            stress_stack = torch.zeros(S, K, 6, device=out.device, dtype=out.dtype)
            stress_stack.scatter_add_(0, flat_sid[:, None, None].expand(-1, K, 6), flat_stress)
            # INTENSIVE pooling: average the per-atom channels instead of summing them, so a
            # replicated cell predicts its primitive cell's stress (the target is intensive; the
            # sum is not). Padded sample slots have natoms 0 -> clamp.
            natoms = batch.natoms.to(stress_stack.dtype).clamp(min=1.0)
            stress_stack = stress_stack / natoms[:, None, None]
            stress_stack = stress_stack.permute(1, 0, 2).contiguous()  # (K, S, 6)

        return StackedPredictions(
            energy_stack=energy_stack,
            forces_stack=forces_stack,
            stress_stack=stress_stack,
            slot_specs=self.slot_specs,
        )

    @torch._dynamo.disable(recursive=True)
    def route_predictions(self, stacked: StackedPredictions) -> dict[str, dict[str, torch.Tensor]]:
        """Eager router: stacked tensors → per-task dict. Runs outside the compile
        region so string keys never enter the trace."""
        out: dict[str, dict[str, torch.Tensor]] = {}
        if stacked.energy_stack is not None:
            for k, task in enumerate(self.energy_tasks):
                if task is None:
                    continue
                out[task] = {"energy": stacked.energy_stack[k]}
        if stacked.forces_stack is not None:
            for k, task in enumerate(self.forces_tasks):
                if task is None:
                    continue
                out.setdefault(task, {})["forces"] = stacked.forces_stack[..., k, :]
        if stacked.stress_stack is not None:
            for k, task in enumerate(self.stress_tasks):
                if task is None:
                    continue
                out.setdefault(task, {})["stress"] = stacked.stress_stack[k]
        return out

    @torch._dynamo.disable(recursive=True)
    def denormalize(
        self,
        stacked: StackedPredictions,
        batch,
    ) -> StackedPredictions:
        """Inverse transforms (denorm + add refs) for the predict / metrics path;
        returns a fresh ``StackedPredictions``."""
        denorm_e: torch.Tensor | None = None
        denorm_f: torch.Tensor | None = None
        denorm_s: torch.Tensor | None = None
        if stacked.energy_stack is not None and self.energy_transform is not None:
            denorm_e = self.energy_transform.undo(stacked.energy_stack, batch)
        else:
            denorm_e = stacked.energy_stack
        if stacked.forces_stack is not None and self.forces_transform is not None:
            # Forces transform is per-atom; undo expects (K, P, N, 3) — permute first.
            forces_kpn3 = stacked.forces_stack.permute(2, 0, 1, 3).contiguous()
            forces_kpn3 = self.forces_transform.undo(forces_kpn3, batch)
            denorm_f = forces_kpn3.permute(1, 2, 0, 3).contiguous()
        else:
            denorm_f = stacked.forces_stack
        if stacked.stress_stack is not None and self.stress_transform is not None:
            # Stress transform is system-level; already (K, S, 6) as ``undo`` wants.
            denorm_s = self.stress_transform.undo(stacked.stress_stack, batch)
        else:
            denorm_s = stacked.stress_stack
        return StackedPredictions(
            energy_stack=denorm_e,
            forces_stack=denorm_f,
            stress_stack=denorm_s,
            slot_specs=stacked.slot_specs,
        )


def voigt6(stress: torch.Tensor) -> torch.Tensor:
    """``(..., 3, 3) -> (..., 6)`` Voigt ``(xx, yy, zz, yz, xz, xy)`` — matches
    ``pack_batch``'s target convention."""
    return torch.stack(
        (
            stress[..., 0, 0],
            stress[..., 1, 1],
            stress[..., 2, 2],
            stress[..., 1, 2],
            stress[..., 0, 2],
            stress[..., 0, 1],
        ),
        dim=-1,
    )


def safe_volume(cell: torch.Tensor) -> torch.Tensor:
    """``(S,)`` cell volumes, clamped away from zero so the stress division stays
    finite for degenerate cells. The quotient is meaningless there — use
    ``stress_from_virial``, which zeroes those samples."""
    return torch.linalg.det(cell.to(torch.float32)).abs().clamp(min=1e-6)


def stress_from_virial(virial: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """``(..., S, 3, 3)`` virial → ``(..., S, 6)`` Voigt stress ``(1/V)·virial``.

    Degenerate (rank-deficient) cells have no volume, so stress is UNDEFINED for
    them: molecular samples carry an all-zero cell, and the pos-strain still makes
    ``dE/dε`` non-zero, so dividing by ``safe_volume``'s 1e-6 floor turns a finite
    virial into a ~1e6-1e9 garbage prediction. The loss and metrics already mask
    those samples (their stress targets are NaN), but ``predict()`` hands the
    garbage straight to callers — so zero them here instead.

    ``cell`` is ``(S, 3, 3)``; the virial's leading dims (e.g. the slot dim K in
    the all-slot path) broadcast.
    """
    stress = voigt6(virial / safe_volume(cell).view((1,) * (virial.dim() - 3) + (-1, 1, 1)))
    keep = (~cell_is_singular(cell)).to(stress.dtype)  # (S,)
    return stress * keep.view((1,) * (stress.dim() - 2) + (-1, 1))


def magnitude_asinh_compress(vec: torch.Tensor, stds: torch.Tensor) -> torch.Tensor:
    """``T(v) = v̂ · asinh(‖v‖/σ)`` — the magnitude-arcsinh math behind
    ``BatchedDatasetNormalizer.magnitude_asinh`` and its mcore twin.

    ``stds`` broadcasts against ``vec`` with the trailing component dim kept
    (``keepdim`` norm). Smooth at ``‖v‖ → 0`` (→ ``v/σ``)."""
    r = torch.linalg.vector_norm(vec, ord=2, dim=-1, keepdim=True)
    eps = 1e-8
    r_safe = r.clamp_min(eps)
    scale = torch.where(r > eps, torch.asinh(r / stds) / r_safe, 1.0 / stds)
    return vec * scale


def magnitude_sinh_expand(vec: torch.Tensor, stds: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`magnitude_asinh_compress`: ``T^-1(p) = p̂ · σ · sinh(‖p‖)``.

    The ``denorm`` of the direct heads' ``transform="arcsinh_norm"`` force
    normalizer (the head predicts in the compressed space; ``predict`` and the
    metrics undo it). Smooth at ``‖p‖ → 0`` (→ ``σ·p``)."""
    r = torch.linalg.vector_norm(vec, ord=2, dim=-1, keepdim=True)
    eps = 1e-8
    r_safe = r.clamp_min(eps)
    scale = torch.where(r > eps, stds * torch.sinh(r) / r_safe, stds)
    return vec * scale


class GradientStackedHeadGroup(StackedHeadGroup):
    """Stacked ENERGY head whose forces (and stress) are autograd derivatives.

    Same routing / transform / loss surface as ``StackedHeadGroup``, but the
    ``BatchedHeadStack`` has ``output_dim=1`` (per-atom energy only) and the
    force/stress stacks come from ``torch.autograd.grad`` instead of head dims:

    - ``energy_stack (K, S)``: raw normalized-space output, identical contract
      to the direct path (loss vs normalized targets, ``denormalize`` undoes).
    - ``forces_stack (P, N, K, 3)``: ``-dE_phys/dpos`` in PHYSICAL units, where
      ``E_phys = energy_transform.undo(energy_stack)`` — differentiating the
      *denormalized* energy (through refs + the linear / arcsinh_atom energy) makes the
      physical predictions exactly conservative.
    - ``stress_stack (K, S, 6)``: ``(1/V) dE_phys/d(strain)`` in Voigt order
      ``(xx, yy, zz, yz, xz, xy)`` — matches ``pack_batch``'s target convention
      and the ASE sign convention.

    Because forces/stress are already physical, ``forces_transform`` /
    ``stress_transform`` are always ``None``: losses compare physical
    predictions against raw physical targets, and the parent's ``denormalize``
    passes both stacks through untouched. Optional ``forces/stress_loss_sigma``
    (mean-0 LINEAR σ tables) drive a magnitude-arcsinh transform of BOTH sides
    inside the loss (``T(v)=v̂·asinh(‖v‖/σ)``) — a rotation-invariant,
    conservation-safe compression of the physical force/stress tail (the direct
    head's arcsinh normalization, done on the norm). ``None`` → plain physical
    L2-norm loss. The transform is applied PER (SLOT, DATASET) cell, gated by the
    normalizer's ``registered_table``: any cell without real σ stats — a slot that
    declared no normalizer, or a σ table that doesn't list that dataset — keeps
    the plain physical loss. No constant σ makes ``T`` an identity, so mixed
    coverage needs that explicit passthrough rather than the identity cell σ=1.

    Backward strategy — slot-routed: ONE backbone backward of the per-sample
    owning-slot energy ``sum_s E_phys[dataset_to_slot[ds(s)], s]``. Because
    attention is block-diagonal, each atom's gradient is exactly its own
    sample's owning-slot force; off-slot force/stress channels are ZERO. Exact
    for the supervised path (off-slot targets are NaN-masked in the loss and
    excluded from metrics), and K-independent in both backward compute and (in
    train mode) double-backward graph memory. (Every slot's forces for one
    structure are K independent ``autograd.grad`` calls of ``energy_phys[k]``.)

    Requires the ``data_preprocess`` grad plumbing (``config.direct_forces=False``;
    ``config.regress_stress=True`` for the stress variant): ``batch.pos`` must be
    a grad leaf and ``emb["displacement"]`` the per-sample strain leaf.

    Eager by default: the force loss backward is a double-backward through the
    backbone, which AOTAutograd does not support — ``ChiForAtomisticsBase`` forces
    compile off when a gradient group is configured. A force vjp registered on the model (``ChiForAtomisticsBase.set_force_vjp``)
    opts into the vector-Jacobian product instead, which makes the step first-order and the decoder stack compilable; the model then hands
    this group a split under ``emb["force_vjp"]`` and ``_stacked_forward_grad`` delegates the force leg to it (the split takes ONE
    cotangent, the routed owning-slot energy).
    """

    def __init__(
        self,
        *args,
        dataset_to_slot: torch.Tensor | None = None,
        **kwargs,
    ):
        if dataset_to_slot is None:
            raise ValueError(
                "GradientStackedHeadGroup needs a dataset_to_slot routing table for the slot-routed backward."
            )
        super().__init__(*args, dataset_to_slot=dataset_to_slot, **kwargs)
        # ``transform: arcsinh_atom`` is supported here too: the per-atom sinh is applied
        # BEFORE the scatter-sum (``_energy_physical``), so ``E_phys`` is the same extensive
        # ``sum_i sigma_d sinh(clamp(e_i)) + mu_d`` (+ refs) the direct head predicts and the
        # forces / stress are its exact gradient (chain rule: a ``cosh(e_i)`` factor per
        # atom; an atom past the clamp contributes no force -- keep the clamp generous).

    def stacked_forward(self, emb, batch) -> StackedPredictions:
        """Energy head forward + autograd force/stress extraction.

        Grad mode is captured *before* ``enable_grad`` so eval under
        ``torch.no_grad()`` skips ``create_graph`` (no double-backward graph).
        """
        grad_was_enabled = torch.is_grad_enabled()
        with torch.enable_grad():
            return self._stacked_forward_grad(
                emb, batch, create_graph=self.training and grad_was_enabled
            )

    def energy_from_hidden(
        self, node_reps: torch.Tensor, batch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``node_reps (P, N, H)`` -> ``(energy_stack (K, S), energy_phys (K, S))``.

        The head's pure hidden-states -> energy leg, with NO autograd.grad in it.
        Split out so the force computation can be taken as a VJP of the BACKBONE
        instead of a second backward through the whole model::

            forces = -(dE/dh) . (dh/dpos)
                       ^ this      ^ torch.func.vjp over the backbone

        which makes a training step's ``loss.backward()`` FIRST-order and lets
        ``torch.compile`` cover the backbone (AOTAutograd cannot take a second
        backward through a compiled forward, which is why
        ``ChiForAtomisticsBase.__init__`` disables compile for gradient heads).

        ``energy_phys`` is the DENORMALISED energy and is what must be
        differentiated: refs and means are pos-constants that add no gradient, so
        grads come out in physical units for any transform including arcsinh.
        """
        slot = self._routed_slot_per_atom(batch, node_reps)
        counts = (
            self._routed_slot_row_counts(batch, node_reps.shape[0] * node_reps.shape[1])
            if slot is not None
            else None
        )
        out = self.head(node_reps, slot, counts)  # (P, N, K, 1)
        S = batch.natoms.shape[0]
        flat_sid = batch.sample_id.view(-1).clamp(min=0)

        energy_per_atom = out[..., 0]  # (P, N, K)
        if self.energy_atom_transform:
            # Extensive arcsinh: sigma_d sinh(clamp(e_i)) + mu_d per atom (fp64) BEFORE the
            # sum, exactly as the direct group does, so ``energy_stack`` is already the
            # physical ref-subtracted energy and ``undo`` below only adds the refs back.
            if self.energy_transform is None:
                raise RuntimeError("energy_transform is not set")
            energy_per_atom = self.energy_transform.normalizer.atom_energy_physical(
                energy_per_atom.permute(2, 0, 1), batch
            ).permute(1, 2, 0)
        # fp64 extensive sum (``extensive_energy_sum``); forces / stress keep the head's dtype (``_stacked_forward_grad``)
        energy_stack = extensive_energy_sum(energy_per_atom, batch.atom_mask, flat_sid, S)
        energy_stack = energy_stack.t().contiguous()  # (K, S)

        if self.energy_transform is not None:
            energy_phys = self.energy_transform.undo(energy_stack, batch)  # (K, S) fp64
        else:
            energy_phys = energy_stack
        return energy_stack, energy_phys

    def _stacked_forward_grad(self, emb, batch, create_graph: bool) -> StackedPredictions:
        node_reps = emb["node_reps"]
        pos = batch.pos
        displacement = emb.get("displacement")
        if not pos.requires_grad:
            raise RuntimeError(
                "GradientStackedHeadGroup needs batch.pos as a grad leaf; set "
                "config.direct_forces=False so data_preprocess wires the "
                "autograd force/stress plumbing."
            )
        if self.has_stress and displacement is None:
            raise RuntimeError(
                "GradientStackedHeadGroup with stress needs the displacement "
                "leaf; set config.regress_stress=True (and direct_forces=False)."
            )

        split = emb.get("force_vjp")
        if split is not None:  # a training route's vjp of the force leg
            return split.stacked(self, emb, batch, create_graph)

        out_dtype = self.head.output_dtype
        energy_stack, energy_phys = self.energy_from_hidden(node_reps, batch)
        # forces / stress in the head's working dtype (the energy stack is the fp64 extensive sum)

        forces_stack, stress_stack = self._routed_grads(
            energy_phys,
            pos,
            displacement,
            batch,
            create_graph,
            out_dtype,
        )

        return StackedPredictions(
            energy_stack=energy_stack,
            forces_stack=forces_stack,
            stress_stack=stress_stack,
            slot_specs=self.slot_specs,
        )

    def _routed_grads(
        self,
        energy_phys: torch.Tensor,
        pos: torch.Tensor,
        displacement: torch.Tensor | None,
        batch,
        create_graph: bool,
        pred_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """ONE backward of the per-sample owning-slot energy (see class doc).

        Each atom's gradient is its own sample's owning-slot force (cross-sample
        grads are structurally zero through the block-diagonal masks); the
        results scatter into the owning channel of the stacked layout, other
        channels stay zero. Samples whose dataset no slot owns get zero
        forces/stress (they carry no targets either).
        """
        slot_of_sample, owned, routed_energy = self._route_energy(energy_phys, batch)

        grad_inputs = [pos, displacement] if self.has_stress else [pos]
        # profiler stage range of the energy backward (forces / stress); skipped inside a compiled region (no graph break)
        stage = (
            contextlib.nullcontext()
            if torch.compiler.is_compiling()
            else torch.profiler.record_function("chi::energy_backward")
        )
        with stage:
            grads = torch.autograd.grad(
                routed_energy.sum(),
                grad_inputs,
                create_graph=create_graph,
                retain_graph=create_graph,
            )
        return self._scatter_routed_grads(grads, slot_of_sample, owned, batch, pred_dtype)

    def _route_energy(
        self, energy_phys: torch.Tensor, batch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(K, S)`` physical energy -> ``(slot_of_sample, owned, routed (S,))``.

        The routing prologue shared by ``_routed_grads`` and ``_vjp_grads``:
        each sample contributes only its OWNING slot's energy, unowned samples
        contribute zero.
        """
        slot_of_sample = self.dataset_to_slot.to(batch.dataset_id.device)[batch.dataset_id]  # (S,)
        owned = slot_of_sample >= 0
        routed_energy = energy_phys.gather(0, slot_of_sample.clamp(min=0).unsqueeze(0)).squeeze(0)
        routed_energy = torch.where(owned, routed_energy, torch.zeros_like(routed_energy))
        return slot_of_sample, owned, routed_energy

    def _scatter_routed_grads(
        self,
        grads: tuple[torch.Tensor, ...],
        slot_of_sample: torch.Tensor,
        owned: torch.Tensor,
        batch,
        pred_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``(dE/dpos[, dE/dstrain])`` -> the stacked ``(P,N,K,3)`` / ``(K,S,6)`` layout.

        Each atom's routed gradient lands in its owning slot's channel; every
        other channel stays exactly zero (their targets are NaN-masked, so loss
        and metrics are unaffected). Shared by both routed backward strategies so
        the layout cannot drift between them.
        """
        K = self.head.num_slots
        slot_per_atom = slot_of_sample[batch.sample_id.clamp(min=0)]  # (P, N)
        owned_per_atom = owned[batch.sample_id.clamp(min=0)]
        atom_onehot = torch.nn.functional.one_hot(slot_per_atom.clamp(min=0), K).to(pred_dtype)
        atom_onehot = atom_onehot * owned_per_atom.unsqueeze(-1).to(pred_dtype)  # (P, N, K)
        forces_stack = (-grads[0]).to(pred_dtype).unsqueeze(2) * atom_onehot.unsqueeze(
            -1
        )  # (P, N, K, 3)

        stress_stack: torch.Tensor | None = None
        if self.has_stress:
            virial = grads[1].to(pred_dtype)  # (S, 3, 3)
            stress6 = stress_from_virial(virial, batch.cell)  # (S, 6)
            sample_onehot = torch.nn.functional.one_hot(slot_of_sample.clamp(min=0), K).to(
                pred_dtype
            )
            sample_onehot = sample_onehot * owned.unsqueeze(-1).to(pred_dtype)  # (S, K)
            stress_stack = sample_onehot.t().unsqueeze(-1) * stress6.unsqueeze(0)  # (K, S, 6)

        return forces_stack, stress_stack


def _stack_dataset_normalizer(
    per_slot_specs: list[dict | None],
    dataset_key_to_id: dict[str, int],
    target_kind: Literal["energy", "atom", "system"],
    transform_kind: Literal["linear", "arcsinh", "arcsinh_norm", "arcsinh_atom"],
) -> BatchedDatasetNormalizer | None:
    """Build a ``BatchedDatasetNormalizer`` by stacking K per-task
    ``DatasetNormalizer`` specs over the global D-dataset namespace."""
    if all(spec is None for spec in per_slot_specs):
        return None
    K = len(per_slot_specs)
    D = len(dataset_key_to_id)
    norm = BatchedDatasetNormalizer(
        num_slots=K,
        num_datasets=D,
        target_kind=target_kind,
        transform=transform_kind,
    )
    for k, spec in enumerate(per_slot_specs):
        if spec is None:
            continue
        # spec: {"dataset_stats": {ds: {mean, std}}, ...}
        stats = spec["dataset_stats"]
        ds_to_stats: dict[int, dict] = {}
        for ds_name, mean_std in stats.items():
            if ds_name not in dataset_key_to_id:
                raise KeyError(
                    f"Dataset {ds_name!r} registered in slot {k} but not in "
                    f"global dataset_list. Add it to ``dataset_list`` or "
                    f"remove it from the task config."
                )
            ds_to_stats[dataset_key_to_id[ds_name]] = {
                "mean": float(mean_std["mean"]),
                "std": float(mean_std["std"]),
            }
        norm.set_slot_stats(k, ds_to_stats)
    return norm


def _stack_dataset_refs(
    per_slot_specs: list[dict | None],
    dataset_key_to_id: dict[str, int],
    num_elements: int,
) -> BatchedDatasetElementReferences | None:
    """Build a ``BatchedDatasetElementReferences`` by stacking K per-task
    ``DatasetElementReferences`` specs."""
    if all(spec is None for spec in per_slot_specs):
        return None
    K = len(per_slot_specs)
    D = len(dataset_key_to_id)
    refs_module = BatchedDatasetElementReferences(
        num_slots=K,
        num_datasets=D,
        num_elements=num_elements,
    )
    for k, spec in enumerate(per_slot_specs):
        if spec is None:
            continue
        # spec: {"dataset_element_references": {ds: ElementReferences}}
        per_ds = spec["dataset_element_references"]
        ds_to_refs: dict[int, torch.Tensor] = {}
        for ds_name, ref_vector in per_ds.items():
            if ds_name not in dataset_key_to_id:
                raise KeyError(
                    f"Dataset {ds_name!r} in element_references for slot {k} not in global dataset_list."
                )
            # ref_vector: tensor or {"element_references": tensor}.
            if isinstance(ref_vector, dict):
                ref_vector = ref_vector["element_references"]
            ds_to_refs[dataset_key_to_id[ds_name]] = torch.as_tensor(
                ref_vector, dtype=refs_module.refs_table.dtype
            )
        refs_module.set_slot_refs(k, ds_to_refs)
    return refs_module


def _build_branch(
    *,
    transform_specs: list[dict | None] | None,
    refs_specs: list[dict | None] | None,
    target_kind: Literal["energy", "atom", "system"],
    dataset_key_to_id: dict[str, int],
    num_elements: int,
) -> BatchedTransform | None:
    """Build the transform of one property branch (energy / forces / stress); ``None`` when no slot registered any spec for
    the branch."""
    if transform_specs is None or not any(s is not None for s in transform_specs):
        return None
    first = next(s for s in transform_specs if s is not None)
    norm = _stack_dataset_normalizer(
        transform_specs,
        dataset_key_to_id,
        target_kind=target_kind,
        transform_kind=first.get("transform", "linear"),
    )
    refs = (
        _stack_dataset_refs(refs_specs, dataset_key_to_id, num_elements)
        if refs_specs is not None
        else None
    )
    transform = BatchedTransform(normalizer=norm, element_references=refs)
    return transform


def build_stacked_head_group(
    *,
    cfg,
    slot_specs: tuple[SlotSpec, ...],
    output_dim: int,
    energy_transform_specs: list[dict | None],
    forces_transform_specs: list[dict | None],
    energy_refs_specs: list[dict | None],
    forces_refs_specs: list[dict | None],  # always None today
    dataset_key_to_id: dict[str, int],
    num_elements: int = 120,
    # Optional stress wiring — only populated for routed-EFS stacks.
    stress_transform_specs: list[dict | None] | None = None,
) -> StackedHeadGroup:
    """Construct a ``StackedHeadGroup`` from per-slot transform specs.

    ``*_transform_specs[k]`` is None when slot k lacks that task/normalizer.
    Each spec is the dict-form of ``DatasetNormalizer`` / ``DatasetElementReferences``.
    Stress has no element refs (refs are per-element offsets, only meaningful for extensive scalars).
    """
    K = len(slot_specs)
    intermediate = int(cfg.hidden_size * getattr(cfg, "head_intermediate_scale", 2.0))
    head = BatchedHeadStack(
        num_slots=K,
        hidden_size=cfg.hidden_size,
        intermediate_size=intermediate,
        output_dim=output_dim,
        hidden_act=cfg.hidden_act,
        down_mult=head_down_scale(cfg, intermediate),
    )
    init_stacked_head_weights(head, cfg)

    common = {"dataset_key_to_id": dataset_key_to_id, "num_elements": num_elements}
    energy_transform = _build_branch(
        transform_specs=energy_transform_specs,
        refs_specs=energy_refs_specs,
        target_kind="energy",
        **common,
    )
    forces_transform = _build_branch(
        transform_specs=forces_transform_specs,
        refs_specs=forces_refs_specs,
        target_kind="atom",
        **common,
    )
    stress_transform = _build_branch(
        transform_specs=stress_transform_specs,
        refs_specs=None,  # stress doesn't get element refs.
        target_kind="system",
        **common,
    )

    dataset_to_slot, routed_slots = resolve_stacked_head_routing(
        slot_specs=slot_specs,
        energy_transform_specs=energy_transform_specs,
        forces_transform_specs=forces_transform_specs,
        stress_transform_specs=stress_transform_specs,
        dataset_key_to_id=dataset_key_to_id,
    )

    return StackedHeadGroup(
        cfg=cfg,
        slot_specs=slot_specs,
        head=head,
        energy_transform=energy_transform,
        forces_transform=forces_transform,
        stress_transform=stress_transform,
        dataset_to_slot=dataset_to_slot,
        routed_slots=routed_slots,
    )


def resolve_stacked_head_routing(
    *,
    slot_specs: tuple[SlotSpec, ...],
    energy_transform_specs: list[dict | None] | None,
    forces_transform_specs: list[dict | None] | None,
    stress_transform_specs: list[dict | None] | None,
    dataset_key_to_id: dict[str, int],
    head_name: str = "",
) -> tuple[torch.Tensor | None, bool]:
    """Decide, at BUILD time, whether this stack can take the slot-routed head.

    Returns ``(dataset_to_slot, routed_slots)``; ``(None, False)`` means the dense
    stack. Shared by the HF and MCore builders so the two paths can't diverge on
    which stacks route.

    The table is ``build_dataset_to_slot`` — the same ownership rule
    (``core.head_kinds.slot_owned_dataset_names``) the DATAPATH uses to route each
    dataset's targets. That single-sourcing is what makes zeroing off-slot channels
    exact rather than a silent loss of supervision; do not reimplement it here.

    Routing is dropped, with a warning naming the reason, when the table cannot be
    built — a slot owning nothing, a dataset claimed twice, or (the one that actually
    matters) NO slot owning anything, which is how a hand-written test/smoke spec
    looks. With an empty ownership map the datapath falls back to a FLAT target map
    that gives every slot every sample's real targets, so routing there would zero
    channels that are genuinely supervised.

    The remaining gates (train mode, CUDA, a measured-fast architecture, not inside a
    Dynamo trace) are per-batch and live in ``StackedHeadGroup._routed_slot_per_atom``.
    """
    where = f"Stacked head {head_name!r}" if head_name else "Stacked head"
    reason: str | None = None
    table: torch.Tensor | None = None
    try:
        table = build_dataset_to_slot(
            slot_specs,
            list(energy_transform_specs or [None] * len(slot_specs)),
            dataset_key_to_id,
            forces_transform_specs=forces_transform_specs,
            stress_transform_specs=stress_transform_specs,
        )
    except (ValueError, KeyError) as exc:
        reason = f"no usable dataset->slot table ({exc})"
    else:
        if table.numel() == 0:
            # Empty dataset_list: the table cannot be indexed by dataset_id at
            # all. build_dataset_to_slot tolerates it (nothing to double-claim).
            reason = "the dataset_list is empty, so there is nothing to route by"

    if reason is not None:
        logger.warning(
            "%s: routing is unavailable — %s. Falling back to the DENSE stacked head "
            "(identical math, K x the head FLOPs and activation memory).",
            where,
            reason,
        )
        return None, False
    return table, True


def slot_owned_datasets(
    slot: SlotSpec,
    transform_specs_by_prop: tuple[dict | None, ...],
) -> list[str]:
    """Datasets a slot owns, on the model side's representation.

    The rule itself is ``nvalchemi_models.models.chi._heads.kinds.slot_owned_dataset_names`` — the
    single source shared with the datapath's ``nvalchemi_models.models.chi._inputs.adapters._slot_datasets``
    (which routes the TARGETS this backward must match). Only the extraction is
    local: ``SlotSpec`` attributes + normalized spec dicts here, raw YAML there.
    ``transform_specs_by_prop`` MUST be energy → forces → stress order.
    """
    return slot_owned_dataset_names(
        getattr(slot, "datasets", ()),
        tuple((spec or {}).get("dataset_stats") for spec in transform_specs_by_prop),
    )


def build_dataset_to_slot(
    slot_specs: tuple[SlotSpec, ...],
    energy_transform_specs: list[dict | None],
    dataset_key_to_id: dict[str, int],
    *,
    forces_transform_specs: list[dict | None] | None = None,
    stress_transform_specs: list[dict | None] | None = None,
) -> torch.Tensor:
    """``(D,)`` long table: global ``dataset_id`` → owning slot index, ``-1``
    for unowned datasets.

    Ownership comes from ``slot_owned_datasets`` — the mirror of the datapath's
    ``nvalchemi_models.models.chi._inputs.adapters._slot_datasets``, so the slot that OWNS a dataset's
    backward is the same slot the datapath routes its TARGETS to. Routed
    gradients need a *function* dataset → slot, so a dataset claimed by two slots
    is a config error, a slot that ends up owning nothing raises (its force
    targets would train against structurally-zero predictions), and a table with
    no owner at all (routing impossible) raises with a hint.

    Built in PYTHON and materialised once, on CPU, explicitly:

    * ``.item()``-style reads of a partially built tensor break under HF's
      ``load``, which constructs the model with ``meta`` as the default
      device ("Tensor.item() cannot be called on meta tensors"); and
    * a bare ``torch.full`` would inherit that ``meta`` default and hand the head a
      table of garbage indices, which routing would then believe.

    ``device="cpu"`` overrides the ambient default-device context, so the values
    are always real; the head moves the table to the batch's device at use.
    """

    def _at(specs: list[dict | None] | None, idx: int) -> dict | None:
        return specs[idx] if specs is not None and idx < len(specs) else None

    owner: list[int] = [-1] * len(dataset_key_to_id)
    for k, slot in enumerate(slot_specs):
        datasets = slot_owned_datasets(
            slot,
            (
                _at(energy_transform_specs, k),
                _at(forces_transform_specs, k),
                _at(stress_transform_specs, k),
            ),
        )
        if not datasets:
            raise ValueError(
                f"Slot {k} owns no datasets, so the slot-routed gradient backward would "
                "predict zero forces/stress for it while the datapath still routes its "
                "targets there (a silently wrong loss). Declare `datasets` on the slot "
                "(or give it a normalizer with dataset_stats)."
            )
        for ds in datasets:
            if ds not in dataset_key_to_id:
                raise KeyError(
                    f"Slot {k} routes dataset {ds!r} which is not in the global dataset_list."
                )
            ds_id = dataset_key_to_id[ds]
            if owner[ds_id] >= 0 and owner[ds_id] != k:
                raise ValueError(
                    f"Dataset {ds!r} is claimed by slots {owner[ds_id]} and {k}; "
                    "slot-routed gradient heads need exactly one owning slot per "
                    "dataset (fix the slots' `datasets` membership)."
                )
            owner[ds_id] = k
    if owner and max(owner) < 0:
        raise ValueError(
            "No slot owns any dataset — the slot-routed gradient backward can't "
            "route samples. Declare `datasets` (or normalizer dataset_stats) on "
            "the slots."
        )
    return torch.tensor(owner, dtype=torch.long, device="cpu")


def build_gradient_stacked_head_group(
    *,
    cfg,
    head_name: str = "",
    slot_specs: tuple[SlotSpec, ...],
    with_stress: bool,
    energy_transform_specs: list[dict | None],
    energy_refs_specs: list[dict | None],
    dataset_key_to_id: dict[str, int],
    num_elements: int = 120,
    # the per-slot force / stress specs only decide the routing table (which datasets a slot owns)
    forces_transform_specs: list[dict | None] | None = None,
    stress_transform_specs: list[dict | None] | None = None,
) -> GradientStackedHeadGroup:
    """Construct a ``GradientStackedHeadGroup`` (autograd forces/stress).

    The head predicts per-atom energy only (``output_dim=1``); forces/stress
    come from autograd, in physical units — there are no forces/stress
    ``BatchedTransform``s.

    A ``dataset_to_slot`` routing table is built here for the slot-routed single
    backward (see the group class docstring).
    """
    K = len(slot_specs)
    intermediate = int(cfg.hidden_size * getattr(cfg, "head_intermediate_scale", 2.0))
    head = BatchedHeadStack(
        num_slots=K,
        hidden_size=cfg.hidden_size,
        intermediate_size=intermediate,
        output_dim=1,
        hidden_act=cfg.hidden_act,
        down_mult=head_down_scale(cfg, intermediate),
    )
    init_stacked_head_weights(head, cfg)

    energy_transform = _build_branch(
        transform_specs=energy_transform_specs,
        refs_specs=energy_refs_specs,
        target_kind="energy",
        dataset_key_to_id=dataset_key_to_id,
        num_elements=num_elements,
    )

    dataset_to_slot = build_dataset_to_slot(
        slot_specs,
        energy_transform_specs,
        dataset_key_to_id,
        forces_transform_specs=forces_transform_specs,
        stress_transform_specs=stress_transform_specs,
    )
    # Routing the HEAD is independent of routing the BACKWARD (which this path
    # always does), but reuses the same table and the same exactness argument.
    _routed_table, routed_slots = resolve_stacked_head_routing(
        head_name=head_name,
        slot_specs=slot_specs,
        energy_transform_specs=energy_transform_specs,
        forces_transform_specs=forces_transform_specs,
        stress_transform_specs=stress_transform_specs,
        dataset_key_to_id=dataset_key_to_id,
    )
    return GradientStackedHeadGroup(
        cfg=cfg,
        slot_specs=slot_specs,
        head=head,
        energy_transform=energy_transform,
        forces_transform=None,  # physical-unit forces: no transform
        stress_transform=None,  # physical-unit stress: no transform
        dataset_to_slot=dataset_to_slot,
        routed_slots=routed_slots,
    )


# Head-kind name spaces live in ``nvalchemi_models.models.chi._heads.kinds`` (single source, also
# consumed by the datapath) and are re-exported here for the model builders.


def heads_spec_has_gradient(heads_spec) -> bool:
    """True when any configured head kind is a gradient (autograd EFS) kind."""
    if not heads_spec:
        return False
    return any(
        dict(spec).get("kind") in GRADIENT_STACKED_HEAD_KINDS for spec in heads_spec.values()
    )


__all__ = [
    "EnergyForceSlot",
    "EnergyForceStressSlot",
    "SlotSpec",
    "BatchedHeadStack",
    "BatchedDatasetNormalizer",
    "BatchedDatasetElementReferences",
    "BatchedTransform",
    "StackedPredictions",
    "StackedHeadGroup",
    "GradientStackedHeadGroup",
    "build_stacked_head_group",
    "build_gradient_stacked_head_group",
    "resolve_stacked_head_routing",
    "routed_head_device_supported",
    "ENERGY_ARCSINH_ATOM_CLAMP",
    "build_dataset_to_slot",
    "slot_owned_datasets",
    "voigt6",
    "safe_volume",
    "stress_from_virial",
    "magnitude_asinh_compress",
    "DIRECT_STACKED_HEAD_KINDS",
    "GRADIENT_STACKED_HEAD_KINDS",
    "STACKED_HEAD_KINDS",
    "heads_spec_has_gradient",
    "extensive_energy_sum",
]
