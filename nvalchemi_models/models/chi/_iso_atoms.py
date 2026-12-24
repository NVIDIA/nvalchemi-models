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

"""Isolated-atom reference energies: a lone atom answered from the checkpoint's table, not from the model.

A model trained on condensed systems does not know the energy of a free atom (it never saw one). A checkpoint may carry the DFT
energies of the isolated atoms per dataset in ``config["iso_atom_refs"]`` (``release_format.check_iso_atom_refs``). The rule, applied
per sample by :meth:`nvalchemi_models.models.chi._serving.runtime.ServingRuntime.predict` (so optimized execution, its path-1 fallback and
``release_bundles='reference'`` agree, and every front end on the runtime with them):

* a sample with ONE atom, no periodic direction, a dataset mapped to a table and a ``(Z, charge)`` entry present returns the table
  energy with zero forces and zero stress;
* anything else (a missing entry, an unmapped dataset, a periodic one-atom cell, any multi-atom system) is the model's;
* the free atom's spin is its ground state: the input spin is not a key;
* a batch mixes both freely (each sample on its own); a batch made only of table hits runs no model;
* a runtime serving a non-owning task pair (``slot_override``) never uses the table (the table is the dataset's, the outputs another
  slot's).

The hits of a batch are found on the host once per structure (ChiModel's pack counter, else a fingerprint of the batch's
static fields), never per MD step."""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = ["IsoAtomHit", "IsoAtomTable", "apply_hits", "table_only_result"]


@dataclass(frozen=True)
class IsoAtomHit:
    sample: int  # index in the batch's sample axis
    pack: int  # the atom's (pack, row) in the packed layout
    row: int
    energy: float  # eV


class IsoAtomTable:
    """``{dataset_id: {(Z, charge): eV}}`` of one model (its ``dataset_id`` namespace, ``sorted(dataset_list)``)."""

    def __init__(self, by_dataset_id: dict[int, dict[tuple[int, int], float]]) -> None:
        self.by_dataset_id = by_dataset_id

    @classmethod
    def from_config(cls, config, dataset_names) -> IsoAtomTable | None:
        """The table of ``config`` (an ``ChiSettings`` or a dict), or ``None`` when it carries none."""
        from nvalchemi_models.models.chi._presets import _cfg, check_iso_atom_refs, presets_of

        refs = _cfg(config).get("iso_atom_refs")
        if not refs:
            return None
        names = list(dataset_names)
        by_name = check_iso_atom_refs(refs, names, presets_of(config))
        return cls({names.index(d): rows for d, rows in by_name.items()})

    def lookup(self, dataset_id: int, z: int, charge: float) -> float | None:
        rows = self.by_dataset_id.get(int(dataset_id))
        if rows is None or float(charge) != round(float(charge)):
            return None
        return rows.get((int(z), round(float(charge))))

    def hits(self, batch) -> list[IsoAtomHit]:
        """The samples of a packed ``ChiBatch`` the table answers (once per structure). A batch packed by the release packer carries its
        host atom counts (``meta["natoms_list"]``): a batch with no one-atom sample is decided with NO device read, so the normal N > 1
        path adds no op; the per-sample fields are read from the device only when a one-atom sample exists (or for a hand-built batch)."""
        host = (getattr(batch, "meta", None) or {}).get("natoms_list")
        if host is not None:
            cand = [s for s, n in enumerate(host) if int(n) == 1]
            if not cand:
                return []
            natoms = list(host) + [0] * (int(batch.natoms.reshape(-1).shape[0]) - len(host))
        else:
            natoms = batch.natoms.reshape(-1).tolist()
            real = batch.sample_mask.reshape(-1).tolist()
            cand = [
                s for s, (n, r) in enumerate(zip(natoms, real, strict=True)) if r and int(n) == 1
            ]
            if not cand:
                return []
        periodic = batch.pbc.reshape(len(natoms), -1).any(dim=1).tolist()
        cand = [s for s in cand if not periodic[s]]
        if not cand:
            return []
        did = batch.dataset_id.reshape(-1).tolist()
        cand = [s for s in cand if int(did[s]) in self.by_dataset_id]
        if not cand:
            return []
        charge = batch.charge.reshape(len(natoms), -1)[:, 0].tolist()
        sid = batch.sample_id.cpu()
        z = batch.atomic_numbers.cpu()
        atom_q = None if getattr(batch, "atom_charge", None) is None else batch.atom_charge.cpu()
        out = []
        for s in cand:
            where = (sid == s).nonzero()
            if where.shape[0] != 1:
                continue
            p, r = (int(v) for v in where[0].tolist())
            q = float(atom_q[p, r]) if atom_q is not None else float(charge[s])
            e = self.lookup(int(did[s]), int(z[p, r]), q)
            if e is not None:
                out.append(IsoAtomHit(s, p, r, e))
        return out


def apply_hits(result, hits: list[IsoAtomHit]):
    """Overwrite the hit samples of a packed-layout ``OptimizedResult`` in place (energy = table, forces / stress = 0); returns it."""
    if not hits:
        return result
    dev = result.energy.device
    s = torch.tensor([h.sample for h in hits], dtype=torch.long).to(dev)
    with torch.no_grad():
        result.energy.reshape(-1)[s] = torch.tensor(
            [h.energy for h in hits], dtype=result.energy.dtype
        ).to(dev)
        p = torch.tensor([h.pack for h in hits], dtype=torch.long).to(dev)
        r = torch.tensor([h.row for h in hits], dtype=torch.long).to(dev)
        result.forces[p, r] = 0
        if result.stress is not None:
            result.stress[s] = 0
    return result


def table_only_result(batch, hits: list[IsoAtomHit], *, with_stress: bool):
    """The ``OptimizedResult`` of a batch whose every real sample is a table hit (no model run)."""
    from nvalchemi_models.models.chi._serving.runtime import OptimizedResult

    n_s = int(batch.natoms.reshape(-1).shape[0])
    energy = torch.zeros(n_s, dtype=torch.float64, device=batch.pos.device)
    forces = torch.zeros_like(batch.pos)
    stress = (
        torch.zeros(n_s, 6, dtype=batch.pos.dtype, device=batch.pos.device) if with_stress else None
    )
    return apply_hits(OptimizedResult(energy, forces, stress, "iso_atom_table"), hits)
