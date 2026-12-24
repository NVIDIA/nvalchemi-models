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

"""The canonical packer: a flat batch of systems -> the cached packed batch the runtime serves, and its outputs back.

:class:`ServingPacker` is the structure cache of the canonical execution (``nvalchemi_models.models.chi.model.ReferenceServing``): it
reads its input through the batch surface of :class:`~nvalchemi_models.models.chi._inputs.tensor_batch.TensorBatch`. Per call it packs ONCE
per structure: while atomic numbers, sample membership, pbc, charge, spin and dataset ids stay the same, a call only scatters the new
positions (and the regularised cell) into the cached packed batch. A change of any of those repacks (``pack_batch`` through the model's
``adapt_input``) and re-arms the preset refusals.

The structure check is a host fingerprint ``(data_ptr, tensor._version)`` of the structure tensors, which any in-place edit
(``Z[i] = 8``, ``charge.copy_``) or re-assignment changes; a changed fingerprint falls back to the full device comparison (and
re-packs only when a value really changed). The CELL is the exception: it is copied into the packed batch on every call (a Warp
in-place cell update, as a variable-cell integrator does, is invisible to ``_version``). The cache HOLDS the fingerprinted
tensors (``fp_refs``): without the references a freed batch's block is
recycled by the caching allocator for the next same-size batch (same ``data_ptr``, ``_version`` 0), the fingerprints collide and
the new structure is silently served from the old packed batch.

An optimized backend subclasses it (``nvalchemi_models.models.chi._backends.cute.packer.InputPacker``); the three hooks it overrides are
:meth:`ServingPacker._sort_atoms` (the atom placement inside a pack: here the caller's order), :meth:`ServingPacker._bind_structure` (a
per-structure binding of the caller's positions: here none) and :meth:`ServingPacker._bind_call` (the per-call binding: here none, the
positions are scattered into the packed batch).
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from typing import Any

import torch

from nvalchemi_models.models.chi._geometry.cell import nonsingular, regularize_cell
from nvalchemi_models.models.chi._presets import (
    check_loaded_variant,
    check_system,
    presets_of,
    require_named_dataset,
    resolve_preset,
    route_dataset_ids,
)
from nvalchemi_models.models.chi._serving.granule import pack_rows
from nvalchemi_models.models.chi._serving.runtime import (
    OptimizedNotWarm,
    ServingRuntime,
    _capturing,
    _layout_ok,
)

__all__ = [
    "STRUCTURE_FIELDS",
    "ServingPacker",
    "regularize_cells",
    "voigt_to_matrix",
]

STRUCTURE_FIELDS = ("atomic_numbers", "batch_idx", "pbc", "charge", "spin", "dataset_id", "cell")


def voigt_to_matrix(v: torch.Tensor) -> torch.Tensor:
    """``(S, 6)`` Voigt ``xx, yy, zz, yz, xz, xy`` -> symmetric ``(S, 3, 3)``."""
    xx, yy, zz, yz, xz, xy = v.unbind(-1)
    return torch.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], dim=-1).reshape(*v.shape[:-1], 3, 3)


def regularize_cells(cell: torch.Tensor, pbc: torch.Tensor, canonical: bool = False):
    """Batched ``regularize_cell`` (per-sample ``(3, 3)`` / ``(3,)`` rules: singular cell -> non-periodic, 300 A basis on
    non-periodic axes). ``canonical`` (Niggli) is the per-sample original, run on the host."""
    cell = cell.reshape(-1, 3, 3).to(torch.float32)
    pbc = pbc.reshape(-1, 3).to(torch.bool)
    if canonical:
        out = [
            regularize_cell(c.cpu(), p.cpu(), canonical=True)
            for c, p in zip(cell, pbc, strict=True)
        ]
        return (
            torch.cat([o[0] for o in out]).to(cell.device),
            torch.cat([o[1] for o in out]).to(cell.device),
        )
    pbc = pbc & nonsingular(cell).unsqueeze(
        -1
    )  # closed form on the device: no cuSOLVER launch, no host sync
    m = pbc.to(cell.dtype).unsqueeze(-1)
    eye = torch.eye(3, dtype=cell.dtype, device=cell.device) * 300.0
    return cell * m + eye * (1.0 - m), pbc


class ServingPacker:
    """The packing half of a serving front end (see the module docstring), a mixin of the front-end object.

    The front end calls :meth:`_init_packer` in its ``__init__``, :meth:`_pack` per call (-> ``(packed, structure_key, md_io)`` for
    :meth:`ServingRuntime.predict`) and :meth:`_unpack` on the result. Its arguments are those of
    :class:`~nvalchemi_models.models.chi.model.ChiModel` (``preset`` / ``default_dataset`` / ``default_charge`` / ``default_spin``
    (multiplicity) / ``pack_size``).
    """

    def _init_packer(
        self,
        runtime: ServingRuntime,
        *,
        default_dataset: str | int | None,
        default_charge: float,
        default_spin: float,
        preset: str | None,
        pack_size: int | None,
    ) -> None:
        self.runtime = runtime
        self.preset = None
        self.served_datasets: list[
            str
        ] = []  # the dataset (head) that served each sample of the last new structure (every preset / override)
        mcfg = getattr(runtime.model, "config", None)
        if preset is not None or (mcfg is not None and presets_of(mcfg)):
            if preset is None and default_dataset is None:
                resolve_preset(mcfg, None)  # raises, listing the presets
            if preset is not None:
                self.preset = resolve_preset(mcfg, preset)
                default_dataset = self.preset.dataset
        self.default_dataset_id = runtime.dataset_id_of(default_dataset)
        # a file without presets, no dataset given: a structure without its own dataset_id has no default (several datasets)
        self._default_unnamed = self.preset is None and default_dataset is None
        if mcfg is not None and presets_of(
            mcfg
        ):  # a LoRA variant folded at load serves only its own presets (contract step 4a)
            names = runtime.facts.dataset_names
            check_loaded_variant(
                mcfg, getattr(runtime.model, "release_variant", None), self.preset,
                dataset=names[self.default_dataset_id] if self.default_dataset_id < len(names) else None,
            )  # fmt: skip
        self.default_charge = float(default_charge)
        self.default_spin = float(default_spin)
        self.pack_size = pack_size
        self._cache: dict[str, Any] | None = None
        self._pack_count = 0
        self._since_repack = 0
        self._sort_said: set[str] = set()
        # MD glue fold accounting (per call): bound = the kernel reads the caller's positions in place; staging = the caller's storage
        # changed, the kernel reads this wrapper's staging copy (one copy per call); unfused_dtype = non-fp32 positions, the torch scatter
        self.md_stats: Counter = Counter()
        self._md_said: set[str] = set()

    def _system_tensor(
        self, data, name: str, default: float, dtype: torch.dtype, b: int
    ) -> torch.Tensor:
        dev = data.positions.device
        if name in data:
            return (
                data[name].reshape(b, -1)[:, 0].to(dtype)
                if data[name].dim() > 1
                else data[name].to(dtype)
            )
        return torch.full((b,), default, dtype=dtype, device=dev)

    @staticmethod
    def _structure_tensors(data) -> tuple:
        return tuple(
            data.batch_idx if k == "batch_idx" else (data[k] if k in data else None)  # noqa: SIM401  (Batch has no .get)
            for k in STRUCTURE_FIELDS
            if k
            != "cell"  # the cell is copied into the packed batch on EVERY call (``_pack``): a version bump per NPT step must not force the full comparison
        )

    @staticmethod
    def _fingerprint(data) -> tuple:
        """Host-only structure fingerprint: ``(data_ptr, _version, shape)`` of every tensor the packed batch depends on. No
        device access, no sync. A re-assigned tensor changes ``data_ptr``, an in-place edit bumps ``_version``.

        Sound only while the cache holds references to the fingerprinted tensors (``c["fp_refs"]``): a matching
        ``data_ptr`` then means the same LIVE storage (a recycled allocator block cannot reuse an address that is still
        owned), and every view of that storage shares its version counter, so an in-place edit through any alias bumps
        ``_version``. Without the references a freed batch's address is handed to the next same-size batch with
        ``_version`` 0 and the fingerprints collide."""
        return tuple(
            None if t is None else (t.data_ptr(), t._version, tuple(t.shape))
            for t in ServingPacker._structure_tensors(data)
        )

    def _signature(self, data) -> dict[str, torch.Tensor]:
        b = int(data.num_graphs)
        dev = data.positions.device
        pbc = (
            data["pbc"].reshape(b, 3).to(torch.bool)
            if "pbc" in data
            else torch.zeros(b, 3, dtype=torch.bool, device=dev)
        )
        return {
            "atomic_numbers": data.atomic_numbers.reshape(-1),
            "batch_idx": data.batch_idx.reshape(-1),
            "pbc": pbc,
            "charge": self._system_tensor(data, "charge", self.default_charge, torch.float32, b),
            "spin": self._system_tensor(data, "spin", self.default_spin, torch.float32, b),
            "dataset_id": self._routed_dataset_ids(data, b),
        }

    def _routed_dataset_ids(self, data, b: int) -> torch.Tensor:
        """Per sample: its own ``dataset_id`` property, else the default; for an auto-routed preset (``omat-pbe-u`` / ``salex-pbe-u``)
        without a per-sample property, the head the training split's rule picks per structure (+U -> the +U head, else the plain head).
        Runs only when the structure fingerprint changed (``_pack``): the host read of the atomic numbers is once per new structure."""
        if self._default_unnamed and "dataset_id" not in data:
            require_named_dataset(self.runtime.facts.dataset_names)
        ids = self._system_tensor(data, "dataset_id", float(self.default_dataset_id), torch.long, b)
        p = self.preset
        if p is None or p.plain_dataset_id is None or "dataset_id" in data:
            # the served head is recorded for every call (one host read per new structure, as the routed path)
            self.served_datasets = [self.runtime.facts.dataset_names[int(i)] for i in ids.tolist()]
            return ids
        routed = route_dataset_ids(
            p, data.atomic_numbers.reshape(-1).tolist(), data.batch_idx.reshape(-1).tolist(), b
        )
        self.served_datasets = [self.runtime.facts.dataset_names[i] for i in routed]
        return torch.tensor(routed, dtype=torch.long, device=ids.device)

    def _cells(self, data):
        b = int(data.num_graphs)
        dev = data.positions.device
        cell = data["cell"].reshape(b, 3, 3) if "cell" in data else torch.zeros(b, 3, 3, device=dev)
        pbc = (
            data["pbc"].reshape(b, 3)
            if "pbc" in data
            else torch.zeros(b, 3, dtype=torch.bool, device=dev)
        )
        # No Niggli reduction at inference, whatever ``config.pbc_canonical_cell`` says (a TRAINING-data setting): the
        # periodic features are basis-invariant and the image list is the same set for any basis of one lattice.
        return regularize_cells(cell.to(torch.float32), pbc, False)

    def _repack(self, data, sig):
        model = self.runtime.model
        natoms = torch.bincount(sig["batch_idx"], minlength=int(data.num_graphs))
        natoms_h = [
            int(v) for v in natoms.tolist()
        ]  # one read at pack time (it replaces int(natoms.max())): the host atom counts
        n = self.pack_size or pack_rows(max(natoms_h))
        # fixed_num_packs=None: a training config carries the microbatch's pack count, which would pad the step with empty packs
        packed = model.adapt_input(
            data,
            max_atoms_per_pack=int(n),
            fixed_num_packs=None,
            max_num_samples=int(data.num_graphs),
            warn_spin=False,
        )  # spin 0 is checked on the finished pack at plan time (the dataset ids / spin are written below)
        b = int(data.num_graphs)
        # The packed batch's per-system fields must be OUR storage: pack_batch returns the caller's own tensor where the dtype already
        # matches (cell, pbc, charge, spin, dataset_id), and the writes below plus the per-call cell copy-in (``_pack``) would then
        # overwrite the caller's data (a molecule's cell became the 300 A box; a later call's cell landed in the first call's tensor).
        for name in ("charge", "spin", "dataset_id"):
            setattr(packed, name, getattr(packed, name).clone())
        # cell / pbc in the geometry kernels' layout (fp32 / bool, contiguous; ``geom_prep`` refuses any other): pack_batch gives the
        # cell the positions' dtype, so float64 positions would hand the pipeline a float64 cell
        packed.cell = (
            packed.cell.clone()
            if _layout_ok(packed.cell, torch.float32)
            else packed.cell.to(torch.float32).contiguous()
        )
        packed.pbc = (
            packed.pbc.clone()
            if _layout_ok(packed.pbc, torch.bool)
            else packed.pbc.to(torch.bool).contiguous()
        )
        cell, pbc = self._cells(data)
        packed.cell[:b] = cell
        packed.pbc[:b] = pbc
        packed.charge[:b] = sig["charge"]
        packed.spin[:b] = sig["spin"]
        packed.dataset_id[:b] = sig["dataset_id"]
        packed.meta["dataset_id_list"] = [int(i) for i in sig["dataset_id"].tolist()]
        packed.meta["natoms_list"] = (
            natoms_h  # per real sample: the isolated-atom check reads it instead of the device (iso_atoms)
        )
        self._sort_atoms(data, sig, packed, natoms, cell, pbc)
        self._pack_count += 1
        self._since_repack = 0
        md = self._bind_structure(packed, b)
        self._cache = {
            "sig": {k: v.clone() for k, v in sig.items()},
            "cell_in": data["cell"].clone() if "cell" in data else None,
            "packed": packed,
            "key": self._pack_count,
            "f2p": packed.flat_to_packed_index,
            "fp": None,
            "fp_refs": None,
            "md": md,
            # the per-call cell refresh of a sample set that is NOT fully periodic (``_pack``), from the regularised pbc of this repack:
            # ``cell * mask + fill`` is :func:`regularize_cells` with the singular test and the 300 A basis decided once per structure (pbc is
            # structure, a valid cell does not turn singular mid-run); every axis free -> the regularised cell is the constant box written above
            "cell_mask": pbc.to(torch.float32).unsqueeze(-1),
            "cell_fill": torch.eye(3, dtype=torch.float32, device=cell.device)
            * 300.0
            * (1.0 - pbc.to(torch.float32).unsqueeze(-1)),
            "no_periodic": not bool(pbc.any()),
        }

    def _sort_atoms(self, data, sig, packed, natoms, cell, pbc) -> None:  # noqa: ARG002
        """HOOK, once per repack: the placement of every system's atoms inside its slots. The canonical packer computes in the caller's
        order (no sort)."""

    def _bind_structure(self, packed, b: int) -> dict | None:  # noqa: ARG002
        """HOOK, once per repack: a binding of the caller's positions to this structure (the cache's ``md`` entry), or ``None``. The
        canonical packer binds none: every call scatters the positions into the packed batch."""
        return None

    def _bind_call(self, c: dict, data, pos: torch.Tensor) -> tuple[dict | None, dict | None]:  # noqa: ARG002
        """HOOK, every call: ``(cell_fold, md_io)`` of this call's binding, or ``(None, None)``. A bound cell skips the per-call cell
        refresh, an ``md_io`` is returned to the runtime instead of the positions scatter. The canonical packer binds neither."""
        return None, None

    @torch.no_grad()
    def _pack(self, data):
        c = self._cache
        if c is not None and not _capturing():
            self._since_repack += 1
            every = int(self.runtime.options.spatial_resort_every)
            if every > 0 and self._since_repack > every:
                c = self._cache = (
                    None  # the atoms drifted: a fresh repack re-sorts from the current positions
                )
        fp = self._fingerprint(data)
        if _capturing() and (c is None or c["fp"] != fp):
            raise OptimizedNotWarm(
                "the structure changed (or was never packed) inside a CUDA-graph capture: pack it with eager calls first"
            )
        if c is not None and c["fp"] == fp:
            pass  # unchanged structure: no device access at all
        else:
            sig = self._signature(data)
            hit = c is not None and all(torch.equal(sig[k], c["sig"][k]) for k in sig)
            if not hit:
                self._repack(data, sig)
                c = self._cache
                if self.preset is not None:
                    self._check_preset(sig)
                # host flag, read once per (re)pack: every sample periodic along all three axes (pbc is part of the signature, so a change lands here)
                c["all_periodic"] = bool(data["pbc"].all()) if "pbc" in data else False
            else:
                packed = c["packed"]
                cell_in = data["cell"] if "cell" in data else None  # noqa: SIM401  (Batch has no .get)
                if cell_in is not None and not torch.equal(cell_in, c["cell_in"]):
                    cell, _ = self._cells(data)
                    packed.cell[: cell.shape[0]] = cell
                    c["cell_in"] = cell_in.clone()
            # AFTER the pack: adapt_input may add fields (dataset_id, charge) to the batch. The refs pin the storage (see
            # ``_fingerprint``).
            c["fp"] = self._fingerprint(data)
            c["fp_refs"] = self._structure_tensors(data)
        packed = c["packed"]
        pos = data.positions
        fold, io = self._bind_call(c, data, pos)
        if fold is not None and fold["state"]["bound"]:
            pass  # the MD cell fold: the bound plan's cell_geometry reads the caller's cell in-kernel (no per-call copy / addcmul)
        elif "cell" in data:
            # EVERY call (also inside a graph capture: device ops only): the cell is not trusted to the version fingerprint. A variable-cell
            # integrator (NPT / NPH) rewrites ``cell`` in place with Warp kernels, which leave torch's ``_version`` alone, so an unchanged fingerprint
            # would keep serving the OLD cell to the model while the positions scale (NPT densities moved against the pressure). The (B, 3, 3) copy
            # into the packed batch's static buffer is what a replayed graph reads.
            if c.get("all_periodic"):
                # Fully periodic samples: ``regularize_cells`` is the identity on a non-singular cell (no non-periodic axis to put on the 300 A basis), so the
                # per-step work is the one copy (the fp32 cast included). A singular cell would be non-periodic after the regularize; here it reaches the geometry
                # kernel's own singular sentinel (``cell_geometry``: identity cell, pbc off). ~29 small launches saved per step.
                cell = data["cell"].reshape(-1, 3, 3)
                packed.cell.data[: cell.shape[0]].copy_(
                    cell
                )  # ``.data``: the packed cell may alias the batch's cell; a versioned write would change the fingerprint every call
            elif not c["no_periodic"]:
                # Some axes periodic (slabs, wires): ONE launch, ``cell * mask + fill`` with the repack's mask / fill (bitwise ``regularize_cells``: the
                # products are by 0 / 1 and one addend is 0). Every axis free (molecules): nothing per call, the repack wrote the constant 300 A box.
                cell = data["cell"].reshape(-1, 3, 3)
                b = int(cell.shape[0])
                torch.addcmul(
                    c["cell_fill"], cell.to(torch.float32), c["cell_mask"], out=packed.cell.data[:b]
                )
        if io is not None:
            return packed, c["key"], io
        packed.pos.data.view(-1, 3)[c["f2p"]] = pos.to(packed.pos.dtype)
        return packed, c["key"], None

    def _check_preset(self, sig) -> None:
        """The preset's call-time refusals, once per (re)packed structure (the host read rides the repack, never an MD step)."""
        periodic = bool(sig["pbc"].any())
        pairs = set(
            zip(sig["charge"].reshape(-1).tolist(), sig["spin"].reshape(-1).tolist(), strict=True)
        )
        for charge, spin in sorted(pairs) or [(0.0, 1.0)]:
            check_system(self.preset, periodic=periodic, charge=charge, spin=spin)

    def _unpack(self, data, res, md_io, *, stress: bool) -> OrderedDict[str, torch.Tensor]:
        """The runtime result -> ``energy (B, 1)`` fp64, ``forces (N, 3)`` in the caller's atom order and dtype and, with ``stress``,
        ``stress (B, 3, 3)``; output ownership as :meth:`ChiModel.forward` (``zero_copy_outputs``)."""
        b = int(data.num_graphs)
        dt = data.positions.dtype
        out: OrderedDict[str, torch.Tensor] = OrderedDict()
        out["energy"] = res.energy[:b].reshape(
            b, 1
        )  # fp64: absolute energies carry refs of 1e4-1e5 eV
        if (
            md_io is not None and res.forces is md_io["forces_out"]
        ):  # already in the caller's layout (geom_glue.finish)
            out["forces"] = res.forces
        else:
            out["forces"] = res.forces.reshape(-1, 3)[self._cache["f2p"]].to(dt)
        if (
            md_io is not None and not self.zero_copy_outputs
        ):  # the MD binding's persistent buffers: hand the caller its own copy
            out["energy"] = out["energy"].clone()
            out["forces"] = out["forces"].clone()
        if stress:  # the release step's (S, 3, 3) (``stress_3x3``) as is; the other routes' Voigt (S, 6) converted here
            st = res.stress[:b] if res.stress.dim() == 3 else voigt_to_matrix(res.stress[:b])
            out["stress"] = st if st.dtype == dt else st.to(dt)
        return out
