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
"""The release packer: a flat batch of systems -> the cached packed batch the path-2 runtime serves, and its outputs back.

:class:`InputPacker` is the structure cache of the release front end (:class:`~nvalchemi_models.models.chi.model.ChiModel`): it reads
its input through the batch surface of :class:`~nvalchemi_models.models.chi._inputs.tensor_batch.TensorBatch`. Per call it
packs ONCE per structure: while atomic numbers, sample membership, pbc, charge, spin and dataset ids stay the same, a call only
scatters the new positions (and the regularised cell) into the cached packed batch, or binds them in place for the MD glue fold.
A change of any of those repacks (``pack_batch`` through the model's ``adapt_input``), Hilbert-sorts the atoms and re-arms the
preset refusals.

The structure check is a host fingerprint ``(data_ptr, tensor._version)`` of the structure tensors, which any in-place edit
(``Z[i] = 8``, ``charge.copy_``) or re-assignment changes; a changed fingerprint falls back to the full device comparison (and
re-packs only when a value really changed). The CELL is the exception: it is copied into the packed batch on every call (a Warp
in-place cell update, as a variable-cell integrator does, is invisible to ``_version``). The cache HOLDS the fingerprinted
tensors (``fp_refs``): without the references a freed batch's block is
recycled by the caching allocator for the next same-size batch (same ``data_ptr``, ``_version`` 0), the fingerprints collide and
the new structure is silently served from the old packed batch.
"""

from __future__ import annotations

import logging

import torch

from nvalchemi_models.models.chi._backends.cute.spatial_sort import (
    hilbert_system_order,
    resort_packing,
    sort_skip_reason,
)
from nvalchemi_models.models.chi._serving.packer import ServingPacker

__all__ = [
    "MD_FOLD",
    "InputPacker",
]

logger = logging.getLogger(__name__)

MD_FOLD = True  # False: the torch glue around the release step, the reference of the folded kernels (tests patch it)


class InputPacker(ServingPacker):
    """The release front end's packer: the canonical :class:`~nvalchemi_models.models.chi._serving.packer.ServingPacker` plus the
    Hilbert placement of the atoms (:meth:`_sort_atoms`) and the MD binding (:meth:`_bind_structure` / :meth:`_bind_call`: the release plan
    reads the caller's positions and cell in place)."""

    def _bind_structure(self, packed, b: int) -> dict | None:
        """The MD binding of a repacked structure (``ServingPacker`` hook): ``md`` (the caller-row map and the persistent output buffers)
        on a CUDA runtime with a pipeline, else ``None``."""
        md = None
        # the MD glue fold (runtime.predict_release md_io); MD_FOLD False keeps the torch glue (the test / A-B reference). Only on a CUDA
        # runtime: its geom_glue launches need device tensors (a CPU runtime with a pipeline is the fake-pipeline tests' stand-in, which keeps
        # the torch glue like ``OptimizedRuntime._owned_fused``'s CPU carve-out)
        if (
            self.runtime.pipeline is not None
            and getattr(self.runtime, "device", torch.device("cpu")).type == "cuda"
            and MD_FOLD
        ):  # gradient and direct heads
            f2p = packed.flat_to_packed_index.to(torch.int64).contiguous()
            t = int(f2p.numel())
            p2f = torch.full(
                (int(packed.pos.shape[0]) * int(packed.pos.shape[1]),),
                -1,
                dtype=torch.int32,
                device=f2p.device,
            )
            p2f[f2p] = torch.arange(t, dtype=torch.int32, device=f2p.device)
            md = {"f2p": f2p, "src_map": p2f, "forces_out": torch.empty(t, 3, dtype=torch.float32, device=f2p.device),
                  "energy_out": torch.empty(b, dtype=torch.float64, device=f2p.device), "src_pos": None, "staging": None}  # fmt: skip
        return md

    def _sort_atoms(self, data, sig, packed, natoms, cell, pbc) -> None:
        """The Hilbert placement of every system's atoms inside its slots (``spatial_sort``), once per repack; a skip is said once per reason."""
        reason = sort_skip_reason(int(natoms.max()), bool(self.runtime.options.spatial_sort))
        if reason is not None:
            if reason not in self._sort_said:
                self._sort_said.add(reason)
                logger.info(
                    "nvalchemi_models.models.chi._backends.cute: spatial sort off: %s",
                    reason,
                )
            return
        order = hilbert_system_order(data.positions, sig["batch_idx"], cell, pbc)
        resort_packing(packed, order, sig["batch_idx"])

    def _bind_call(self, c: dict, data, pos: torch.Tensor) -> tuple[dict | None, dict | None]:
        """The MD binding of this call (``ServingPacker`` hook): ``(cell_fold, md_io)``; the positions scatter stays where it is ``(.., None)``."""
        md = c.get("md")
        fold = self._cell_fold(c, md, data, pos)
        if fold is not None and fold["staging"]:
            self._md_note(
                "cell_staging",
                "the caller's cell moved to new storage between calls: the fused step reads a staging copy (one small device copy per call; "
                "keep one cell tensor for MD to bind it in place)",
            )
        if md is not None and pos.dtype == torch.float32:
            io = self._md_io(md, pos)
            if fold is not None:
                io["cell_fold"] = fold
            return fold, io
        if md is not None:
            self._md_note(
                "unfused_dtype",
                f"positions are {pos.dtype}, not float32: the MD glue fold is off (torch scatter)",
            )
        return fold, None

    def _md_note(self, kind: str, msg: str) -> None:
        self.md_stats[kind] += 1
        if kind not in self._md_said:
            self._md_said.add(kind)
            logger.warning(
                "nvalchemi_models.models.chi._backends.cute: %s (counted in ChiModel.md_stats[%r])",
                msg,
                kind,
            )

    @staticmethod
    def _cell_fold(c: dict, md: dict | None, data, pos: torch.Tensor) -> dict | None:
        """The MD cell fold of this call, or None (the per-call torch refresh stays): an MD-bound call (fp32 positions) whose caller cell is
        a contiguous fp32 (B, 3, 3) and whose structure needs a per-call refresh at all (periodic axes; molecules have none). ``mode`` 1 =
        the copy (every sample fully periodic), 2 = ``fill + cell * mask`` (this repack's mask / fill, bitwise ``regularize_cells``). The
        view of the caller's storage is kept while the storage stays (so the plan's binding holds); ``state["bound"]`` is set by the runtime
        when its plan binds it (``OptimizedRuntime._bind``)."""
        if md is None or pos.dtype != torch.float32 or "cell" not in data or c.get("no_periodic"):
            return None
        cell = data["cell"]
        b = int(c["cell_mask"].shape[0])
        if cell.dtype != torch.float32 or not cell.is_contiguous() or cell.numel() != b * 9:
            return None
        f = md.get("cell_fold")

        def fold(src: torch.Tensor, staging: bool) -> dict:
            return {
                "src_cell": src, "mode": 1 if c.get("all_periodic") else 2, "mask": c["cell_mask"], "fill": c["cell_fill"],
                "state": {"bound": False}, "staging": staging,
            }  # fmt: skip

        if f is None:
            f = md["cell_fold"] = fold(
                cell.view(b, 9), False
            )  # first call: bind the caller's tensor itself
        elif f["staging"]:
            with torch.no_grad():  # the buffer is this wrapper's: the caller's cell of THIS call goes in (a changed cell value is used)
                f["src_cell"].copy_(cell.reshape(b, 9))
        elif f["src_cell"].data_ptr() != cell.data_ptr():
            # the caller's cell is other storage than the bound one (a new tensor per call, e.g. a new mapping per ASE step). The bound
            # plan holds the tensor, so a new tensor per call would rebind it every call. Switch ONCE to a buffer this wrapper owns (one
            # re-bind, then one small copy per call), as ``_md_io`` does for the positions.
            f = md["cell_fold"] = fold(cell.detach().clone().view(b, 9), True)
        return f

    def _md_io(self, md: dict, pos: torch.Tensor) -> dict:
        """The runtime's MD binding for this call. The release plan reads the caller's positions IN PLACE (no scatter, no copy) as long as
        they stay in the same storage (an MD batch's ``positions``); a call with other storage switches the binding ONCE to a staging buffer
        this wrapper owns (one copy per call from then on: never a re-plan per call)."""
        src = md["src_pos"]
        if src is None:  # first call: bind the caller's tensor itself
            src = md["src_pos"] = pos if pos.is_contiguous() else None
            if src is None:
                md["staging"] = md["src_pos"] = pos.contiguous().clone()
                src = md["src_pos"]
        elif md["staging"] is None and (pos.data_ptr() != src.data_ptr() or pos.shape != src.shape):
            md["staging"] = md["src_pos"] = (
                pos.detach().clone().contiguous()
            )  # the switch: re-binds (re-plans) once
            src = md["src_pos"]
        if md["staging"] is not None:
            self._md_note(
                "staging",
                "the caller's positions are not contiguous or moved to new storage between calls: the fused step reads a staging copy "
                "(one device copy per call; keep one Batch for MD to bind its positions in place)",
            )
            if pos.data_ptr() != src.data_ptr():
                with torch.no_grad():
                    src.copy_(pos)
        else:
            self.md_stats["bound"] += 1
        return {
            "src_pos": src,
            "src_map": md["src_map"],
            "f2p": md["f2p"],
            "forces_out": md["forces_out"],
            "energy_out": md["energy_out"],
        }
