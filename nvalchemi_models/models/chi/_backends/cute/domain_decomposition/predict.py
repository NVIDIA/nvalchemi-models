# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Large systems on several GPUs through the optimized runtime: one system is split over the ranks of a process group (``torchrun``) and every rank hands
in ONLY its own atoms.

    predictor = load_domain_predictor(model, high_precision=True)     # after dist.init_process_group("nccl")
    res = predictor.predict(owned_pos, owned_z, n_total, cell, pbc, dataset_id)   # energy, forces of the owned atoms, stress

The entry points do not change when the step's internals grow: the scope refusals live in :meth:`DomainPredictor.check_scope`, the only place that names
a size limit; the step itself refuses an architecture it does not serve (:func:`~.step.arch_error`) and a decomposition that does not fit a budget.
Large systems fragment the CUDA caching allocator: run with the allocator's expandable segments configured in the launch environment.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from ..loader import load_release
from ..periodic_dense.step import list_cutoff_eff
from ..planning.contracts import MAX_ROWS as SINGLE_CALL_MAX_ATOMS
from ..planning.route_report import RuntimeRefused, record_refusal
from .context import partition_rows
from .options import DomainDecompositionOptions
from .preset import dataset_id_of_preset, serving_module
from .refusals import AtomsPerRankRefused, DomainPresetRefused
from .step import DomainStep, arch_error, check_supported_scope

__all__ = ["SINGLE_CALL_MAX_ATOMS", "DomainPredictor", "DomainResult", "load_domain_predictor"]
# SINGLE_CALL_MAX_ATOMS: the most atoms (padded rows) one single-point call serves; above it a system runs through this module

log = logging.getLogger(__name__)


@dataclass
class DomainResult:
    """Per rank: ``energy`` is the system's energy (fp64, eV, identical on every rank); ``forces (n_real, 3)`` the forces of this rank's atoms (eV / A) and
    ``gids`` their global ids (row ``i`` = atom ``gids[i]``); ``stress (6,)`` Voigt (eV / A^3, identical on every rank) when asked for and the model has a
    stress output."""

    energy: Tensor
    forces: Tensor
    gids: Tensor
    stress: Tensor | None = None


def check_multiplicity(multiplicity, spin) -> None:
    """``multiplicity`` is the spin multiplicity 2S + 1 (1 = singlet, the default). The public ``spin`` of a Chi mapping is 2S and is NOT accepted
    here: passing it unconverted would hit the spin embedding's unknown-spin value (0) or shift every state by one."""
    if spin is not None:
        raise TypeError(
            "predict(spin=...) is not accepted: the domain route takes the spin MULTIPLICITY 2S + 1 as multiplicity= (1 = singlet); "
            "the public spin of a Chi mapping is 2S, so pass multiplicity = spin + 1"
        )
    if multiplicity is not None and int(torch.as_tensor(multiplicity).reshape(-1).min()) < 1:
        raise ValueError(
            "multiplicity must be >= 1 (1 = singlet): 0 is the spin embedding's unknown-spin value, not a singlet"
        )


class DomainPredictor:
    """The predict front end of a domain-decomposed system: owns the :class:`~.step.DomainStep` of this rank, built on the optimized runtime's pipeline
    (the runtime itself never imports this module)."""

    def __init__(
        self,
        runtime,
        options: DomainDecompositionOptions,
        rank: int,
        world: int,
        group: Any = None,
        dataset_id: int | None = None,
    ) -> None:
        self.dataset_id = dataset_id  # the dataset of the preset the predictor was loaded for (None: no preset, every call names its dataset)
        self.rt, self.options, self.rank, self.world, self.group = (
            runtime,
            options,
            rank,
            world,
            group,
        )
        self.pipe = runtime.pipeline
        self._step: DomainStep | None = None
        self._refuse_unserved_arch()

    def _refuse_unserved_arch(self) -> None:
        """The step is served on the architectures whose every internal it calls is native; elsewhere it would run torch reference stages (a silent route),
        so it is refused."""
        err = arch_error(self.pipe, "DomainPredictor")
        if err is not None:
            record_refusal(err)
            raise err

    # ------------------------------------------------------------------------------------------ scope
    @property
    def gradient(self) -> bool:
        return self.pipe.spec.head_kind == "gradient"

    def owned_atoms_per_rank(self, n_total: int) -> int:
        """The largest owned block over the ranks (128-atom tiles; the partition is deterministic, no collective)."""
        bounds = partition_rows(int(n_total), self.world)
        return max(bounds[r + 1] - bounds[r] for r in range(self.world))

    def check_scope(
        self, n_total: int, pbc: Tensor, dataset_id: Tensor, *, want_stress: bool = False
    ) -> None:
        """Refuse what the domain-decomposed path does not cover, with the remedy. Host-only, no collective, so every rank raises alike.

        * gradient heads above ``options.max_atoms_per_rank_gradient`` owned atoms per rank (use more ranks, or a direct-head export);
        * a stress request on a model without a stress output;
        * the dense (30 A) embedding group: direct heads, non-periodic only (periodic dense / gradient dense: refused);
        * a non-periodic cell without live dense heads, or a partially periodic cell with them.

        The dense-live column bound is checked later, in the step, on the real column count (``ColumnCapacityExceeded``)."""
        spec = self.pipe.spec
        self._refuse_unserved_arch()
        if self.dataset_id is not None and int(dataset_id.reshape(-1)[0]) != self.dataset_id:
            exc = DomainPresetRefused(
                f"DomainPredictor: the call names dataset id {int(dataset_id.reshape(-1)[0])}, the predictor was loaded for the preset whose dataset id is "
                f"{self.dataset_id} (predictor.dataset_id)",
                code="preset_dataset_mismatch",
            )
            record_refusal(exc)
            raise exc
        owned = self.owned_atoms_per_rank(n_total)
        cap = self.options.max_atoms_per_rank_gradient
        if self.gradient and owned > cap:
            exc = AtomsPerRankRefused(owned, cap, int(n_total), self.world, entry="DomainPredictor")
            record_refusal(exc)
            raise exc
        if want_stress and not spec.with_stress:
            raise ValueError("stress requested but this model has no stress output")
        ds = dataset_id.reshape(-1)[:1].long()
        hm = self.pipe.embedding_w["dataset_head_mask"][ds].reshape(1, -1).float()
        check_supported_scope(
            spec,
            self.pipe.embedding_w,
            pbc,
            ds,
            hm,
            allow_long_range=not self.gradient,
            list_cutoff=list_cutoff_eff(self.pipe),
        )

    # ------------------------------------------------------------------------------------------ step
    def _make_step(self) -> DomainStep:
        return DomainStep(self.pipe, self.rank, self.world, self.group, options=self.options)

    def predict(
        self, owned_pos: Tensor, owned_z: Tensor, n_total: int, cell: Tensor, pbc: Tensor, dataset_id: Tensor, *,
        want_stress: bool = False, charge=None, multiplicity=None, spin=None,
    ) -> DomainResult:  # fmt: skip
        """One point. ``owned_pos (n_i, 3)`` / ``owned_z (n_i,)`` are THIS rank's atoms in ascending global id (rank ``r`` owns the ids ``[row0, row0 + n_i)``
        of the 128-aligned partition of ``n_total``, ``DomainContext.build(rank, world, n_total)``); any ``n_total`` is accepted. ``cell (3, 3)``, ``pbc (3,)``,
        ``dataset_id (1,)`` are the same on every rank. Direct heads give the predicted (non-conservative) forces of the owning slot, gradient heads
        ``-dE/dpos``; stress is the model's stress output (direct) or the virial (gradient)."""
        check_multiplicity(multiplicity, spin)
        self.check_scope(n_total, pbc, dataset_id, want_stress=want_stress)
        if self._step is None:
            self._step = self._make_step()
        step = self._step
        ds = dataset_id.reshape(-1)[:1].long()
        slot = int(self.pipe.head_w.dataset_to_slot[ds[0]])
        with torch.no_grad() if not self.gradient else contextlib.nullcontext():
            if self.gradient:
                out = step.run_gradient_local(
                    owned_pos,
                    owned_z,
                    n_total,
                    cell,
                    pbc,
                    ds,
                    charge,
                    multiplicity,
                    want_stress=want_stress,
                )
                f, st = out.forces, out.stress
            else:
                out = step.run_local(
                    owned_pos, owned_z, n_total, cell, pbc, ds, charge, multiplicity
                )
                f, st = (
                    out.forces[:, slot],
                    (
                        out.stress[slot, 0]
                        if out.stress is not None and out.stress.dim() == 3
                        else out.stress
                    ),
                )
        e = out.energy.double().reshape(-1, out.energy.shape[-1])[0, slot]
        if st is not None and st.dim() == 2:
            st = st[0]
        return DomainResult(e, f.detach(), out.gids, st if want_stress else None)

    def predict_all(
        self, pos: Tensor, z: Tensor, cell: Tensor, pbc: Tensor, dataset_id: Tensor, *,
        want_stress: bool = False, charge=None, multiplicity=None, spin=None,
    ) -> DomainResult:  # fmt: skip
        """One whole system on a ONE-rank predictor, its atoms in ANY order. ``pos (n, 3)`` / ``z (n,)`` are all the atoms in the caller's order; they are sorted along a
        space-filling curve inside (the compact blocks the step needs) and the forces come back in the CALLER's order (``gids`` is ``arange(n)``). Everything else is
        :meth:`predict`'s: ``cell (3, 3)``, ``pbc (3,)``, ``dataset_id (1,)``, the energy (fp64), the Voigt stress."""
        if self.world != 1:
            raise ValueError(
                f"predict_all serves a whole system on one rank (this predictor has {self.world}); give each rank its block to predict()"
            )
        from nvalchemi_models.models.chi._backends.cute.spatial_sort import hilbert_system_order

        n = int(pos.shape[0])
        order = hilbert_system_order(
            pos,
            torch.zeros(n, dtype=torch.long, device=pos.device),
            cell.reshape(1, 3, 3),
            pbc.reshape(1, 3),
        )
        res = self.predict(
            pos[order],
            z[order],
            n,
            cell,
            pbc,
            dataset_id,
            want_stress=want_stress,
            charge=charge,
            multiplicity=multiplicity,
            spin=spin,
        )
        forces = torch.empty_like(res.forces)
        forces[order[res.gids.long()]] = res.forces
        return DomainResult(
            res.energy,
            forces,
            torch.arange(n, dtype=res.gids.dtype, device=forces.device),
            res.stress,
        )


def load_domain_predictor(
    model: Any,
    high_precision: bool = False,
    device: str | torch.device = "cuda",
    *,
    options: DomainDecompositionOptions | None = None,
    group: Any = None,
    preset: str | None = None,
    **runtime_overrides: Any,
) -> DomainPredictor:
    """Load a model for large-system use on the ranks of the initialised process group (``torchrun``, one GPU per rank): the optimized runtime
    (``load_release``: ``model``, ``high_precision``, ``device`` and ``runtime_overrides`` as there) and the predictor over its pipeline. The optimized
    kernel package is required: a missing package or a model outside the pipeline's contract raises there (there is no torch-reference path at this size)."""
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "load_domain_predictor: initialise the process group first (dist.init_process_group('nccl') under torchrun)"
        )
    opts = options if options is not None else DomainDecompositionOptions()
    model = serving_module(
        model
    )  # a ChiModel serves its own copy (a LoRA preset's adapter folded in), not the base weights
    ds = (
        None
        if preset is None
        else dataset_id_of_preset(model, preset, entry="load_domain_predictor")
    )
    rt = load_release(model, high_precision, device, preset=preset, **runtime_overrides)
    if rt.pipeline is None:
        exc = RuntimeRefused(
            f"load_domain_predictor: no optimized pipeline ({rt.unavailable_reason})",
            code="no_optimized_pipeline",
            entry="load_domain_predictor",
        )
        record_refusal(exc)
        raise exc
    return DomainPredictor(
        rt, opts, dist.get_rank(group), dist.get_world_size(group), group, dataset_id=ds
    )
