# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The public large-system surface of the Chi model: one system split over the GPUs of a process group.

Each rank owns a block of atoms (128-atom tiles along a space-filling curve) and holds a spatial halo of the atoms within the attention
cutoff; every layer exchanges the halo's keys and values between the ranks. The energy is summed over the ranks, forces are returned for the
rank's own atoms, and stress is the model's stress output (direct heads) or the virial (gradient heads). The path runs the optimized kernels
only: whatever it cannot serve it refuses with a typed error (below), never with a torch fallback.

Launching: one process per GPU (``torchrun --nproc-per-node=<GPUs>``), each calling ``torch.distributed.init_process_group("nccl")`` and
setting its CUDA device before loading; every rank calls with the same system and its own block of atoms.

Two entry points, both on the optimized runtime of a loaded :class:`~nvalchemi_models.models.chi.ChiModel`::

    from nvalchemi_models.models.chi.domain_decomposition import DomainDecompositionOptions, load_domain_predictor

    predictor = load_domain_predictor(model, high_precision=True, device="cuda", options=DomainDecompositionOptions())
    result = predictor.predict(owned_pos, owned_z, n_total, cell, pbc, dataset_id, want_stress=True)

* ``SINGLE_CALL_MAX_ATOMS``: the most atoms (padded rows) one single-point call of the optimized runtime serves; a larger system is served by this module.
* :class:`DomainPredictor` (one point): ``owned_pos [n_i, 3]`` and ``owned_z [n_i]`` are this rank's atoms in ascending global id (rank ``r``
  owns the ids of its block of the 128-aligned partition of ``n_total``); ``cell [3, 3]``, ``pbc [3]`` and ``dataset_id [1]`` are the same on
  every rank. It returns a :class:`DomainResult`: the energy (fp64, eV, identical on every rank), the forces of this rank's atoms (eV / A)
  with their global ids and the Voigt stress (eV / A^3) when asked for.
  ``predict_all(pos, z, cell, pbc, dataset_id, want_stress=...)`` is the one-rank form: every atom of the system, in ANY order; the atoms are sorted along a
  space-filling curve inside and the forces come back in the caller's order.
* :class:`DomainForceModel` (repeated evaluation of one system whose atoms move: an integrator, an optimizer): built over a
  :class:`DomainStep` (``DomainStep(predictor.pipe, rank, world, options=options.with_static_halo(below, above))``), it is called like the
  single-GPU predictor with this rank's owned atoms as one system. Its input is the mapping of
  :func:`~nvalchemi_models.runners.make_predictor` (``atomic_numbers``, ``batch_idx``, ``positions``, ``cell``, ``pbc`` and optionally
  ``charge``, ``spin``, ``dataset_index``) and it returns the requested keys of a
  :class:`~nvalchemi_models.potentials.PotentialRequest` (``energy`` fp64 ``[1, 1]``, ``forces`` ``[N, 3]`` of the owned rows, ``stress``
  ``[1, 3, 3]``). It reuses the halo and the neighbor lists while no atom has moved past the skin, follows a changing periodic cell, and
  migrates atoms between the ranks when ``needs_atom_migration`` becomes true.

Served architectures: Blackwell (sm100 / sm103) and Hopper (sm90) are verified; Ampere (sm80) is admitted by the kernel route data. On Hopper and Ampere a layer chunk is at most 16384 rows. Other architectures (sm86,
sm89) and an installation without the CuTe DSL raise :class:`ArchitectureRefused`.

What is refused, each as a typed error that every rank raises alike:

* :class:`ArchitectureRefused`: an architecture (or an installation) whose every kernel route is not native;
* :class:`MemoryBudgetRefused`: the system or its halo does not fit the memory budget of a rank;
* :class:`AtomsPerRankRefused`: a gradient head above ``options.max_atoms_per_rank_gradient`` owned atoms per rank (use more ranks, or a
  direct-head model);
* :class:`DenseEmbeddingGroupRefused`: a gradient head with a dense embedding group on a periodic cell (the dense group is served for direct
  heads on a non-periodic system; periodic dense systems run on a single GPU);
* :class:`DomainPresetRefused`: a LoRA-variant preset on a model not loaded for that variant, a preset that routes each structure to a different
  dataset, or a call whose dataset id is not the one of the predictor's preset (``load_domain_predictor(..., preset=NAME)`` resolves the dataset id by
  name with :func:`dataset_id_of_preset` and keeps it as ``predictor.dataset_id``);
* :class:`HaloCapacityExceeded`: a halo larger than the static capacities (a :class:`DomainForceModel` grows them and retries on its own);
* :class:`StressRefused`: a stress request that the head or the cell cannot serve (a direct head without a stress output, a cell that is not
  periodic on every axis).

Also refused: an empty rank (:class:`EmptyRankRefused`).

The names of this module resolve on first use. A name whose implementation is not part of the installed release raises an
:class:`ImportError` naming it; the others are unaffected.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = (  # noqa: F822  (the names below resolve on first use)
    "ArchitectureRefused",
    "AtomsPerRankRefused",
    "DenseEmbeddingGroupRefused",
    "DomainDecompositionOptions",
    "DomainForceModel",
    "DomainPredictor",
    "DomainPresetRefused",
    "DomainResult",
    "DomainStep",
    "EmptyRankRefused",
    "HaloCapacityExceeded",
    "MemoryBudgetRefused",
    "SINGLE_CALL_MAX_ATOMS",
    "StressRefused",
    "dataset_id_of_preset",
    "load_domain_predictor",
)

_LAZY_MODULES = {
    "ArchitectureRefused": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals",
    "AtomsPerRankRefused": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals",
    "DenseEmbeddingGroupRefused": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals",
    "DomainDecompositionOptions": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.options",
    "DomainForceModel": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.force_model",
    "DomainPredictor": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.predict",
    "DomainPresetRefused": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals",
    "DomainResult": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.predict",
    "DomainStep": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.step",
    "EmptyRankRefused": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals",
    "HaloCapacityExceeded": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals",
    "MemoryBudgetRefused": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals",
    "SINGLE_CALL_MAX_ATOMS": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.predict",
    "StressRefused": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals",
    "dataset_id_of_preset": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.preset",
    "load_domain_predictor": "nvalchemi_models.models.chi._backends.cute.domain_decomposition.predict",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name and not module_name.startswith(f"{error.name}."):
            raise
        raise ImportError(
            f"{name} is not available: its implementation module {module_name} is not installed"
        ) from error
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
