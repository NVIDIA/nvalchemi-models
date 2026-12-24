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

"""Test / smoke systems for inference: one crystal or molecule as a ``_batches.SystemData``
(:func:`make_system`, Morton-sorted for the list kernels' tiles), packed as the ONE pack the list kernels take
(:func:`pack_systems`), from a namespace with the smokes' CLI fields (:func:`builder_args` makes one with their
defaults, so a script hands its parsed ``argparse`` namespace straight in).
"""

from __future__ import annotations

import math
import types

import torch

from nvalchemi_models.models.chi._serving.granule import pack_rows

__all__ = ["builder_args", "make_system", "pack_systems"]


def builder_args(**overrides) -> types.SimpleNamespace:
    """The namespace the builders read, with the dev parity smokes' CLI defaults except the system size (100
    atoms); ``n_padded`` defaults to :func:`nvalchemi_models.models.chi._serving.granule.pack_rows` (64 rows up to 64 atoms, else a multiple of 128)."""
    ns = {
        "n_atoms": 100,
        "mode": "crystal",
        "density": 0.08,
        "hidden": 256,
        "intermediate": 1024,
        "layers": 4,
        "seed": 0,
        "grad_force": False,
        "structure": "random",
        "spacing": None,
        "jitter": 0.05,
        "elements": None,
        "zmax": 20,
        "no_morton": False,
        "dense_heads": "auto",
        "list_slots": None,
        "checkpoint": None,
        "dataset_name": "test_ds",
        "dataset_id": 0,
        # the spin MULTIPLICITY of the built system (1 = closed shell; 0 would be the model's unknown-spin sentinel) and its charge
        "spin": 1.0,
        "charge": 0.0,
        **overrides,
    }
    ns.setdefault("n_padded", pack_rows(ns["n_atoms"]))
    return types.SimpleNamespace(**ns)


def make_system(args, device):
    """One system of ``args.n_atoms`` atoms as a ``_batches.SystemData`` on ``device``: a crystal (periodic cube) or a molecule (no
    pbc, 300 A box) with ``args.structure`` positions -- uniform random, a rattled simple-cubic lattice or a rattled FCC
    crystal -- Morton-sorted unless ``args.no_morton``, stamped ``dataset_id = args.dataset_id``."""
    from tests.models.chi._batches import system_data

    g = torch.Generator().manual_seed(args.seed)
    n = args.n_atoms
    side = (n / args.density) ** (1.0 / 3.0)
    structure = getattr(args, "structure", "random")
    if structure == "fcc":
        # a rattled FCC crystal (conventional cubic cell a = --spacing, default Cu 3.615 A; --jitter A): the
        # near-equilibrium structure the precision study needs -- forces are small and physical, so the metrics
        # compare precisions on realistic force magnitudes instead of the 0.3 A-pair tail of random positions.
        # n atoms = the first n sites of an m^3 block of cells (a partial top layer = a slab surface when n < 4 m^3).
        a = float(args.spacing) if args.spacing is not None else 3.615
        jitter = float(args.jitter)
        m = int(math.ceil((n / 4.0) ** (1.0 / 3.0)))
        side = m * a
        axes = (torch.arange(m, dtype=torch.float64),) * 3
        corners = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 1, 3)
        basis = torch.tensor(
            [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=torch.float64
        )
        pos = ((corners + basis) * a).reshape(-1, 3)[:n] + a / 4
        pos = pos + torch.randn(n, 3, generator=g, dtype=torch.float64) * jitter
        if args.mode == "crystal":
            cell = torch.eye(3, dtype=torch.float64) * side
            pbc = True
        else:
            cell = torch.eye(3, dtype=torch.float64) * (side + 300.0)
            pos = pos + 150.0
            pbc = False
    elif structure == "lattice":
        # a rattled simple-cubic lattice (spacing --spacing A, jitter --jitter A): physically plausible distances for a
        # TRAINED model, where uniformly random positions put atoms at 0.3 A and the forces of those pairs dominate
        m = int(math.ceil(n ** (1.0 / 3.0)))
        spacing = float(args.spacing) if args.spacing is not None else 2.9
        jitter = float(args.jitter)
        side = m * spacing
        axes = (torch.arange(m, dtype=torch.float64),) * 3
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        pos = (
            grid[:n] * spacing
            + spacing / 2
            + torch.randn(n, 3, generator=g, dtype=torch.float64) * jitter
        )
        if args.mode == "crystal":
            cell = torch.eye(3, dtype=torch.float64) * side
            pbc = True
        else:
            cell = torch.eye(3, dtype=torch.float64) * (side + 300.0)
            pos = pos + 150.0
            pbc = False
    elif args.mode == "crystal":
        cell = torch.eye(3, dtype=torch.float64) * side
        pos = torch.rand(n, 3, generator=g, dtype=torch.float64) @ cell
        pbc = True
    else:
        cell = torch.eye(3, dtype=torch.float64) * 300.0
        pos = torch.rand(n, 3, generator=g, dtype=torch.float64) * side + 150.0 - side / 2
        pbc = False
    elements = getattr(args, "elements", None)
    if not elements and structure == "fcc":
        elements = "29"  # Cu unless told otherwise: a single-element FCC metal
    if elements:
        zs = torch.tensor([int(e) for e in str(elements).split(",")])
        z = zs[torch.randint(0, len(zs), (n,), generator=g)]
    else:
        z = torch.randint(1, int(getattr(args, "zmax", 20)), (n,), generator=g)
    if not args.no_morton:
        # the list kernels' 128-atom tiles must be spatially compact (tile_geometry.morton_perm): a random atom order
        # makes the dense group's tile CSR dense and the attention O(N^2)
        from nvalchemi_models.models.chi._geometry.tiles.boxes import morton_perm

        perm = morton_perm(pos.to(torch.float32))
        pos, z = pos[perm], z[perm]
    dt = torch.float32
    data = system_data(
        positions=pos.to(dt).to(device),
        atomic_numbers=z.to(device),
        cell=cell.to(dt).unsqueeze(0).to(device),
        pbc=torch.full((1, 3), bool(pbc), dtype=torch.bool, device=device),
        charge=torch.full((1, 1), float(getattr(args, "charge", 0.0)), device=device),
        spin=torch.full((1, 1), float(getattr(args, "spin", 1.0)), device=device),
        energy=torch.zeros(1, 1, dtype=dt, device=device),
        forces=torch.zeros((n, 3), dtype=dt, device=device),
        # the model's dataset_id namespace is sorted(dataset_list): the id of the picked dataset (pick_dataset), NOT 0 -- with
        # id 0 a trained multi-slot export ran the molecule as its first (periodic) dataset: dense heads masked off and the
        # routed backward writing that dataset's slot, so the read slot's forces were exactly zero
        dataset_id=torch.full(
            (1, 1), int(getattr(args, "dataset_id", 0)), dtype=torch.long, device=device
        ),
    )
    return data


def pack_systems(samples, n_padded: int, *, dataset_name: str = "test_ds"):
    """``samples`` (one ``SystemData`` or a list) as ONE ``n_padded``-atom pack, the shape the list kernels take;
    ``dataset_name`` labels the batch's ``meta`` (the export's normaliser row, else the fixture's ``test_ds``)."""
    from nvalchemi_models.models.chi._inputs.packing import pack_batch
    from tests.models.chi._batches import stack_systems

    samples = list(samples) if isinstance(samples, (list, tuple)) else [samples]
    return pack_batch(
        stack_systems(samples),
        max_atoms_per_pack=n_padded,
        fixed_num_packs=1,
        max_num_samples=len(samples),
        dataset_id_to_name={0: dataset_name},
    )
