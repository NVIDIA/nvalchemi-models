# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whole predictor calls of the CuTe route: positions in; energies, forces and stress out.

The runner's generic route forms float32 edge vectors, calls the energy operator and
differentiates the energy through autograd. For the plain inference request (energy,
atomic energies, forces and stress from positions, cell and lattice shifts) the CuTe
route evaluates the whole call itself, as one :class:`PositionFrame` of the engine:

- edge vectors are formed in float64 (``r_receiver - r_sender + shift @ cell``) and
  rounded once to float32 for the kernels; ``accurate`` edge preparation reads the
  float64 vectors themselves;
- the engine returns the per-edge energy gradients, from which forces are accumulated
  in float64 and the symmetric virial is reduced per system in float64;
- edge vectors, the force accumulation and the final forces and stress each take one
  kernel (kernels/frame.py) when the inputs are contiguous and 16-byte aligned, and
  the equivalent torch operations otherwise;
- the engine replays a repeated neighbor list from one CUDA Graph that holds all of it.

Outputs follow the runner's contract: ``energy`` float64 ``[B,1]``, ``atomic_energies``
float64 ``[N]``, ``forces`` float32 ``[N,3]`` and ``stress`` float32 ``[B,3,3]``
(tensile positive, zero for systems without periodic directions), detached.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from .graph import Graph

__all__ = ("PositionFrame", "frame_accepts", "frame_outputs_supported", "position_outputs")

_FRAME_OUTPUTS = frozenset({"energy", "atomic_energies", "forces", "stress"})
_ENTRIES: dict = {}  # compiled frame kernels by (kernel, variant, argument dtypes)


def _index(value: torch.Tensor) -> torch.Tensor:
    return value if value.dtype == torch.int64 else value.long()


def _kernel_ready(*tensors) -> bool:
    """Whether the frame kernels can take these tensors (``None`` entries are not passed)."""
    return all(
        t is None or (t.is_contiguous() and t.data_ptr() % 16 == 0 and t.is_cuda) for t in tensors
    )


def _launch(name: str, variant: int, args: list) -> None:
    from ..._kernels import frame as KF
    from ..._kernels._compilation import run_compiled

    key = (name, variant) + tuple(str(a.dtype) for a in args if torch.is_tensor(a))
    entry = _ENTRIES.get(key)
    if entry is None:
        make = {
            "vectors": KF.make_edge_vectors,
            "scatter": lambda _: KF.make_force_scatter(),
            "finalize": KF.make_frame_finalize,
        }[name]
        entry = _ENTRIES[key] = [make(variant), None]
    run_compiled(entry, args, ("sevennet.frame", name, variant))


def _dummy(device, dtype, *shape):
    """A placeholder argument the kernel variant does not read (no launch, also under capture)."""
    return torch.empty(shape, dtype=dtype, device=device)


class PositionFrame:
    """One predictor call around the engine (see ``engine.EdgeFrame`` for the frame protocol).

    ``live`` inputs are positions ``[N,3]``, the cell ``[B,3,3]`` (or ``None``), the edge shifts
    ``[E,3]`` (integer lattice offsets with a cell, Cartesian displacements without one, or
    ``None``) and the PBC flags ``[B,3]`` (or ``None``). The topology (``edge_index`` and the
    atoms' ``batch_idx``) is fixed for a frame and belongs to the neighbor list the plan was built
    from; it is widened to int64 only when a call runs eagerly or is captured, so a replay of a
    captured call launches nothing but the input copies and the graph.
    """

    def __init__(self, live, edge_index, batch_idx, num_systems, *, forces, stress):
        positions, cell, shifts, pbc = live
        self.live = live
        self.edge_index, self.batch_idx = edge_index, batch_idx
        self.num_systems = num_systems
        self.forces, self.stress = forces, stress
        self.key = (
            "positions",
            tuple(None if value is None else value.dtype for value in live),
            forces,
            stress,
        )
        self._topology = None
        self._vectors = None

    def topology(self):
        """(sender, receiver, system of every edge or None for one system), int64."""
        if self._topology is None:
            sender, receiver = _index(self.edge_index[0]), _index(self.edge_index[1])
            edge_system = (
                None if self.num_systems == 1 else _index(self.batch_idx).index_select(0, sender)
            )
            self._topology = (sender, receiver, edge_system)
        return self._topology

    def owned(self):
        """A frame whose topology tensors are private copies (a capture outlives the caller's)."""
        frame = PositionFrame(
            self.live,
            self.edge_index,
            self.batch_idx,
            self.num_systems,
            forces=self.forces,
            stress=self.stress,
        )
        frame._topology = tuple(None if t is None else t.clone() for t in self.topology())
        frame._vectors = self._vectors
        return frame

    def vectors(self):
        """Edge vectors in the engine's convention (``r_sender - r_receiver - shift @ cell``), float64."""
        if self._vectors is None:
            self._vectors = self._edge_vectors(*self.live)
        return self._vectors

    def _edge_vectors(self, positions, cell, shifts, pbc):
        del pbc
        from ..._kernels import frame as KF

        sender, receiver, edge_system = self.topology()
        E = sender.shape[0]
        if shifts is None:
            mode = KF.NO_SHIFTS
        elif cell is None:
            mode = KF.CARTESIAN
        else:
            mode = KF.ONE_CELL if edge_system is None else KF.CELLS
        cell9 = None if cell is None else cell.reshape(-1, 9)
        if E and _kernel_ready(positions, cell9, shifts, sender, receiver, edge_system):
            dev = positions.device
            vec = torch.empty(E, 3, dtype=torch.float64, device=dev)
            _launch(
                "vectors",
                mode,
                [
                    positions,
                    _dummy(dev, torch.float64, 1, 9) if cell9 is None else cell9,
                    _dummy(dev, torch.float64, 1, 3) if shifts is None else shifts,
                    sender,
                    receiver,
                    _dummy(dev, torch.int64, 1) if edge_system is None else edge_system,
                    vec,
                    E,
                ],
            )
            return vec
        p = positions.to(torch.float64)
        vec = p.index_select(0, sender) - p.index_select(0, receiver)
        if shifts is None:
            return vec
        s = shifts.to(torch.float64)
        if cell is None:  # Cartesian image displacements
            return vec - s
        c = cell.to(torch.float64)
        if edge_system is None:  # one system: the same cell for every edge
            rows = c[0]
            disp = s[:, 0:1] * rows[0] + s[:, 1:2] * rows[1] + s[:, 2:3] * rows[2]
        else:
            rows = c.reshape(-1, 9).index_select(0, edge_system)
            disp = s[:, 0:1] * rows[:, 0:3] + s[:, 1:2] * rows[:, 3:6] + s[:, 2:3] * rows[:, 6:9]
        # elementwise and sign-symmetric: an edge and its reverse image stay exactly opposite
        return vec - disp

    def run(self, engine, plan, positions, cell, shifts, pbc):
        """(energy [B,1] f64, atomic energies [N] f64, forces [N,3] f32 or None, stress [B,3,3] f32 or None)."""
        sender, receiver, _ = self.topology()
        if self._vectors is not None and all(
            a is b for a, b in zip((positions, cell, shifts, pbc), self.live)
        ):
            vec = self._vectors  # an eager call of the frame's own inputs: formed for its plan
        else:
            vec = self._edge_vectors(positions, cell, shifts, pbc)
        unit = torch.ones(self.num_systems, dtype=torch.float64, device=vec.device)
        energy, atomic, grad = engine._fast(plan, vec, unit)  # grad = dE/d(engine vector)
        forces = stress = None
        cell9 = None if cell is None else cell.reshape(-1, 9)
        flags = None if pbc is None else pbc.reshape(-1, 3)
        if flags is not None and flags.dtype == torch.bool:
            flags = flags.view(torch.uint8)
        if (self.forces or self.stress) and _kernel_ready(grad, sender, receiver, cell9, flags):
            forces, stress = self._derivatives(vec, grad, positions.shape[0], cell9, flags)
            return energy.unsqueeze(-1), atomic, forces, stress
        if self.forces:
            g = grad.to(torch.float64)
            total = torch.zeros(positions.shape[0], 3, dtype=torch.float64, device=vec.device)
            total.index_add_(0, receiver, g).index_add_(0, sender, -g)
            forces = total.to(torch.float32)
        if self.stress:
            stress = self._stress(vec, grad.to(torch.float64), cell, pbc)
        return energy.unsqueeze(-1), atomic, forces, stress

    def _derivatives(self, vec, grad, n_atoms, cell9, flags):
        """(forces [N,3] f32 or None, stress [B,3,3] f32 or None) with the frame kernels."""
        sender, receiver, edge_system = self.topology()
        dev, f64, f32 = vec.device, torch.float64, torch.float32
        E, B = grad.shape[0], self.num_systems
        total = torch.zeros(n_atoms, 3, dtype=f64, device=dev) if self.forces else None
        if self.forces and E:
            _launch("scatter", 0, [grad, sender, receiver, total, E])
        virial = None
        if self.stress:
            g = grad.to(f64)
            if edge_system is None:
                virial = (vec.mT @ g).reshape(1, 9)
            else:
                per_edge = (vec[:, :, None] * g[:, None, :]).reshape(-1, 9)
                virial = torch.zeros(B, 9, dtype=f64, device=dev).index_add_(
                    0, edge_system, per_edge
                )
        forces = torch.empty(n_atoms, 3, dtype=f32, device=dev) if self.forces else None
        stress = torch.empty(B, 9, dtype=f32, device=dev) if self.stress else None
        n_f, n_s = (n_atoms if self.forces else 0), (B if self.stress else 0)
        if max(n_f, n_s):
            _launch(
                "finalize",
                int(flags is not None),
                [
                    total if total is not None else _dummy(dev, f64, 1, 3),
                    forces if forces is not None else _dummy(dev, f32, 1, 3),
                    virial if virial is not None else _dummy(dev, f64, 1, 9),
                    cell9 if cell9 is not None and self.stress else _dummy(dev, f64, 1, 9),
                    flags if flags is not None else _dummy(dev, torch.uint8, 1, 3),
                    stress if stress is not None else _dummy(dev, f32, 1, 9),
                    n_f,
                    n_s,
                    max(n_f, n_s),
                ],
            )
        return forces, None if stress is None else stress.view(B, 3, 3)

    def _stress(self, vec, grad, cell, pbc):
        """Symmetric virial over each system's edges divided by the cell volume (unit volume and zero
        stress for systems without periodic directions), as the runner's edge-virial route."""
        edge_system = self.topology()[2]
        if edge_system is None:
            virial = (vec.mT @ grad).unsqueeze(0)
        else:
            per_edge = (vec[:, :, None] * grad[:, None, :]).reshape(-1, 9)
            virial = torch.zeros(self.num_systems, 9, dtype=torch.float64, device=vec.device)
            virial = virial.index_add_(0, edge_system, per_edge).view(-1, 3, 3)
        virial = (virial + virial.mT) * 0.5
        c = cell.to(torch.float64)
        volume = torch.linalg.cross(c[:, 0], c[:, 1], dim=-1).mul(c[:, 2]).sum(-1).abs()
        if pbc is not None:
            active = pbc.any(-1)
            volume = torch.where(active, volume, torch.ones_like(volume))
            virial = virial * active[:, None, None]
        return (virial / volume[:, None, None]).to(torch.float32)


def frame_accepts(batch: Mapping[str, torch.Tensor], *, stress: bool) -> bool:
    """Whether a position-mode batch is inside the frame's contract.

    Outside it (the runner then uses its generic route): supplied edge vectors or distances,
    positions or a cell that carry a caller graph, a missing cell for stress, integer shifts
    without a cell, an omitted ``batch_ptr``, an empty system, or a non-CUDA batch.
    """
    positions, edge_index = batch.get("positions"), batch.get("edge_index")
    if (
        not isinstance(positions, torch.Tensor)
        or not isinstance(edge_index, torch.Tensor)
        or not isinstance(batch.get("batch_ptr"), torch.Tensor)
        or "edge_vectors" in batch
        or "edge_distances" in batch
        or positions.requires_grad
        or not positions.is_cuda
        or positions.shape[0] == 0
    ):
        return False
    cell, shifts = batch.get("cell"), batch.get("edge_shifts")
    if stress and cell is None:
        return False
    if cell is None:
        return shifts is None or shifts.is_floating_point()
    return not cell.requires_grad and (shifts is None or not shifts.is_floating_point())


def position_outputs(
    engine, batch: Mapping[str, torch.Tensor], announced, modal, *, request, forces, stress
):
    """Evaluate the requested outputs of an accepted position-mode batch (:func:`frame_accepts`)
    through a :class:`PositionFrame`. ``announced`` is the operator's (revision, images, verify) and
    ``modal`` the task of every system ``[B]`` (int64)."""
    positions, edge_index = batch["positions"], batch["edge_index"]
    num_systems = batch["batch_ptr"].shape[0] - 1
    revision, images, verify = announced
    # index tensors as prepared: a reused plan does not read them, and planning widens them
    graph = Graph(
        edge_vec=None,
        dst=edge_index[1],
        src=edge_index[0],
        Z=batch["atomic_numbers"],
        batch=batch["batch_idx"],
        modal=modal,
        volume=None,
        n_struct=num_systems,
        revision=revision,
        images=images,
        verify=verify,
    )
    frame = PositionFrame(
        (positions, batch.get("cell"), batch.get("edge_shifts"), batch.get("pbc")),
        edge_index,
        batch["batch_idx"],
        num_systems,
        forces=forces,
        stress=stress,
    )
    energy, atomic, force_value, stress_value = engine(graph, frame)
    values = {
        "energy": energy,
        "atomic_energies": atomic,
        "forces": force_value,
        "stress": stress_value,
    }
    return {name: values[name] for name in sorted(request.outputs)}


def frame_outputs_supported(request) -> bool:
    """Whether a request is one the position frame evaluates (direct energies and their first derivatives)."""
    return bool(request.outputs) and request.outputs <= _FRAME_OUTPUTS
