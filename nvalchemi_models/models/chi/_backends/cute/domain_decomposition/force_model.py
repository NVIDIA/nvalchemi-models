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
"""A force model over the domain-decomposition predict path, for repeated evaluation of one system whose atoms move.

:class:`DomainForceModel` is called like the single-GPU Chi predictor, with this rank's OWNED atoms as the batch (``N`` owned atoms, one system,
``B = 1``). A caller (an integrator, an optimizer, a driver of its own) updates the owned positions (and, for a periodic system, the cell)
between calls.

Inputs: a mapping of ``str`` to tensor with ``atomic_numbers [N]``, ``batch_idx [N]``, ``positions [N, 3]`` (float32 Angstrom; a float64
caller state is also read), ``cell [B, 3, 3]`` (Angstrom), ``pbc [B, 3]`` (bool) and, optionally, ``charge [B]`` (total charge, e),
``spin [B]`` (twice the spin, 2S, converted once to the spin multiplicity 2S + 1) and ``dataset_index [B]``. A missing ``charge`` / ``spin`` /
``dataset_index`` takes the constructor's value (``dataset_index`` is read when an epoch is prepared).

Outputs: a mapping with only the requested keys of the :class:`~nvalchemi_models.potentials.PotentialRequest` (default energy and
forces): ``energy`` float64 ``[B, 1]`` eV, ``forces`` float32 ``[N, 3]`` eV / Angstrom (this rank's rows), ``stress`` float32 ``[B, 3, 3]``
eV / Angstrom^3 (tensile-positive; gradient heads with a stress output and a fully periodic cell).

Refusals are typed (:class:`~.refusals.StressRefused` for a stress request a direct head, a spec without the stress
output or a cell that is not periodic on every axis cannot serve; ``ValueError`` for an output name outside energy / forces / stress and
for a negative ``spin``).

The model keeps the state that is worth reusing from call to call: the prepared epoch of :class:`~.step.DomainStep` (the
halo plan and the neighbor lists selected a skin beyond the reach) and the static halo capacities. It never reshapes the caller's rows.

What a call does:

* The first call prepares the epoch at the given positions. The halo capacities start small and grow on the first overflow to the largest halo
  needed times ``options.halo_capacity_margin`` (one factor for every growth); an overflow is raised on every rank alike
  (:class:`~.refusals.HaloCapacityExceeded`), the capacities grow and the epoch is prepared again, at most
  ``_STATIC_CAPACITY_ATTEMPTS`` times.
* A later call reuses the epoch while no atom of any rank has moved more than the epoch budget (``skin / 2``, less the share of a cell strain);
  past it the step re-selects the halo in place (:meth:`DomainStep.halo_budget`). A halo that outgrows the capacities then re-prepares the epoch with
  grown capacities and the force call is retried.
* A periodic system's cell may change between calls. The cell the epoch was prepared at is kept with the integer lattice coefficients of the
  wrap shifts, and every call re-forms the shifts at the current cell, updates the cell tensor in place and tells the step the strain since
  the epoch (the criterion of :meth:`DomainStep.halo_budget`).

The atoms leave their rank's box as they move. That only costs halo size, never correctness; :attr:`DomainForceModel.needs_atom_migration` becomes
true when the step had to re-select the halo or the capacities grew, and :meth:`DomainForceModel.migrate_atoms` migrates the atoms to the rank of their
new compact box (a distributed orthogonal recursive bisection, :func:`migrate_atoms`) and renumbers them along the Hilbert curve of that box. The
caller refills its tensors with the returned rows (the owned row count is constant) and the next call prepares a new epoch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn

from nvalchemi_models.potentials import PotentialRequest

from ...._geometry.lattice_geom import wrap_shift
from ...._geometry.tiles.boxes import box_cells, hilbert_index
from .context import check_no_empty_rank, partition_rows
from .refusals import HaloCapacityExceeded, StressRefused, refuse_stress
from .step import DomainStep

__all__ = [
    "DomainForceModel",
    "StressRefused",
    "hilbert_sort_keys",
    "migrate_atoms",
    "voigt_to_matrix",
    "wrap_from_integers",
    "wrap_integers",
]

_KEY_BITS = 62
_BISECTION_COORDINATE_BITS = (
    30  # quantisation of the bisection key: 2^30 levels across a group's extent
)
_STATIC_CAPACITY_ATTEMPTS = 4
_OUTPUT_NAMES = frozenset({"energy", "forces", "stress"})
_HALO_CAPACITY_TILE = 128  # added to every grown capacity
VOIGT_PAIRS = (
    (0, 0),
    (1, 1),
    (2, 2),
    (1, 2),
    (0, 2),
    (0, 1),
)  # the step's stress order (ASE): xx, yy, zz, yz, xz, xy


# ---------------------------------------------------------------------------------------------------- re-partition
def _id_bits(uid: Tensor, n_total: int) -> int:
    """Bits of the atom-id field of a sort key: enough for ``n_total`` and the largest id present (a caller's persistent ids need not be
    below ``n_total``; a too-narrow field would bleed id bits into the spatial key). One host read."""
    hi = int(uid.max()) + 1 if uid.numel() else 1
    return max(1, (max(int(n_total), hi) - 1).bit_length())


def hilbert_sort_keys(pos: Tensor, uid: Tensor, n_total: int) -> Tensor:
    """Unique int64 key per atom: the Hilbert index of the position on the box-cell grid over the bounding box of ``pos`` itself (every
    axis scaled to its own extent) in the high bits, the persistent atom id in the low bits."""
    id_bits = _id_bits(uid, n_total)
    curve_bits = min(21, (_KEY_BITS - id_bits) // 3)
    if int(pos.shape[0]) == 0:
        return uid.long().clone()
    cells = box_cells(pos.double(), curve_bits)
    return (hilbert_index(cells, curve_bits) << id_bits) | uid.long()


def _bisection_destinations(
    pos: Tensor, uid: Tensor, cell: Tensor, n_total: int, world: int, group: Any
) -> Tensor:
    """Destination rank of every local atom under a distributed orthogonal recursive bisection.

    Level by level every rank group ``[r0, r1)`` is cut along its longest extent (fractional coordinates times the cell's perpendicular
    widths, extents all-reduced) so that the lower half holds exactly ``partition_rows`` bounds[rm] - bounds[r0] atoms. The cut is found
    by bisection on a unique int64 key (quantised coordinate, then uid) with the per-group counts all-reduced: one ``(groups,)``
    all-reduce per bisection step for every group of the level at once. The leaves are compact boxes, so the halo is a box shell.
    """
    dev = pos.device
    bounds = partition_rows(int(n_total), world)
    inv = torch.linalg.inv(cell.to(torch.float64))
    frac = pos.double() @ inv
    width = 1.0 / inv.norm(dim=0)  # perpendicular width along each fractional axis (A)
    lo_r = torch.zeros(
        pos.shape[0], dtype=torch.long, device=dev
    )  # each atom's current group [lo_r, hi_r)
    hi_r = torch.full_like(lo_r, world)
    uid64 = uid.long()
    id_bits = max(1, (int(n_total) - 1).bit_length())
    while True:
        active = (
            sorted(
                {
                    (int(a), int(b))
                    for a, b in torch.stack([lo_r, hi_r], 1).unique(dim=0).tolist()
                    if b - a > 1
                }
            )
            if pos.shape[0]
            else []
        )
        # every rank walks the same groups: all-reduce the open group ends (a group is named by its first rank)
        ends = torch.zeros(world, dtype=torch.long, device=dev)
        for a, b in active:
            ends[a] = b
        if world > 1:
            dist.all_reduce(ends, op=dist.ReduceOp.MAX, group=group)
        groups = [(r0, int(ends[r0])) for r0 in range(world) if int(ends[r0]) - r0 > 1]
        if not groups:
            return lo_r
        group_of = torch.full_like(lo_r, -1)
        for k, (r0, _r1) in enumerate(groups):
            group_of[lo_r == r0] = k
        n_groups = len(groups)
        sel = group_of >= 0
        g = group_of[sel]
        big = torch.full((n_groups, 3), float("inf"), dtype=torch.float64, device=dev)
        mn = big.clone().scatter_reduce(
            0, g[:, None].expand(-1, 3), frac[sel], "amin", include_self=True
        )
        mx = (-big).scatter_reduce(
            0, g[:, None].expand(-1, 3), frac[sel], "amax", include_self=True
        )
        if world > 1:
            dist.all_reduce(mn, op=dist.ReduceOp.MIN, group=group)
            dist.all_reduce(mx, op=dist.ReduceOp.MAX, group=group)
        axis = ((mx - mn).clamp_min(0) * width).argmax(dim=1)
        span = (mx - mn).gather(1, axis[:, None]).squeeze(1).clamp_min(1e-300)
        low = mn.gather(1, axis[:, None]).squeeze(1)
        target = torch.tensor(
            [bounds[(r0 + r1) // 2] - bounds[r0] for r0, r1 in groups], dtype=torch.long, device=dev
        )
        x = frac[sel].gather(1, axis[g][:, None]).squeeze(1)
        quantised = (
            ((x - low[g]) / span[g]).clamp(0.0, 1.0) * ((1 << _BISECTION_COORDINATE_BITS) - 1)
        ).long()
        key = (quantised << id_bits) | uid64[sel]
        lo = torch.zeros(n_groups, dtype=torch.long, device=dev)
        hi = torch.full(
            (n_groups,),
            (1 << (_BISECTION_COORDINATE_BITS + id_bits)) - 1,
            dtype=torch.long,
            device=dev,
        )
        for _ in range(
            _BISECTION_COORDINATE_BITS + id_bits + 1
        ):  # the smallest key T with count(key <= T) >= target
            mid = (lo + hi) // 2
            count = torch.zeros(n_groups, dtype=torch.long, device=dev).scatter_add_(
                0, g, (key <= mid[g]).long()
            )
            if world > 1:
                dist.all_reduce(count, group=group)
            enough = count >= target
            hi = torch.where(enough, mid, hi)
            lo = torch.where(enough, lo, mid + 1)
        lower = (key <= lo[g]) & (target[g] > 0)
        r0s = torch.tensor([r0 for r0, _ in groups], dtype=torch.long, device=dev)
        r1s = torch.tensor([r1 for _, r1 in groups], dtype=torch.long, device=dev)
        rms = (r0s + r1s) // 2
        idx = sel.nonzero().squeeze(1)
        lo_r[idx] = torch.where(lower, r0s[g], rms[g])
        hi_r[idx] = torch.where(lower, rms[g], r1s[g])


def migrate_atoms(
    pos: Tensor, z: Tensor, uid: Tensor, cell: Tensor, n_total: int, world: int, group: Any = None,
    carried: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:  # fmt: skip
    """Migrate the atoms to their rank (a compact box of the distributed bisection) and renumber them in Hilbert order inside the box.

    Returns ``(pos, z, uid, carried)`` of the new owned rows: row ``i`` is the global row ``row0 + i``, and every rank owns exactly its
    ``partition_rows`` count. Positions are wrapped into the cell. Traffic per rank is the atoms that change rank. ``carried (n, k)``:
    per-atom values (velocities, forces, masses) that follow the atoms through the migration and the renumbering.
    """
    check_no_empty_rank(n_total, world, "migrate_atoms")  # every rank alike, before the collectives
    cell64 = cell.to(torch.float64)
    frac = pos.double() @ torch.linalg.inv(cell64)
    pos = ((frac - torch.floor(frac)) @ cell64).to(pos.dtype)
    if world > 1:
        dest = _bisection_destinations(pos, uid, cell, n_total, world, group)
        order = torch.argsort(dest, stable=True)
        send_splits = torch.bincount(dest, minlength=world)
        recv_counts = torch.empty_like(send_splits)
        dist.all_to_all_single(recv_counts, send_splits, group=group)
        send, recv = [int(c) for c in send_splits.tolist()], [int(c) for c in recv_counts.tolist()]
        n_carried = 0 if carried is None else int(carried.shape[1])
        floats = torch.cat([pos] + ([carried.to(pos.dtype)] if n_carried else []), dim=1)[
            order
        ].contiguous()
        ints = torch.stack([z.long(), uid.long()], dim=1)[order].contiguous()
        floats_in = torch.empty(
            (sum(recv), 3 + n_carried), dtype=floats.dtype, device=floats.device
        )
        ints_in = torch.empty((sum(recv), 2), dtype=ints.dtype, device=ints.device)
        dist.all_to_all_single(
            floats_in, floats, output_split_sizes=recv, input_split_sizes=send, group=group
        )
        dist.all_to_all_single(
            ints_in, ints, output_split_sizes=recv, input_split_sizes=send, group=group
        )
        pos, z, uid = floats_in[:, :3], ints_in[:, 0], ints_in[:, 1]
        carried = floats_in[:, 3:] if n_carried else None
    order = torch.argsort(hilbert_sort_keys(pos, uid, n_total))
    return (
        pos[order].contiguous(), z[order].contiguous(), uid[order].contiguous(),
        None if carried is None else carried[order].contiguous(),
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------------- positions and cell
def voigt_to_matrix(v: Tensor) -> Tensor:
    """``(..., 6)`` Voigt (xx, yy, zz, yz, xz, xy) -> the symmetric ``(..., 3, 3)`` matrix."""
    m = v.new_zeros(*v.shape[:-1], 3, 3)
    for k, (a, b) in enumerate(VOIGT_PAIRS):
        m[..., a, b] = v[..., k]
        m[..., b, a] = v[..., k]
    return m


def wrap_integers(shift: Tensor, cell: Tensor) -> Tensor:
    """The integer lattice coefficients ``n (nr, 3)`` fp64 of a wrap shift ``n . cell`` (exact: the shift is an integer combination of the rows
    of the cell it was taken with)."""
    return torch.round(shift.double() @ torch.linalg.inv(cell.double()))


def wrap_from_integers(n: Tensor, cell: Tensor) -> Tensor:
    """``n . cell`` fp64: the lattice shift of the integers ``n`` at the CURRENT cell (the cell moves between calls, the integers of the epoch
    stay)."""
    return n.double() @ cell.double()


def _step_positions(pos: Tensor, shift: Tensor | None) -> Tensor:
    """The step's input: fp32 positions. ``shift (nr, 3)`` fp64: the epoch's lattice translation (:func:`_state_wrap`); the fp64 state
    minus it is cast, so the fp32 positions the geometry sees lie within about one cell."""
    if shift is not None and pos.dtype == torch.float64:
        return (pos - shift).float().contiguous()
    return pos if pos.dtype == torch.float32 else pos.float().contiguous()


def _state_wrap(pos: Tensor, cell: Tensor, pbc: Tensor) -> Tensor | None:
    """The fp64 lattice shift ``n . cell`` of the owned rows of an fp64 caller state, taken when an epoch is bound and held until the next bind (the
    epoch's neighbor lists are reused: an atom that crossed a cell face mid-epoch keeps its integer ``n``, so no atom jumps by a lattice vector
    between calls). The caller's positions are never moved. ``None``: an fp32 state or a non-periodic system."""
    if pos.dtype != torch.float64 or not bool(pbc.any()):
        return None
    return wrap_shift(pos, cell.to(pos.device, torch.float64), pbc.to(pos.device))


class DomainForceModel(nn.Module):
    """Force model: energy, forces (and stress) of the rank's owned atoms, the epoch state reused across calls (module docstring).

    Parameters
    ----------
    step : DomainStep
        The rank's step, built with the static halo layout (``options.with_static_halo``; any start capacities, they grow on the first overflow).
    dataset_id : Tensor
        The system's dataset id, used when a call carries no ``dataset_index``; its head slot is the one returned.
    n_total : int
        Atoms of the whole system (all ranks).
    request : PotentialRequest, optional
        The outputs of every call (default energy and forces). A stress request needs a gradient head with a stress output and a fully
        periodic cell (otherwise :class:`StressRefused`).
    charge, spin : float
        Total charge (e) and public twice-spin 2S (``0`` = closed shell) of the system, used when a call carries no ``charge`` / ``spin``.
    """

    def __init__(
        self, step: DomainStep, dataset_id: Tensor, n_total: int, *,
        request: PotentialRequest | None = None, charge: float = 0.0, spin: float = 0.0,
    ) -> None:  # fmt: skip
        super().__init__()
        request = PotentialRequest(("energy", "forces")) if request is None else request
        unknown = sorted(request.outputs - _OUTPUT_NAMES)
        if unknown:
            raise ValueError(f"DomainForceModel serves energy, forces and stress, not {unknown}")
        if float(spin) < 0:
            raise ValueError(f"spin is twice the spin 2S (>= 0, closed shell = 0), got {spin}")
        spec = step.pipe.spec
        self.is_gradient = spec.head_kind == "gradient"
        self.request = request
        self.with_stress = request.requires("stress")
        if self.with_stress and not self.is_gradient:
            raise refuse_stress(
                "DomainForceModel: the stress needs a gradient head (forces and stress as derivatives of one energy); direct heads are not supported",
                "stress_needs_gradient_head",
            )
        if self.with_stress and not spec.with_stress:
            raise refuse_stress(
                "DomainForceModel: the stress needs the stress output (the pipeline spec has with_stress=False)",
                "stress_not_in_spec",
            )
        self.step, self.n_total = step, int(n_total)
        device = dataset_id.device
        self.charge = torch.full((1,), float(charge), dtype=torch.float32, device=device)
        self.spin = torch.full((1,), float(spin) + 1.0, dtype=torch.float32, device=device)
        self._set_dataset(dataset_id)
        self.epoch: Any = None
        self.cell: Tensor | None = (
            None  # the cell tensor the epoch reads (fp32, ours; updated in place)
        )
        self.pbc: Tensor | None = None
        self.last_energy: Tensor | None = None  # fp64 scalar of the last call
        self.last_stress: Tensor | None = None  # (3, 3) of the last call
        self.capacity_regrows = 0
        self.migrate_atoms_due = False

    def _set_dataset(self, dataset_id: Tensor) -> None:
        self.dataset_id = dataset_id.reshape(-1)[:1]
        self.slot = int(self.step.pipe.head_w.dataset_to_slot[self.dataset_id[0]])

    def _read_system_fields(self, inputs: Mapping[str, Tensor], first: bool) -> None:
        """Copy the call's ``charge`` / ``spin`` (2S, stored as the multiplicity 2S + 1) into the tensors the step reads (in place); the
        dataset and the spin range are read when an epoch is prepared (``first``)."""
        if "charge" in inputs:
            self.charge.copy_(inputs["charge"].reshape(-1)[:1].to(self.charge.dtype))
        if "spin" in inputs:
            twice_spin = inputs["spin"].reshape(-1)[:1].to(self.spin.dtype)
            if first and bool((twice_spin < 0).any()):
                raise ValueError("spin (2S) must be non-negative")
            self.spin.copy_(twice_spin + 1.0)
        if first and "dataset_index" in inputs:
            self._set_dataset(inputs["dataset_index"])

    # ------------------------------------------------------------------------------------------ epoch
    def _set_halo(self, epoch: Any) -> None:
        """Bind a prepared epoch; a periodic system also records its cell reference (:meth:`_bind_cell`)."""
        self.epoch = epoch
        if self.cell is not None and bool(self.pbc.any()):
            self._bind_cell(epoch)

    @property
    def needs_atom_migration(self) -> bool:
        """True once the step re-selected its halo (an atom moved past the epoch budget) or the capacities grew since the epoch was prepared."""
        return self.migrate_atoms_due or (
            self.epoch is not None and getattr(self.epoch, "rehalos", 0) > 0
        )

    def _bind_epoch(self, pos: Tensor, z: Tensor) -> None:
        """Prepare the epoch on the current rows. A halo that outgrew the static capacities raises on every rank alike: grow the capacities
        (the same on every rank) and prepare again, at most ``_STATIC_CAPACITY_ATTEMPTS`` times."""
        state_shift = _state_wrap(pos, self.cell, self.pbc)
        for _ in range(_STATIC_CAPACITY_ATTEMPTS):
            try:
                epoch = self.step.prepare_halo(
                    _step_positions(pos, state_shift), z, self.n_total, self.cell, self.pbc, self.dataset_id,
                    self.step.options.neighbor_skin,
                )  # fmt: skip
                break
            except HaloCapacityExceeded as exc:
                self._grow_capacities(exc)
        else:
            raise RuntimeError(
                f"the static halo capacities did not converge after {_STATIC_CAPACITY_ATTEMPTS} growths"
            )
        epoch.state_wrap_shift = state_shift
        self._set_halo(epoch)

    def _grow_capacities(self, exc: HaloCapacityExceeded) -> None:
        margin = self.step.options.halo_capacity_margin
        self.step.below_cap = max(
            int(self.step.below_cap), int(exc.below * margin) + _HALO_CAPACITY_TILE
        )
        self.step.above_cap = max(
            int(self.step.above_cap), int(exc.above * margin) + _HALO_CAPACITY_TILE
        )
        self.capacity_regrows += 1
        self.migrate_atoms_due = True

    def _bind_cell(self, epoch: Any) -> None:
        """The cell this epoch was bound at (``epoch.cell`` now), the integer lattice coefficients of its wrap shifts (re-multiplied by the
        current cell every call), the column norms of its inverse (the perpendicular widths) and the identity deformation gradient
        ``epoch.strain_F`` (an in-place device tensor, updated every call)."""
        epoch.cell_bind = epoch.cell.detach().double().clone()
        epoch.inv_norm_bind = torch.linalg.inv(epoch.cell_bind).norm(dim=0)
        epoch.strain_F = torch.eye(3, dtype=torch.float64, device=epoch.cell_bind.device)
        epoch.sigma_min = 1.0
        epoch.wrap_n = (
            None if epoch.wrap_shift is None else wrap_integers(epoch.wrap_shift, epoch.cell_bind)
        )
        epoch.wrap_id = None if epoch.wrap_shift is None else id(epoch.wrap_shift)
        state = epoch.state_wrap_shift
        epoch.state_wrap_n = None if state is None else wrap_integers(state, epoch.cell_bind)

    def _sync_cell(self, cell: Tensor) -> None:
        """Every call, before the force call, for a periodic system.

        (1) The exact skin criterion: the epoch's halo was selected at ``reach + skin`` in the epoch cell; the cell has since been strained by
        ``F = cell_now cell_bind^-1`` (positions move with it). The halo is complete while ``s (reach + skin) - 2 d >= reach`` with ``d`` the
        residual displacement from the strained epoch position and ``s = min_a w_a(now) / w_a(bind)`` (w_a = the perpendicular widths, 1 / the
        norms of the columns of the inverse cell; capped at 1). ``epoch.sigma_min`` and ``epoch.strain_F`` are set here and
        :meth:`DomainStep.halo_budget` / :meth:`DomainStep.halo_drift` apply them in the step's own re-halo guard (the halo is re-selected in
        place when the budget is gone: no separate trigger). One 3x3 host read per call. (2) The cell tensor the step reads (``epoch.cell``) is
        updated IN PLACE (a captured step reads its device memory), and the epoch's wrap shifts are re-formed as ``n . cell_now``.
        """
        epoch = self.epoch
        rebound = epoch.wrap_shift is not None and id(epoch.wrap_shift) != getattr(
            epoch, "wrap_id", None
        )
        if rebound or getattr(epoch, "strain_F", None) is None:
            # the step's own re-halo re-prepared the epoch at the cell of the previous call (epoch.cell, not yet updated): a new bind cell
            self._bind_cell(epoch)
        cell_now = cell.reshape(-1, 3, 3)[0].detach().double()
        inv_now = torch.linalg.inv(cell_now)
        epoch.strain_F.copy_(cell_now @ torch.linalg.inv(epoch.cell_bind))
        ratio = epoch.inv_norm_bind / inv_now.norm(dim=0)  # w_a(now) / w_a(bind) per axis
        epoch.sigma_min = min(1.0, float(ratio.min()))
        epoch.cell.copy_(cell_now.to(epoch.cell.dtype))
        if epoch.wrap_shift is not None:
            epoch.wrap_shift.copy_(wrap_from_integers(epoch.wrap_n, cell_now))
        if epoch.state_wrap_shift is not None:
            epoch.state_wrap_shift.copy_(wrap_from_integers(epoch.state_wrap_n, cell_now))

    # ------------------------------------------------------------------------------------------ call
    def forward(self, inputs: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """The requested outputs of this rank's owned atoms: energy ``[1, 1]`` float64 eV, forces ``[N, 3]`` float32 eV / A and, when requested,
        stress ``[1, 3, 3]`` float32 eV / A^3.

        ``inputs`` is the Chi mapping of the module docstring (``atomic_numbers``, ``batch_idx``, ``positions``, ``cell``, ``pbc`` and the optional
        ``charge`` / ``spin`` / ``dataset_index``)."""
        positions = inputs["positions"]
        first = self.epoch is None
        self._read_system_fields(inputs, first)
        if first:
            self.cell = inputs["cell"].reshape(-1, 3, 3)[0].detach().float().clone()
            self.pbc = inputs["pbc"].reshape(-1, 3)[0].detach().clone()
            if self.with_stress and not bool(self.pbc.all()):
                raise refuse_stress(
                    "DomainForceModel: the stress needs a fully periodic cell (pbc True on every axis)",
                    "stress_needs_periodic_cell",
                )
            self._bind_epoch(positions, inputs["atomic_numbers"])
        if bool(self.pbc.any()):
            self._sync_cell(inputs["cell"])
        advance = self.step.predict_gradient if self.is_gradient else self.step.predict_direct
        for _ in range(_STATIC_CAPACITY_ATTEMPTS):
            try:
                out = advance(
                    self.epoch,
                    _step_positions(positions, getattr(self.epoch, "state_wrap_shift", None)),
                    charge=self.charge,
                    spin=self.spin,
                )
                break
            except (
                HaloCapacityExceeded
            ) as exc:  # the step's re-halo overflowed the capacities (raised on every rank alike)
                self._grow_capacities(exc)
                self._bind_epoch(positions, inputs["atomic_numbers"])
        else:
            raise RuntimeError(
                f"the static halo capacities did not converge after {_STATIC_CAPACITY_ATTEMPTS} growths"
            )
        energy = out.energy.double().reshape(-1, out.energy.shape[-1])[0, self.slot]
        self.last_energy = energy.detach()  # fp64: absolute energies carry references of 1e4-1e6 eV
        result: dict[str, Tensor] = {}
        if self.request.requires("energy"):
            result["energy"] = energy.reshape(1, 1)
        if self.request.requires("forces"):
            forces = out.forces if out.forces.dim() == 2 else out.forces[:, self.slot]
            result["forces"] = forces.to(torch.float32)
        if self.with_stress:
            if out.stress is None:
                raise RuntimeError(
                    "DomainForceModel: the step returned no stress (spec.with_stress)"
                )
            sigma = voigt_to_matrix(
                out.stress.double().reshape(-1, 6)[0]
            )  # tensile-positive (ASE) eV / A^3
            self.last_stress = sigma.detach()
            result["stress"] = sigma.to(torch.float32).reshape(1, 3, 3)
        return result

    def migrate_atoms(
        self, pos: Tensor, z: Tensor, uid: Tensor, cell: Tensor, carried: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """:func:`migrate_atoms` of this system's atoms over this model's ranks. The bound epoch is dropped: the next call prepares a new one
        at the positions the caller refills (rows in the returned order)."""
        rows = migrate_atoms(
            pos, z, uid, cell, self.n_total, self.step.world, self.step.group, carried
        )
        self.epoch, self.migrate_atoms_due = None, False
        return rows
