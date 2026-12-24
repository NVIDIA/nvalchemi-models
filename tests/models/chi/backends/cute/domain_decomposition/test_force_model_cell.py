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
"""The cell path of the domain-decomposition force model: the stress refusals, the Voigt order, the integer wrap coefficients, the in-place cell
update with the strain criterion, and the epoch budget (CPU, no step is run)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.force_model import (  # noqa: E402
    DomainForceModel,
    StressRefused,
    voigt_to_matrix,
    wrap_from_integers,
    wrap_integers,
)
from nvalchemi_models.potentials import PotentialRequest

step_module = pytest.importorskip(
    "nvalchemi_models.models.chi._backends.cute.domain_decomposition.step"
)
DomainStep = step_module.DomainStep
N_TOTAL = 128


def _step(head_kind="gradient", with_stress=True):
    pipe = SimpleNamespace(
        spec=SimpleNamespace(head_kind=head_kind, with_stress=with_stress),
        head_w=SimpleNamespace(dataset_to_slot=torch.zeros(4, dtype=torch.long)),
    )
    return SimpleNamespace(
        pipe=pipe, rank=0, world=1, group=None, options=SimpleNamespace(neighbor_skin=1.0)
    )


def _request(stress):
    return PotentialRequest(("energy", "forces", "stress") if stress else ("energy", "forces"))


def _model(head_kind="gradient", with_stress=True, stress=True):
    return DomainForceModel(
        _step(head_kind, with_stress),
        torch.zeros(1, dtype=torch.long),
        N_TOTAL,
        request=_request(stress),
    )


def _cell0():
    return torch.tensor(
        [[31.0, 0.0, 0.0], [3.0, 29.5, 0.0], [-2.0, 1.5, 30.2]], dtype=torch.float64
    )  # triclinic


def _wrap_shift(pos, cell):
    frac = pos @ torch.linalg.inv(cell)
    return torch.floor(frac) @ cell  # n . cell with n the home-cell integers


def test_stress_refusals_are_typed_and_coded():
    with pytest.raises(StressRefused, match="gradient head") as direct:
        _model("direct")
    assert direct.value.code == "stress_needs_gradient_head"
    with pytest.raises(StressRefused, match="stress output") as no_stress:
        _model("gradient", with_stress=False)
    assert no_stress.value.code == "stress_not_in_spec"
    assert isinstance(direct.value, ValueError)
    _model("gradient")  # a gradient head with the stress is accepted
    _model("direct", stress=False)  # a direct head without the stress is accepted


def test_stress_needs_a_fully_periodic_cell():
    model = _model()
    data = {
        "cell": _cell0().float().unsqueeze(0),
        "pbc": torch.tensor([[True, True, False]]),
        "positions": torch.zeros(4, 3),
        "atomic_numbers": torch.ones(4, dtype=torch.long),
        "batch_idx": torch.zeros(4, dtype=torch.long),
    }
    with pytest.raises(StressRefused, match="fully periodic") as exc:
        model(data)
    assert exc.value.code == "stress_needs_periodic_cell"


def test_negative_spin_is_refused():
    with pytest.raises(ValueError, match="spin"):
        DomainForceModel(_step(), torch.zeros(1, dtype=torch.long), N_TOTAL, spin=-1.0)


def test_unknown_output_is_refused():
    with pytest.raises(ValueError, match="energy, forces and stress"):
        DomainForceModel(
            _step(),
            torch.zeros(1, dtype=torch.long),
            N_TOTAL,
            request=PotentialRequest(("energy", "dipole")),
        )


def test_spin_is_converted_once_to_the_multiplicity():
    model = DomainForceModel(
        _step(), torch.zeros(1, dtype=torch.long), N_TOTAL, charge=1.0, spin=2.0
    )
    assert (
        float(model.spin) == 3.0 and float(model.charge) == 1.0
    )  # public 2S = 2 -> multiplicity 3
    model._read_system_fields({"spin": torch.tensor([0.0]), "charge": torch.tensor([-1.0])}, True)
    assert float(model.spin) == 1.0 and float(model.charge) == -1.0


def test_outputs_follow_the_single_gpu_contract(monkeypatch):
    """Only the requested keys come back, with the contract's dtypes and shapes (the step is replaced by a stub)."""
    n = 5
    for stress in (False, True):
        model = _model(stress=stress)
        model.epoch = SimpleNamespace(rehalos=0, wrap_shift=None, cell=torch.zeros(3, 3))
        model.cell, model.pbc = torch.eye(3), torch.zeros(3, dtype=torch.bool)
        out = SimpleNamespace(
            energy=torch.zeros(1, 1),
            forces=torch.zeros(n, 3, dtype=torch.float64),
            stress=torch.arange(6.0).reshape(1, 6),
        )
        model.step.predict_gradient = lambda *a, **k: out
        inputs = {
            "positions": torch.zeros(n, 3, dtype=torch.float64),
            "atomic_numbers": torch.ones(n, dtype=torch.long),
            "batch_idx": torch.zeros(n, dtype=torch.long),
            "cell": torch.eye(3)[None],
            "pbc": torch.zeros(1, 3, dtype=torch.bool),
        }
        result = model(inputs)
        assert set(result) == ({"energy", "forces", "stress"} if stress else {"energy", "forces"})
        assert result["energy"].dtype == torch.float64 and result["energy"].shape == (1, 1)
        assert result["forces"].dtype == torch.float32 and result["forces"].shape == (n, 3)
        if stress:
            assert result["stress"].dtype == torch.float32 and result["stress"].shape == (1, 3, 3)
    energy_only = DomainForceModel(
        _step(),
        torch.zeros(1, dtype=torch.long),
        N_TOTAL,
        request=PotentialRequest(("energy",)),
    )
    energy_only.epoch = model.epoch
    energy_only.cell, energy_only.pbc = model.cell, model.pbc
    energy_only.step.predict_gradient = lambda *a, **k: out
    assert set(energy_only(inputs)) == {"energy"}


def test_voigt_to_matrix_order_and_symmetry():
    v = torch.arange(1.0, 7.0, dtype=torch.float64)  # xx yy zz yz xz xy
    m = voigt_to_matrix(v)
    assert torch.equal(m, m.T)
    assert (m[0, 0], m[1, 1], m[2, 2], m[1, 2], m[0, 2], m[0, 1]) == tuple(float(x) for x in v)
    assert voigt_to_matrix(v.reshape(1, 6)).shape == (1, 3, 3)


@pytest.mark.parametrize("strain", [1e-4, 1e-2, -3e-2])
def test_integer_wrap_stays_consistent_after_a_cell_step(strain):
    """The positions scale with the cell: pos' = pos F, cell' = cell F. The epoch's integers n (taken at the bind cell) must reproduce the wrapped
    frame exactly: pos' - n . cell' == (pos - n . cell0) F, and n stays integral."""
    g = torch.Generator().manual_seed(3)
    cell0 = _cell0()
    pos = (
        torch.rand(500, 3, generator=g, dtype=torch.float64) * 3.0 - 1.0
    ) @ cell0  # atoms in neighboring cells
    shift0 = _wrap_shift(pos, cell0)
    n = wrap_integers(shift0, cell0)
    assert torch.equal(n, torch.round(n))  # integral
    assert torch.allclose(wrap_from_integers(n, cell0), shift0, atol=1e-12)
    f = torch.eye(3, dtype=torch.float64) + strain * torch.tensor(
        [[1.0, 0.3, -0.2], [0.3, 0.7, 0.1], [-0.2, 0.1, 1.2]], dtype=torch.float64
    )
    cell1, pos1 = cell0 @ f, pos @ f
    wrapped1 = pos1 - wrap_from_integers(n, cell1)
    assert torch.allclose(wrapped1, (pos - shift0) @ f, atol=1e-10)
    frac1 = wrapped1 @ torch.linalg.inv(cell1)
    assert (
        float(frac1.min()) >= -1e-12 and float(frac1.max()) < 1.0 + 1e-12
    )  # an affine step keeps the wrapped fractional coordinates
    assert torch.equal(
        wrap_integers(wrap_from_integers(n, cell1), cell1), n
    )  # the integers survive the round trip at the new cell


def _model_with_epoch(nr=64):
    model = _model()
    cell0 = _cell0()
    model.cell, model.pbc = cell0.float().clone(), torch.ones(3, dtype=torch.bool)
    pos = (
        torch.rand(nr, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
        @ cell0
        * 2.0
        - cell0.sum(0) * 0.3
    )
    shift = _wrap_shift(pos, cell0)
    epoch = SimpleNamespace(
        cell=model.cell,
        skin=1.0,
        reach=6.0,
        wrap_shift=shift.clone(),
        state_wrap_shift=shift.clone(),
    )
    model._set_halo(epoch)
    return model, epoch, cell0


def test_sync_cell_updates_in_place_and_keeps_the_integers():
    model, epoch, cell0 = _model_with_epoch()
    cell_obj, shift_obj, state_obj = epoch.cell, epoch.wrap_shift, epoch.state_wrap_shift
    n0 = epoch.wrap_n.clone()
    f = torch.eye(3, dtype=torch.float64) + 2e-3 * torch.tensor(
        [[1.0, 0.2, 0.0], [0.2, -0.5, 0.1], [0.0, 0.1, 0.8]], dtype=torch.float64
    )
    cell1 = cell0 @ f
    model._sync_cell(cell1.unsqueeze(0))
    # the SAME tensors (a captured step reads their device memory)
    assert (
        epoch.cell is cell_obj
        and epoch.wrap_shift is shift_obj
        and epoch.state_wrap_shift is state_obj
    )
    assert torch.allclose(epoch.cell.double(), cell1, atol=1e-5)
    assert torch.allclose(epoch.wrap_shift, n0 @ cell1, atol=1e-12) and torch.equal(
        epoch.wrap_n, n0
    )
    assert torch.allclose(epoch.state_wrap_shift, n0 @ cell1, atol=1e-12)
    assert epoch.sigma_min <= 1.0  # set every call, capped at 1
    assert torch.allclose(epoch.strain_F, cell1 @ torch.linalg.inv(epoch.cell_bind), atol=1e-12)


def test_strain_factor_is_the_per_axis_width_ratio_and_the_strained_reference_has_zero_residual():
    model, epoch, cell0 = _model_with_epoch()
    ref = torch.rand(64, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(9)) @ cell0
    epoch.ref_pos = ref.clone()
    # a uniform 3 % shrink: every perpendicular width shrinks by 0.97; positions carried by the strain have NO residual displacement
    f = torch.eye(3, dtype=torch.float64) * 0.97
    model._sync_cell((cell0 @ f).unsqueeze(0))
    assert epoch.sigma_min == pytest.approx(
        0.97, abs=1e-6
    )  # (the epoch cell is fp32: the bind cell carries its rounding)
    assert torch.allclose(epoch.strain_F, f, atol=1e-6)
    step = DomainStep.__new__(DomainStep)
    step.world = 1
    assert step.halo_drift(epoch, ref @ f) == pytest.approx(
        0.0, abs=1e-5
    )  # the affine part is the budget's, not the residual's
    assert (
        step.halo_drift(epoch, ref) > 0.5
    )  # without the strain a 3 % shrink of a ~60 A box is a large displacement
    model._sync_cell((cell0 @ (torch.eye(3, dtype=torch.float64) * 1.02)).unsqueeze(0))
    assert epoch.sigma_min == 1.0  # an expansion never shrinks the budget


def test_strain_factor_of_a_shear_uses_the_widths_not_the_diagonal():
    model, epoch, cell0 = _model_with_epoch()
    f = torch.tensor(
        [[1.0, 0.04, 0.0], [0.0, 1.0, 0.03], [0.0, 0.0, 1.0]], dtype=torch.float64
    )  # the diagonal is untouched
    cell1 = cell0 @ f
    model._sync_cell(cell1.unsqueeze(0))
    w0, w1 = 1.0 / torch.linalg.inv(cell0).norm(dim=0), 1.0 / torch.linalg.inv(cell1).norm(dim=0)
    assert epoch.sigma_min == pytest.approx(min(1.0, float((w1 / w0).min())), abs=1e-6)
    assert epoch.sigma_min < 1.0  # a shear thins a perpendicular width


def test_a_rehalo_of_the_step_rebinds_the_cell_reference():
    """The step re-prepares the epoch in place (new wrap-shift tensor, strain reset): the next sync takes the epoch's cell as the new bind cell."""
    model, epoch, cell0 = _model_with_epoch()
    first_bind = epoch.cell_bind.clone()
    epoch.wrap_shift = epoch.wrap_shift.clone()  # what ``prepare_halo`` hands back: a new tensor
    epoch.strain_F = None
    model._sync_cell((cell0 * 1.001).unsqueeze(0))
    assert torch.equal(
        epoch.cell_bind, first_bind
    )  # rebound at epoch.cell (unchanged until this sync)
    assert epoch.strain_F is not None and epoch.sigma_min <= 1.0


def test_halo_budget_is_half_the_skin_at_a_fixed_cell_and_shrinks_with_the_cell():
    epoch = SimpleNamespace(skin=1.0, reach=6.0, sigma_min=1.0)
    assert DomainStep.halo_budget(epoch) == 0.5
    epoch.sigma_min = 0.99
    assert DomainStep.halo_budget(epoch) == pytest.approx(0.5 * (1.0 - 0.01 * 7.0))
    epoch.sigma_min = 0.85  # the cell shrank so far that the halo reach is gone: a negative budget forces the re-halo
    assert DomainStep.halo_budget(epoch) < 0.0
