# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The exact periodic image sum (``model.dense_periodic: image_sum``, the canonical model: ``_geometry/image_columns.py`` on the fused list
layer, fp64) ON CPU: the physics identities the CPU suite checked on the release step's TABLE route until
that route was removed (the release periodic dense route is the CUDA tiles kernels only, a CPU call is canonical execution):

* a 2 x 1 x 1 supercell is the same periodic system: twice the energy, the forces repeated, the same stress (direct and gradient heads);
* the gradient head's forces and the stress of a TRICLINIC cell (the strain derivative through the image shifts) against central finite
  differences of the energy.

The same identities on CUDA: ``test_dense_periodic_image_sum.py``."""

from __future__ import annotations

import pytest
import torch

from tests.models.chi.conftest import make_tiny_atomistics, set_seed
from tests.models.chi.model.api.test_list_fused_attention import (
    _CELL,
    _atomic_data,
    _batch,
    _randomize,
    _real_forces,
    _supercell,
    _v3_cfg,
)

_CFG = {"head_cutoff_caps": [6.0, 12.0], "head_group_cutoff_init": [5.0, 11.0]}
_TRICLINIC = _CELL  # 3.4 - 4.2 A, triclinic: many image shells inside the 12 A dense cap


@pytest.fixture(autouse=True)
def _exact_reference():
    """fp64 operands (no bf16 operand rounding): the identities and the finite differences are about the image sum, not the rounding."""
    from nvalchemi_models.models.chi._layers.attention.list_attention import set_operand_rounding

    set_operand_rounding(False)
    yield
    set_operand_rounding(None)


def _sample(n: int, seed: int, cell: torch.Tensor):
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(n, 3, generator=g, dtype=torch.float64) @ cell
    z = torch.randint(1, 20, (n,), generator=g)
    return _atomic_data(pos, z, cell, pbc=True, device="cpu")


def _model(gradient: bool):
    set_seed(0)
    if gradient:
        from tests.models.chi.conftest import make_tiny_gradient_heads

        kw = {
            "heads": make_tiny_gradient_heads(with_stress=True),
            **_v3_cfg(**_CFG, direct_forces=False, regress_stress=True),
        }
    else:
        kw = _v3_cfg(**_CFG)
    m = make_tiny_atomistics(**kw, dense_periodic="image_sum").double()
    _randomize(m)
    return m.eval()


def _run(model, sample, *, gradient: bool):
    b = _batch([sample], max_atoms_per_pack=64)
    if gradient:
        d = model.denormalize_predictions(model(b), b)
        return (
            d["energy"]["energy"].sum(),
            _real_forces(d["forces"]["forces"], b),
            d["stress"]["stress"].reshape(-1)[:6],
        )
    with torch.no_grad():
        o = model(b)
    return o["energy"]["energy"].sum(), _real_forces(o["forces"]["forces"], b), None


@pytest.mark.parametrize("gradient", [False, True])
def test_supercell_identity_on_cpu(gradient):
    model = _model(gradient)
    base = _sample(5, 3, _TRICLINIC)
    e1, f1, s1 = _run(model, base, gradient=gradient)
    e2, f2, s2 = _run(model, _supercell(base, 2, 0), gradient=gradient)
    torch.testing.assert_close(e2, 2 * e1, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(f2.detach(), f1.detach().repeat(2, 1), rtol=1e-8, atol=1e-8)
    if gradient:
        torch.testing.assert_close(s2.detach(), s1.detach(), rtol=1e-8, atol=1e-9)


def test_gradient_fd_forces_and_triclinic_stress_on_cpu():
    model = _model(True)
    base = _sample(4, 5, _TRICLINIC)
    cell0, pos0 = base.cell.reshape(3, 3).clone(), base.positions.clone()

    def run(pos, cell):
        s = _atomic_data(pos, base.atomic_numbers, cell, pbc=True, device="cpu")
        return _run(model, s, gradient=True)

    energy = lambda p, c: float(run(p, c)[0])  # noqa: E731
    _, forces, stress = run(pos0, cell0)
    h = 1e-5
    for i, c in ((1, 0), (1, 1), (2, 2)):
        d = torch.zeros_like(pos0)
        d[i, c] = h
        fd = -(energy(pos0 + d, cell0) - energy(pos0 - d, cell0)) / (2 * h)
        assert abs(fd - float(forces[i, c])) < 1e-6 * max(1.0, abs(fd)), (
            i,
            c,
            fd,
            float(forces[i, c]),
        )
    vol = float(torch.linalg.det(cell0).abs())
    eye = torch.eye(3, dtype=torch.float64)
    for v, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        e = torch.zeros(3, 3, dtype=torch.float64)
        e[a, b] += h / 2
        e[b, a] += h / 2
        fd = (
            (
                energy(pos0 @ (eye + e), cell0 @ (eye + e))
                - energy(pos0 @ (eye - e), cell0 @ (eye - e))
            )
            / (2 * h)
            / vol
        )
        assert abs(fd - float(stress[v])) < 1e-6 * max(1.0, abs(fd)), (v, fd, float(stress[v]))


@pytest.mark.parametrize("long_range_cutoff", [5.0, 11.0])
def test_embedding_long_range_group_supercell_identity_on_cpu(long_range_cutoff):
    """The embedding's wide group inside the image list (5 A) and outside it (11 A): both exact image sums (the release step's wide group
    above the list cutoff ran on the CPU table route before that route was removed)."""
    set_seed(0)
    m = make_tiny_atomistics(
        **_v3_cfg(**_CFG, embed_cutoff_caps=[6.0, 12.0]),
        dense_periodic="image_sum",
    ).double()
    _randomize(m)
    with torch.no_grad():
        m.model.embed_tokens.embed_group_envelopes.cutoff[1] = long_range_cutoff
    m.eval()
    base = _sample(4, 6, _TRICLINIC)
    e1, f1, _ = _run(m, base, gradient=False)
    e2, f2, _ = _run(m, _supercell(base, 2, 0), gradient=False)
    torch.testing.assert_close(e2, 2 * e1, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(f2, f1.repeat(2, 1), rtol=1e-8, atol=1e-8)


def test_image_sum_memory_refusal_boundary():
    """The canonical image sum refuses exactly past its estimated peak (rows x columns x dense heads x the per-pair-head bytes),
    typed, and the message names the optimized execution."""
    from nvalchemi_models.models.chi._geometry.image_columns import (
        IMAGE_SUM_BYTES_PER_PAIR_HEAD,
        ImageSumTooLarge,
        check_image_sum_memory,
    )

    rows, cols, heads = 128, 32768, 8
    need = rows * cols * heads * IMAGE_SUM_BYTES_PER_PAIR_HEAD
    check_image_sum_memory(rows, cols, heads, need)  # fits exactly: no refusal
    with pytest.raises(ImageSumTooLarge, match=r'prepare_execution\(model, mode="optimized"\)'):
        check_image_sum_memory(rows, cols, heads, need - 1)
    assert issubclass(ImageSumTooLarge, MemoryError)
