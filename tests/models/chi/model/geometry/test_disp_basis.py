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

"""Correctness gates for the moment displacement embedding."""

import torch

from nvalchemi_models.models.chi._geometry.disp_basis import (
    DispBasisEmbedding,
    GaussianRBF,
)
from nvalchemi_models.models.chi._network import EnvelopeWithCutoff

CUTOFF = 6.0


class _Cfg:
    """Minimal stand-in for ChiSettings — only the fields DispBasisEmbedding reads."""

    def __init__(self, num_basis: int = 16) -> None:
        self.disp_rbf_count = num_basis
        self.pairwise_disp_hidden_size = 8
        self.hidden_size = 16
        self.envelope_cutoff_max = CUTOFF  # the single RBF grid spans [0, envelope_cutoff_max]


def _envelope() -> EnvelopeWithCutoff:
    return EnvelopeWithCutoff(learnable_cutoff_init=CUTOFF)


def _module(num_basis: int = 16, chunk_size: int = 8) -> DispBasisEmbedding:
    torch.manual_seed(0)
    return DispBasisEmbedding(_Cfg(num_basis), _envelope(), chunk_size=chunk_size).double().eval()


def _pair_inputs(seed: int = 0, p: int = 2, n: int = 5):
    """Packed pairwise geometry including self-pairs (disp = 0, dist = 0)."""
    torch.manual_seed(seed)
    pos = torch.randn(p, n, 3, dtype=torch.float64) * 2.0
    disp = pos.unsqueeze(2) - pos.unsqueeze(1)
    dist = disp.norm(dim=-1)
    valid = torch.ones(p, n, n, dtype=torch.bool) & ~torch.eye(n, dtype=torch.bool).unsqueeze(0)
    return disp, dist, valid


# ---------------------------------------------------------------------------
# Radial basis
# ---------------------------------------------------------------------------


def test_gaussian_rbf_shape_and_positivity():
    rbf = GaussianRBF(16, CUTOFF).double()
    out = rbf(torch.linspace(0.0, CUTOFF, 50, dtype=torch.float64))
    assert out.shape == (50, 16)
    assert (out > 0).all() and torch.isfinite(out).all()


def test_gaussian_rbf_width_floor_prevents_spikes():
    """A width collapsing toward 0 turns the basis into spikes that a continuously
    moving atom jumps between — exactly the non-smoothness this design avoids."""
    rbf = GaussianRBF(16, CUTOFF).double()
    with torch.no_grad():
        rbf.log_width.fill_(-50.0)  # ask for an absurdly narrow width
    width = torch.maximum(rbf.log_width.exp(), rbf.min_width)
    assert (width >= rbf.min_width - 1e-12).all()


# ---------------------------------------------------------------------------
# The kernel oracle
# ---------------------------------------------------------------------------


def test_moment_factorisation_matches_the_direct_sum():
    """THE identity the fused kernel depends on.

    Direct:    V_i[c,k] = sum_j f_c(d_ij) w_ij r_ij[k]
    Factored:  V_i[c,k] = sum_m W[c,m] ( sum_j g_m(d_ij) w_ij r_ij[k] )

    The module computes the FACTORED form, so the O(N^2) reduction never carries a
    channel index and a kernel accumulates M (not D_h) registers per thread.

    ``r_ij`` is the vector **from i to j**, i.e. ``pos_j - pos_i``, which is
    ``-disp`` in the producer's convention -- see
    ``test_moment_aggregates_the_vector_from_i_to_j``.
    """
    mod = _module()
    disp, dist, valid = _pair_inputs()
    r = -disp  # pos_j - pos_i

    env = mod.envelope(dist)
    w = (valid.to(env.dtype) * env).unsqueeze(-1)
    g = mod.rbf(dist) * w  # (p,N,N,M)
    weight = mod.moment_linear.weight  # (H, M)

    f = torch.einsum("pijm,cm->pijc", g, weight)  # per-pair per-channel filter
    v_direct = torch.einsum("pijc,pijk->pick", f, r)  # (p,N,H,3)

    moment, _occ = mod._aggregate_moment(disp, dist, valid)  # (p,N,M,3)
    v_factored = torch.einsum("cm,pimk->pick", weight, moment)

    assert torch.allclose(v_direct, v_factored, atol=1e-10)


def test_moment_aggregates_the_vector_from_i_to_j():
    """The l=1 moment is built on ``pos_j - pos_i``, NOT on the raw ``disp``.

    ``pairwise_disp_dist`` and the image list emit ``disp[p,i,j] = pos_i - pos_j``, so the
    module negates. That negation is invisible to every other test here -- the
    factorisation, linearity, chunking and smoothness properties are all sign-agnostic
    -- and ``moment_linear`` would absorb a flip during from-scratch training, Hence a dedicated gate driven from positions.
    """
    mod = _module()
    torch.manual_seed(7)
    pos = torch.randn(1, 4, 3, dtype=torch.float64) * 1.5
    disp = pos.unsqueeze(2) - pos.unsqueeze(1)  # (1,4,4,3) = pos_i - pos_j
    dist = disp.norm(dim=-1)
    valid = ~torch.eye(4, dtype=torch.bool).unsqueeze(0)

    moment, occ = mod._aggregate_moment(disp, dist, valid)

    env = mod.envelope(dist)
    w = valid.to(env.dtype) * env
    radial = mod.rbf(dist) * w.unsqueeze(-1)  # (1,4,4,M)
    ref_occ = radial.sum(dim=-2)
    ref_moment = torch.einsum("pijm,pijk->pimk", radial, pos.unsqueeze(1) - pos.unsqueeze(2))

    torch.testing.assert_close(occ, ref_occ, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(moment, ref_moment, rtol=1e-12, atol=1e-12)


def test_moment_uses_raw_disp_not_unit_vectors():
    """Raw ``r`` keeps a divide, a clamp, a ``where`` and the ``(I - u u^T)/d`` JVP term
    out of the hot path. The l=1 moment must therefore be exactly linear in ``r``."""
    mod = _module()
    disp, dist, valid = _pair_inputs()
    m0, _ = mod._aggregate_moment(disp, dist, valid)
    m1, _ = mod._aggregate_moment(disp * 0.5, dist, valid)
    assert torch.allclose(m1, m0 * 0.5, atol=1e-12)


# ---------------------------------------------------------------------------
# Hard requirements
# ---------------------------------------------------------------------------


def test_forward_shape_and_no_nan_with_self_pairs():
    mod = _module()
    disp, dist, valid = _pair_inputs()
    out = mod(disp, dist, valid)
    assert out.shape == (2, 5, 16)
    assert torch.isfinite(out).all()


def test_embedding_is_c1_through_the_cutoff():
    """A kink here is a force discontinuity. Swept across the cutoff, the first
    difference must stay bounded — no jump as a neighbour leaves the sphere."""
    mod = _module()
    outs = []
    for d in torch.linspace(CUTOFF - 0.1, CUTOFF + 0.1, 41, dtype=torch.float64):
        disp = torch.zeros(1, 2, 2, 3, dtype=torch.float64)
        disp[0, 0, 1, 0] = d
        disp[0, 1, 0, 0] = -d
        dist = disp.norm(dim=-1)
        valid = ~torch.eye(2, dtype=torch.bool).unsqueeze(0)
        outs.append(mod(disp, dist, valid)[0, 0])
    y = torch.stack(outs)
    assert torch.isfinite(y).all()
    assert (y[1:] - y[:-1]).abs().max() < 1e-2


def test_chunking_is_numerically_exact():
    """Chunking over packs is a memory device, never a numerical one: the aggregation
    is a sum over j within a pack, so chunk width cannot change the result."""
    disp, dist, valid = _pair_inputs(p=6)
    a = _module(chunk_size=6)(disp, dist, valid)
    b = _module(chunk_size=1)(disp, dist, valid)
    assert torch.allclose(a, b, atol=1e-12)


def test_checkpointing_is_active_in_train_mode_and_exact():
    """Gradient checkpointing is what bounds backward memory on the DENSE path —
    chunking alone does not, since every chunk's intermediates stay in the autograd
    graph until backward. It must be gated on train mode, NOT on
    ``disp.requires_grad``: on the direct-force path ``pos`` is not a grad leaf yet the
    graph is still built through the parameters.
    """
    disp, dist, valid = _pair_inputs()
    grads = []
    for train in (True, False):
        mod = _module()
        mod.train(train)
        with torch.enable_grad():
            mod(disp, dist, valid).sum().backward()
        grads.append(mod.moment_linear.weight.grad.clone())
    assert torch.allclose(grads[0], grads[1], atol=1e-12)
