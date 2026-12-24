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
"""The long-range (dense, 30 A) EMBEDDING group of a non-periodic molecule / cluster in the domain-decomposed step: the direct step sums it over the rank's local columns; the list-math shortcut (the group as the list group's math over the
image list, direct and gradient heads) equals the single-rank pipeline; the refusals of the scope check (``check_supported_scope``) are typed; ``list_cutoff_eff`` lifts the list only past the list cutoff."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.chi._backends.cute.domain_decomposition.context import (
    partition_rows,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.refusals import (
    DenseEmbeddingGroupRefused,  # noqa: E402
)
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.step import (  # noqa: E402
    DomainStep,
    check_supported_scope,
)
from nvalchemi_models.models.chi._backends.cute.periodic_dense.step import (  # noqa: E402
    LONG_RANGE_LIST_MARGIN,
    WideCutoffRefused,
    list_cutoff_eff,
)
from nvalchemi_models.models.chi._backends.cute.planning.route_report import Refusal  # noqa: E402
from nvalchemi_models.models.chi._layers.attention import (
    list_attention as list_attention_module,  # noqa: E402
)
from tests.models.chi.backends.cute.domain_decomposition._ranks import (  # noqa: E402
    init_gloo,
    put_by_value,
    run_ranks,
)
from tests.models.chi.backends.cute.domain_decomposition._tiny_pipelines import (  # noqa: E402
    DSPEC,
    LONG_RANGE_CUT,
    LONG_RANGE_CUT_PAST_LIST,
    SPEC,
    N,
    cluster_system,
    dense_heads_pipeline,
    exact_operand_rounding,
    long_range_pipeline,
    options,
    shortcut_pipeline,
    single_rank_inputs,
)

FREE = torch.zeros(3, dtype=torch.bool)
DATASET = torch.zeros(1, dtype=torch.int64)


def _single_rank(pipe, pos, cell, z, *, gradient):
    ref = pipe.run(
        single_rank_inputs(pos, cell, z, periodic=False),
        pipe.plan(N, 1, 1, 128, gradient, dense_dead=False),
    )
    return ref.energy.clone(), ref.forces[0].clone()


def _head_mask(pipe):
    return pipe.embedding_w["dataset_head_mask"][0].reshape(1, -1).float()


# ---------------------------------------------------------------------------------------------------------------------
# the direct step with the long-range group live
# ---------------------------------------------------------------------------------------------------------------------
def _long_range_worker(rank, world, rendezvous, queue, arms):
    """One process of the ranks: the pipeline and cluster built once, then one direct step per arm ``(mode, chunk)``."""
    init_gloo(rank, world, rendezvous)
    list_attention_module.set_operand_rounding(False)
    pipe = long_range_pipeline()
    pos, cell, z = cluster_system()
    records = []
    for mode, chunk in arms:
        step = DomainStep(pipe, rank, world, options=options(row_chunk_size=chunk))
        if mode == "global":
            out = step.run(pos, cell, FREE, z, DATASET)
        else:
            lo, hi = partition_rows(N, world)[rank : rank + 2]
            out = step.run_local(
                pos[lo:hi].contiguous(), z[lo:hi].contiguous(), N, cell, FREE, DATASET
            )
        records.append((rank, out.energy, out.forces, out.ctx.row0, out.ctx.nr))
    put_by_value(queue, records)


def test_long_range_embedding_group_direct_step_matches_the_single_rank_pipeline():
    """Direct forward of a non-periodic cluster with the long-range (dense) embedding group live. Each rank's owned atoms sum the group over its local columns (the attention layout's window, the rect tile CSR at the group's cutoff;
    here the rows x columns torch reference); the 2-rank direct forward, with global input and with owned input in row chunks of 128, equals the single-rank pipeline. Control: masking the group changes the energy."""
    with exact_operand_rounding():
        pipe = long_range_pipeline()
        assert bool(
            (pipe.embedding_w["dataset_embed_group_mask"][0][..., 1:] != 0).any()
        )  # the long-range group is live
        pos, cell, z = cluster_system()
        e_ref, f_ref = _single_rank(pipe, pos, cell, z, gradient=False)
        off = dense_heads_pipeline()  # the same weights with the long-range group masked
        e_off, _ = _single_rank(off, pos, cell, z, gradient=False)
        assert (
            float((e_ref - e_off).abs().max() / e_ref.abs().max()) > 1e-4
        )  # the group really contributes
    per_rank = run_ranks(_long_range_worker, 2, (("global", 0), ("local", 128)))
    for rows in zip(*per_rank, strict=True):
        f_all = torch.zeros_like(f_ref)
        for _rank, e, f, row0, nr in rows:
            assert float((e - e_ref).abs().max() / e_ref.abs().max()) < 1e-5
            f_all[row0 : row0 + nr] = f
        assert float((f_all - f_ref).abs().max() / f_ref.abs().max()) < 1e-4


# ---------------------------------------------------------------------------------------------------------------------
# the list-math shortcut: the group as the list group's math over the image list
# ---------------------------------------------------------------------------------------------------------------------
def _shortcut_worker(rank, world, rendezvous, queue, gradient, cut):
    init_gloo(rank, world, rendezvous)
    list_attention_module.set_operand_rounding(False)
    pipe = shortcut_pipeline(SPEC if gradient else DSPEC, cut)
    pos, cell, z = cluster_system()
    step = DomainStep(pipe, rank, world, options=options())
    args = (pos, cell, FREE, z, DATASET)
    out = step.run_gradient(*args) if gradient else step.run(*args)
    put_by_value(queue, (rank, out.energy, out.forces, out.ctx.row0, out.ctx.nr))


@pytest.mark.parametrize(
    ("gradient", "cut"), [(False, LONG_RANGE_CUT_PAST_LIST), (True, LONG_RANGE_CUT)]
)  # each branch once: direct past the list, gradient inside it
def test_list_math_shortcut_step_matches_the_single_rank_pipeline(gradient, cut):
    """The long-range embedding group runs as the list group's math: the 2-rank step equals the single-rank pipeline: DIRECT with the long-range cutoff past the 6 A list (6.244 A, the shipped small
    models: the step's list is built at ``list_cutoff_eff``) and GRADIENT with it inside the list. Control: the group really contributes."""
    spec = SPEC if gradient else DSPEC
    with exact_operand_rounding():
        pipe = shortcut_pipeline(spec, cut)
        pos, cell, z = cluster_system()
        e_ref, f_ref = _single_rank(pipe, pos, cell, z, gradient=gradient)
        e_off, _ = _single_rank(
            dense_heads_pipeline(spec), pos, cell, z, gradient=gradient
        )  # control: the same weights with the group masked
        assert float((e_ref - e_off).abs().max() / e_ref.abs().max()) > 1e-4
    f_all = torch.zeros_like(f_ref)
    for _rank, e, f, row0, nr in run_ranks(_shortcut_worker, 2, gradient, cut):
        assert float((e - e_ref).abs().max() / e_ref.abs().max()) < 1e-5
        f_all[row0 : row0 + nr] = f
    assert float((f_all - f_ref).norm() / f_ref.norm()) < (4e-3 if gradient else 1e-4)


# ---------------------------------------------------------------------------------------------------------------------
# the scope check
# ---------------------------------------------------------------------------------------------------------------------
def test_gradient_step_refuses_the_long_range_group_without_the_shortcut():
    """The gradient step admits the long-range group only through the list-math shortcut (no cutoff to check it against: refused, typed)."""
    pipe = long_range_pipeline(SPEC)
    with pytest.raises(DenseEmbeddingGroupRefused, match="list-math shortcut") as ei:
        check_supported_scope(
            pipe.spec, pipe.embedding_w, FREE, DATASET, _head_mask(pipe), allow_long_range=False
        )
    assert (
        isinstance(ei.value, (Refusal, NotImplementedError))
        and ei.value.code == "dense_embedding_group"
    )


def test_long_range_group_with_a_nonfinite_cutoff_is_a_typed_refusal():
    """A live long-range group on a non-periodic cell whose clamped cutoff is not finite (so the shortcut is not admitted) raises ``WideCutoffRefused`` (code ``wide_cutoff_nonfinite``, still a ``NotImplementedError``), recorded
    before it is raised; a finite cutoff below the list cutoff is admitted."""
    pipe = long_range_pipeline(SPEC)
    hm = _head_mask(pipe)
    kw = {"allow_long_range": True}
    check_supported_scope(
        pipe.spec, pipe.embedding_w, FREE, DATASET, hm, list_cutoff=list_cutoff_eff(pipe), **kw
    )  # finite: admitted
    ep = pipe.embedding_w["env_params"].clone()
    ep[1:, 0] = float("inf")
    w = dict(pipe.embedding_w, env_params=ep)
    with pytest.raises(WideCutoffRefused) as ei:
        check_supported_scope(
            pipe.spec, w, FREE, DATASET, hm, list_cutoff=list_cutoff_eff(pipe), **kw
        )
    assert (
        isinstance(ei.value, (Refusal, NotImplementedError))
        and ei.value.code == "wide_cutoff_nonfinite"
    )
    assert "inf" in str(ei.value)


def test_shortcut_guard_refuses_a_cutoff_at_or_past_the_list_cutoff_and_periodic_cells():
    """The gradient step admits the long-range group only through the shortcut: a clamped cutoff >= the 6 A list cutoff (12 A here) or a periodic cell is refused loudly, naming the cutoff; the admitted case passes. (The tiny model's own
    cutoff is 5 A: inside the list.)"""

    def check(pipe, pbc):
        return check_supported_scope(
            pipe.spec,
            pipe.embedding_w,
            pbc,
            DATASET,
            _head_mask(pipe),
            allow_long_range=False,
            list_cutoff=6.0,
        )

    assert check(shortcut_pipeline(), FREE) is True
    with pytest.raises(DenseEmbeddingGroupRefused, match=r"list-math shortcut.*12\.0"):
        check(shortcut_pipeline(cut=12.0), FREE)
    with pytest.raises(DenseEmbeddingGroupRefused, match="list-math shortcut"):
        check(shortcut_pipeline(cut=6.0), FREE)  # at the list cutoff: refused too
    with pytest.raises(DenseEmbeddingGroupRefused, match="list-math shortcut"):
        check(
            shortcut_pipeline(), torch.ones(3, dtype=torch.bool)
        )  # periodic + long-range stays refused


def test_list_cutoff_eff_widens_only_past_the_list_cutoff():
    """``list_cutoff_eff``: the spec list cutoff while every long-range clamped cutoff is inside it (the step's embedding options are then the pipeline's own, untouched: those models are unchanged), the widest long-range cutoff +
    ``LONG_RANGE_LIST_MARGIN`` at or past it."""
    inside, over = shortcut_pipeline(), shortcut_pipeline(cut=LONG_RANGE_CUT_PAST_LIST)
    assert list_cutoff_eff(inside) == float(inside.layers[0].list_cutoff) == 6.0
    assert list_cutoff_eff(over) == pytest.approx(LONG_RANGE_CUT_PAST_LIST + LONG_RANGE_LIST_MARGIN)
    assert list_cutoff_eff(shortcut_pipeline(cut=6.0)) == pytest.approx(
        6.0 + LONG_RANGE_LIST_MARGIN
    )  # at the cutoff: widened (the shortcut needs <)
    assert DomainStep(inside, 0, 1, options=options())._embedding_options() == dict(
        inside._embedding_options()
    )
    assert DomainStep(over, 0, 1, options=options())._embedding_options()[
        "list_cutoff"
    ] == pytest.approx(LONG_RANGE_LIST_MARGIN + LONG_RANGE_CUT_PAST_LIST)


@pytest.mark.parametrize("transform", ["linear", "arcsinh"])
def test_pool_stress_matches_the_one_call_head(transform):
    """``_pool_stress`` of per-chunk head outputs (one chunk with 0 live atoms, no host counts) equals the head's own mean-then-undo over all atoms (the mean of the raw output, optional sinh, ``* std + mean``)."""
    g = torch.Generator().manual_seed(3)
    k, n = 2, 300
    raw = torch.randn(n, k, 6, generator=g)
    live = torch.ones(n, dtype=torch.bool)
    live[200:] = False  # the last chunk has no live atom
    sg, mu = torch.rand(k, 1) + 0.5, torch.randn(k, 1)

    def head(rows):
        m = live[rows]
        mean = (raw[rows] * m[:, None, None]).sum(0) / m.sum().clamp_min(1)  # (K, 6)
        mean = torch.sinh(mean) if transform == "arcsinh" else mean
        out = (mean * sg + mu)[:, None, :]  # (K, 1, 6)
        return out.masked_fill(m.sum() == 0, 0.0)

    me = SimpleNamespace(
        pipe=SimpleNamespace(
            head_w=SimpleNamespace(s_mean32=mu, s_std32=sg, s_transform=transform)
        ),
        world=1,
        group=None,
    )
    chunks = [slice(0, 128), slice(128, 256), slice(256, 300)]
    parts = [(head(c), live[c].sum(dtype=torch.float64)) for c in chunks]
    got = DomainStep._pool_stress(me, parts, DATASET)
    want = head(slice(0, n))
    assert float((got - want).abs().max() / want.abs().max()) < 1e-5
