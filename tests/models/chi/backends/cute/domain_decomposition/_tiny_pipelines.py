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
"""The tiny systems and pipelines of the domain-decomposition tests: a periodic crystal (list heads), a non-periodic cluster (dense attention heads, long-range embedding group), and the single-rank
inputs the multi-rank step is compared with. Every pipeline is the torch-reference (CPU) pipeline of the shared tiny model."""

from __future__ import annotations

import contextlib

import torch

import nvalchemi_models.models.chi._backends.cute.planning as R
from nvalchemi_models.models.chi._backends.cute.domain_decomposition.options import (
    DomainDecompositionOptions,
)
from nvalchemi_models.models.chi._geometry.tiles.boxes import morton_perm
from nvalchemi_models.models.chi._layers.attention import list_attention as list_attention_module
from tests.models.chi.backends.cute.planning.test_pipeline import DSPEC, SPEC, _pipe, _weights

__all__ = [
    "A",
    "DSPEC",
    "LONG_RANGE_CUT",
    "LONG_RANGE_CUT_PAST_LIST",
    "N",
    "SPEC",
    "cluster_system",
    "crystal_system",
    "dense_heads_pipeline",
    "exact_operand_rounding",
    "crystal_pipeline",
    "long_range_pipeline",
    "options",
    "shortcut_pipeline",
    "single_rank_inputs",
]

N, A = 512, 2.2
LONG_RANGE_CUT = 4.5  # a trained model's long-range cutoff (4.1 - 5.5 A): inside the 6 A list
LONG_RANGE_CUT_PAST_LIST = 6.244  # the cutoff of the shipped small models: past the 6 A list (the step builds its list at ``list_cutoff_eff`` = 6.254 A)


def crystal_system(cells: tuple[int, int, int] = (8, 8, 8)):
    """A jittered ``cells`` lattice (default 8 x 8 x 8 = 512 atoms, a periodic cube of 17.6 A, wider than twice the 6 A list cutoff) in Morton order: ``(pos, cell, z)``. The geometry tests that need a rank's chunk
    reach to be a strict subset of its columns pass ``(16, 8, 8)`` (1024 atoms)."""
    n = cells[0] * cells[1] * cells[2]
    g = torch.Generator().manual_seed(0)
    ix = torch.stack(torch.meshgrid(*(torch.arange(c) for c in cells), indexing="ij"), -1).reshape(
        -1, 3
    )
    pos = (ix.float() + 0.5) * A + 0.2 * (torch.rand(n, 3, generator=g) - 0.5)
    pos = pos[morton_perm(pos, 2.0)].contiguous()
    cell = torch.diag(torch.tensor([c * A for c in cells]))
    z = torch.randint(1, 8, (n,), generator=g)
    return pos, cell, z


def cluster_system(cells: tuple[int, int, int] = (4, 8, 16)):
    """A non-periodic cluster of a jittered ``cells`` lattice (default 4 x 8 x 16 = 512 atoms, ~8.8 x 17.6 x 35 A: every atom has dense-head neighbors within the 12 A dense cutoff, many do
    not reach across): ``(pos, cell, z)``."""
    n = cells[0] * cells[1] * cells[2]
    g = torch.Generator().manual_seed(3)
    ix = torch.stack(torch.meshgrid(*(torch.arange(c) for c in cells), indexing="ij"), -1).reshape(
        -1, 3
    )
    pos = (ix.float() + 0.5) * A + 0.2 * (torch.rand(n, 3, generator=g) - 0.5) + 130.0
    pos = pos[morton_perm(pos, 2.0)].contiguous()
    z = torch.randint(1, 8, (n,), generator=g)
    return pos, torch.eye(3) * 300.0, z


def crystal_pipeline(spec=DSPEC):
    """The tiny model with the dense head group and the long-range embedding group off (a crystal: list heads only)."""
    _, w = _weights(spec)
    emb = dict(w.embedding)
    hm = emb["dataset_head_mask"].clone()
    hm[:, spec.group_heads[0] :] = 0
    emb["dataset_head_mask"] = hm
    gm = emb["dataset_embed_group_mask"].clone()
    gm[..., 1:] = (
        0  # the long-range group is the molecules' (plain distances over all columns): off for a crystal
    )
    emb["dataset_embed_group_mask"] = gm
    return _pipe(spec, R.PipelineWeights(emb, w.layers, w.head))


def dense_heads_pipeline(spec=DSPEC):
    """The tiny model with the dense attention heads live and the long-range embedding group masked off for the dataset."""
    _, w = _weights(spec)
    emb = dict(w.embedding)
    gm = emb["dataset_embed_group_mask"].clone()
    gm[..., 1:] = 0
    emb["dataset_embed_group_mask"] = gm
    return _pipe(spec, R.PipelineWeights(emb, w.layers, w.head))


def long_range_pipeline(spec=DSPEC):
    """The tiny model with the dense attention heads AND the long-range (dense) embedding group live: a molecule-mode model."""
    _, w = _weights(spec)
    return _pipe(spec, R.PipelineWeights(dict(w.embedding), w.layers, w.head))


def shortcut_pipeline(spec=SPEC, cut=LONG_RANGE_CUT):
    """The long-range-live molecule model with every long-range group's clamped cutoff set to ``cut`` (inside the 6 A list: the list-math shortcut applies)."""
    _, w = _weights(spec)
    emb = dict(w.embedding)
    ep = emb["env_params"].clone()
    ep[1:, 0] = cut
    emb["env_params"] = ep
    return _pipe(spec, R.PipelineWeights(emb, w.layers, w.head))


def single_rank_inputs(pos, cell, z, *, periodic: bool, sample_id=None):
    """The one-sample, one-pack input of the single-rank pipeline (``sample_id`` (n,) int: -1 = padding; default every atom real)."""
    n = int(pos.shape[0])
    sid = (
        torch.zeros(1, n, dtype=torch.int64)
        if sample_id is None
        else sample_id.reshape(1, n).to(torch.int64)
    )
    return R.EmbeddingFwdInputs(
        pos=pos[None], cell=cell[None], pbc=torch.full((1, 3), periodic, dtype=torch.bool), atomic_numbers=z[None], sample_id=sid,
        dataset_id=torch.zeros(1, dtype=torch.int64), charge=torch.zeros(1), spin=torch.ones(1),
    )  # fmt: skip


def options(**kw) -> DomainDecompositionOptions:
    """The step options of the tests: 128 list slots and an unchunked direct step unless the test says otherwise."""
    return DomainDecompositionOptions(**({"neighbor_slots": 128, "row_chunk_size": 0} | kw))


@contextlib.contextmanager
def exact_operand_rounding():
    """The reference attention's bf16 operand rounding off (fp32 operands) for the body: the comparisons of different GEMM shapes (chunks, ranks) are about the layout, and with the rounding on a last-bit
    difference of the fp32 GEMMs flips a bf16 rounding of q / k / v and moves a force by ~1e-4 relative."""
    was = list_attention_module._ROUND_BF16
    list_attention_module.set_operand_rounding(False)
    try:
        yield
    finally:
        list_attention_module.set_operand_rounding(was)
