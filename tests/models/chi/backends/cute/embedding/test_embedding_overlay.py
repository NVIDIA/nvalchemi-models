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

"""The embedding arena's stage-lifetime overlay (``embedding.embedding_overlay``): groups share one base, nothing else aliases them (``mo_gbox`` of the dm_fwd moments call, ``rd_p2`` / ``rd_p2s`` that span both groups), and the overlay costs less than the flat layout."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._backends.cute.embedding import stage as E
from nvalchemi_models.models.chi._backends.cute.embedding import torch_stages as ref
from nvalchemi_models.models.chi._backends.cute.planning.arena import ArenaLayout


def _ws(m=4096, with_gbox=True):
    ws = ref.readout_requests(m, 768, 2, 128, 512, True)
    ws["mo_moment"] = m * 2 * 128 * 3 * 4
    ws["mo_occ"] = m * 2 * 128 * 4
    ws["rd_s64"] = 64
    ws["rd_s32"] = 64
    if with_gbox:
        ws["mo_gbox"] = 1 << 20
    return ws


def _span(layout, name):
    s = next(x for x in layout if x.name == name)
    return s.offset, s.end


def _disjoint(a, b):
    return a[1] <= b[0] or b[1] <= a[0]


@pytest.mark.parametrize("with_gbox", [True, False])
def test_overlay_aliases_only_across_groups(with_gbox):
    ws = _ws(with_gbox=with_gbox)
    groups = E.embedding_overlay(ws)
    assert len(groups) == 2 and all(groups)
    lay = ArenaLayout.from_requests(ws, overlay=groups)
    flat = ArenaLayout.from_requests(ws)
    assert lay.total_bytes < flat.total_bytes
    members = {n for g in groups for n in g}
    # within a group: back to back (disjoint); across groups: they start at one base
    for g in groups:
        spans = [_span(lay, n) for n in g]
        for i, a in enumerate(spans):
            for b in spans[i + 1 :]:
                assert _disjoint(a, b)
    assert min(_span(lay, n)[0] for n in groups[0]) == min(_span(lay, n)[0] for n in groups[1])
    # everything outside the groups (mo_gbox, rd_p2, rd_p2s, the sample tables) aliases no member
    for n in ws:
        if n in members:
            continue
        for g in groups:
            for m_ in g:
                assert _disjoint(_span(lay, n), _span(lay, m_)), (n, m_)
    assert "mo_gbox" not in members and "rd_emb" not in ws


def test_overlay_is_empty_without_the_readout_scratch():
    assert E.embedding_overlay({"mo_gbox": 8, "fused_embedding_scratch": 16}) == ()
