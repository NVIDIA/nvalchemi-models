# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``auto`` counts and logs, once per reason, each moments call it keeps on the torch reference."""

from __future__ import annotations

import logging
from types import SimpleNamespace

from nvalchemi_models.models.chi._backends.cute.training import fused_list_attention as fla


def test_each_reason_is_logged_once_and_counted_every_time(caplog):
    basis = SimpleNamespace()
    with caplog.at_level(logging.WARNING, logger=fla.__name__):
        for _ in range(3):
            fla._keep_on_reference(basis, "reason a")
        fla._keep_on_reference(basis, "reason b")
    assert basis.__dict__[fla._FALLBACKS_KEY] == {"reason a": 3, "reason b": 1}
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 2
    assert "reason a" in messages[0] and "reason b" in messages[1]


def test_the_public_view_is_a_copy():
    import torch

    from nvalchemi_models.models.chi._geometry.disp_basis import DispBasisEmbedding

    holder = torch.nn.Module()
    basis = object.__new__(DispBasisEmbedding)
    torch.nn.Module.__init__(basis)
    basis.__dict__[fla._FALLBACKS_KEY] = {"why": 2}
    holder.disp_basis = basis
    view = fla.FusedListAttention.moments_fallbacks(holder)
    view.clear()
    assert fla.FusedListAttention.moments_fallbacks(holder) == {"why": 2}
