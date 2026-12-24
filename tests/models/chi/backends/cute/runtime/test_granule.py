# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shared pack-size rule (``nvalchemi_models.models.chi._serving.granule.pack_rows``): 64 rows up to 64 atoms, else a multiple of 128; the standard system builder and the release packer both use it (CPU)."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._serving import granule
from tests.models.chi import _systems as systems


@pytest.mark.parametrize(
    ("n", "rows"),
    [
        (0, 64),
        (1, 64),
        (33, 64),
        (63, 64),
        (64, 64),
        (65, 128),
        (96, 128),
        (127, 128),
        (128, 128),
        (129, 256),
        (999, 1024),
        (2048, 2048),
    ],
)
def test_pack_rows(n, rows):
    assert granule.pack_rows(n) == rows


def test_builder_default_padding_follows_the_rule():
    for n in (48, 64, 65, 100, 129):
        assert systems.builder_args(n_atoms=n).n_padded == granule.pack_rows(n)
    assert systems.builder_args(n_atoms=64, n_padded=128).n_padded == 128  # an explicit pad wins


def test_release_packer_uses_the_same_rule():
    from nvalchemi_models.models.chi._serving import (
        packer,  # the packer both executions share (the optimized InputPacker subclasses it)
    )

    assert packer.pack_rows is granule.pack_rows
    assert not hasattr(packer, "PACK_GRANULE"), (
        "a second copy of the granule would let the packer and the builder diverge"
    )
