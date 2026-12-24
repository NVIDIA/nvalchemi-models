# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The kernel selection per capability equals the table recorded before the backend registry was added (``data/selection_pre_l2.json``,
recorded by ``_selection.py`` at the commit before it): the same folders, acceptance, per-bundle refusals (messages included), release
rows and periodic dense routes for (8,0), (8,6), (9,0), (10,0), (10,3), (12,0). A bundle
absent from this package (an install without it) is compared where present. Each installed backend spec names the row's folder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nvalchemi_models.models.chi._kernels import _registry
from tests.models.chi.kernels.loader._selection import CAPABILITIES, selection_table

BASELINE = json.loads((Path(__file__).parent / "data" / "selection_pre_l2.json").read_text())
LIVE = selection_table()


@pytest.mark.parametrize("key", sorted(BASELINE))
def test_selection_row_unchanged(key):
    old, new = BASELINE[key], LIVE[key]
    assert set(new) == set(old), key
    for field in old:
        if field == "bundle_refusal":
            shared = set(old[field]) & set(new[field])
            assert set(new[field]) <= set(old[field]), (
                f"{key}: bundles not in the baseline: {set(new[field]) - set(old[field])}"
            )
            assert {b: new[field][b] for b in shared} == {b: old[field][b] for b in shared}, key
        else:
            assert new[field] == old[field], (key, field)


@pytest.mark.parametrize("cap", CAPABILITIES)
def test_installed_backend_names_the_selected_folder(cap):
    if not _registry.supports_capability(cap):
        pytest.skip(f"no native Chi backend installed for sm_{cap[0]}{cap[1]}")
    spec = _registry.get_backend_for_capability(cap)
    assert spec.arch_dir == LIVE[f"sm{cap[0]}{cap[1]}"]["arch_dir"]
