# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint catalog defaults and explicitly selected models."""

from __future__ import annotations

from tools._checkpoints import load_manifest, select_models
from tools.e2e import _DEFAULT_MODELS

NSE_MODEL = "aimnet2-nse-wB97M-member-0"


def test_nse_is_in_main_manifest_but_is_not_default_selected() -> None:
    manifest = load_manifest()
    all_models = {spec.model: spec for spec in manifest}
    defaults = select_models(None, manifest=manifest)

    assert NSE_MODEL in all_models
    assert all_models[NSE_MODEL].selection == "explicit"
    assert NSE_MODEL not in {spec.model for spec in defaults}
    assert set(_DEFAULT_MODELS) <= {spec.model for spec in defaults}
    assert len(all_models) == len(manifest)
    assert len({spec.source_filename for spec in manifest}) == len(manifest)


def test_explicit_model_selection_resolves_nse_in_manifest_order() -> None:
    manifest = load_manifest()

    assert select_models((NSE_MODEL,), manifest=manifest) == (
        next(spec for spec in manifest if spec.model == NSE_MODEL),
    )
