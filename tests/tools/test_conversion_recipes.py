# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Identity coverage for the maintained conversion recipes."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from tools.conversion import get_recipe
from tools.conversion.recipes import _identity
from tools.converter._identity import _implementation_identity


@pytest.mark.parametrize("family", ("aimnet2", "mace", "sevennet", "uma"))
def test_maintained_recipe_uses_an_absolute_worker_file(family: str) -> None:
    recipe = get_recipe(family)
    worker_path, callable_name = recipe.extractor.rsplit(":", 1)

    assert recipe.model_type == family
    assert callable_name == "extract"
    assert Path(worker_path).is_absolute()
    assert Path(worker_path).is_file()


@pytest.mark.parametrize(
    ("family", "semantic_helper"),
    (
        ("aimnet2", "nvalchemi_models/nn/_geometry.py"),
        ("uma", "tools/conversion/_uma_source.py"),
    ),
)
def test_maintained_identity_tracks_declared_semantic_helpers(
    tmp_path: Path,
    family: str,
    semantic_helper: str,
) -> None:
    identity = _identity(family)
    assert semantic_helper in identity.files

    copied_root = tmp_path / "repository"
    for relative in identity.files:
        source = identity.root / relative
        destination = copied_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    copied_identity = replace(identity, root=copied_root)
    before = _implementation_identity(copied_identity)["sha256"]
    helper_copy = copied_root / semantic_helper
    helper_copy.write_text(helper_copy.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    after = _implementation_identity(copied_identity)["sha256"]
    assert after != before
