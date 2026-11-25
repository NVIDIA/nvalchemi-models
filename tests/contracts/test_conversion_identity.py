# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Content identity and canonical JSON checks for the conversion contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.converter import ImplementationIdentity
from tools.converter._identity import (
    _canonical_json,
    _copy_json_object,
    _implementation_identity,
)


def _write_implementation(root: Path) -> None:
    (root / "src").mkdir(parents=True)
    (root / "src" / "mapper.py").write_text("VALUE = 7\n", encoding="utf-8")
    (root / "recipe.py").write_text("def recipe(): pass\n", encoding="utf-8")


def test_content_identity_is_relocatable_and_uses_normalized_sorted_paths(
    tmp_path: Path,
) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "relocated"
    _write_implementation(first_root)
    _write_implementation(second_root)
    first = _implementation_identity(
        ImplementationIdentity(
            name="custom.recipe",
            revision="1",
            root=first_root,
            files=("src/./mapper.py", "recipe.py"),
        )
    )
    second = _implementation_identity(
        ImplementationIdentity(
            name="custom.recipe",
            revision="1",
            root=second_root,
            files=("recipe.py", "src/mapper.py"),
        )
    )

    assert first["sha256"] == second["sha256"]
    assert first["root"] != second["root"]
    assert first["files"] == ["recipe.py", "src/mapper.py"]

    (second_root / "src" / "mapper.py").write_text("VALUE = 8\n", encoding="utf-8")
    changed = _implementation_identity(
        ImplementationIdentity(
            name="custom.recipe",
            revision="1",
            root=second_root,
            files=("recipe.py", "src/mapper.py"),
        )
    )
    assert changed["sha256"] != first["sha256"]


@pytest.mark.parametrize(
    ("files", "message"),
    [
        (("../outside.py",), "escapes its root"),
        (("src/mapper.py", "src/mapper.py"), "duplicate identity path"),
        (("src/mapper.py", "src/./mapper.py"), "duplicate identity path"),
        (("missing.py",), "unavailable"),
        (("/absolute.py",), "must be relative"),
    ],
)
def test_identity_rejects_escaping_duplicate_missing_and_absolute_paths(
    tmp_path: Path, files: tuple[str, ...], message: str
) -> None:
    _write_implementation(tmp_path)
    identity = ImplementationIdentity(
        name="custom.recipe",
        revision="1",
        root=tmp_path,
        files=files,
    )
    with pytest.raises(ValueError, match=message):
        _implementation_identity(identity)


def test_canonical_json_is_sorted_copied_and_rejects_non_json_values() -> None:
    options = {"z": [1, {"b": True}], "a": "value"}
    detached = _copy_json_object(options)
    options["a"] = "changed"
    assert detached["a"] == "value"
    assert _canonical_json({"z": 1, "a": 2}) == b'{"a":2,"z":1}'

    with pytest.raises(ValueError, match="finite"):
        _canonical_json({"value": float("inf")})
    with pytest.raises(TypeError, match="not JSON-compatible"):
        _canonical_json({"value": (1, 2)})
    with pytest.raises(TypeError, match="keys must be strings"):
        _canonical_json({1: "value"})

    cyclic: list[object] = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError, match="cycles"):
        _canonical_json(cyclic)
