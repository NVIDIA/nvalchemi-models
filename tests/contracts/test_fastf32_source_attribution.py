# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The adapted SM80 layout must retain its source and binary BSD notice."""

import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_cutlass_layout_notice_is_in_the_source_and_wheel_manifests() -> None:
    attribution_path = ".licenses/source-attributions.json"
    manifest = json.loads((ROOT / attribution_path).read_text(encoding="utf-8"))
    (component,) = (
        item
        for item in manifest["components"]
        if item["name"] == "CUTLASS Ampere shared-memory B layout"
    )
    notice_path = component["notice"]
    notice = (ROOT / notice_path).read_text(encoding="utf-8")
    assert component["copyright"] in notice
    assert component["revision"] in notice
    assert "Redistribution and use in source and binary forms" in notice
    assert '"AS IS"' in notice
    for upstream in component["upstream_files"]:
        for file in upstream["local_files"]:
            content = (ROOT / file).read_text(encoding="utf-8")
            assert "SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0" in content
            assert notice_path in content

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert notice_path in config["project"]["license-files"]
    sdist = config["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    assert f"/{notice_path}" in sdist
    assert f"/{attribution_path}" in sdist


def test_vendored_source_credits_and_notices_are_packaged() -> None:
    inventory_path = ".licenses/source-attributions.json"
    inventory = json.loads((ROOT / inventory_path).read_text())
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    license_files = project["project"]["license-files"]
    sdist_files = project["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    assert inventory["schema"] == 1 and inventory["components"]
    for path in (inventory_path, *(record["notice"] for record in inventory["components"])):
        assert (ROOT / path).is_file(), path
        assert path in license_files, f"wheel metadata omits {path}"
        assert f"/{path}" in sdist_files, f"source distribution omits {path}"
    for record in inventory["components"]:
        assert re.fullmatch(r"[a-f0-9]{40}", record["revision"])
        assert record["release"] and record["upstream_files"]
        assert (ROOT / record["notice"]).read_text().find(record["copyright"]) >= 0
        for upstream in record["upstream_files"]:
            assert re.fullmatch(r"[a-f0-9]{40}", upstream["git_blob_sha"])
            assert upstream["url"] == (
                f"{record['repository']}/blob/{record['revision']}/{upstream['path']}"
            )
            for local in upstream["local_files"]:
                path = ROOT / local
                assert path.is_file(), local
                assert record["revision"] in path.read_text(), f"missing release credit in {local}"
