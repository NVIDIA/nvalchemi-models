# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""The shared conversion command exposes one manifest and custom-source route."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.convert as convert
import tools.converter as conversion_api
from tools import _checkpoints
from tools._checkpoints import CheckpointSpec
from tools.converter import _driver


def test_shared_conversion_help_is_available_without_a_checkpoint() -> None:
    result = subprocess.run(  # noqa: S603 - fixed module and argv, no shell.
        [sys.executable, "-m", "tools.convert", "--help"],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "--model" in result.stdout
    assert "--source" in result.stdout
    assert "--recipe" in result.stdout
    assert "--output" in result.stdout
    assert "--skip-numerical-validation" in result.stdout


def test_shared_conversion_rejects_manifest_and_custom_sources_together(
    tmp_path: Path,
) -> None:
    result = subprocess.run(  # noqa: S603 - fixed module and argv, no shell.
        [
            sys.executable,
            "-m",
            "tools.convert",
            "--model",
            "fixture",
            "--source",
            str(tmp_path / "source.pt"),
            "--upstream-python",
            sys.executable,
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 2
    assert "not allowed with argument" in result.stderr


def test_shared_conversion_reserves_success_stdout_for_absolute_path(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    output = (tmp_path / "native.safetensors").resolve()

    def convert_with_chatter(_arguments: object) -> Path:
        print("dependency import chatter")
        return output

    monkeypatch.setattr(convert, "_convert", convert_with_chatter)
    assert (
        convert.main(
            [
                "--source",
                str(tmp_path / "source.pt"),
                "--recipe",
                "fixture:recipe",
                "--output",
                str(output),
                "--upstream-python",
                sys.executable,
            ]
        )
        == 0
    )

    captured = capsys.readouterr()
    assert captured.out == f"{output}\n"
    assert "dependency import chatter\n" in captured.err


def test_manifest_cache_uses_the_shared_transaction_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tools import conversion

    spec = CheckpointSpec(
        model="fixture",
        family="uma",
        task="omat",
        source_url=None,
        source_sha256="0" * 64,
        source_filename="fixture.pt",
        conversion="uma",
    )
    source = tmp_path / spec.source_filename
    source.write_bytes(b"verified source")
    cache = tmp_path / "cache"
    native = cache / f"{spec.model}.safetensors"
    native.parent.mkdir()
    native.write_bytes(b"previous native artifact")
    interpreter = tmp_path / "upstream-python"
    interpreter.touch()
    recipe = object()
    calls: list[tuple[object, ...]] = []

    def convert_transaction(
        source_path: Path,
        output_path: Path,
        *,
        recipe: object,
        upstream_python: Path,
        options: dict[str, object],
        reconvert: bool,
    ) -> SimpleNamespace:
        calls.append((source_path, output_path, recipe, upstream_python, options, reconvert))
        return SimpleNamespace(path=output_path, cache_status="rebuilt")

    monkeypatch.setattr(_checkpoints, "download_verified", lambda _spec, _cache: source)
    monkeypatch.setattr(conversion, "get_recipe", lambda name: recipe if name == "uma" else None)
    monkeypatch.setattr(_driver, "_convert_checkpoint_with_status", convert_transaction)

    resolved = _checkpoints.ensure_artifacts(
        spec,
        cache_dir=cache,
        upstream_python=interpreter,
        force=True,
    )

    assert calls == [(source, native, recipe, interpreter, {"task": "omat"}, True)]
    assert resolved.native == native
    assert resolved.native_cache_status == "rebuilt"


@pytest.mark.parametrize(
    ("family", "task"),
    (("aimnet2", None), ("mace", None), ("sevennet", "mpa"), ("uma", "omat")),
)
def test_manifest_cli_routes_each_family_through_the_maintained_recipe(
    family: str,
    task: str | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tools import conversion

    spec = CheckpointSpec(
        model=f"fixture-{family}",
        family=family,
        task=task,
        source_url=None if family == "uma" else "https://example.invalid/source",
        source_sha256="0" * 64,
        source_filename="fixture.pt",
        conversion=family,
    )
    source = tmp_path / "verified-source.pt"
    source.touch()
    upstream_python = tmp_path / "upstream-python"
    upstream_python.touch()
    cache = tmp_path / "cache"
    recipe = object()
    seen: list[tuple[object, ...]] = []

    def convert_checkpoint(
        source_path: Path,
        output_path: Path,
        *,
        recipe: object,
        upstream_python: Path,
        options: dict[str, object],
        reconvert: bool,
        skip_numerical_validation: bool,
    ) -> Path:
        seen.append(
            (
                source_path,
                output_path,
                recipe,
                upstream_python,
                options,
                reconvert,
                skip_numerical_validation,
            )
        )
        return output_path.resolve()

    monkeypatch.setattr(_checkpoints, "load_manifest", lambda: (spec,))
    monkeypatch.setattr(_checkpoints, "download_verified", lambda _spec, _cache: source)
    monkeypatch.setattr(_checkpoints, "resolve_cache_dir", lambda _cache: cache)
    monkeypatch.setattr(conversion, "get_recipe", lambda name: recipe if name == family else None)
    monkeypatch.setattr(conversion_api, "convert_checkpoint", convert_checkpoint)

    assert (
        convert.main(
            [
                "--model",
                spec.model,
                "--upstream-python",
                str(upstream_python),
                "--cache-dir",
                str(cache),
                "--reconvert",
            ]
        )
        == 0
    )
    expected_options = {"task": task} if task is not None else {}
    assert seen == [
        (
            source,
            cache / f"{spec.model}.safetensors",
            recipe,
            upstream_python,
            expected_options,
            True,
            False,
        )
    ]
    assert capsys.readouterr().out == f"{(cache / f'{spec.model}.safetensors').resolve()}\n"


def test_manifest_cli_routes_explicit_nse_catalog_entry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tools import conversion

    spec = next(
        item for item in _checkpoints.load_manifest() if item.model == "aimnet2-nse-wB97M-member-0"
    )
    source = tmp_path / spec.source_filename
    source.touch()
    cache = tmp_path / "cache"
    upstream_python = tmp_path / "upstream-python"
    upstream_python.touch()
    recipe = object()
    seen: list[tuple[object, ...]] = []

    def convert_checkpoint(source_path: Path, output_path: Path, **kwargs: object) -> Path:
        seen.append((source_path, output_path, kwargs["recipe"], kwargs["options"]))
        return output_path.resolve()

    monkeypatch.setattr(_checkpoints, "download_verified", lambda _spec, _cache: source)
    monkeypatch.setattr(_checkpoints, "resolve_cache_dir", lambda _cache: cache)
    monkeypatch.setattr(
        conversion,
        "get_recipe",
        lambda family: recipe if family == "aimnet2" else None,
    )
    monkeypatch.setattr(conversion_api, "convert_checkpoint", convert_checkpoint)

    assert convert.main(["--model", spec.model, "--upstream-python", str(upstream_python)]) == 0
    assert seen == [(source, cache / f"{spec.model}.safetensors", recipe, {})]
    assert capsys.readouterr().out == f"{(cache / f'{spec.model}.safetensors').resolve()}\n"


def test_custom_cli_imports_native_module_and_loads_local_recipe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib

    module_name = "fixture_native_registration_c10"
    (tmp_path / f"{module_name}.py").write_text("REGISTERED = True\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    recipe_file = tmp_path / "custom_recipe.py"
    recipe_file.write_text("def recipe():\n    return {'name': 'custom'}\n", encoding="utf-8")
    source = tmp_path / "source.pt"
    source.touch()
    upstream_python = tmp_path / "upstream-python"
    upstream_python.touch()
    options_path = tmp_path / "options.json"
    options_path.write_text(json.dumps({"precision": "float32"}), encoding="utf-8")
    output = tmp_path / "custom.safetensors"
    seen: list[tuple[object, ...]] = []

    def convert_checkpoint(
        source_path: Path,
        output_path: Path,
        **kwargs: object,
    ) -> Path:
        seen.append((source_path, output_path, kwargs))
        return output_path.resolve()

    monkeypatch.setattr(conversion_api, "convert_checkpoint", convert_checkpoint)
    assert (
        convert.main(
            [
                "--source",
                str(source),
                "--recipe",
                f"{recipe_file}:recipe",
                "--options",
                str(options_path),
                "--native-module",
                module_name,
                "--output",
                str(output),
                "--upstream-python",
                str(upstream_python),
            ]
        )
        == 0
    )

    assert importlib.import_module(module_name).REGISTERED is True
    assert seen == [
        (
            source,
            output,
            {
                "recipe": {"name": "custom"},
                "upstream_python": upstream_python,
                "options": {"precision": "float32"},
                "reconvert": False,
                "skip_numerical_validation": False,
            },
        )
    ]
    assert capsys.readouterr().out == f"{output.resolve()}\n"
