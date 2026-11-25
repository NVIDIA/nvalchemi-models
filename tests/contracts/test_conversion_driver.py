# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public driver checks for cache identity, isolated extraction and publication."""

from __future__ import annotations

import os
import shutil
import site
import subprocess
import sys
import sysconfig
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from pydantic import BaseModel, ConfigDict
from torch import nn

from nvalchemi_models.models._checkpoint import read_native_checkpoint, write_native_checkpoint
from nvalchemi_models.registry import load_model, register_model_type
from tools.converter import (
    ConversionRecipe,
    ConversionResult,
    Coverage,
    ExportBundle,
    ImplementationIdentity,
    QualificationContext,
    QualificationPolicy,
    QualificationResult,
    _driver,
    convert_checkpoint,
)
from tools.converter._driver import _convert_checkpoint_with_status


class _ToyConstruction(BaseModel):
    """Small registered construction schema used by the conversion test."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    width: int = 2
    weight_trainable: bool = True


class _ToyModel(nn.Module):
    """Small native family with an alias, frozen parameter and persistent buffer."""

    def __init__(self, construction: _ToyConstruction) -> None:
        super().__init__()
        self.construction = construction
        self.weight = nn.Parameter(torch.zeros(construction.width))
        self.weight_alias = self.weight
        self.frozen = nn.Parameter(torch.zeros(construction.width), requires_grad=False)
        self.register_buffer("scale", torch.ones(()))

    @classmethod
    def from_construction(
        cls,
        construction: BaseModel,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> _ToyModel:
        del validate_inputs
        model = cls(construction)  # type: ignore[arg-type]
        model.weight.requires_grad_(construction.weight_trainable)  # type: ignore[attr-defined]
        if device is not None:
            model.to(device)
        return model

    def export_construction(self) -> BaseModel:
        return self.construction


register_model_type(
    "tests.conversion.driver_toy",
    model_class=_ToyModel,
    construction_type=_ToyConstruction,
    construction_version=1,
)


def _map_export(
    bundle: ExportBundle,
    options: Mapping[str, object],
) -> ConversionResult:
    expected_prefix = options.get("expected_prefix")
    if expected_prefix is not None:
        assert bundle.metadata["child_prefix"] == expected_prefix
    construction = _ToyConstruction(
        weight_trainable=options.get("construction_weight_trainable", True)  # type: ignore[arg-type]
    )
    return ConversionResult(
        model_type="tests.conversion.driver_toy",
        construction_version=1,
        construction=construction,
        state_dict={
            "weight": bundle.tensors["source.weight"],
            "weight_alias": bundle.tensors["source.weight"].clone(),
            "frozen": bundle.tensors["source.frozen"],
            "scale": torch.ones(()),
        },
        parameter_trainability=options.get(
            "parameter_trainability",
            {"weight": True, "weight_alias": True, "frozen": False},
        ),  # type: ignore[arg-type]
        coverage=Coverage(
            consumed_source=frozenset({"source.weight", "source.frozen"}),
            dropped_source={},
            mapped_target=frozenset({"weight", "weight_alias", "frozen"}),
            reconstructed_target={"scale": "fixed unit scale"},
        ),
    )


def _qualify(
    bundle: ExportBundle,
    context: QualificationContext,
    options: Mapping[str, object],
) -> QualificationResult:
    del bundle, options
    envelope, _ = read_native_checkpoint(context.candidate_checkpoint, device="cpu")
    assert envelope.provenance["conversion"]["qualification"]["status"] == "pending"
    policy = _policy()
    return QualificationResult(
        status="passed",
        routes=policy.routes,
        metrics={"energy_rmse": 0.0},
        tolerances=policy.tolerances,
        devices=policy.devices,
        reason=None,
    )


def _failed_qualification(
    bundle: ExportBundle,
    context: QualificationContext,
    options: Mapping[str, object],
) -> QualificationResult:
    del bundle, context, options
    policy = _policy()
    return QualificationResult(
        status="failed",
        routes=policy.routes,
        metrics={"energy_rmse": 1.0},
        tolerances=policy.tolerances,
        devices=policy.devices,
        reason="intentional test failure",
    )


def _policy() -> QualificationPolicy:
    return QualificationPolicy(
        routes=("energy",),
        comparator_revision="toy-reference-v1",
        tolerances={"energy_rmse": 0.01},
        devices={"native": "cpu", "reference": "cpu"},
    )


def _write_recipe_files(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "extract_worker.py").write_text(
        """import json
import os
import sys
from pathlib import Path
import torch
from safetensors.torch import save_file

def extract(job):
    output = Path(job['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    marker = Path(job['options']['marker'])
    marker.write_text(marker.read_text() + 'x' if marker.exists() else 'x')
    save_file({
        'source.weight': torch.tensor([2.0, 3.0]),
        'source.frozen': torch.tensor([4.0, 5.0]),
    }, output / 'state.safetensors')
    metadata = {
        'schema_version': job['export_schema_version'],
        'source_model_class': 'UpstreamToy',
        'stress_supervised_tasks': ['fixture_task'],
        'child_prefix': sys.prefix,
    }
    (output / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
""",
        encoding="utf-8",
    )
    (root / "mapper.py").write_text(
        "# mapper identity for the conversion fixture\n", encoding="utf-8"
    )


def _recipe(root: Path, *, qualify=_qualify) -> ConversionRecipe:
    return ConversionRecipe(
        name="tests.toy-conversion",
        revision="v1",
        model_type="tests.conversion.driver_toy",
        construction_version=1,
        construction_device="cpu",
        qualification=_policy(),
        extractor="./extract_worker.py:extract",
        identities=(
            ImplementationIdentity(
                name="toy-conversion",
                revision="v1",
                root=root,
                files=("extract_worker.py", "mapper.py"),
            ),
        ),
        map_export=_map_export,
        qualify=qualify,
    )


def _symlink_venv(root: Path) -> Path:
    """Create a minimal real venv whose executable symlink tests prefix retention."""
    executable = Path(sys.executable).resolve(strict=True)
    environment = root / "selected-venv"
    binary_directory = environment / "bin"
    binary_directory.mkdir(parents=True)
    (binary_directory / "python").symlink_to(executable)
    (environment / "pyvenv.cfg").write_text(
        f"home = {sysconfig.get_config_var('BINDIR')}\n"
        "include-system-site-packages = false\n"
        f"version = {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}\n",
        encoding="utf-8",
    )
    return binary_directory / "python"


def test_driver_preserves_selected_venv_and_reports_same_transaction_cache_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_recipe_files(tmp_path)
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.pt"
    source.write_bytes(b"upstream-checkpoint")
    marker = tmp_path / "worker-runs.txt"
    interpreter = _symlink_venv(tmp_path)
    assert interpreter.is_symlink()
    assert os.path.isabs(str(interpreter.absolute()))
    package_paths = [str(path) for path in site.getsitepackages()]
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        package_paths.append(existing_pythonpath)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(package_paths))

    recipe = _recipe(tmp_path)
    output = tmp_path / "native.safetensors"
    options = {"marker": str(marker), "expected_prefix": str(interpreter.parent.parent)}
    result = convert_checkpoint(
        source,
        output,
        recipe=recipe,
        upstream_python=interpreter,
        options=options,
    )
    assert result == output.absolute()
    assert marker.read_text(encoding="utf-8") == "x"
    envelope, tensors = read_native_checkpoint(output, device="cpu")
    assert envelope.provenance["conversion"]["upstream_python"] == str(interpreter.absolute())
    assert envelope.provenance["conversion"]["qualification"]["status"] == "passed"
    original_fingerprint = envelope.provenance["conversion"]["qualified_payload_fingerprint"]
    assert original_fingerprint["version"] == 1
    assert original_fingerprint["algorithm"] == "sha256"
    assert len(original_fingerprint["digest"]) == 64
    upstream = envelope.provenance["conversion"]["export"]["metadata"]["upstream_environment"]
    assert upstream["python"] == sys.version.split()[0]
    assert "torch" in upstream["packages"]
    assert envelope.provenance["conversion"]["export"]["metadata"]["stress_supervised_tasks"] == [
        "fixture_task"
    ]
    torch.testing.assert_close(tensors["weight"], torch.tensor([2.0, 3.0]))
    assert envelope.tensor_inventory["weight"]["requires_grad"] is True
    assert envelope.tensor_inventory["weight_alias"]["requires_grad"] is True
    assert envelope.tensor_inventory["frozen"]["requires_grad"] is False
    restored = load_model(output)
    assert restored.weight is restored.weight_alias
    assert restored.weight.requires_grad is True
    assert restored.frozen.requires_grad is False

    reused = _convert_checkpoint_with_status(
        source,
        output,
        recipe=recipe,
        upstream_python=interpreter,
        options=options,
    )
    assert reused.cache_status == "reused"
    assert reused.path == output.absolute()
    assert marker.read_text(encoding="utf-8") == "x"

    envelope, tensors = read_native_checkpoint(output, device="cpu")
    corrupted_provenance = dict(envelope.provenance)
    corrupted_conversion = dict(corrupted_provenance["conversion"])
    corrupted_qualification = dict(corrupted_conversion["qualification"])
    corrupted_qualification["metrics"] = {}
    corrupted_conversion["qualification"] = corrupted_qualification
    corrupted_provenance["conversion"] = corrupted_conversion
    write_native_checkpoint(
        output,
        model_type=envelope.model_type,
        construction_version=envelope.construction_version,
        construction=envelope.construction,
        tensors=tensors,
        inventory=envelope.tensor_inventory,
        provenance=corrupted_provenance,
    )
    malformed_report = _convert_checkpoint_with_status(
        source,
        output,
        recipe=recipe,
        upstream_python=interpreter,
        options=options,
    )
    assert malformed_report.cache_status == "rebuilt"
    assert marker.read_text(encoding="utf-8") == "xx"

    (tmp_path / "mapper.py").write_text("# changed mapper identity\n", encoding="utf-8")
    rebuilt = _convert_checkpoint_with_status(
        source,
        output,
        recipe=recipe,
        upstream_python=interpreter,
        options=options,
    )
    assert rebuilt.cache_status == "rebuilt"
    assert marker.read_text(encoding="utf-8") == "xxx"


def test_saved_model_weight_update_invalidates_qualified_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    output = tmp_path / "native.safetensors"
    convert_checkpoint(
        source, output, recipe=recipe, options=options, upstream_python=sys.executable
    )
    envelope, _ = read_native_checkpoint(output, device="cpu")
    qualified_fingerprint = envelope.provenance["conversion"]["qualified_payload_fingerprint"]

    model = load_model(output)
    with torch.no_grad():
        model.weight[1] = 99.0
    from nvalchemi_models.registry import save_model

    save_model(model, output)

    saved_envelope, saved_tensors = read_native_checkpoint(output, device="cpu")
    assert (
        saved_envelope.provenance["conversion"]["qualified_payload_fingerprint"]
        == qualified_fingerprint
    )
    torch.testing.assert_close(saved_tensors["weight"], torch.tensor([2.0, 99.0]))
    assert Path(options["marker"]).read_text(encoding="utf-8") == "x"

    rebuilt = _convert_checkpoint_with_status(
        source,
        output,
        recipe=recipe,
        options=options,
        upstream_python=sys.executable,
    )

    assert rebuilt.cache_status == "rebuilt"
    assert Path(options["marker"]).read_text(encoding="utf-8") == "xx"
    _, restored_tensors = read_native_checkpoint(output, device="cpu")
    torch.testing.assert_close(restored_tensors["weight"], torch.tensor([2.0, 3.0]))


def test_provenance_only_checkpoint_edit_preserves_cache_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    output = tmp_path / "native.safetensors"
    convert_checkpoint(
        source, output, recipe=recipe, options=options, upstream_python=sys.executable
    )
    envelope, tensors = read_native_checkpoint(output, device="cpu")
    provenance = dict(envelope.provenance)
    provenance["implementation_roots"] = {"description": "edited outside the payload"}
    write_native_checkpoint(
        output,
        model_type=envelope.model_type,
        construction_version=envelope.construction_version,
        construction=envelope.construction,
        tensors=tensors,
        inventory=envelope.tensor_inventory,
        provenance=provenance,
    )

    reused = _convert_checkpoint_with_status(
        source,
        output,
        recipe=recipe,
        options=options,
    )

    assert reused.cache_status == "reused"
    assert Path(options["marker"]).read_text(encoding="utf-8") == "x"


@pytest.mark.parametrize("corruption", ("missing", "malformed", "unsupported", "mismatch"))
def test_cache_requires_a_supported_matching_payload_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    output = tmp_path / "native.safetensors"
    convert_checkpoint(
        source, output, recipe=recipe, options=options, upstream_python=sys.executable
    )
    envelope, tensors = read_native_checkpoint(output, device="cpu")
    provenance = dict(envelope.provenance)
    conversion = dict(provenance["conversion"])
    fingerprint = dict(conversion["qualified_payload_fingerprint"])
    if corruption == "missing":
        conversion.pop("qualified_payload_fingerprint")
    elif corruption == "malformed":
        conversion["qualified_payload_fingerprint"] = [1, "sha256", "0" * 64]
    elif corruption == "unsupported":
        fingerprint["version"] = 2
        conversion["qualified_payload_fingerprint"] = fingerprint
    else:
        fingerprint["digest"] = "0" * 64
        conversion["qualified_payload_fingerprint"] = fingerprint
    provenance["conversion"] = conversion
    write_native_checkpoint(
        output,
        model_type=envelope.model_type,
        construction_version=envelope.construction_version,
        construction=envelope.construction,
        tensors=tensors,
        inventory=envelope.tensor_inventory,
        provenance=provenance,
    )
    previous = output.read_bytes()

    with pytest.raises(ValueError, match="cache miss.*upstream interpreter"):
        _convert_checkpoint_with_status(source, output, recipe=recipe, options=options)

    assert output.read_bytes() == previous
    assert Path(options["marker"]).read_text(encoding="utf-8") == "x"


@pytest.mark.parametrize("change", ("buffer", "construction", "trainability", "inventory"))
def test_qualified_cache_fingerprint_covers_full_payload_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    output = tmp_path / "native.safetensors"
    convert_checkpoint(
        source, output, recipe=recipe, options=options, upstream_python=sys.executable
    )
    envelope, tensors = read_native_checkpoint(output, device="cpu")
    inventory = {name: dict(entry) for name, entry in envelope.tensor_inventory.items()}
    construction = dict(envelope.construction)
    changed_tensors = dict(tensors)
    if change == "buffer":
        changed_tensors["scale"] = torch.tensor(2.0)
    elif change == "construction":
        construction["weight_trainable"] = False
    elif change == "trainability":
        inventory["weight"]["requires_grad"] = False
    else:
        inventory["scale"] = {
            "shape": inventory["scale"]["shape"],
            "dtype": inventory["scale"]["dtype"],
            "kind": "parameter",
            "requires_grad": False,
        }
    write_native_checkpoint(
        output,
        model_type=envelope.model_type,
        construction_version=envelope.construction_version,
        construction=construction,
        tensors=changed_tensors,
        inventory=inventory,
        provenance=envelope.provenance,
    )
    previous = output.read_bytes()

    with pytest.raises(ValueError, match="cache miss.*upstream interpreter"):
        _convert_checkpoint_with_status(source, output, recipe=recipe, options=options)

    assert output.read_bytes() == previous
    assert Path(options["marker"]).read_text(encoding="utf-8") == "x"


def test_qualifier_cannot_change_the_candidate_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    output = tmp_path / "native.safetensors"
    output.write_bytes(b"previous artifact")
    previous = output.read_bytes()

    def mutate_candidate(bundle, context, callback_options):
        del bundle, callback_options
        envelope, tensors = read_native_checkpoint(context.candidate_checkpoint, device="cpu")
        changed = {name: tensor.clone() for name, tensor in tensors.items()}
        with torch.no_grad():
            changed["weight"][0] = 99.0
            changed["weight_alias"][0] = 99.0
        write_native_checkpoint(
            context.candidate_checkpoint,
            model_type=envelope.model_type,
            construction_version=envelope.construction_version,
            construction=envelope.construction,
            tensors=changed,
            inventory=envelope.tensor_inventory,
            provenance=envelope.provenance,
        )
        return _qualify(None, context, {})

    with pytest.raises(RuntimeError, match="conversion qualification failed") as captured:
        convert_checkpoint(
            source,
            output,
            recipe=_recipe(tmp_path, qualify=mutate_candidate),
            upstream_python=sys.executable,
            options=options,
            reconvert=True,
        )

    assert isinstance(captured.value.__cause__, ValueError)
    assert "candidate payload changed during qualification" in str(captured.value.__cause__)
    assert output.read_bytes() == previous


def test_final_save_cannot_change_the_qualified_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    output = tmp_path / "native.safetensors"
    output.write_bytes(b"previous artifact")
    previous = output.read_bytes()
    original_save_model = _driver.save_model

    def mutate_before_final_save(model, path, *, provenance=None):
        if provenance is not None:
            conversion = provenance.get("conversion", {})
            qualification = conversion.get("qualification", {})
            if qualification.get("status") == "passed":
                with torch.no_grad():
                    model.weight[1] = 99.0
        return original_save_model(model, path, provenance=provenance)

    monkeypatch.setattr(_driver, "save_model", mutate_before_final_save)

    with pytest.raises(RuntimeError, match="conversion publication failed") as captured:
        convert_checkpoint(
            source,
            output,
            recipe=recipe,
            upstream_python=sys.executable,
            options=options,
            reconvert=True,
        )

    assert isinstance(captured.value.__cause__, ValueError)
    assert "final payload differs from the qualified candidate" in str(captured.value.__cause__)
    assert output.read_bytes() == previous


def test_failed_qualification_keeps_prior_native_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_recipe_files(tmp_path)
    source = tmp_path / "source.pt"
    source.write_bytes(b"upstream-checkpoint")
    output = tmp_path / "native.safetensors"
    output.write_bytes(b"previous artifact")
    before = output.read_bytes()
    original_rmtree = shutil.rmtree

    def fail_stage_cleanup(path: str | os.PathLike[str], *args: object, **kwargs: object) -> None:
        if Path(path).name.startswith(".native.safetensors.conversion-"):
            raise OSError("controlled staging cleanup failure")
        original_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(_driver.shutil, "rmtree", fail_stage_cleanup)

    with pytest.raises(RuntimeError, match="conversion qualification failed") as captured:
        convert_checkpoint(
            source,
            output,
            recipe=_recipe(tmp_path, qualify=_failed_qualification),
            upstream_python=sys.executable,
            options={"marker": str(tmp_path / "runs.txt")},
            reconvert=True,
        )

    assert isinstance(captured.value.__cause__, ValueError)
    assert output.read_bytes() == before
    leftovers = list(tmp_path.glob(".native.safetensors.conversion-*"))
    assert len(leftovers) == 1
    assert "controlled staging cleanup failure" in capsys.readouterr().err
    original_rmtree(leftovers[0])


def test_failed_extractor_preserves_worker_cause_and_bounded_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_recipe_files(tmp_path)
    (tmp_path / "extract_worker.py").write_text(
        "import sys\n"
        "print('child stdout marker')\n"
        "print('child stderr marker', file=sys.stderr)\n"
        "raise SystemExit(11)\n",
        encoding="utf-8",
    )
    source = tmp_path / "source.pt"
    source.write_bytes(b"upstream-checkpoint")
    output = tmp_path / "native.safetensors"
    output.write_bytes(b"previous artifact")
    before = output.read_bytes()

    with pytest.raises(RuntimeError, match="conversion extraction failed") as captured:
        convert_checkpoint(
            source,
            output,
            recipe=_recipe(tmp_path),
            upstream_python=sys.executable,
            options={"marker": str(tmp_path / "runs.txt")},
            reconvert=True,
        )

    assert isinstance(captured.value.__cause__, subprocess.CalledProcessError)
    assert "child stderr marker" in str(captured.value)
    forwarded = capsys.readouterr().err
    assert "child stdout marker" in forwarded
    assert "child stderr marker" in forwarded
    assert output.read_bytes() == before


@pytest.mark.parametrize(
    "trainability",
    [
        {"weight": True, "weight_alias": True},
        {"weight": True, "weight_alias": True, "frozen": False, "extra": False},
        {"weight": True, "weight_alias": True, "frozen": False, "scale": True},
    ],
    ids=("missing", "extra", "buffer"),
)
def test_driver_requires_exact_parameter_trainability_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trainability: dict[str, bool],
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_recipe_files(tmp_path)
    source = tmp_path / "source.pt"
    source.write_bytes(b"upstream-checkpoint")
    output = tmp_path / "native.safetensors"
    output.write_bytes(b"previous artifact")
    before = output.read_bytes()

    with pytest.raises(RuntimeError, match="conversion mapping failed") as captured:
        convert_checkpoint(
            source,
            output,
            recipe=_recipe(tmp_path),
            upstream_python=sys.executable,
            options={
                "marker": str(tmp_path / "runs.txt"),
                "parameter_trainability": trainability,
            },
            reconvert=True,
        )

    assert "parameter_trainability mismatch" in str(captured.value.__cause__)
    assert output.read_bytes() == before


@pytest.mark.parametrize(
    ("trainability", "construction_trainable", "message"),
    [
        (
            {"weight": True, "weight_alias": True, "frozen": False},
            False,
            "representation",
        ),
        (
            {"weight": True, "weight_alias": False, "frozen": False},
            True,
            "alias trainability disagrees",
        ),
    ],
    ids=("cannot-unfreeze", "alias-mask-disagrees"),
)
def test_driver_preserves_construction_trainability_and_alias_constraints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trainability: dict[str, bool],
    construction_trainable: bool,
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_recipe_files(tmp_path)
    source = tmp_path / "source.pt"
    source.write_bytes(b"upstream-checkpoint")
    output = tmp_path / "native.safetensors"
    output.write_bytes(b"previous artifact")
    before = output.read_bytes()

    with pytest.raises(RuntimeError, match="conversion coverage failed") as captured:
        convert_checkpoint(
            source,
            output,
            recipe=_recipe(tmp_path),
            upstream_python=sys.executable,
            options={
                "marker": str(tmp_path / "runs.txt"),
                "parameter_trainability": trainability,
                "construction_weight_trainable": construction_trainable,
            },
            reconvert=True,
        )

    assert message in str(captured.value.__cause__)
    assert output.read_bytes() == before


def test_explicit_skip_is_saved_as_skipped_with_policy_and_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_recipe_files(tmp_path)
    source = tmp_path / "source.pt"
    source.write_bytes(b"upstream-checkpoint")
    output = tmp_path / "native.safetensors"

    convert_checkpoint(
        source,
        output,
        recipe=_recipe(tmp_path, qualify=None),
        upstream_python=sys.executable,
        options={"marker": str(tmp_path / "runs.txt")},
        skip_numerical_validation=True,
    )
    envelope, _ = read_native_checkpoint(output, device="cpu")
    conversion = envelope.provenance["conversion"]
    assert conversion["qualification"]["status"] == "skipped"
    assert conversion["qualification"]["reason"]
    assert conversion["qualified_payload_fingerprint"]["version"] == 1
    assert conversion["qualification_policy"]["routes"] == ["energy"]
    assert conversion["qualification_policy"]["skipped_by_caller"] is True


def _cache_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    _write_recipe_files(tmp_path)
    source = tmp_path / "source.pt"
    source.write_bytes(b"upstream-checkpoint")
    return source, _recipe(tmp_path), {"marker": str(tmp_path / "runs.txt")}


def test_content_cache_reuses_without_interpreter_and_keeps_option_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    first = convert_checkpoint(
        source, recipe=recipe, options=options, cache_dir=cache, upstream_python=sys.executable
    )
    assert first.name == "model.safetensors"
    assert first.parent.parent == cache / "conversions" / "v1"
    assert len(first.parent.name) == 64
    previous = first.read_bytes()
    assert convert_checkpoint(source, recipe=recipe, options=options, cache_dir=cache) == first
    assert (
        convert_checkpoint(
            source,
            recipe=recipe,
            options=options,
            cache_dir=cache,
            upstream_python=tmp_path / "removed-environment" / "python",
        )
        == first
    )
    assert Path(options["marker"]).read_text() == "x"

    second = convert_checkpoint(
        source,
        recipe=recipe,
        options={**options, "variant": 1},
        cache_dir=cache,
        upstream_python=sys.executable,
    )
    assert second != first
    assert first.read_bytes() == previous
    assert Path(options["marker"]).read_text() == "xx"
    convert_checkpoint(
        source,
        recipe=recipe,
        options=options,
        cache_dir=cache,
        upstream_python=sys.executable,
        reconvert=True,
    )
    assert Path(options["marker"]).read_text() == "xxx"


@pytest.mark.parametrize("change", ("source", "implementation", "policy", "skip", "corrupt"))
def test_cache_misses_require_an_interpreter_without_changing_prior_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from dataclasses import replace

    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    output = tmp_path / "native.safetensors"
    convert_checkpoint(
        source, output, recipe=recipe, options=options, upstream_python=sys.executable
    )
    if change == "source":
        source.write_bytes(b"changed source")
    elif change == "implementation":
        (tmp_path / "mapper.py").write_text("# changed mapper\n")
    elif change == "policy":
        recipe = replace(
            recipe, qualification=replace(recipe.qualification, comparator_revision="v2")
        )
    elif change == "corrupt":
        output.write_bytes(b"not a native checkpoint")
    previous = output.read_bytes()
    with pytest.raises(ValueError, match="cache miss.*upstream interpreter") as caught:
        convert_checkpoint(
            source,
            output,
            recipe=recipe,
            options=options,
            skip_numerical_validation=change == "skip",
        )
    assert "recipe author's instructions" in str(caught.value)
    assert "tools/upstream_envs/" not in str(caught.value)
    assert output.read_bytes() == previous
    assert Path(options["marker"]).read_text() == "x"


@pytest.mark.parametrize("family", ("aimnet2", "mace", "sevennet", "uma"))
def test_maintained_cache_miss_names_the_family_environment(tmp_path: Path, family: str) -> None:
    from tools.conversion import get_recipe

    source = tmp_path / "source.pt"
    source.write_bytes(b"upstream-checkpoint")
    with pytest.raises(ValueError, match="cache miss.*upstream interpreter") as caught:
        convert_checkpoint(source, recipe=get_recipe(family), cache_dir=tmp_path / "cache")
    message = str(caught.value)
    assert f"tools/upstream_envs/{family}/pyproject.toml" in message
    assert f"uv sync --locked --project tools/upstream_envs/{family} --python 3.12" in message


def test_recipe_names_are_rejected_without_the_checkout_tools(tmp_path: Path) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"upstream-checkpoint")
    with pytest.raises(TypeError, match="tools.conversion.get_recipe"):
        convert_checkpoint(source, recipe="aimnet2", cache_dir=tmp_path / "cache")


@pytest.mark.parametrize("location", ("explicit", "environment", "platform"))
def test_cache_location_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    explicit, environment, platform = (tmp_path / name for name in ("explicit", "env", "xdg"))
    monkeypatch.setenv("NVALCHEMI_MODELS_CACHE_DIR", str(environment))
    monkeypatch.setenv("XDG_CACHE_HOME", str(platform))
    if location == "platform":
        monkeypatch.delenv("NVALCHEMI_MODELS_CACHE_DIR")
    selected = explicit if location == "explicit" else None
    output = convert_checkpoint(
        source, recipe=recipe, options=options, cache_dir=selected, upstream_python=sys.executable
    )
    expected = {
        "explicit": explicit,
        "environment": environment,
        "platform": platform / "nvalchemi_models",
    }
    assert output.is_relative_to(expected[location])


def test_concurrent_callers_publish_once_and_waiters_recheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import multiprocessing
    from dataclasses import replace

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("concurrent process test requires fork")
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    process_context = multiprocessing.get_context("fork")
    entered_receiver, entered_sender = process_context.Pipe(duplex=False)
    release_receiver, release_sender = process_context.Pipe(duplex=False)
    results_receiver, results_sender = process_context.Pipe(duplex=False)
    waiter_receiver, waiter_sender = process_context.Pipe(duplex=False)

    def qualify(bundle, context, callback_options):
        entered_sender.send("qualifying")
        assert release_receiver.poll(30)
        release_receiver.recv()
        return _qualify(bundle, context, callback_options)

    recipe = replace(recipe, qualify=qualify)
    output = tmp_path / "native.safetensors"

    def invoke(interpreter, sender):
        if interpreter is None:
            sender.send("waiter-started")
        try:
            result = convert_checkpoint(
                source, output, recipe=recipe, options=options, upstream_python=interpreter
            )
            sender.send(("ok", str(result)))
        except BaseException as error:
            sender.send(("error", repr(error)))

    owner = process_context.Process(target=invoke, args=(sys.executable, results_sender))
    waiter = process_context.Process(target=invoke, args=(None, waiter_sender))
    owner.start()
    try:
        assert entered_receiver.poll(30)
        assert entered_receiver.recv() == "qualifying"
        waiter.start()
        assert waiter_receiver.poll(30)
        assert waiter_receiver.recv() == "waiter-started"
        assert not output.exists()
        assert not waiter_receiver.poll(0.1)
        release_sender.send("publish")
        assert results_receiver.poll(30)
        assert results_receiver.recv() == ("ok", str(output))
        assert waiter_receiver.poll(30)
        assert waiter_receiver.recv() == ("ok", str(output))
        owner.join(timeout=10)
        waiter.join(timeout=10)
        assert owner.exitcode == waiter.exitcode == 0
    finally:
        for process in (owner, waiter):
            if process.pid is not None and process.is_alive():
                process.kill()
                process.join(timeout=10)
        for connection in (
            entered_receiver,
            entered_sender,
            release_receiver,
            release_sender,
            results_receiver,
            results_sender,
            waiter_receiver,
            waiter_sender,
        ):
            connection.close()
    assert Path(options["marker"]).read_text() == "x"


def test_process_death_releases_lock_and_preserves_previous_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import multiprocessing
    from dataclasses import replace

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("process-death test requires fork")
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    process_context = multiprocessing.get_context("fork")
    import signal

    receiver, sender = process_context.Pipe(duplex=False)
    parent_pid = os.getpid()

    def qualify(bundle, context, callback_options):
        if os.getpid() != parent_pid:
            sender.send("qualification-entered")
            signal.pause()
        return _qualify(bundle, context, callback_options)

    recipe = replace(recipe, qualify=qualify)
    output = tmp_path / "native.safetensors"
    output.write_bytes(b"previous artifact")
    previous = output.read_bytes()

    def invoke():
        convert_checkpoint(
            source,
            output,
            recipe=recipe,
            options=options,
            upstream_python=sys.executable,
            reconvert=True,
        )

    owner = process_context.Process(target=invoke)
    owner.start()
    try:
        assert receiver.poll(30)
        assert receiver.recv() == "qualification-entered"
        owner.terminate()
        owner.join(timeout=10)
        assert not owner.is_alive()
        assert output.read_bytes() == previous
        assert Path(str(output) + ".lock").is_file()
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(timeout=10)
        receiver.close()
        sender.close()
    invoke()
    restored = load_model(output)
    torch.testing.assert_close(restored.weight, torch.tensor([2.0, 3.0]))
    assert Path(options["marker"]).read_text() == "xx"


@pytest.mark.parametrize("model_class", ("omitted", None, "", "   ", 1))
def test_source_model_class_is_optional_nonempty_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_class: object
) -> None:
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    worker = tmp_path / "extract_worker.py"
    text = worker.read_text()
    if model_class == "omitted":
        text = text.replace("        'source_model_class': 'UpstreamToy',\n", "")
    else:
        text = text.replace(
            "'source_model_class': 'UpstreamToy'", f"'source_model_class': {model_class!r}"
        )
    worker.write_text(text)
    output = tmp_path / "native.safetensors"
    if model_class == "omitted":
        convert_checkpoint(
            source, output, recipe=recipe, options=options, upstream_python=sys.executable
        )
        envelope, _ = read_native_checkpoint(output, device="cpu")
        assert "source_model_class" not in envelope.provenance["conversion"]["export"]
    else:
        with pytest.raises(RuntimeError, match="source_model_class must be a nonempty string"):
            convert_checkpoint(
                source, output, recipe=recipe, options=options, upstream_python=sys.executable
            )


def test_lock_acquisition_failure_preserves_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, recipe, options = _cache_inputs(tmp_path, monkeypatch)
    output = tmp_path / "native.safetensors"
    output.write_bytes(b"previous artifact")
    Path(str(output) + ".lock").mkdir()
    with pytest.raises(OSError):
        convert_checkpoint(
            source,
            output,
            recipe=recipe,
            options=options,
            upstream_python=sys.executable,
            reconvert=True,
        )
    assert output.read_bytes() == b"previous artifact"
    assert not Path(options["marker"]).exists()
