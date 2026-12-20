# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned trained MPA0 on SM80/SM90 versus independent native eager E/F/S.

Requires NVALCHEMI_MACE_GPU_CHECKPOINT pointing to the SHA256-pinned current
native checkpoint; missing dependency explicitly skips, never qualifies a GPU.
No downloads, substituted installers, or compiler/kernel doubles are used.
This scope does not promise the same absolute gates for arbitrary random networks.
"""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

import pytest
import torch
from torch._inductor import config as inductor_config

from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models._checkpoint import read_native_checkpoint, write_native_checkpoint
from nvalchemi_models.models.mace import MACEConfig, MACEModel
from nvalchemi_models.models.mace.checkpoint import MACEConstruction
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests._support.native_checkpoints import read_native_file
from tools._checkpoints import load_manifest, select_model

_ARCHITECTURES = (
    pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
    pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
)


@dataclass(frozen=True)
class _TrainedCheckpointIdentity:
    path: Path
    sha256: str
    source_sha256: str


def _verified_trained_checkpoint() -> _TrainedCheckpointIdentity:
    """Validate an explicit local dependency without constructing a model."""
    value = os.environ.get("NVALCHEMI_MACE_GPU_CHECKPOINT")
    if not value:
        pytest.skip("requires NVALCHEMI_MACE_GPU_CHECKPOINT pinned trained MPA0 dependency")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"NVALCHEMI_MACE_GPU_CHECKPOINT must name an existing file: {path}")
    expected = os.environ.get("NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256")
    if expected is None:
        raise ValueError("NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256 is required with the checkpoint")
    if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
        raise ValueError("NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256 must be lowercase SHA256 hex")
    with path.open("rb") as stream:
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if observed != expected:
        raise ValueError(
            f"trained MPA0 checkpoint SHA256 {observed} != NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256"
        )
    try:
        envelope, _ = read_native_checkpoint(path, device="cpu")
    except (OSError, ValueError) as error:
        raise ValueError("trained MPA0 checkpoint has an invalid native envelope") from error
    if envelope.model_type != "mace":
        raise ValueError("trained MPA0 checkpoint native model_type must be 'mace'")
    try:
        MACEConstruction.model_validate(envelope.construction)
    except ValueError as error:
        raise ValueError("trained MPA0 checkpoint has invalid MACE construction data") from error
    try:
        source_sha256 = envelope.provenance["conversion"]["source"]["sha256"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("trained MPA0 checkpoint is missing native source provenance") from error
    source = select_model("mace-mpa-0", "mace", manifest=load_manifest())
    if source_sha256 != source.source_sha256:
        raise ValueError(
            "trained MPA0 checkpoint provenance source SHA256 "
            f"{source_sha256!r} != manifest SHA256 {source.source_sha256}"
        )
    return _TrainedCheckpointIdentity(path, observed, source_sha256)


def _trained_checkpoint() -> Path:
    return _verified_trained_checkpoint().path


@contextmanager
def _strict_precision():
    """Temporarily match qualification precision without process-global leaks."""
    precision = torch.get_float32_matmul_precision()
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with (
            inductor_config.patch({"triton.cudagraphs": False}),
            torch.autocast("cuda", enabled=False),
            torch.enable_grad(),
        ):
            yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def _periodic_frame(
    device, pair_count, variant, *, reverse_within_source=False, atomic_numbers=(11, 17, 11, 17)
):
    """Authored reciprocal pairs, never the production canonicalizer as oracle."""
    pairs = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))[:pair_count]
    images = (
        ((-1, 0, 0), (0, 0, 0), (0, -1, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)),
        ((0, 0, 0), (0, 1, 0), (0, 0, 0), (0, 0, 0)),
        ((-1, 0, 0), (0, 0, 0)),
    )[variant]
    records = []
    for (source, target), shift in zip(pairs, images, strict=True):
        records.append((source, target, shift))
        records.append((target, source, tuple(-component for component in shift)))
    records.sort(key=lambda edge: (edge[0], -edge[1] if reverse_within_source else edge[1]))
    edges = torch.tensor([(s, t) for s, t, _ in records], dtype=torch.int32, device=device).T
    shifts = torch.tensor([shift for _, _, shift in records], dtype=torch.int32, device=device)
    positions = torch.tensor(
        [[0.2, 0.3, 0.4], [2.4, 0.4, 0.5], [0.4, 2.6, 0.6], [0.5, 0.6, 2.8]],
        dtype=torch.float32,
        device=device,
    )
    positions = positions + variant * torch.tensor(
        [[0.01, -0.02, 0.03], [-0.03, 0.01, 0.02], [0.02, 0.04, -0.01], [0.03, -0.02, 0.01]],
        dtype=torch.float32,
        device=device,
    )
    cell = torch.tensor(
        [[[5.4, 0.2, 0.1], [0.3, 5.6, 0.2], [0.1, 0.4, 5.8]]],
        dtype=torch.float32,
        device=device,
    ) * (1 + 0.03 * variant)
    return {
        "atomic_numbers": torch.tensor(atomic_numbers, dtype=torch.int32, device=device),
        "batch_idx": torch.zeros(4, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor([0, 4], dtype=torch.int32, device=device),
        "positions": positions,
        "edge_index": edges.contiguous(),
        "edge_shifts": shifts,
        "cell": cell,
        "pbc": torch.ones((1, 3), dtype=torch.bool, device=device),
    }


def _periodic_batch(frames):
    """Join disconnected systems, preserving the original binding for singleton calls."""
    if len(frames) == 1:
        return frames[0]
    offsets = list(accumulate((len(frame["positions"]) for frame in frames), initial=0))
    return {
        **{
            name: torch.cat([frame[name] for frame in frames])
            for name in ("atomic_numbers", "positions", "edge_shifts", "cell", "pbc")
        },
        "batch_idx": torch.cat([frame["batch_idx"] + i for i, frame in enumerate(frames)]),
        "batch_ptr": frames[0]["batch_ptr"].new_tensor(offsets),
        "edge_index": torch.cat(
            [frame["edge_index"] + offsets[i] for i, frame in enumerate(frames)], dim=1
        ),
    }


def _native_eager(model, batch):
    inputs, geometry = coo_geometry(batch, forces=True, stress=True, validate_inputs=True)
    result = resolve_outputs(
        model(inputs),
        geometry,
        PotentialRequest(("energy", "forces", "stress")),
        spec=model.spec,
        create_graph=False,
        inputs=inputs,
        validate_inputs=True,
    )
    return {name: value.detach().clone() for name, value in result.items()}


def _source_metadata(model):
    modules = tuple(
        (name, id(module), type(module), module.training) for name, module in model.named_modules()
    )
    tensors = tuple(
        (
            kind,
            name,
            id(value),
            value.data_ptr(),
            value._version,
            value.dtype,
            value.device,
            tuple(value.shape),
            tuple(value.stride()),
            value.requires_grad,
        )
        for kind, named in (("parameter", model.named_parameters), ("buffer", model.named_buffers))
        for name, value in named(remove_duplicate=False)
    )
    return modules, tensors, model.export_construction()


def _assert_source_unchanged(model, metadata, values):
    assert _source_metadata(model) == metadata
    current = dict(model.named_parameters(remove_duplicate=False))
    current.update(model.named_buffers(remove_duplicate=False))
    assert current.keys() == values.keys()
    for name, expected in values.items():
        torch.testing.assert_close(current[name].detach().cpu(), expected, rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert not any(
        name.startswith("_fastf32") for module in model.modules() for name in vars(module)
    ), "optimized preparation installed private packs on the native source"


def _assert_full_stack_report(report, architecture):
    """Fail on canonical/partial fallback even when numerical outputs agree."""
    assert report.mode == "optimized"
    assert report.state == "specialized"
    assert [(item.path, item.selected) for item in report.operations] == [
        ("energy", f"mace_mpa_fastf32.{architecture}")
    ]
    selection = report.operations[0]
    assert any(
        option.name == selection.selected and option.eligibility == "eligible"
        for option in selection.alternatives
    )
    assert "BF16x6" in report.numerical_policy
    assert report.derivatives.forward and report.derivatives.input_adjoints
    assert not report.derivatives.parameter_gradients
    assert not report.derivatives.force_stress_parameter_gradients
    assert report.transforms.dynamic_fx and report.transforms.compilation
    expected = {
        "reciprocal_radial_backend": "mace_pair_major_reciprocal_radial",
        "pair_vjp_backend": "mace_pair_major_direct_pair_weight_vjp",
        "tensor_product_backend": "mace_fastf32_complete_tensor_product",
        "reciprocal_features_backend": "mace_pair_major_direct_reciprocal_features",
        "pair_feature_weight_vjp_backend": "mace_pair_major_direct_pair_weight_vjp",
        "pair_feature_node_edge_vjp_backend": "mace_pair_owned_strict_fp32",
    }
    if architecture == "sm80":
        expected.update(
            shared_linear_backend="bf16x6_grouped_sm80_hmma_cpasync_bn128",
            exact_k64_backend="mace_bf16x6_exact_k64_hmma_cpasync_sm80",
            hidden_radial_backend="mace_hidden_radial_chain_bf16x6_hmma_cpasync_sm80",
            i1_forward_backend="mace_receiver_owned_pair_feature_forward_fp32",
        )
        absent = ("full_radial_backend", "symmetric_contraction_backend")
    else:
        expected.update(
            shared_linear_backend="bf16x6_grouped_rs_bn128",
            exact_k64_backend="mace_bf16x6_exact_k64_rs_wgmma_sm90",
            full_radial_backend="mace_full_radial_chain_bf16x6_sm90",
            symmetric_contraction_backend="mace_cached_uniform_1d_symmetric_contraction",
            i1_forward_backend="mace_i1_fused_pair_feature_forward_fp32_sm90",
        )
        absent = ("hidden_radial_backend",)
    restrictions = set(report.restrictions)
    assert {f"{key}={value}" for key, value in expected.items()} <= restrictions
    assert not any(item.startswith(f"{name}=") for name in absent for item in restrictions)


@dataclass
class _RealStack:
    architecture: str
    native: MACEModel
    execution: object
    frames: tuple
    references: tuple
    source_metadata: tuple
    source_values: dict


@pytest.fixture(scope="module", params=_ARCHITECTURES)
def real_stack(request, tmp_path_factory):
    """Load pinned trained weights once per architecture; report dependency skips."""
    checkpoint = _trained_checkpoint()
    if not torch.cuda.is_available():
        pytest.skip("requires a usable CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != request.param:
        pytest.skip(f"requires exact compute capability {request.param}")
    architecture = f"sm{request.param[0]}{request.param[1]}"
    # manual_seed seeds all CUDA devices, so preserve all of those generators,
    # not just the device on which this fixture builds the model.
    with _strict_precision(), torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(1729)
        native = (
            MACEModel.from_checkpoint(checkpoint, device=device, validate_inputs=True)
            .eval()
            .requires_grad_(False)
        )
        config = native.config
        assert all(parameter.dtype == torch.float32 for parameter in native.parameters())
        frames = (
            _periodic_frame(device, 6, 0),
            _periodic_frame(device, 2, 2),
            _periodic_frame(device, 4, 1, reverse_within_source=True),
            _periodic_frame(device, 6, 0, reverse_within_source=True),
            _periodic_frame(device, 6, 0, atomic_numbers=(17, 11, 17, 11)),
        )
        assert [batch["edge_index"].shape[1] for batch in frames] == [12, 4, 8, 12, 12]
        for batch in frames:
            inputs, _ = coo_geometry(batch, validate_inputs=True)
            assert bool(batch["edge_shifts"].any())
            distances = inputs["edge_vectors"].norm(dim=-1)
            assert bool(((distances > 0) & (distances < config.cutoff)).all())
        metadata = _source_metadata(native)
        values = {
            name: value.detach().cpu().clone()
            for name, value in (
                *native.named_parameters(remove_duplicate=False),
                *native.named_buffers(remove_duplicate=False),
            )
        }
        directory = tmp_path_factory.mktemp(f"mace-real-stack-{architecture}")
        before_path, after_path = directory / "before.safetensors", directory / "after.safetensors"
        native.save_checkpoint(before_path)
        references = tuple(_native_eager(native, batch) for batch in frames)
        # The reference is calculated before any optimized owner exists.
        execution = prepare_execution(native, mode="optimized", state="specialized")
        _assert_source_unchanged(native, metadata, values)
        yield_stack = _RealStack(
            architecture, native, execution, frames, references, metadata, values
        )
    yield yield_stack
    with _strict_precision():
        _assert_source_unchanged(native, metadata, values)
        native.save_checkpoint(after_path)
        before_header, before_tensors = read_native_file(before_path)
        after_header, after_tensors = read_native_file(after_path)
        assert before_header == after_header
        assert before_tensors.keys() == after_tensors.keys()
        for name, expected in before_tensors.items():
            torch.testing.assert_close(after_tensors[name], expected, rtol=0, atol=0)


def _assert_accuracy(actual, reference, *, label, atom_count):
    assert actual.keys() <= reference.keys()
    for name, candidate in actual.items():
        expected = reference[name]
        assert candidate.shape == expected.shape
        # Native MACE pools energy in FP64; coordinate/strain derivatives are
        # explicitly returned in FP32. Do not downcast either side to compare.
        native_dtype = torch.float64 if name == "energy" else torch.float32
        assert expected.dtype == native_dtype, f"{label} {name}: native dtype={expected.dtype}"
        assert candidate.dtype == expected.dtype, (
            f"{label} {name}: dtype={candidate.dtype} != native dtype={expected.dtype}"
        )
        assert not candidate.requires_grad and candidate.grad_fn is None
        assert bool(torch.isfinite(candidate).all()), f"{label} {name}: nonfinite output"
        error = candidate.double() - expected.double()
        maximum = error.abs().max().item()
        if name == "energy":
            assert maximum / atom_count <= 1e-5, (
                f"{label}: energy/atom maxabs={maximum / atom_count}"
            )
            continue
        reference_norm = expected.double().norm().item()
        error_norm = error.norm().item()
        relative_l2 = (
            error_norm / reference_norm
            if reference_norm
            else (0 if error_norm == 0 else float("inf"))
        )
        # These trained four-atom fixtures have a separate cap from the large-system benchmark.
        absolute_gate, relative_gate = (5e-5, 5e-5) if name == "forces" else (1e-6, 2e-4)
        assert maximum <= absolute_gate, f"{label} {name}: maxabs={maximum} > {absolute_gate}"
        assert relative_l2 <= relative_gate, (
            f"{label} {name}: relativeL2={relative_l2} > {relative_gate}"
        )


def _assert_batch_accuracy(actual, references, *, label):
    """Apply all gates per system against independently evaluated native frames."""
    parts = {
        name: value.split([reference[name].shape[0] for reference in references])
        for name, value in actual.items()
    }
    for i, reference in enumerate(references):
        _assert_accuracy(
            {name: values[i] for name, values in parts.items()},
            reference,
            label=f"{label} system={i}",
            atom_count=reference["forces"].shape[0],
        )


@pytest.fixture
def native_mixed_precision_outputs():
    return {
        "energy": torch.tensor([[1.125]], dtype=torch.float64),
        "forces": torch.tensor([[0.25, -0.5, 0.75]] * 4, dtype=torch.float32),
        "stress": torch.eye(3, dtype=torch.float32).unsqueeze(0) * 0.125,
    }


def test_accuracy_helper_accepts_native_mixed_precision_energy_and_derivatives(
    native_mixed_precision_outputs,
):
    """FP64 native energy pooling must not be mistaken for reduced precision."""
    reference = native_mixed_precision_outputs
    actual = {name: value.clone() for name, value in reference.items()}
    _assert_accuracy(actual, reference, label="CPU native dtype regression", atom_count=4)


def test_batch_accuracy_does_not_dilute_per_system_energy_error(native_mixed_precision_outputs):
    reference = native_mixed_precision_outputs
    actual = {name: torch.cat((value, value)) for name, value in reference.items()}
    # Exceeds the per-atom cap for four atoms, but not if divided by all eight.
    actual["energy"][1] += 5e-5
    with pytest.raises(AssertionError, match="system=1: energy/atom"):
        _assert_batch_accuracy(actual, (reference, reference), label="per-system cap")


@pytest.mark.parametrize("force_error,accepted", ((4.9e-5, True), (5.1e-5, False)))
def test_accuracy_helper_enforces_small_system_force_absolute_cap(
    native_mixed_precision_outputs, force_error, accepted
):
    reference = native_mixed_precision_outputs
    actual = {name: value.clone() for name, value in reference.items()}
    actual["forces"][0, 0] += force_error
    if accepted:
        _assert_accuracy(actual, reference, label="small-system force cap", atom_count=4)
    else:
        with pytest.raises(AssertionError, match="forces: maxabs"):
            _assert_accuracy(actual, reference, label="small-system force cap", atom_count=4)


@pytest.mark.parametrize("name", ("energy", "forces", "stress"))
def test_accuracy_helper_rejects_output_dtype_changes(native_mixed_precision_outputs, name):
    reference = native_mixed_precision_outputs
    wrong_dtype = torch.float32 if name == "energy" else torch.float64
    actual = {name: reference[name].to(wrong_dtype)}
    with pytest.raises(AssertionError, match="dtype"):
        _assert_accuracy(actual, reference, label="CPU altered output dtype", atom_count=4)


def test_trained_checkpoint_missing_dependency_skips_without_loading(monkeypatch):
    monkeypatch.delenv("NVALCHEMI_MACE_GPU_CHECKPOINT", raising=False)
    monkeypatch.delenv("NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256", raising=False)

    def forbidden_load(*args, **kwargs):
        pytest.fail("missing checkpoint dependency must not load a model")

    monkeypatch.setattr(MACEModel, "from_checkpoint", forbidden_load)
    with pytest.raises(pytest.skip.Exception, match="NVALCHEMI_MACE_GPU_CHECKPOINT"):
        _trained_checkpoint()


def test_trained_checkpoint_invalid_path_fails_without_loading(monkeypatch, tmp_path):
    monkeypatch.setenv("NVALCHEMI_MACE_GPU_CHECKPOINT", str(tmp_path / "missing.safetensors"))
    monkeypatch.setenv("NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="NVALCHEMI_MACE_GPU_CHECKPOINT.*file"):
        _trained_checkpoint()


def test_trained_checkpoint_directory_is_not_a_file(monkeypatch, tmp_path):
    monkeypatch.setenv("NVALCHEMI_MACE_GPU_CHECKPOINT", str(tmp_path))
    monkeypatch.setenv("NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="NVALCHEMI_MACE_GPU_CHECKPOINT.*file"):
        _trained_checkpoint()


def _write_checkpoint_fixture(path, *, provenance, payload=1, model_type="mace"):
    config = MACEConfig(atomic_numbers=(11, 17))
    write_native_checkpoint(
        path,
        model_type=model_type,
        construction_version=1,
        construction=MACEConstruction(config=config).model_dump(mode="json"),
        tensors={"payload": torch.tensor([payload], dtype=torch.int64)},
        inventory={"payload": {"shape": (1,), "dtype": "int64", "kind": "buffer"}},
        provenance=provenance,
    )


def _set_checkpoint_env(monkeypatch, path, expected_sha256):
    monkeypatch.setenv("NVALCHEMI_MACE_GPU_CHECKPOINT", str(path))
    monkeypatch.setenv("NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256", expected_sha256)


def _sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def test_trained_checkpoint_missing_expected_hash_fails(monkeypatch, tmp_path):
    checkpoint = tmp_path / "checkpoint.safetensors"
    checkpoint.write_bytes(b"checkpoint fixture")
    monkeypatch.setenv("NVALCHEMI_MACE_GPU_CHECKPOINT", str(checkpoint))
    monkeypatch.delenv("NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256", raising=False)
    with pytest.raises(ValueError, match="NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256 is required"):
        _trained_checkpoint()


def test_trained_checkpoint_wrong_hash_fails_without_reading_provenance(monkeypatch, tmp_path):
    checkpoint = tmp_path / "wrong.safetensors"
    checkpoint.write_bytes(b"not the pinned trained checkpoint")
    _set_checkpoint_env(monkeypatch, checkpoint, "0" * 64)
    with pytest.raises(ValueError, match="checkpoint SHA256.*NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256"):
        _trained_checkpoint()


@pytest.mark.parametrize(
    "provenance",
    (None, {"conversion": {"source": {"sha256": "0" * 64}}}),
    ids=("missing", "wrong"),
)
def test_trained_checkpoint_rejects_missing_or_wrong_provenance(monkeypatch, tmp_path, provenance):
    checkpoint = tmp_path / "bad-provenance.safetensors"
    _write_checkpoint_fixture(checkpoint, provenance={} if provenance is None else provenance)
    _set_checkpoint_env(monkeypatch, checkpoint, _sha256_file(checkpoint))
    expected_message = (
        "missing native source provenance" if provenance is None else "provenance source SHA256"
    )
    with pytest.raises(ValueError, match=expected_message):
        _trained_checkpoint()


def test_trained_checkpoint_changed_payload_with_unchanged_provenance_fails(monkeypatch, tmp_path):
    source = select_model("mace-mpa-0", "mace", manifest=load_manifest())
    provenance = {"conversion": {"source": {"sha256": source.source_sha256}}}
    checkpoint = tmp_path / "changed-payload.safetensors"
    _write_checkpoint_fixture(checkpoint, provenance=provenance, payload=1)
    trusted_sha256 = _sha256_file(checkpoint)
    _write_checkpoint_fixture(checkpoint, provenance=provenance, payload=2)
    _set_checkpoint_env(monkeypatch, checkpoint, trusted_sha256)
    with pytest.raises(ValueError, match="checkpoint SHA256.*NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256"):
        _trained_checkpoint()


def test_trained_checkpoint_valid_hash_and_source_provenance(monkeypatch, tmp_path):
    source = select_model("mace-mpa-0", "mace", manifest=load_manifest())
    checkpoint = tmp_path / "stand-in.safetensors"
    _write_checkpoint_fixture(
        checkpoint, provenance={"conversion": {"source": {"sha256": source.source_sha256}}}
    )
    expected = _sha256_file(checkpoint)

    def forbidden_load(*args, **kwargs):
        pytest.fail("checkpoint trust helper must not deserialize or load a model")

    monkeypatch.setattr(MACEModel, "from_checkpoint", forbidden_load)
    _set_checkpoint_env(monkeypatch, checkpoint, expected)
    assert _trained_checkpoint() == checkpoint.resolve()


def test_trained_checkpoint_rejects_non_mace_native_model(monkeypatch, tmp_path):
    source = select_model("mace-mpa-0", "mace", manifest=load_manifest())
    checkpoint = tmp_path / "other-family.safetensors"
    _write_checkpoint_fixture(
        checkpoint,
        model_type="test.other",
        provenance={"conversion": {"source": {"sha256": source.source_sha256}}},
    )
    _set_checkpoint_env(monkeypatch, checkpoint, _sha256_file(checkpoint))
    with pytest.raises(ValueError, match="model_type must be 'mace'"):
        _trained_checkpoint()


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.slow
@pytest.mark.parametrize("compile_derivatives", (False, True), ids=("separate", "complete"))
@pytest.mark.parametrize(
    "outputs", (("energy", "forces"), ("energy", "forces", "stress")), ids=("ef", "efs")
)
def test_real_mpa_stack_live_periodic_graphs_match_native(
    real_stack, outputs, compile_derivatives, monkeypatch
):
    """Catch stale topology/geometry, wrong architecture, and pair-order diagnostics."""
    stack = real_stack
    from nvalchemi_models.models.mace._backends.fastf32 import variable_batch

    route_decisions = []
    matches_fixed = variable_batch._matches_fixed_batch

    def record_route(owner, batch):
        is_fixed = matches_fixed(owner, batch)
        route_decisions.append("fixed" if is_fixed else "live")
        return is_fixed

    monkeypatch.setattr(variable_batch, "_matches_fixed_batch", record_route)
    with _strict_precision():
        predictor = make_predictor(
            stack.execution,
            stack.frames[0],
            PotentialRequest(outputs),
            compile_derivatives=compile_derivatives,
        )
        _assert_full_stack_report(predictor.report, stack.architecture)
        route = (
            "independent_edges"
            if compile_derivatives and "stress" in outputs
            else ("positions" if compile_derivatives else "positions/strain")
        )
        assert any(
            f"derivative geometry: {route}" in item for item in predictor.report.restrictions
        )
        # Original/reordered/replayed graphs have the same physical expectation,
        # not a bitwise or deterministic-kernel promise.
        initial_report = predictor.report
        report_after_live = None
        # Reuse one live runner across 2 -> 3 -> 4 -> 2 systems (8/12/16/8 atoms).
        # Reverse the final two-system batch to catch stale atom/system assignments.
        single = ((0,), (4,), (0,), (1,), (2,), (3,), (0,))
        multi = ((1, 4), (2, 4, 1), (3, 1, 2, 4), (4, 1))
        sequence = (*single, *multi, (0,))
        for indices in sequence:
            batch = _periodic_batch([stack.frames[i] for i in indices])
            original = {name: value.clone() for name, value in batch.items()}
            actual = predictor(batch)
            if indices == (0,) and report_after_live is None:
                assert predictor.report is initial_report
            if indices == (4,):
                report_after_live = predictor.report
                assert predictor.variable is not None
                assert report_after_live is predictor.variable.report
                assert report_after_live is not initial_report
            elif report_after_live is not None:
                assert predictor.report is report_after_live
            assert set(actual) == set(outputs)
            _assert_batch_accuracy(
                actual,
                [stack.references[i] for i in indices],
                label=f"{stack.architecture} {outputs} complete={compile_derivatives} frames={indices}",
            )
            for name, expected in original.items():
                torch.testing.assert_close(batch[name], expected, rtol=0, atol=0)
            assert all(value.grad is None for value in batch.values())
        assert route_decisions == ["fixed" if indices == (0,) else "live" for indices in sequence]
        # Prove diagnostics are enabled, not merely that good graphs execute.
        malformed = dict(stack.frames[0])
        malformed["edge_index"] = malformed["edge_index"].flip(1)
        malformed["edge_shifts"] = malformed["edge_shifts"].flip(0)
        with pytest.raises(ValueError, match="nondecreasing"):
            predictor(malformed)
        _assert_source_unchanged(stack.native, stack.source_metadata, stack.source_values)
        # Native eager remains independently usable after all optimized calls.
        _assert_accuracy(
            _native_eager(stack.native, stack.frames[0]),
            stack.references[0],
            label="native after optimized preparation",
            atom_count=4,
        )
