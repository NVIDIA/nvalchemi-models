# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Full native UMA GPU qualification cases (collected, not host-qualified)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.models.uma import UMAConfig, UMAModel
from nvalchemi_models.models.uma._kernels.spec import UMA_M, UMA_S, UMASpec
from nvalchemi_models.nn._radial.basis import ShiftedGaussianBasis
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.models.uma.backends.fastf32.test_activation import _active_runner, _evaluate

_ARCHITECTURES = (
    pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
    pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
)
pytestmark = [pytest.mark.cuda, pytest.mark.compile]


@pytest.fixture
def strict_fp32() -> None:
    """Keep reference matrix products in FP32 and restore caller settings."""
    precision = torch.get_float32_matmul_precision()
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32


def _config(spec: UMASpec = UMA_S) -> UMAConfig:
    return UMAConfig(
        element_table_size=10,
        sphere_channels=spec.sphere_channels,
        hidden_channels=spec.hidden_channels,
        num_interactions=spec.num_layers,
        num_experts=2,
        lmax=spec.lmax,
        mmax=spec.mmax,
        num_radial_basis=spec.num_distance_basis,
        radial_mlp_hidden_channels=(128, 128),
        mole_dropout=0.0,
        composition_dropout=0.0,
        random_gamma=False,
    )


def _batch(
    device: torch.device,
    *,
    two_graphs: bool = False,
    edge_mode: str = "full",
    displacement: float = 0.0,
    expanded: bool = False,
    heterogeneous: bool = False,
) -> dict[str, torch.Tensor]:
    """Vary N/E while preserving each system's composition and conditioning."""
    species = [[1, 1, 8] * (4 if expanded else 1)]
    if two_graphs:
        species.append(([1, 8, 8] if heterogeneous else [1, 1, 8]) * 2)
    xyz = [
        [0.1, 0.2, 0.3],
        [1.0, 0.4, 0.2],
        [0.5, 1.1, 0.6],
        [2.1, 1.5, 0.9],
        [2.4, 2.2, 0.4],
        [1.8, 2.0, 1.3],
        [3.0, 0.7, 1.1],
        [3.3, 1.4, 1.7],
        [2.8, 2.6, 2.1],
        [3.7, 2.0, 0.8],
        [4.0, 2.8, 1.5],
        [3.2, 3.1, 0.3],
    ]
    numbers: list[int] = []
    positions: list[list[float]] = []
    batches: list[int] = []
    pointers = [0]
    edges: list[list[int]] = []
    for graph, values in enumerate(species):
        start = len(numbers)
        numbers.extend(values)
        positions.extend(
            [x + graph * 0.2 + displacement * (index + 1), y, z]
            for index, (x, y, z) in enumerate(xyz[: len(values)])
        )
        batches.extend([graph] * len(values))
        pointers.append(len(numbers))
        if edge_mode == "empty" or (edge_mode == "mixed" and graph == 1):
            continue
        for source in range(len(values)):
            for target in range(len(values)):
                if source == target:
                    continue
                if edge_mode == "chain" and abs(source - target) != 1:
                    continue
                edges.append([start + source, start + target])
    graphs = len(species)
    return {
        "atomic_numbers": torch.tensor(numbers, dtype=torch.int32, device=device),
        "positions": torch.tensor(positions, dtype=torch.float32, device=device),
        "edge_index": torch.tensor(edges, dtype=torch.int32, device=device)
        .reshape(-1, 2)
        .mT.contiguous(),
        "edge_shifts": torch.zeros((len(edges), 3), dtype=torch.int32, device=device),
        "batch_idx": torch.tensor(batches, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor(pointers, dtype=torch.int32, device=device),
        "cell": torch.eye(3, dtype=torch.float32, device=device)[None].repeat(graphs, 1, 1) * 12,
        "charge": torch.tensor(
            [int(heterogeneous and graph == 1) for graph in range(graphs)],
            dtype=torch.int32,
            device=device,
        ),
        "spin": torch.tensor(
            [int(heterogeneous and graph == 1) for graph in range(graphs)],
            dtype=torch.int32,
            device=device,
        ),
        "task_index": torch.tensor(0, dtype=torch.int32, device=device),
    }


@pytest.mark.parametrize("capability", _ARCHITECTURES)
def test_cross_system_edge_diagnostics_preserve_cuda_context(capability):
    """Isolate the failure case because a device assertion poisons its process."""
    assert torch.cuda.get_device_capability() == capability
    code = """
import pytest
import torch

from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.models.uma import UMAModel
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests.models.uma.backends.fastf32.test_gpu import _batch, _config

device = torch.device("cuda", torch.cuda.current_device())
torch.manual_seed(20261124)
model = UMAModel(_config(), device=device, validate_inputs=True).eval()
batch = _batch(device, two_graphs=True)
execution = prepare_execution(model, mode="optimized", state="specialized")
predict = make_predictor(execution, batch, PotentialRequest(("energy",)))
expected = predict(batch)["energy"].clone()
torch.cuda.synchronize()
for kind, message in (
    ("cross-system", "edge endpoints must belong to the same system"),
    ("edge-range", "out-of-range indices"),
    ("task-range", "outside the public task table"),
    ("fractional-charge", "finite, integral"),
):
    invalid = {name: value.clone() for name, value in batch.items()}
    if kind == "cross-system":
        invalid["edge_index"][1, 0] = batch["batch_ptr"][1]
    elif kind == "edge-range":
        invalid["edge_index"][0, 0] = batch["atomic_numbers"].numel()
    elif kind == "task-range":
        invalid["task_index"] += model.config.num_public_tasks
    else:
        invalid["charge"] = invalid["charge"].float() + 0.25
    with pytest.raises(ValueError, match=message):
        predict(invalid)
        torch.cuda.synchronize()
    assert (torch.zeros(1, device=device) + 1).item() == 1.0
    actual = predict(batch)["energy"]
    torch.cuda.synchronize()
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
"""
    result = subprocess.run(  # noqa: S603 - trusted isolated CUDA regression script
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("capability", _ARCHITECTURES)
def test_nonzero_periodic_images_match_canonical_efs(
    strict_fp32: None, capability: tuple[int, int]
) -> None:
    """A boundary crossing must affect the reference and survive FastF32 capture."""
    del strict_fp32
    device = torch.device("cuda", torch.cuda.current_device())
    assert torch.cuda.get_device_capability(device) == capability
    torch.manual_seed(20261105)
    source = UMAModel(_config(), device=device).eval().requires_grad_(False)
    batch = _batch(device)
    batch["positions"][1, 0] += 10.0
    sender, receiver = batch["edge_index"]
    batch["edge_shifts"][:, 0] = (sender == 1).to(torch.int32) - (receiver == 1).to(torch.int32)
    missing_images = dict(batch, edge_shifts=torch.zeros_like(batch["edge_shifts"]))
    request = PotentialRequest(("energy", "forces", "stress"))
    canonical = make_predictor(source, batch, request, compile_derivatives=False)
    optimized = make_predictor(
        prepare_execution(source, mode="optimized", state="specialized"),
        batch,
        request,
        compile_derivatives=False,
    )
    with torch.no_grad():
        expected = canonical(batch)
        dropped_images = canonical(missing_images)
        actual = optimized(batch)

    # Guard the fixture itself: an implementation that ignores shifts must fail.
    atoms = batch["atomic_numbers"].numel()
    assert float((expected["energy"] - dropped_images["energy"]).abs().max()) / atoms > 5e-5
    assert float((expected["forces"] - dropped_images["forces"]).abs().max()) > 5e-5
    for name in request.outputs:
        assert bool(torch.isfinite(actual[name]).all())
        error = (actual[name].double() - expected[name].double()).abs().max()
        assert float(error) / (atoms if name == "energy" else 1) <= 5e-5, name


@pytest.mark.parametrize("capability", _ARCHITECTURES)
def test_global_radial_hook_matches_canonical_compiled_forces(strict_fp32, capability):
    device = torch.device("cuda", torch.cuda.current_device())
    assert torch.cuda.get_device_capability(device) == capability
    torch.manual_seed(20261105)
    source = UMAModel(_config(), device=device).eval().requires_grad_(False)
    batch = _batch(device)
    request = PotentialRequest(("energy", "forces"))

    def shift_distances(module, args):
        if type(module) is ShiftedGaussianBasis:
            return (args[0] + 0.25,)
        return None

    def canonical():
        positions = batch["positions"].detach().requires_grad_()
        energy = _evaluate(source, dict(batch, positions=positions))["energy"]
        (gradient,) = torch.autograd.grad(energy.sum(), positions)
        return {"energy": energy, "forces": -gradient}

    unhooked = canonical()
    with torch.nn.modules.module.register_module_forward_pre_hook(shift_distances):
        expected = canonical()
        execution = prepare_execution(source, mode="optimized", state="specialized")
        actual = make_predictor(execution, batch, request, compile_derivatives=True)(batch)

    assert (expected["forces"] - unhooked["forces"]).abs().max() > 5e-5
    for name in request.outputs:
        torch.testing.assert_close(actual[name], expected[name], atol=5e-5, rtol=5e-5)


@pytest.mark.parametrize("capability", _ARCHITECTURES)
@pytest.mark.parametrize("merged", (False, True), ids=("expert", "merged"))
@pytest.mark.parametrize("compile_derivatives", (False, True))
@pytest.mark.parametrize("outputs", (("energy", "forces"), ("energy", "forces", "stress")))
def test_public_checkpoint_predictor_dynamic_ef_efs(
    tmp_path: Path,
    strict_fp32: None,
    capability: tuple[int, int],
    merged: bool,
    compile_derivatives: bool,
    outputs: tuple[str, ...],
) -> None:
    """Exercise real forward/dX kernels through the shared optimized captured UMA runner."""
    del strict_fp32
    _check_public_checkpoint_predictor_dynamic_ef_efs(
        tmp_path, capability, merged, compile_derivatives, outputs, UMA_S
    )


@pytest.mark.exact_capability(8, 0)
@pytest.mark.parametrize(
    "merged,compile_derivatives,outputs",
    (
        pytest.param(False, False, ("energy", "forces", "stress"), id="expert-eager-efs"),
        pytest.param(False, True, ("energy", "forces", "stress"), id="expert-compiled-efs"),
        pytest.param(True, True, ("energy", "forces"), id="merged-compiled-ef"),
        pytest.param(True, False, ("energy", "forces", "stress"), id="merged-eager-efs"),
    ),
)
def test_uma_m_public_checkpoint_predictor_dynamic_ef_efs(
    tmp_path: Path,
    strict_fp32: None,
    merged: bool,
    compile_derivatives: bool,
    outputs: tuple[str, ...],
) -> None:
    """Qualify the active UMA-M SM80 tiled forward/backward via public EF/EFS."""
    del strict_fp32
    _check_public_checkpoint_predictor_dynamic_ef_efs(
        tmp_path, (8, 0), merged, compile_derivatives, outputs, UMA_M
    )


def _check_public_checkpoint_predictor_dynamic_ef_efs(
    tmp_path: Path,
    capability: tuple[int, int],
    merged: bool,
    compile_derivatives: bool,
    outputs: tuple[str, ...],
    spec: UMASpec,
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    assert torch.cuda.get_device_capability(device) == capability
    torch.manual_seed(20261105)
    source = UMAModel(_config(spec), device=device).eval()
    initial = _batch(device, two_graphs=True, heterogeneous=not merged)
    if merged:
        source = source.merge_mole(
            atomic_numbers=initial["atomic_numbers"][:3],
            charge=initial["charge"][0],
            spin=initial["spin"][0],
            task_index=initial["task_index"],
        )
    checkpoint = tmp_path / "uma.safetensors"
    source.save_checkpoint(checkpoint)
    native = UMAModel.from_checkpoint(checkpoint, device=device)
    fast = UMAModel.from_checkpoint(checkpoint, device=device)
    canonical_state = {name: value.clone() for name, value in fast.state_dict().items()}
    canonical_flags = {name: value.requires_grad for name, value in fast.named_parameters()}
    execution = prepare_execution(fast, mode="optimized", state="specialized")
    assert execution._report.mode == "optimized" and execution.report.state == "specialized"
    assert fast.backbone._fastf32_backend is None
    assert {name: value.requires_grad for name, value in fast.named_parameters()} == canonical_flags
    assert native.state_dict().keys() == fast.state_dict().keys()
    for name, tensor in native.state_dict().items():
        torch.testing.assert_close(tensor, fast.state_dict()[name], atol=0, rtol=0)
        torch.testing.assert_close(canonical_state[name], fast.state_dict()[name], atol=0, rtol=0)
    if not merged and not compile_derivatives and ("stress" not in outputs or spec == UMA_M):
        outputs = (*outputs, "atomic_energies")
    request = PotentialRequest(outputs)
    reference = make_predictor(native, initial, request, compile_derivatives=compile_derivatives)
    predictor = make_predictor(execution, initial, request, compile_derivatives=compile_derivatives)
    runtime = _active_runner(predictor)._model.runtime
    plans = runtime.pairs
    assert runtime.spec == spec
    assert len(plans) == spec.num_layers
    assert (runtime.radial_wigner is not None) == (spec == UMA_S)
    assert runtime.stem is not None and runtime.edge_final is not None and len(runtime.head) == 2
    assert all(first.route_count == (1 if merged else 2) for first, _ in plans)
    assert all(first.route_tile_rows == (64 if capability == (8, 0) else 128) for first, _ in plans)
    if not merged:
        for first, _ in plans:
            # Guarded sources are the actual canonical effective route banks.
            weights = first._weights.source_guards[0].source
            assert weights.shape[0] == 2
            assert not torch.equal(weights[0], weights[1])
    for plan in runtime.head:
        assert plan.weight.dtype == torch.float32
        assert plan.bias is None or plan.bias.dtype == torch.float32
    for plan in (runtime.stem, runtime.edge_final, *runtime.radial_final):
        info = plan.runtime_info()
        assert info.prepare_calls == 1
        assert info.fallback_calls == 0
    for first, _ in plans:
        assert first.runtime_info().prepare_calls == 1
        assert first.runtime_info().fallback_calls == 0
    frames = (
        initial,
        _batch(
            device,
            two_graphs=True,
            edge_mode="chain",
            displacement=0.01,
            heterogeneous=not merged,
        ),
        _batch(device, two_graphs=True, edge_mode="mixed", heterogeneous=not merged),
        _batch(device, two_graphs=True, displacement=0.02, heterogeneous=not merged),
        _batch(
            device,
            two_graphs=True,
            expanded=True,
            displacement=0.03,
            heterogeneous=not merged,
        ),
        _batch(device, two_graphs=True, edge_mode="empty", heterogeneous=not merged),
        initial,
    )
    assert frames[4]["edge_index"].shape[1] == 162 > 128
    assert torch.count_nonzero(frames[4]["edge_index"][1] < 12) == 132 > 128
    if spec == UMA_M and not merged and not compile_derivatives:
        one_edge = {
            **initial,
            "edge_index": initial["edge_index"][:, :1].contiguous(),
            "edge_shifts": initial["edge_shifts"][:1],
        }
        frames = (*frames[:-1], one_edge, frames[-1])
    first: dict[str, torch.Tensor] | None = None
    for batch in frames:
        with torch.no_grad():
            expected = reference(batch)
            actual = predictor(batch)
        assert set(actual) == set(outputs)
        for name in outputs:
            assert torch.isfinite(actual[name]).all()
            assert actual[name].shape == expected[name].shape
            value, truth = actual[name], expected[name]
            if name == "energy":
                counts = (batch["batch_ptr"][1:] - batch["batch_ptr"][:-1]).reshape(-1, 1)
                value, truth = value / counts, truth / counts
            torch.testing.assert_close(value, truth, atol=5e-5, rtol=2e-5)
        if first is None:
            first = {name: value.clone() for name, value in actual.items()}
        if batch["edge_index"].shape[1] == 0:
            assert torch.count_nonzero(actual["forces"]) == 0
            if "stress" in outputs:
                assert torch.count_nonzero(actual["stress"]) == 0
        assert runtime.pairs is plans
    assert first is not None
    for name in outputs:
        torch.testing.assert_close(actual[name], first[name], atol=5e-5, rtol=2e-5)
    # Canonical owners remain independent of the frozen predictor snapshot.
    captured_weight = (
        _active_runner(predictor)._model.model.backbone.blocks[0].edge_wise.so2_conv_1.fc_m0.weight
    )
    captured_values = captured_weight.clone()
    assert captured_weight is not fast.backbone.blocks[0].edge_wise.so2_conv_1.fc_m0.weight
    with torch.no_grad():
        fast.backbone.blocks[0].edge_wise.so2_conv_1.fc_m0.weight.add_(0.01)
    torch.testing.assert_close(captured_weight, captured_values, atol=0, rtol=0)
    after_original_mutation = predictor(initial)
    for name in outputs:
        value, truth = after_original_mutation[name], first[name]
        if name == "energy":
            counts = (initial["batch_ptr"][1:] - initial["batch_ptr"][:-1]).reshape(-1, 1)
            value, truth = value / counts, truth / counts
        torch.testing.assert_close(value, truth, atol=5e-5, rtol=2e-5)
    # Explicit debugging audits detect unsupported mutations of the captured source.
    target = _active_runner(predictor)._model.model.backbone.blocks[0].edge_wise.so2_conv_1.fc_m0
    with torch.no_grad():
        target.weight.add_(0.01)
    with pytest.raises(RuntimeError, match="changed|modified"):
        predictor.validate_state()


@pytest.mark.parametrize("capability", _ARCHITECTURES)
def test_shared_captured_predictors_keep_conditioning_and_banks_independent(
    strict_fp32, capability
):
    """One compact real-kernel interleave complements the dynamic EF/EFS matrix."""
    del strict_fp32
    device = torch.device("cuda", torch.cuda.current_device())
    assert torch.cuda.get_device_capability(device) == capability
    torch.manual_seed(20261117)
    source = UMAModel(_config(), device=device).eval()
    execution = prepare_execution(source, mode="optimized", state="specialized")
    first_batch = _batch(device, two_graphs=True, heterogeneous=True)
    second_batch = _batch(device, two_graphs=True, heterogeneous=True, displacement=0.02)
    second_batch["atomic_numbers"][0] = 2
    second_batch["charge"] += 1
    second_batch["spin"] += 1
    request = PotentialRequest(("energy", "forces", "stress"))
    first = make_predictor(execution, first_batch, request, compile_derivatives=True)
    second = make_predictor(execution, second_batch, request, compile_derivatives=True)
    first_pairs, second_pairs = (
        _active_runner(first)._model.runtime.pairs,
        _active_runner(second)._model.runtime.pairs,
    )
    assert first_pairs is not second_pairs
    assert _active_runner(first)._model.runtime.stem is _active_runner(second)._model.runtime.stem
    for predictor, batch in (
        (first, first_batch),
        (second, second_batch),
        (first, first_batch),
        (second, second_batch),
    ):
        expected = make_predictor(source, batch, request, compile_derivatives=True)(batch)
        actual = predictor(batch)
        counts = (batch["batch_ptr"][1:] - batch["batch_ptr"][:-1]).reshape(-1, 1)
        for name in request.outputs:
            value, truth = actual[name], expected[name]
            if name == "energy":
                value, truth = value / counts, truth / counts
            torch.testing.assert_close(value, truth, atol=5e-5, rtol=2e-5)
        assert _active_runner(first)._model.runtime.pairs is first_pairs
        assert _active_runner(second)._model.runtime.pairs is second_pairs
    # Rebind one predictor to a new system count while preserving the other.
    changed = _batch(device)
    expected = make_predictor(source, changed, request, compile_derivatives=True)(changed)
    other_expected = second(second_batch)
    cuda_rng = torch.cuda.get_rng_state(device)
    actual = first(changed)
    torch.testing.assert_close(torch.cuda.get_rng_state(device), cuda_rng, atol=0, rtol=0)
    for name in request.outputs:
        divisor = 3 if name == "energy" else 1
        torch.testing.assert_close(
            actual[name] / divisor, expected[name] / divisor, atol=5e-5, rtol=2e-5
        )
    assert _active_runner(first)._model.runtime.pairs is not first_pairs
    assert _active_runner(second)._model.runtime.pairs is second_pairs
    for name, value in second(second_batch).items():
        truth = other_expected[name]
        if name == "energy":
            counts = (second_batch["batch_ptr"][1:] - second_batch["batch_ptr"][:-1]).reshape(-1, 1)
            value, truth = value / counts, truth / counts
        torch.testing.assert_close(value, truth, atol=5e-5, rtol=2e-5)
