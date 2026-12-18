# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SevenNet's CuTe engine route against its cuEquivariance reference route."""

from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
import textwrap
import warnings

import pytest
import torch

from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.models.sevennet import SevenNetConfig, SevenNetModel
from nvalchemi_models.models.sevennet._backends.cute.bundle import (
    UnsupportedSevenNetConfig,
    fold_sevennet,
    unsupported_reason,
)
from nvalchemi_models.models.sevennet._backends.cute.execution import prepare_optimized_sevennet
from nvalchemi_models.models.sevennet._kernels import kcache
from nvalchemi_models.nn._radial.cutoffs import CutoffFunctionConfig
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor

CUTOFF = 4.0


@pytest.fixture(autouse=True, scope="module")
def _private_kernel_cache(tmp_path_factory: pytest.TempPathFactory):
    """Keep compiled kernels of this module out of the user's cache directory."""
    saved = {
        name: os.environ.get(name)
        for name in ("NVALCHEMI_MODELS_CACHE_DIR", "NVALCHEMI_MODELS_COMPILE_CACHE")
    }
    os.environ["NVALCHEMI_MODELS_CACHE_DIR"] = str(tmp_path_factory.mktemp("kernel-cache"))
    os.environ.pop("NVALCHEMI_MODELS_COMPILE_CACHE", None)
    kcache.reset()
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    kcache.reset()


def _config(**overrides) -> SevenNetConfig:
    """Smallest configuration with a CuTe route: lmax 3, XPLOR, 32-channel irreps, tasks."""
    values = dict(
        atomic_numbers=(1, 8, 14),
        cutoff=CUTOFF,
        hidden_channels=32,
        lmax=3,
        num_interactions=2,
        cutoff_function=CutoffFunctionConfig(kind="xplor", onset=3.5),
        task_names=("a", "b"),
        use_modal_self_inter_intro=True,
        use_modal_self_inter_outro=True,
        use_modal_output_block=True,
        atomic_energy_bias_layout="task_atomic_number",
        atomic_energy_bias=((-1.0, -2.0, -3.0), (0.5, 0.25, -4.0)),
    )
    values.update(overrides)
    return SevenNetConfig(**values)


def _structures(device, *, empty_system=False, isolated_atom=False, task=1):
    """Two periodic structures (a rattled Si/O/H diamond cell and a small molecule box)."""
    gen = torch.Generator().manual_seed(0)
    a = 5.43
    frac = torch.tensor(
        [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=torch.float64
    )
    basis = torch.cat([frac, frac + 0.25])
    cells = [torch.eye(3, dtype=torch.float64) * a, torch.eye(3, dtype=torch.float64) * 9.0]
    positions = [
        basis * a + 0.05 * torch.randn(8, 3, generator=gen, dtype=torch.float64),
        torch.tensor([[1.0, 1.0, 1.0], [1.96, 1.0, 1.0], [0.76, 1.93, 1.0]], dtype=torch.float64),
    ]
    numbers = [[14, 14, 8, 14, 1, 14, 14, 14], [8, 1, 1]]
    if isolated_atom:
        positions.append(torch.tensor([[4.0, 4.0, 4.0]], dtype=torch.float64))
        cells.append(torch.eye(3, dtype=torch.float64) * 30.0)
        numbers.append([8])
    if empty_system:
        positions.insert(1, torch.zeros(0, 3, dtype=torch.float64))
        cells.insert(1, torch.eye(3, dtype=torch.float64) * 10.0)
        numbers.insert(1, [])
    senders, receivers, shifts, batch, ptr = [], [], [], [], [0]
    offset = 0
    for index, (pos, cell) in enumerate(zip(positions, cells, strict=True)):
        n = pos.shape[0]
        reps = torch.tensor([math.ceil(CUTOFF / float(cell[k, k])) for k in range(3)])
        images = torch.cartesian_prod(*[torch.arange(-r, r + 1) for r in reps.tolist()]).double()
        for i in range(n):
            for j in range(n):
                vec = pos[i] - pos[j] - images @ cell  # receiver i, sender j
                dist = vec.norm(dim=1)
                keep = (dist < CUTOFF) & (dist > 1e-8)
                for s in images[keep]:
                    senders.append(j + offset)
                    receivers.append(i + offset)
                    shifts.append(-s)
        batch += [index] * n
        ptr.append(ptr[-1] + n)
        offset += n
    order = torch.argsort(torch.tensor(senders), stable=True)
    return {
        "atomic_numbers": torch.tensor(sum(numbers, []), dtype=torch.int32, device=device),
        "batch_idx": torch.tensor(batch, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor(ptr, dtype=torch.int32, device=device),
        "positions": torch.cat(positions).to(device=device, dtype=torch.float32),
        "cell": torch.stack(cells).to(device=device, dtype=torch.float32),
        "pbc": torch.ones(len(cells), 3, dtype=torch.bool, device=device),
        "edge_index": torch.tensor([senders, receivers], dtype=torch.int32, device=device)[
            :, order
        ],
        "edge_shifts": torch.stack(shifts).to(device=device, dtype=torch.int32)[order],
        "task_index": torch.tensor(task, dtype=torch.int32, device=device),
    }


def _edge_inputs(batch):
    """Independent-edge model inputs from a positions batch."""
    edges = batch["edge_index"].long()
    system = batch["batch_idx"].long()[edges[0]]
    vectors = (
        batch["positions"][edges[1]]
        - batch["positions"][edges[0]]
        + torch.einsum("ei,eij->ej", batch["edge_shifts"].float(), batch["cell"][system])
    )
    keys = ("atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "task_index")
    return {**{key: batch[key] for key in keys}, "edge_vectors": vectors}


def _optimized(model, precision="fast"):
    """Optimized execution of ``model`` with the backend's numerical variant set."""
    saved = os.environ.get("NVALCHEMI_SEVENNET_CUTE_PRECISION")
    os.environ["NVALCHEMI_SEVENNET_CUTE_PRECISION"] = precision
    try:
        return prepare_execution(model, mode="optimized")
    finally:
        if saved is None:
            os.environ.pop("NVALCHEMI_SEVENNET_CUTE_PRECISION", None)
        else:
            os.environ["NVALCHEMI_SEVENNET_CUTE_PRECISION"] = saved


def _evaluate(target, inputs, route="reference"):
    """Energies, atomic energies and the energy gradient with respect to the edge vectors.

    ``target`` is a model or a prepared execution; ``route="cute"`` prepares the
    optimized execution of a model first.
    """
    if route == "cute":
        target = _optimized(target)
    vectors = inputs["edge_vectors"].detach().clone().requires_grad_(True)
    outputs = target({**inputs, "edge_vectors": vectors})
    (gradient,) = torch.autograd.grad(outputs["energy"].sum(), vectors)
    return outputs["energy"].detach(), outputs["atomic_energies"].detach(), gradient


def _clone(model):
    """Deep copy as compile_calculation does: the immutable declarations are shared, not copied."""
    shared = (model.spec, model.canonical_derivatives, model.canonical_transforms)
    return copy.deepcopy(model, {id(value): value for value in shared})


def _frozen_model(device, **overrides):
    torch.manual_seed(0)
    model = SevenNetModel(_config(**overrides), device=device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


requires_cute_gpu = pytest.mark.min_capability(8, 0)


def _skip_unsupported_gpu() -> None:
    if torch.cuda.get_device_capability()[0] not in (8, 9):
        pytest.skip("the CuTe route covers compute capability 8.x and 9.x")


# ---------------------------------------------------------------- preparation (CPU)


def test_unsupported_configurations_name_their_reason() -> None:
    assert unsupported_reason(_config()) is None
    assert unsupported_reason(_config(lmax=2, is_parity=False)) is None
    assert (
        unsupported_reason(_config(cutoff_function=CutoffFunctionConfig(kind="polynomial"))) is None
    )
    assert "lmax_edge" in unsupported_reason(_config(lmax=1))
    assert "cutoff" in unsupported_reason(
        _config(cutoff_function=CutoffFunctionConfig(kind="cosine"))
    )
    assert "divisible by 32" in unsupported_reason(_config(hidden_channels=48))
    assert "divisible by 32" in unsupported_reason(_config(hidden_channels=16))
    # stage layouts the kernels are not built for stay on the canonical route
    vector_output = ("32x0e", "32x0e+32x1o", "32x0e+32x1o")
    assert "scalar-only" in unsupported_reason(_config(manual_irreps=vector_output))
    degree_four = ("32x0e", "32x0e+32x4e", "32x0e")
    assert "degree 3" in unsupported_reason(_config(manual_irreps=degree_four))
    assert unsupported_reason(_config(manual_irreps=("32x0e", "32x0e+32x1o", "32x0e"))) is None


def test_optimized_preparation_names_what_is_unsupported(naive_sevennet_backend: None) -> None:
    # the owner the model's private hook builds from a specialized snapshot
    with pytest.raises(ValueError, match="compute capability"):
        prepare_optimized_sevennet(_frozen_model("cpu"), example_inputs=None)
    with pytest.raises(ValueError, match="lmax_edge"):
        prepare_optimized_sevennet(_frozen_model("cpu", lmax=1), example_inputs=None)


def test_canonical_forward_does_not_depend_on_trainability(naive_sevennet_backend: None) -> None:
    """Freezing the parameters leaves forward on the same route, with every derivative it had."""
    torch.manual_seed(0)
    model = SevenNetModel(_config(), device="cpu").eval()
    inputs = _edge_inputs(_structures("cpu"))
    weights = None
    results = []
    for frozen in (False, True):
        for parameter in model.parameters():
            parameter.requires_grad_(not frozen)
        vectors = inputs["edge_vectors"].clone().requires_grad_(True)
        outputs = model({**inputs, "edge_vectors": vectors})
        if weights is None:
            weights = torch.arange(outputs["atomic_energies"].shape[0], dtype=torch.float64)
        # a weighted sum of atomic energies differentiates on the canonical route
        (gradient,) = torch.autograd.grad((outputs["atomic_energies"] * weights).sum(), vectors)
        results.append((outputs["energy"].detach(), gradient))
    torch.testing.assert_close(results[1][0], results[0][0])
    torch.testing.assert_close(results[1][1], results[0][1])


def test_fold_checks_every_module_and_reads_supplied_state(naive_sevennet_backend: None) -> None:
    model = _frozen_model("cpu")
    bundle = fold_sevennet(model)
    assert len(bundle["spec"]["layers"]) == 2
    assert bundle["spec"]["modal_map"] == {"a": 0, "b": 1}
    state = {name: tensor.clone() for name, tensor in model.named_parameters()}
    state["interactions.0.self_interaction_1.weight"] = (
        state["interactions.0.self_interaction_1.weight"] * 2.0
    )
    changed = fold_sevennet(model, state)
    torch.testing.assert_close(
        changed["tensors"]["L0.lin1.0e"], 2.0 * bundle["tensors"]["L0.lin1.0e"]
    )
    torch.testing.assert_close(changed["tensors"]["L1.lin1.0e"], bundle["tensors"]["L1.lin1.0e"])


def test_fold_rejects_unsupported_configurations(naive_sevennet_backend: None) -> None:
    model = SevenNetModel(_config(lmax=1), device="cpu")
    with pytest.raises(UnsupportedSevenNetConfig, match="lmax_edge"):
        fold_sevennet(model)


def test_kernel_cache_directory_must_be_private(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVALCHEMI_MODELS_CACHE_DIR", str(tmp_path))
    kcache.reset()
    directory = kcache.cache_dir()
    assert directory == tmp_path / "compiled" / "sevennet"
    assert directory.stat().st_mode & 0o777 == 0o700

    directory.chmod(0o770)
    kcache.reset()
    with pytest.warns(RuntimeWarning, match="not be writable by group or others"):
        assert kcache.cache_dir() is None
    directory.chmod(0o700)

    monkeypatch.setenv("NVALCHEMI_MODELS_COMPILE_CACHE", "0")
    kcache.reset()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert kcache.cache_dir() is None
        assert kcache.load("0" * 64) is None
    monkeypatch.undo()
    kcache.reset()


# ---------------------------------------------------------------- numerical agreement (GPU)


VARIANTS = {
    "o3_xplor_l3": {},
    "so3_polynomial_l3": {
        "is_parity": False,
        "cutoff_function": CutoffFunctionConfig(kind="polynomial", order=6),
    },
    "so3_xplor_l2": {"is_parity": False, "lmax": 2},
}


@requires_cute_gpu
@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("precision", ["fast", "accurate"])
@pytest.mark.parametrize(
    "layout", ["batch", "empty_and_isolated"], ids=["two_systems", "empty_and_isolated"]
)
@pytest.mark.parametrize("task", [0, 1])
def test_cute_route_matches_reference(precision: str, layout: str, variant: str, task: int) -> None:
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device, **VARIANTS[variant])
    extra = layout == "empty_and_isolated"
    inputs = _edge_inputs(_structures(device, empty_system=extra, isolated_atom=extra, task=task))
    execution = _optimized(model, precision)
    assert execution.report.selected_implementations == ("sevennet.cute",)
    assert precision in execution._report.numerical_policy
    assert not execution.report.derivatives.parameter_gradients
    reference = _evaluate(model, inputs)
    cute = _evaluate(execution, inputs)
    torch.testing.assert_close(cute[0], reference[0], rtol=0, atol=2e-5)
    torch.testing.assert_close(cute[1], reference[1], rtol=0, atol=5e-6)
    torch.testing.assert_close(cute[2], reference[2], rtol=0, atol=5e-6)


@requires_cute_gpu
@pytest.mark.parametrize("compile_derivatives", [False, True])
@pytest.mark.parametrize("task", [0, 1])
def test_predictor_forces_and_stress_match_reference(compile_derivatives: bool, task: int) -> None:
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    batch = _structures(device, task=task)
    request = PotentialRequest(("energy", "atomic_energies", "forces", "stress"))
    results = {}
    for route in ("reference", "cute"):
        torch.manual_seed(0)
        model = SevenNetModel(_config(), device=device).eval()
        target = prepare_execution(model, mode="optimized") if route == "cute" else model
        predict = make_predictor(target, batch, request, compile_derivatives=compile_derivatives)
        # the backend each predictor exercises, in both derivative modes
        selected = ("sevennet.cute",) if route == "cute" else ()
        assert tuple(predict.report.selected_implementations) == selected
        assert predict.report.mode == ("optimized" if route == "cute" else "canonical")
        results[route] = predict(batch)
    for key, tolerance in (
        ("energy", 2e-5),
        ("atomic_energies", 5e-6),
        ("forces", 1e-5),
        ("stress", 1e-6),
    ):
        torch.testing.assert_close(
            results["cute"][key].double(),
            results["reference"][key].double(),
            rtol=0,
            atol=tolerance,
        )


@requires_cute_gpu
def test_execution_is_a_snapshot_and_a_new_preparation_sees_updates() -> None:
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device)
    inputs = _edge_inputs(_structures(device))
    execution = _optimized(model)
    before = _evaluate(execution, inputs)[0]
    with torch.no_grad():
        model.interactions[0].self_interaction_1.weight.mul_(1.05)
    # the prepared execution owns its frozen snapshot
    torch.testing.assert_close(_evaluate(execution, inputs)[0], before, rtol=0, atol=1e-6)
    after = _evaluate(model, inputs, "cute")
    reference = _evaluate(model, inputs)
    assert (after[0] - before).abs().max() > 1e-4
    torch.testing.assert_close(after[0], reference[0], rtol=0, atol=2e-5)
    torch.testing.assert_close(after[2], reference[2], rtol=0, atol=5e-6)


_REQUEST = PotentialRequest(("energy", "atomic_energies", "forces", "stress"))
_TOLERANCES = (("energy", 2e-5), ("atomic_energies", 5e-6), ("forces", 1e-5), ("stress", 1e-6))


def _engine_of(execution):
    """The engine that evaluated the last call: the owner's, or its compiled copy's."""
    from nvalchemi_models.models.sevennet._backends.cute import op

    owner = execution._call_model._engine
    if owner._graphs:
        return owner
    return max((h, e) for h, e in op._ENGINES.items() if e._graphs)[1]


def _count_comparisons(engine):
    """Count the engine's value comparisons of a graph with a cached plan (each reads back once)."""
    calls = []
    compare = engine._compare

    def counted(ent, g, frame):
        calls.append(g.revision)
        return compare(ent, g, frame)

    engine._compare = counted
    return calls


def _assert_predictions_close(result, reference):
    for key, tolerance in _TOLERANCES:
        torch.testing.assert_close(
            result[key].double(), reference[key].double(), rtol=0, atol=tolerance
        )


@requires_cute_gpu
def test_paths_of_large_graphs_match_reference_on_a_small_batch() -> None:
    """Every mode forced on a small batch: table-mode pair kernels (with the spatial receiver order),
    then the radial-MLP + GEMM path that accurate precision and the chunked modes use."""
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device)
    batch = _structures(device)
    reference = make_predictor(model, batch, _REQUEST)(batch)
    execution = _optimized(model)
    predict = make_predictor(execution, batch, _REQUEST)
    table = predict(batch)  # fast precision: the pair kernels evaluate the radial tables
    engine = _engine_of(execution)
    assert engine.tables is not None
    assert next(iter(engine._graphs.values()))["plan"]["lean"] == "table"
    engine.spatial_min_edges = 0  # spatial receiver order, as above 100,000 edges
    engine._graphs.clear()
    table_spatial = predict(batch)
    assert next(iter(engine._graphs.values()))["plan"]["spatial"]
    for result in (table, table_spatial):
        _assert_predictions_close(result, reference)

    tables, engine.tables = engine.tables, None  # the radial-MLP + GEMM path
    engine.pair_min_edges, engine.spatial_min_edges = 12_000, 100_000
    engine._graphs.clear()
    default = predict(batch)
    assert any(key[0] == "radial_mlp" for key in engine._edge if isinstance(key, tuple))
    engine.pair_min_edges = 0  # pair kernels, as above 12,000 edges
    engine.spatial_min_edges = 0  # spatial receiver order, as above 100,000 edges
    engine._graphs.clear()
    forced = predict(batch)
    plan = next(iter(engine._graphs.values()))["plan"]
    assert plan["lean"] and plan["spatial"]
    replayed = predict(batch)  # the cached plan and its kept weights
    for result in (default, forced, replayed):
        _assert_predictions_close(result, reference)

    engine.fused_mlp = False  # the torch radial MLP gives the same rows up to rounding
    engine._graphs.clear()
    torch_mlp = predict(batch)
    torch.testing.assert_close(torch_mlp["forces"], forced["forces"], rtol=0, atol=2e-6)
    engine.fused_mlp = True

    engine.lean_force = "off"  # fused pair mode: radial rows per pair, read through the pair index
    engine._graphs.clear()
    fused_pair = predict(batch)
    plan = next(iter(engine._graphs.values()))["plan"]
    assert plan["pair"] is not None and not plan["lean"]
    _assert_predictions_close(fused_pair, reference)
    _assert_predictions_close(predict(batch), reference)
    engine.lean_force = None

    engine.clean_force = "1"  # chunked lean mode, as for systems beyond 32-bit pair buffers
    engine._graphs.clear()
    chunked_lean = predict(batch)
    assert next(iter(engine._graphs.values()))["plan"]["lean"] == "chunks"
    _assert_predictions_close(chunked_lean, reference)
    engine.clean_force = None

    engine.chunk_atoms = 32  # node-chunked per-edge mode, as beyond 32-bit message buffers
    engine.pair_min_edges = 10**9
    engine._graphs.clear()
    chunked = predict(batch)
    assert "chunks" in next(iter(engine._graphs.values()))["plan"]
    _assert_predictions_close(chunked, reference)
    engine.tables = tables


@requires_cute_gpu
@pytest.mark.parametrize("pairs", [False, True], ids=["per_edge", "pairs"])
def test_a_warmed_cuda_graph_replays_changed_geometry(pairs: bool) -> None:
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device)
    batch = _structures(device)
    execution = _optimized(model)
    predict = make_predictor(execution, batch, _REQUEST)
    predict(batch)
    engine = _engine_of(execution)
    engine.pair_min_edges = 0 if pairs else 10**9
    engine._graphs.clear()
    torch.manual_seed(2)
    for step in range(5):  # plan, capture, then replays: each with new edge vectors
        positions = batch["positions"] + 0.02 * torch.randn_like(batch["positions"])
        current = {**batch, "positions": positions}
        result = predict(current)
        _assert_predictions_close(result, make_predictor(model, current, _REQUEST)(current))
        entry = next(iter(engine._graphs.values()))
        assert bool(entry["captures"]) == (step >= 1)
        assert (entry["plan"]["pair"] is not None) == pairs


@requires_cute_gpu
@pytest.mark.parametrize("compile_derivatives", [False, True])
def test_an_unchanged_neighbor_list_is_reused_without_comparison(
    compile_derivatives: bool,
) -> None:
    """Plan reuse follows the revision of the caller's neighbor-list tensors, not their values."""
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device)
    batch = _structures(device)
    execution = _optimized(model)
    predict = make_predictor(execution, batch, _REQUEST, compile_derivatives=compile_derivatives)
    predict(batch)
    engine = _engine_of(execution)
    engine.pair_min_edges = 0
    engine.cuda_graph = False
    engine._graphs.clear()
    comparisons = _count_comparisons(engine)

    def moved(source):
        positions = source["positions"] + 0.01 * torch.randn_like(source["positions"])
        return {**source, "positions": positions}

    def check(current):
        reference = make_predictor(model, current, _REQUEST)(current)
        _assert_predictions_close(predict(current), reference)

    torch.manual_seed(1)
    check(batch)
    entry = next(iter(engine._graphs.values()))
    assert entry["plan"]["pair"] is not None  # exact images from edge_shifts: pairs are cached
    for _ in range(3):  # new geometry under the same neighbor-list tensors
        check(moved(batch))
    assert comparisons == []
    assert next(iter(engine._graphs.values())) is entry

    # equal values in new tensors: compared once, then the plan follows the new revision
    copied = {**batch, "edge_index": batch["edge_index"].clone()}
    check(moved(copied))
    check(moved(copied))
    assert len(comparisons) == 1
    assert next(iter(engine._graphs.values())) is entry

    # an in-place update starts a revision: the reordered list no longer matches the plan
    order = torch.randperm(batch["edge_index"].shape[1], device=device)
    copied["edge_index"].copy_(copied["edge_index"][:, order])
    reordered = {**copied, "edge_shifts": batch["edge_shifts"][order]}
    check(moved(reordered))
    assert len(comparisons) == 2
    assert next(iter(engine._graphs.values())) is not entry
    check(moved(reordered))
    assert len(comparisons) == 2


@requires_cute_gpu
def test_supplied_edge_vectors_keep_the_per_edge_kernels() -> None:
    """Without edge_shifts the producer guarantees no periodic images: no pairs are cached."""
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device)
    inputs = _edge_inputs(_structures(device))
    request = PotentialRequest(("energy", "atomic_energies"))
    execution = _optimized(model)
    predict = make_predictor(execution, inputs, request)
    predict(inputs)
    engine = _engine_of(execution)
    engine.pair_min_edges = 0
    engine._graphs.clear()
    comparisons = _count_comparisons(engine)
    reference = make_predictor(model, inputs, request)(inputs)
    for _ in range(3):
        result = predict(inputs)
        torch.testing.assert_close(result["energy"], reference["energy"], rtol=0, atol=2e-5)
    entry = next(iter(engine._graphs.values()))
    assert entry["plan"]["pair"] is None
    assert comparisons == []  # the edge order still follows the revision

    # a direct call announces nothing: per-edge kernels, compared by value
    engine._graphs.clear()
    for _ in range(2):
        direct = _evaluate(execution, inputs)
    assert next(iter(engine._graphs.values()))["plan"]["pair"] is None
    assert comparisons == [None]
    torch.testing.assert_close(direct[0], reference["energy"].double(), rtol=0, atol=2e-5)


@requires_cute_gpu
@pytest.mark.parametrize("precision", ["fast", "accurate"])
def test_a_list_without_reverse_pairs_runs_the_per_edge_kernels(precision: str) -> None:
    """A list whose edges have no reverses fails the pairing: the plan builds no pair tables from
    it (an odd edge count once indexed past the pair rows) and runs the per-edge kernels."""
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device)
    positions = [[5.0, 5.0, 5.0], [6.6, 5.0, 5.0], [5.0, 6.7, 5.0]]
    positions += [[5.0, 5.0, 6.8], [3.4, 5.1, 5.0], [5.1, 3.3, 4.9]]
    batch = {
        "atomic_numbers": torch.full((6,), 14, dtype=torch.int32, device=device),
        "batch_idx": torch.zeros(6, dtype=torch.int32, device=device),
        "batch_ptr": torch.tensor([0, 6], dtype=torch.int32, device=device),
        "positions": torch.tensor(positions, device=device),
        "cell": torch.eye(3, device=device)[None] * 10.0,
        "pbc": torch.ones(1, 3, dtype=torch.bool, device=device),
        # five edges from atom 0 (sender), none with its reverse
        "edge_index": torch.tensor([[0] * 5, [5, 1, 2, 3, 4]], dtype=torch.int32, device=device),
        "edge_shifts": torch.zeros(5, 3, dtype=torch.int32, device=device),
        "task_index": torch.tensor(1, dtype=torch.int32, device=device),
    }
    reference = make_predictor(model, batch, _REQUEST)(batch)
    execution = _optimized(model, precision)
    result = make_predictor(execution, batch, _REQUEST)(batch)
    plan = next(iter(_engine_of(execution)._graphs.values()))["plan"]
    assert plan["conv"] == "v4" and plan["pair"] is None
    _assert_predictions_close(result, reference)


@requires_cute_gpu
def test_edges_at_or_beyond_the_cutoff_contribute_nothing() -> None:
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device)
    inputs = _edge_inputs(_structures(device))
    far = inputs["edge_vectors"] / inputs["edge_vectors"].norm(dim=1, keepdim=True) * (CUTOFF + 0.5)
    far[::2] = torch.tensor([CUTOFF, 0.0, 0.0], device=device)  # exactly at the cutoff
    padded = {
        **inputs,
        "edge_index": torch.cat([inputs["edge_index"], inputs["edge_index"]], 1),
        "edge_vectors": torch.cat([inputs["edge_vectors"], far]),
    }
    execution = _optimized(model)
    base = _evaluate(execution, inputs)
    extended = _evaluate(execution, padded)
    torch.testing.assert_close(extended[0], base[0], rtol=0, atol=1e-9)
    torch.testing.assert_close(extended[2][: base[2].shape[0]], base[2], rtol=0, atol=1e-7)
    assert extended[2][base[2].shape[0] :].abs().max() == 0
    reference = _evaluate(model, padded)
    torch.testing.assert_close(extended[0], reference[0], rtol=0, atol=2e-5)
    torch.testing.assert_close(extended[2], reference[2], rtol=0, atol=5e-6)


@requires_cute_gpu
@pytest.mark.parametrize("precision", ["fast", "accurate"])
def test_a_zero_edge_vector_gives_the_canonical_result(precision: str) -> None:
    """The canonical route clamps the length at 1e-12: finite energy and edge gradients."""
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device)
    inputs = _edge_inputs(_structures(device))
    vectors = inputs["edge_vectors"].clone()
    vectors[5] = 0.0
    inputs = {**inputs, "edge_vectors": vectors}
    reference = _evaluate(model, inputs)
    cute = _evaluate(_optimized(model, precision), inputs)
    assert torch.isfinite(reference[2]).all() and torch.isfinite(cute[2]).all()
    torch.testing.assert_close(cute[0], reference[0], rtol=0, atol=2e-5)
    rest = torch.arange(vectors.shape[0], device=device) != 5
    torch.testing.assert_close(cute[2][rest], reference[2][rest], rtol=0, atol=5e-6)
    torch.testing.assert_close(cute[2][5], reference[2][5], rtol=1e-4, atol=0)


@requires_cute_gpu
def test_an_fp32_model_runs_under_an_fp64_default_dtype() -> None:
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device)
    batch = _structures(device)
    reference = make_predictor(model, batch, _REQUEST)(batch)
    torch.set_default_dtype(torch.float64)
    try:
        execution = _optimized(model)
        predict = make_predictor(execution, batch, _REQUEST)
        result = predict(batch)
        engine = _engine_of(execution)
        engine.pair_min_edges = 0
        engine._graphs.clear()
        paired = predict(batch)
    finally:
        torch.set_default_dtype(torch.float32)
    _assert_predictions_close(result, reference)
    _assert_predictions_close(paired, reference)


@requires_cute_gpu
def test_two_streams_share_one_plan_without_racing() -> None:
    """Replay buffers are shared by streams: calls are ordered by events, not by a host sync."""
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _frozen_model(device)
    execution = _optimized(model)
    base = _edge_inputs(_structures(device))
    torch.manual_seed(3)
    geometries = [
        {**base, "edge_vectors": base["edge_vectors"] * scale} for scale in (1.0, 0.97, 1.02, 0.99)
    ]
    expected = [_evaluate(execution, inputs) for inputs in geometries]  # plans and captures
    assert next(iter(execution._call_model._engine._graphs.values()))["captures"]
    streams = [torch.cuda.Stream(device), torch.cuda.Stream(device)]
    results = []
    for index, inputs in enumerate(geometries * 3):  # no synchronization between the calls
        with torch.cuda.stream(streams[index % 2]):
            results.append(_evaluate(execution, inputs))
    torch.cuda.synchronize()
    for index, result in enumerate(results):
        for got, want in zip(result, expected[index % len(geometries)], strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=1e-6)


@pytest.mark.min_capability(8, 0)
def test_the_route_runs_on_a_device_that_is_not_current() -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    device = torch.device("cuda:1")
    if torch.cuda.get_device_capability(device)[0] not in (8, 9):
        pytest.skip("the CuTe route covers compute capability 8.x and 9.x")
    assert torch.cuda.current_device() == 0
    model = _frozen_model(device)
    batch = _structures(device)
    reference = make_predictor(model, batch, _REQUEST)(batch)
    execution = _optimized(model)
    predict = make_predictor(execution, batch, _REQUEST)
    engine = execution._call_model._engine
    engine.pair_min_edges = 0  # the tensor-core radial GEMM and the side stream
    for _ in range(3):
        _assert_predictions_close(predict(batch), reference)
    assert torch.cuda.current_device() == 0


def test_reverse_edges_need_distinct_exactly_opposite_partners() -> None:
    from nvalchemi_models.models.sevennet._backends.cute.pairs import reverse_edges

    index = torch.tensor
    # an atom and its periodic images at +v and -v: two self edges that pair with each other
    vec = torch.tensor([[4e-5, 0.0, 0.0], [-4e-5, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    dst, src = index([0, 0, 0, 1]), index([0, 0, 1, 0])
    assert reverse_edges(dst, src, vec).tolist() == [1, 0, 3, 2]
    # a short self image without its opposite must not match itself
    assert reverse_edges(index([0, 0, 1]), index([0, 1, 0]), vec[[0, 2, 3]]) is None
    # a zero-length self edge would be its own reverse
    zero = torch.zeros(1, 3)
    assert reverse_edges(index([0, 0, 1]), index([0, 1, 0]), torch.cat([zero, vec[2:]])) is None
    # nearly opposite vectors do not share a radial value
    near = vec.clone()
    near[3, 0] += 1e-5
    assert reverse_edges(dst, src, near) is None
    assert reverse_edges(dst[:0], src[:0], vec[:0]).numel() == 0


@requires_cute_gpu
def test_second_derivatives_and_per_atom_cotangents_are_rejected() -> None:
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    model = _optimized(_frozen_model(device))
    inputs = _edge_inputs(_structures(device))
    vectors = inputs["edge_vectors"].clone().requires_grad_(True)
    outputs = model({**inputs, "edge_vectors": vectors})
    (gradient,) = torch.autograd.grad(outputs["energy"].sum(), vectors, create_graph=True)
    with pytest.raises(NotImplementedError, match="second derivatives"):
        torch.autograd.grad(gradient.square().sum(), vectors)

    outputs = model({**inputs, "edge_vectors": vectors})
    weights = torch.arange(outputs["atomic_energies"].shape[0], device=device, dtype=torch.float64)
    with pytest.raises(NotImplementedError, match="system totals"):
        torch.autograd.grad((outputs["atomic_energies"] * weights).sum(), vectors)

    # a cotangent that is uniform within each system is the system total's derivative
    outputs = model({**inputs, "edge_vectors": vectors})
    (from_atoms,) = torch.autograd.grad(outputs["atomic_energies"].sum(), vectors)
    outputs = model({**inputs, "edge_vectors": vectors})
    (from_total,) = torch.autograd.grad(outputs["energy"].sum(), vectors)
    torch.testing.assert_close(from_atoms, from_total)


@requires_cute_gpu
def test_copies_of_the_owner_outlive_it() -> None:
    """A compiler evaluates a private deep copy of the owner; the engine belongs to its owners."""
    _skip_unsupported_gpu()
    import gc

    device = torch.device("cuda")
    model = _frozen_model(device)
    inputs = _edge_inputs(_structures(device))
    execution = _optimized(model)
    owner = execution._call_model
    original = _evaluate(owner, inputs)
    deep, shallow = _clone(owner), copy.copy(owner)
    assert deep._engine is not owner._engine and deep._handle != owner._handle
    assert shallow._engine is owner._engine
    del execution, owner, model
    gc.collect()
    for clone in (deep, shallow):
        result = _evaluate(clone, inputs)
        torch.testing.assert_close(result[0], original[0], rtol=0, atol=1e-6)
        torch.testing.assert_close(result[2], original[2], rtol=0, atol=1e-6)


@requires_cute_gpu
def test_changed_snapshot_state_is_rejected() -> None:
    """The engine holds weights folded at preparation: the state guards catch what changed."""
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    inputs = _edge_inputs(_structures(device))

    execution = _optimized(_frozen_model(device))
    _evaluate(execution, inputs)
    snapshot = execution._call_model.model
    with torch.no_grad():
        snapshot.interactions[0].self_interaction_1.weight.mul_(1.05)
    with pytest.raises(RuntimeError, match="changed"):
        execution.validate_state()  # the runtime's audit of a specialized snapshot

    # a transposed square weight keeps shape, dtype and device: only its identity changes
    execution = _optimized(_frozen_model(device))
    module, name, weight = next(
        (module, name, parameter)
        for module in execution._call_model.model.modules()
        for name, parameter in module.named_parameters(recurse=False)
        if parameter.ndim == 2 and parameter.shape[0] == parameter.shape[1] > 1
    )
    setattr(module, name, torch.nn.Parameter(weight.detach().T.contiguous(), requires_grad=False))
    with pytest.raises(RuntimeError, match="changed"):
        execution.validate_state()
    with pytest.raises(RuntimeError, match="changed"):
        execution._call_model._validate_optimized_state()


@requires_cute_gpu
def test_state_created_in_inference_mode_is_rejected_at_preparation() -> None:
    """Inference tensors have no version counter: the runtime names that, nothing reads one later."""
    _skip_unsupported_gpu()
    device = torch.device("cuda")
    with torch.inference_mode():
        torch.manual_seed(0)
        model = SevenNetModel(_config(), device=device).eval()
    with pytest.raises(RuntimeError, match="versioned registered tensors"):
        _optimized(model)


_WARM_START = """
import json, sys, torch
sys.path.insert(0, {root!r})
from tests.models.sevennet import test_cute_route as t
from nvalchemi_models.models.sevennet._kernels import kcache
device = torch.device("cuda")
model = t._frozen_model(device)
energy = t._evaluate(model, t._edge_inputs(t._structures(device)), "cute")[0]
print(json.dumps({{"stats": kcache.STATS, "energy": energy.flatten().tolist()}}))
"""


@requires_cute_gpu
@pytest.mark.slow
def test_a_second_process_loads_every_kernel_from_the_cache(tmp_path) -> None:
    _skip_unsupported_gpu()
    import json

    root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
    env = {**os.environ, "NVALCHEMI_MODELS_CACHE_DIR": str(tmp_path)}
    env.pop("NVALCHEMI_MODELS_COMPILE_CACHE", None)
    runs = []
    for _ in range(2):
        out = subprocess.run(  # noqa: S603
            [sys.executable, "-c", textwrap.dedent(_WARM_START).format(root=root)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        runs.append(json.loads(out.stdout.strip().splitlines()[-1]))
    cold, warm = (run["stats"] for run in runs)
    assert cold["misses"] > 0 and cold["stored"] == cold["misses"] and cold["hits"] == 0
    assert warm["misses"] == 0 and warm["hits"] == cold["misses"]
    assert len(runs[1]["energy"]) == 2
    torch.testing.assert_close(
        torch.tensor(runs[1]["energy"]), torch.tensor(runs[0]["energy"]), rtol=0, atol=1e-6
    )
