# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from nvalchemi_models.models.pet import PETConfig, PETModel
from nvalchemi_models.models.pet._precision import apply_matmul_precision

CUDA = torch.cuda.is_available()
CAPABILITY = torch.cuda.get_device_capability() if CUDA else None
SUPPORTED = {"bf16x6": ((8, 0), (9, 0)), "fp16x3": ((8, 0), (9, 0))}
ENERGY_RTOL = {"bf16x6": 2e-6, "fp16x3": 2e-5}
if os.environ.get("PET_DEV_FP16X3_SM120") == "1":  # opt-in sm120 backend
    SUPPORTED["fp16x3"] += ((12, 0),)


def _scheme_for_fused() -> str:
    """Precision for the swapped Linears around fused blocks: BF16x6, else FP16x3 (sm120)."""
    for scheme in ("bf16x6", "fp16x3"):
        if CAPABILITY in SUPPORTED[scheme]:
            return scheme
    pytest.skip(f"no matmul precision scheme for sm{CAPABILITY[0]}{CAPABILITY[1]}")


def _water_inputs(device: str, side: int = 3, seed: int = 0):
    """A jittered periodic water box and a padded neighbor matrix at 4.5 A."""
    from nvalchemiops.torch.neighbors import neighbor_list

    rng = np.random.default_rng(seed)
    spacing = 3.104
    length = side * spacing
    molecule = np.array([[0.0, 0.0, 0.119], [0.0, 0.757, -0.477], [0.0, -0.757, -0.477]])
    positions = []
    for index in np.ndindex(side, side, side):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        center = (np.array(index) + 0.5) * spacing + rng.normal(scale=0.1, size=3)
        positions.append(molecule @ q.T + center)
    positions = torch.tensor(np.concatenate(positions) % length, dtype=torch.float32, device=device)
    num_atoms = positions.shape[0]
    cell = torch.eye(3, device=device) * length
    pbc = torch.ones(1, 3, dtype=torch.bool, device=device)
    batch_ptr = torch.tensor([0, num_atoms], dtype=torch.int32, device=device)
    nm, nn_, shifts = neighbor_list(
        positions, 4.5, cell=cell[None], pbc=pbc, batch_ptr=batch_ptr, fill_value=num_atoms
    )
    k = int(nn_.max())
    nm, shifts = nm[:, :k].contiguous(), shifts[:, :k]
    valid = torch.arange(k, device=device)[None] < nn_[:, None]
    safe = torch.where(valid, nm, 0).long()
    offsets = shifts.to(torch.float32) @ cell
    inputs = {
        "atomic_numbers": torch.tensor([8, 1, 1] * side**3, dtype=torch.int32, device=device),
        "batch_idx": torch.zeros(num_atoms, dtype=torch.int32, device=device),
        "batch_ptr": batch_ptr,
        "neighbor_matrix": nm,
        "num_neighbors": nn_,
    }

    volume = float(length**3)

    def energy_and_forces(model, p, *, stress=False):
        """Energy and forces; with ``stress``, also the stress from a strain derivative."""
        p = p.detach().requires_grad_(True)
        vectors = p[safe] - p[:, None] + offsets
        targets = (p,)
        if stress:
            # As nvalchemi_models: positions and cell strained by I + sym(strain).
            strain = torch.zeros(3, 3, device=device, requires_grad=True)
            vectors = vectors @ (torch.eye(3, device=device) + 0.5 * (strain + strain.mT))
            targets = (p, strain)
        vectors = torch.where(valid[..., None], vectors, 0.0)
        energy = model({**inputs, "matrix_vectors": vectors})["energy"].sum()
        grads = torch.autograd.grad(energy, targets)
        if stress:
            return energy.detach(), -grads[0], grads[1] / volume
        return energy.detach(), -grads[0]

    # Raw batch for make_predictor (positions instead of matrix_vectors).
    energy_and_forces.predictor_batch = {
        **inputs,
        "positions": positions,
        "cell": cell[None],
        "pbc": pbc,
        "neighbor_matrix_shifts": shifts.contiguous(),
    }
    return positions, energy_and_forces


def _model(device: str, adaptive_sizing: str = "exact") -> PETModel:
    torch.manual_seed(0)
    config = PETConfig(atomic_numbers=(1, 8), num_neighbors_adaptive=16)
    model = PETModel(config, adaptive_sizing=adaptive_sizing, device=device)
    return model.eval().requires_grad_(False)


def test_fp32_is_a_frozen_copy():
    model = PETModel(PETConfig(atomic_numbers=(1, 8)), device="cpu")
    prepared, report = apply_matmul_precision(model, "fp32")
    assert prepared is not model and not report.swapped
    assert not any(p.requires_grad for p in prepared.parameters())
    assert prepared.state_dict().keys() == model.state_dict().keys()


@pytest.mark.parametrize("scheme", ["bf16x6", "fp16x3"])
def test_rejects_cpu(scheme):
    model = PETModel(PETConfig(atomic_numbers=(1, 8)), device="cpu")
    with pytest.raises(RuntimeError, match="CUDA"):
        apply_matmul_precision(model, scheme)


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize("scheme", ["bf16x6", "fp16x3"])
def test_unsupported_arch_fails_closed(scheme):
    if CAPABILITY in SUPPORTED[scheme]:
        pytest.skip("architecture is supported")
    with pytest.raises(RuntimeError, match="needs sm|no backend for sm"):
        apply_matmul_precision(_model("cuda"), scheme)


def test_fastf32_defaults_per_arch(monkeypatch):
    from nvalchemi_models.models.pet._kernels import _backends

    for capability, block_k in (((9, 0), 64), ((8, 0), 32)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
        expected = {
            "block_k": block_k,
            "forward_cta_cap_per_sm": 2,
            "backward_cta_cap_per_sm": 2,
        }
        assert _backends.fastf32_defaults() == expected
        # Callers get a copy they may modify without changing backend settings.
        _backends.fastf32_defaults()["block_k"] = 0
        assert _backends.fastf32_defaults() == expected
    # Untuned architectures fall back to FastF32's own defaults.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    assert _backends.fastf32_defaults() == {}


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
def test_fastf32_defaults_valid_on_device():
    if CAPABILITY not in SUPPORTED["bf16x6"]:
        pytest.skip("FastF32 needs sm80 or sm90")
    from nvalchemi_models._kernels.fastf32.linear import FastF32Linear
    from nvalchemi_models.models.pet._kernels._backends import fastf32_defaults

    source = nn.Linear(128, 256, device="cuda").eval().requires_grad_(False)
    layer = FastF32Linear.from_linear(source, **fastf32_defaults())
    x = torch.randn(64, 128, device="cuda")
    torch.testing.assert_close(layer(x), source(x), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize(
    ("scheme", "compiled"),
    [
        pytest.param("bf16x6", False, id="eager-bf16x6"),
        pytest.param("fp16x3", False, id="eager-fp16x3"),
        pytest.param("fp16x3", True, id="compiled-fp16x3"),
    ],
)
def test_matches_fp32(scheme, compiled):
    if CAPABILITY not in SUPPORTED[scheme]:
        pytest.skip(f"{scheme} unsupported on sm{CAPABILITY[0]}{CAPABILITY[1]}")
    model = _model("cuda")
    prepared, report = apply_matmul_precision(model, scheme)
    # Width-1 heads and the 4 -> d geometry embedding stay FP32.
    assert report.swapped and all("last_layer" not in name for name in report.swapped)
    # FP16x3 runs every SwiGLU FFN (edge and center) with SwiGLU output operations.
    swiglu = scheme == "fp16x3"
    layers = model.config.num_gnn_layers * model.config.num_attention_layers
    assert len(report.swiglu) == (2 * layers if swiglu else 0)
    assert prepared.state_dict().keys() == model.state_dict().keys()
    assert not any(type(m) is nn.Linear for n, m in prepared.named_modules() if n in report.swapped)

    positions, energy_and_forces = _water_inputs("cuda")
    energy_ref, forces_ref = energy_and_forces(model, positions)
    run = prepared
    if compiled:
        run = torch.compile(lambda inputs: prepared(inputs), fullgraph=True)
    energy, forces = energy_and_forces(run, positions)
    scale = float(forces_ref.abs().max())
    energy_error = abs(float(energy - energy_ref)) / abs(float(energy_ref))
    force_error = float((forces - forces_ref).abs().max())
    detail = f"|dE|/|E|={energy_error:.3g} max|dF|={force_error:.3g} max|F|={scale:.3g}"
    assert energy_error <= ENERGY_RTOL[scheme], detail
    assert force_error <= 1e-4 * scale, detail


@pytest.mark.skipif(CAPABILITY != (9, 0), reason="simulates the sm80 backend on sm90")
def test_fp16x3_mma_backend_matches_fp32(monkeypatch):
    """The sm80/sm120 backend, including SwiGLU output operations, compiled for sm90."""
    from nvalchemi_models._kernels.fastf32.fp16x3 import _backends

    mma = _backends.GemmBackendSpec(
        "fp16x3_mma_sm90_test",
        (9, 0),
        "nvalchemi_models._kernels.fastf32.common.mma_fp16x3",
        "gemm_fp16x3_mma",
        options={"gpu_arch": "sm_90"},
        gated="nvalchemi_models._kernels.fastf32.common.mma_fp16x3_swiglu",
    )
    monkeypatch.setattr(_backends, "BACKENDS", {**_backends.BACKENDS, (9, 0): mma})
    model = _model("cuda")
    prepared, report = apply_matmul_precision(model, "fp16x3")
    layers = model.config.num_gnn_layers * model.config.num_attention_layers
    assert len(report.swiglu) == 2 * layers
    assert {prepared.get_submodule(p).backend_name for p in report.swiglu} == {mma.name}
    positions, energy_and_forces = _water_inputs("cuda")
    energy_ref, forces_ref = energy_and_forces(model, positions)
    energy, forces = energy_and_forces(prepared, positions)
    scale = float(forces_ref.abs().max())
    assert abs(float(energy - energy_ref)) <= ENERGY_RTOL["fp16x3"] * abs(float(energy_ref))
    assert float((forces - forces_ref).abs().max()) <= 1e-4 * scale


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
def test_fp16x3_swiglu_opt_out():
    if CAPABILITY not in SUPPORTED["fp16x3"]:
        pytest.skip(f"fp16x3 unsupported on sm{CAPABILITY[0]}{CAPABILITY[1]}")
    model = _model("cuda")
    _, report = apply_matmul_precision(model, "fp16x3")
    _, plain = apply_matmul_precision(model, "fp16x3", fp16x3_swiglu=False)
    assert report.swiglu and not plain.swiglu
    linears = {f"{path}.{child}" for path in report.swiglu for child in ("w_in", "w_out")}
    assert linears <= set(plain.swapped) and not linears & set(report.swapped)
    assert not linears & set(report.skipped)


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize("fold", [False, True], ids=["canonical", "folded"])
@pytest.mark.parametrize("mode", ["eager", "compiled", "cudagraphs"])
def test_fp16x3_residual_fusion(mode, fold):
    """Residual adds in the GEMM output operations: the same model and results as the opt-out.

    Folded, the combination's output GEMM also adds its residual (in another
    order) and scatters to edge order, and the edge tokens' GEMM writes the
    first token buffer.
    """
    if CAPABILITY not in SUPPORTED["fp16x3"]:
        pytest.skip(f"fp16x3 unsupported on sm{CAPABILITY[0]}{CAPABILITY[1]}")
    # CUDA graphs need static shapes, so capped sizing (exact reads K' and E back).
    model = _model("cuda", "capped" if mode == "cudagraphs" else "exact")
    fused, report = apply_matmul_precision(model, "fp16x3", fold=fold, fp16x3_residual=True)
    plain, plain_report = apply_matmul_precision(model, "fp16x3", fold=fold)
    layers = range(model.config.num_gnn_layers)
    paths = tuple(f"gnn_layers.{i}.trans" for i in layers)
    combinations = tuple(f"folded_combinations.{i}" for i in layers) if fold else ()
    assert report.residual == paths + combinations and not plain_report.residual
    assert all(fused.get_submodule(p).fuse_residuals for p in paths)
    assert not any(plain.get_submodule(p).fuse_residuals for p in paths)
    if fold:
        assert all(
            layer.folded_edge_tokens.output_linear.supports_fused_output
            for layer in fused.gnn_layers
        )
    assert all(fused.get_submodule(p).fused_residual for p in combinations)
    assert not any(plain.get_submodule(p).fused_residual for p in combinations)
    assert fused.state_dict().keys() == plain.state_dict().keys()
    assert report.swapped == plain_report.swapped and report.swiglu == plain_report.swiglu

    positions, energy_and_forces = _water_inputs("cuda")
    expected = energy_and_forces(plain, positions, stress=True)
    run = fused
    if mode != "eager":
        # reduce-overhead with dynamic=True crashes the backward here already
        # without the fusion; CUDA graphs run static shapes (one graph per size).
        graphs = mode == "cudagraphs"
        options = {"mode": "reduce-overhead", "dynamic": False} if graphs else {"dynamic": True}
        run = torch.compile(lambda inputs: fused(inputs), fullgraph=True, **options)
    for _ in range(3 if mode == "cudagraphs" else 1):
        if mode == "cudagraphs":
            torch.compiler.cudagraph_mark_step_begin()
        actual = energy_and_forces(run, positions, stress=True)
    for name, value, reference in zip(("energy", "forces", "stress"), actual, expected):
        scale = float(reference.abs().max())
        error = float((value - reference).abs().max())
        # Eager runs the same FP32 operations (the adds in another kernel).
        exact = mode == "eager" and not fold
        assert error <= (0 if exact else 1e-5) * scale, f"{name}: {error:.3g}"
    # Another system size: dynamic rows (compiled) or a second graph (cudagraphs).
    positions, energy_and_forces = _water_inputs("cuda", side=2, seed=1)
    if mode == "cudagraphs":
        torch.compiler.cudagraph_mark_step_begin()
    energy, forces = energy_and_forces(run, positions)
    energy_ref, forces_ref = energy_and_forces(plain, positions)
    assert abs(float(energy - energy_ref)) <= 1e-5 * abs(float(energy_ref))
    assert float((forces - forces_ref).abs().max()) <= 1e-5 * float(forces_ref.abs().max())


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize(
    ("mode", "backend"),
    [("eager", "device"), ("compiled", "device"), ("cudagraphs", "device"), ("eager", "mma-sm90")],
)
def test_fused_attention_edge_residual(mode, backend, monkeypatch):
    """Fused attention adding the edge residual in its output GEMM: same results as the opt-out.

    ``mma-sm90`` runs the sm80/sm120 split path (shared core, ``mma.sync``
    FP16x3 GEMMs) compiled for sm90.
    """
    _skip_unsupported("fp16x3", ("attention",))
    if backend == "mma-sm90":
        if CAPABILITY != (9, 0):
            pytest.skip("simulates the sm80 backends on sm90")
        from nvalchemi_models._kernels.fastf32.fp16x3 import _backends as gemm_backends
        from nvalchemi_models.models.pet._kernels.attention import _backends as attention_backends

        gemm = gemm_backends.GemmBackendSpec(
            "fp16x3_mma_sm90_test",
            (9, 0),
            "nvalchemi_models._kernels.fastf32.common.mma_fp16x3",
            "gemm_fp16x3_mma",
            options={"gpu_arch": "sm_90"},
            gated="nvalchemi_models._kernels.fastf32.common.mma_fp16x3_swiglu",
        )
        core = replace(
            attention_backends.BACKENDS[(8, 0)],
            name="fused_attention_mma_sm90_test",
            capability=(9, 0),
        )
        monkeypatch.setattr(gemm_backends, "BACKENDS", {**gemm_backends.BACKENDS, (9, 0): gemm})
        monkeypatch.setattr(
            attention_backends, "BACKENDS", {**attention_backends.BACKENDS, (9, 0): core}
        )
    model = _s_widths_model("capped" if mode == "cudagraphs" else "exact")
    fused, report = apply_matmul_precision(
        model, "fp16x3", fused=("attention",), fold=True, fp16x3_residual=True
    )
    plain, _ = apply_matmul_precision(
        model,
        "fp16x3",
        fp16x3_residual=True,
        fused=("attention",),
        fused_options={"attention": {"residual": False}},
        fold=True,
    )
    assert report.residual and report.fused
    assert all(fused.get_submodule(p).adds_edge_residual for p in report.fused)
    assert not any(plain.get_submodule(p).adds_edge_residual for p in report.fused)
    if backend == "mma-sm90":
        attention = fused.get_submodule(report.fused[0])
        assert attention_backends.backend_for(attention.input_linear.weight.device) == core

    positions, energy_and_forces = _water_inputs("cuda")
    expected = energy_and_forces(plain, positions, stress=True)
    run = fused
    if mode != "eager":
        graphs = mode == "cudagraphs"
        options = {"mode": "reduce-overhead", "dynamic": False} if graphs else {"dynamic": True}
        run = torch.compile(lambda inputs: fused(inputs), fullgraph=True, **options)
    for _ in range(3 if mode == "cudagraphs" else 1):
        if mode == "cudagraphs":
            torch.compiler.cudagraph_mark_step_begin()
        actual = energy_and_forces(run, positions, stress=True)
    for name, value, reference in zip(("energy", "forces", "stress"), actual, expected):
        scale = float(reference.abs().max())
        error = float((value - reference).abs().max())
        # Eager: the same FP32 operations on every real row, including the residual adds.
        assert error <= (0 if mode == "eager" else 1e-5) * scale, f"{name}: {error:.3g}"
    # Another system size: dynamic rows (compiled) or a second graph (cudagraphs).
    positions, energy_and_forces = _water_inputs("cuda", side=2, seed=1)
    if mode == "cudagraphs":
        torch.compiler.cudagraph_mark_step_begin()
    energy, forces = energy_and_forces(run, positions)
    energy_ref, forces_ref = energy_and_forces(plain, positions)
    assert abs(float(energy - energy_ref)) <= 1e-5 * abs(float(energy_ref))
    assert float((forces - forces_ref).abs().max()) <= 1e-5 * float(forces_ref.abs().max())


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize("save_qkv", [False, True], ids=["eager-recompute", "eager-save_qkv"])
def test_fused_attention_matches_fp32(save_qkv):
    from nvalchemi_models.models.pet._kernels.attention import attention_unsupported_reason

    reason = attention_unsupported_reason(256, 8)
    if reason is not None:
        pytest.skip(reason)
    torch.manual_seed(0)
    # PET-MAD S widths: the fused kernel supports 8 heads with d_pet 256 or 384.
    config = PETConfig(
        atomic_numbers=(1, 8),
        num_neighbors_adaptive=16,
        d_pet=256,
        d_node=1024,
        d_feedforward=512,
    )
    model = PETModel(config, device="cuda").eval().requires_grad_(False)
    scheme = _scheme_for_fused()
    prepared, report = apply_matmul_precision(
        model, scheme, fused=("attention",), fused_options={"attention": {"save_qkv": save_qkv}}
    )
    assert len(report.fused) == config.num_gnn_layers * config.num_attention_layers
    assert all(prepared.get_submodule(path).gemm == scheme for path in report.fused)
    assert prepared.state_dict().keys() == model.state_dict().keys()
    # Linears inside the fused blocks keep FP32 weights for the fused kernel.
    assert all(not any(name.startswith(p + ".") for p in report.fused) for name in report.swapped)

    positions, energy_and_forces = _water_inputs("cuda")
    energy_ref, forces_ref = energy_and_forces(model, positions)
    energy, forces = energy_and_forces(prepared, positions)
    scale = float(forces_ref.abs().max())
    energy_error = abs(float(energy - energy_ref)) / abs(float(energy_ref))
    force_error = float((forces - forces_ref).abs().max())
    detail = f"|dE|/|E|={energy_error:.3g} max|dF|={force_error:.3g} max|F|={scale:.3g}"
    assert energy_error <= ENERGY_RTOL[scheme], detail
    assert force_error <= 1e-4 * scale, detail


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize(
    ("scheme", "fused", "fold", "core"),
    [
        ("fp16x3", (), False, None),
        ("fp16x3", ("attention",), True, None),
        ("fp16x3", ("attention",), True, "fp16x3"),
        ("fp16x3", ("attention",), True, "bf16x6"),
    ],
    ids=[
        "fp16x3",
        "fp16x3-fold-attention",
        "fp16x3-fold-attention-core16",
        "fp16x3-fold-attention-core6",
    ],
)
def test_stress_matches_fp32(scheme, fused, fold, core):
    """Stress through the fast paths, compiled, against eager FP32.

    Stress comes from the same backward as the forces (a strain derivative),
    so it exercises the custom backward kernels along a different contraction:
    every edge vector times its gradient, summed over the system.
    """
    _skip_unsupported(scheme, fused, core)
    model = _s_widths_model()
    prepared = _prepare(model, scheme, fused, fold, core)
    run = torch.compile(lambda inputs: prepared(inputs), fullgraph=True)

    positions, energy_and_forces = _water_inputs("cuda")
    energy_ref, forces_ref, stress_ref = energy_and_forces(model, positions, stress=True)
    # Forces alone match the forces of the stress call.
    _, forces_only = energy_and_forces(model, positions)
    torch.testing.assert_close(forces_only, forces_ref, rtol=0, atol=1e-6)

    energy, forces, stress = energy_and_forces(run, positions, stress=True)
    scale = float(stress_ref.abs().max())
    stress_error = float((stress - stress_ref).abs().max())
    force_error = float((forces - forces_ref).abs().max())
    detail = f"max|dS|={stress_error:.3g} max|S|={scale:.3g} max|dF|={force_error:.3g}"
    assert scale > 0, detail
    torch.testing.assert_close(stress, stress.mT, rtol=0, atol=1e-6 * scale)
    assert stress_error <= 1e-4 * scale, detail
    assert force_error <= 1e-4 * float(forces_ref.abs().max()), detail


def _s_widths_model(adaptive_sizing: str = "exact") -> PETModel:
    """Random model at PET-MAD S widths, which every fused kernel supports."""
    torch.manual_seed(0)
    config = PETConfig(
        atomic_numbers=(1, 8), num_neighbors_adaptive=16, d_pet=256, d_node=1024, d_feedforward=512
    )
    model = PETModel(config, adaptive_sizing=adaptive_sizing, device="cuda")
    return model.eval().requires_grad_(False)


def _skip_unsupported(scheme: str, fused: tuple[str, ...], core: str | None = None) -> None:
    if CAPABILITY not in SUPPORTED[scheme]:
        pytest.skip(f"{scheme} unsupported on sm{CAPABILITY[0]}{CAPABILITY[1]}")
    from nvalchemi_models.models.pet._kernels.attention import attention_unsupported_reason

    reasons = {"attention": attention_unsupported_reason(256, 8)}
    for block in fused:
        if reasons[block] is not None:
            pytest.skip(reasons[block])
    if core is not None:
        from nvalchemi_models.models.pet._kernels.attention import core_math_unsupported_reason

        reason = core_math_unsupported_reason(core)
        if reason is not None:
            pytest.skip(reason)


# (scheme, fused blocks, fold, attention core math or None for the default)
FAST_PATHS = [
    ("fp16x3", (), False, None),
    ("fp16x3", ("attention",), True, None),
    ("fp16x3", ("attention",), True, "bf16x6"),
]
FAST_PATH_IDS = [
    "fp16x3",
    "fp16x3-fold-attention",
    "fp16x3-fold-attention-core6",
]


def _prepare(model, scheme, fused, fold, core=None):
    options = {}
    if core is not None:
        options["attention"] = {"core": core}
    prepared, _ = apply_matmul_precision(
        model, scheme, fused=fused, fused_options=options, fold=fold
    )
    return prepared


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize("compile_derivatives", [False, True], ids=["predictor", "compiled"])
@pytest.mark.parametrize(("scheme", "fused", "fold", "core"), FAST_PATHS, ids=FAST_PATH_IDS)
def test_predictor_runs_fast_paths(scheme, fused, fold, core, compile_derivatives):
    """nvalchemi_models predictors deep-copy and trace the model; packed layers survive both."""
    from nvalchemi_models.potentials import PotentialRequest

    _skip_unsupported(scheme, fused, core)
    model = _s_widths_model()
    prepared = _prepare(model, scheme, fused, fold, core)
    _, energy_and_forces = _water_inputs("cuda")
    batch = energy_and_forces.predictor_batch
    request = PotentialRequest(("energy", "forces", "stress"))
    options = {"compile_derivatives": compile_derivatives, "size_adaptive_limits": False}
    expected = model.make_predictor(batch, request, **options)(batch)
    actual = prepared.make_predictor(batch, request, **options)(batch)
    for name in ("forces", "stress"):
        scale = float(expected[name].abs().max())
        error = float((actual[name] - expected[name]).abs().max())
        assert error <= 1e-4 * scale, f"{name}: max|d|={error:.3g} max={scale:.3g}"
    energy_error = float((actual["energy"] - expected["energy"]).abs().max())
    assert energy_error <= 2e-5 * float(expected["energy"].abs().max())


def test_optimized_execution_raises_without_kernels():
    from nvalchemi_models.execution import prepare_execution

    model = PETModel(PETConfig(atomic_numbers=(1, 8)), device="cpu")
    with pytest.raises(ValueError, match="PET optimized requires .*a CUDA model, got cpu"):
        prepare_execution(model, mode="optimized")


def _with_limit(model: PETModel, max_adaptive_neighbors: int) -> PETModel:
    construction = model.export_construction().model_copy(
        update={"max_adaptive_neighbors": max_adaptive_neighbors}
    )
    sized = PETModel.from_construction(construction, device=model.device)
    sized.load_state_dict(model.state_dict())
    return sized.eval().requires_grad_(False)


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
def test_optimized_execution_checks_model_and_attention_slots():
    from nvalchemi_models.execution import prepare_execution
    from nvalchemi_models.models.pet._kernels.attention._ops import MAX_SLOTS

    _skip_unsupported("fp16x3", ("attention",))
    # The attention-slot limit applies to capped sizing's fixed K'.
    model = _s_widths_model("capped")
    prepare_execution(_with_limit(model, MAX_SLOTS - 1), mode="optimized")
    with pytest.raises(ValueError, match=f"exceeds the {MAX_SLOTS - 1} fused attention"):
        prepare_execution(_with_limit(model, MAX_SLOTS), mode="optimized")
    narrow = PETModel(PETConfig(atomic_numbers=(1, 8), num_neighbors_adaptive=16), device="cuda")
    with pytest.raises(ValueError, match="fused PET attention supports d_model"):
        prepare_execution(narrow, mode="optimized")


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
def test_optimized_execution_installs_fast_path():
    from nvalchemi_models._kernels.fastf32.fp16x3 import FP16x3Linear
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import FP16x3GatedFeedForward
    from nvalchemi_models.execution import prepare_execution
    from nvalchemi_models.models.pet._kernels.attention import FusedPETAttention
    from nvalchemi_models.models.pet._layers import PETAttention, PETFeedForward

    _skip_unsupported("fp16x3", ("attention",))
    source = _s_widths_model()
    model = PETModel.from_construction(
        source.export_construction(), device="cuda", validate_inputs=True
    )
    model.load_state_dict(source.state_dict())
    model.train().requires_grad_(True)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    execution = prepare_execution(model, mode="optimized")

    report = execution.report
    assert execution.spec == model.spec
    assert report.state == "specialized"
    assert report.derivatives.input_adjoints and not report.derivatives.parameter_gradients
    assert report.selected_implementations == ("pet.fastf32",)
    policy = execution._report.numerical_policy
    assert "FP16x3" in policy and "fused attention" in policy
    assert any("neighbor slots" in restriction for restriction in execution._report.restrictions)
    # The canonical model is untouched.
    assert model.training and all(parameter.requires_grad for parameter in model.parameters())
    assert model.state_dict().keys() == before.keys()
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
    owned = execution._call_model.model
    assert owned.validate_inputs
    kinds = {type(module) for module in owned.modules()}
    assert {FusedPETAttention, FP16x3Linear, FP16x3GatedFeedForward} <= kinds
    assert not kinds & {PETAttention, PETFeedForward}
    for module in owned.modules():
        if isinstance(module, FusedPETAttention):
            assert (module.gemm, module.core) == ("fp16x3", "fp32")
            assert module.save_qkv and module.adds_edge_residual
    assert owned.folded_combinations is not None
    assert all(layer.trans.fuse_residuals for layer in owned.gnn_layers)
    assert all(combination.fused_residual for combination in owned.folded_combinations)

    positions, energy_and_forces = _water_inputs("cuda")
    reference, _ = apply_matmul_precision(
        model, "fp16x3", fold=True, fused=("attention",), fp16x3_residual=True
    )
    expected = energy_and_forces(reference, positions)
    torch.testing.assert_close(energy_and_forces(execution, positions), expected)
    execution.validate_state()


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize("compile_derivatives", [False, True], ids=["predictor", "compiled"])
def test_optimized_execution_predictor_matches_canonical(compile_derivatives):
    """The runtime route: the owner survives the predictor's deep copy and compilation."""
    from nvalchemi_models.execution import prepare_execution
    from nvalchemi_models.potentials import PotentialRequest
    from nvalchemi_models.runners import make_predictor

    _skip_unsupported("fp16x3", ("attention",))
    model = _s_widths_model()
    _, energy_and_forces = _water_inputs("cuda")
    batch = energy_and_forces.predictor_batch
    request = PotentialRequest(("energy", "forces", "stress", "neighbor_overflow"))
    expected = make_predictor(model, batch, request)(batch)
    execution = prepare_execution(model, mode="optimized")
    options = {"compile_derivatives": compile_derivatives}
    predictor = make_predictor(execution, batch, request, **options)
    actual = predictor(batch)
    predictor.validate_state()
    # A second predictor from the same execution, built after the first ran.
    again = make_predictor(execution, batch, request, **options)(batch)

    assert actual.keys() == expected.keys()
    assert actual["neighbor_overflow"].tolist() == expected["neighbor_overflow"].tolist() == [False]
    for name in ("energy", "forces", "stress"):
        # Equal up to the order of atomic adds in the backward.
        scale = float(actual[name].abs().max())
        torch.testing.assert_close(again[name], actual[name], rtol=0.0, atol=1e-5 * scale)
    for name in ("forces", "stress"):
        scale = float(expected[name].abs().max())
        error = float((actual[name] - expected[name]).abs().max())
        assert error <= 1e-4 * scale, f"{name}: max|d|={error:.3g} max={scale:.3g}"
    energy_error = float((actual["energy"] - expected["energy"]).abs().max())
    assert energy_error <= 2e-5 * float(expected["energy"].abs().max())
    if not compile_derivatives:
        _, second_system = _water_inputs("cuda", side=2, seed=1)
        second_batch = second_system.predictor_batch
        actual_second = make_predictor(execution, second_batch, request)(second_batch)
        expected_second = make_predictor(model, second_batch, request)(second_batch)
        for name in ("energy", "forces", "stress"):
            scale = float(expected_second[name].abs().max())
            torch.testing.assert_close(
                actual_second[name], expected_second[name], rtol=0.0, atol=1e-4 * scale
            )
        assert actual_second["neighbor_overflow"].tolist() == [False]

    with (
        torch.autocast("cuda"),
        pytest.raises(RuntimeError, match="CUDA autocast is unsupported for FastF32"),
    ):
        predictor(batch)


def test_frozen_copies_keep_validate_inputs():
    from nvalchemi_models.models.pet._folding import apply_inference_folding

    model = PETModel.from_construction(
        PETModel(PETConfig(atomic_numbers=(1, 8)), device="cpu").export_construction(),
        device="cpu",
        validate_inputs=True,
    )
    assert apply_matmul_precision(model, "fp32")[0].validate_inputs
    assert apply_inference_folding(model).validate_inputs


def _guarded_modules(model) -> dict[str, torch.nn.Module]:
    """First packed module of each adapter type, by name."""
    from nvalchemi_models._kernels.fastf32.fp16x3.gated_feed_forward import FP16x3GatedFeedForward
    from nvalchemi_models._kernels.fastf32.fp16x3.linear import FP16x3Linear
    from nvalchemi_models.models.pet._kernels.attention import FusedPETAttention

    found = {}
    kinds = (FP16x3Linear, FP16x3GatedFeedForward, FusedPETAttention)
    for name, module in model.named_modules():
        for kind in kinds:
            if isinstance(module, kind):
                found.setdefault(kind.__name__, name)
    return found


@pytest.mark.skipif(not CUDA, reason="requires CUDA")
@pytest.mark.parametrize(("scheme", "fused", "fold", "core"), FAST_PATHS, ids=FAST_PATH_IDS)
def test_deepcopy_of_packed_model(scheme, fused, fold, core):
    """A deep copy runs on its own state, keeps guarding, and stale sources are not copied."""
    import copy
    import gc

    _skip_unsupported(scheme, fused, core)
    prepared = _prepare(_s_widths_model(), scheme, fused, fold, core)
    positions, energy_and_forces = _water_inputs("cuda")
    energy, forces = energy_and_forces(prepared, positions)

    def deepcopy(model):
        # As nvalchemi_models predictors copy: the immutable model declarations
        # (spec, derivative and transform support) are shared, not copied.
        shared = (model.spec, model.canonical_derivatives, model.canonical_transforms)
        return copy.deepcopy(model, {id(value): value for value in shared})

    clone = deepcopy(prepared)
    clone_energy, clone_forces = energy_and_forces(clone, positions)
    torch.testing.assert_close(clone_energy, energy, rtol=0, atol=0)
    torch.testing.assert_close(clone_forces, forces, rtol=0, atol=0)
    # Freeing the copy leaves the original's per-instance state (plans) intact.
    del clone
    gc.collect()
    torch.testing.assert_close(energy_and_forces(prepared, positions)[1], forces, rtol=0, atol=0)

    names = _guarded_modules(prepared)
    assert names, "no packed modules"
    stale = "changed after|modified after"
    for name in names.values():
        clone = deepcopy(prepared)
        with torch.no_grad():
            next(clone.get_submodule(name).parameters()).add_(0.0)
        with pytest.raises(RuntimeError, match=stale):
            energy_and_forces(clone, positions)
    # Last: make the original stale; copying it then refuses.
    with torch.no_grad():
        next(prepared.get_submodule(next(iter(names.values()))).parameters()).add_(0.0)
    with pytest.raises(RuntimeError, match=stale):
        deepcopy(prepared)
