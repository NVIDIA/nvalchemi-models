# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the fused PET attention block (``nvalchemi_models.models.pet._kernels.attention``).

GPU tests run on every device with a registered backend
(``nvalchemi_models.models.pet._kernels.attention._backends``); modes whose kernels or dense GEMM
the backend lacks are skipped with the reason. Layouts come from the
repository's neighbor code on a small periodic water box.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import replace

import pytest
import torch
from torch import nn

from nvalchemi_models._kernels.fastf32.fp16x3 import fp16x3_unsupported_reason
from nvalchemi_models.models.pet._kernels.attention import (
    FusedPETAttention,
    _backends,
    apply_fused_attention,
    attention_unsupported_reason,
    core_math_unsupported_reason,
)
from nvalchemi_models.models.pet._layers import PETAttention
from nvalchemi_models.models.pet._neighbors import (
    _AttentionLayout,
    pack_neighbor_data,
    prepare_neighbor_data,
    select_adaptive_neighbors_capped,
)

CUDA = torch.cuda.is_available()
UNSUPPORTED = attention_unsupported_reason(384, 8) if CUDA else "fused attention needs CUDA"
requires_backend = pytest.mark.skipif(UNSUPPORTED is not None, reason=str(UNSUPPORTED))


def _require(options: dict) -> None:
    """Skip unless this device's backend and dense GEMM support ``options``."""
    if options.get("gemm") in (None, "fp16x3"):
        reason = fp16x3_unsupported_reason()
        if reason is not None:
            pytest.skip(reason)
    if options.get("gemm") == "bf16x6" and torch.cuda.get_device_capability() not in (
        (8, 0),
        (9, 0),
    ):
        pytest.skip("BF16x6 projection GEMMs need sm80 or sm90")
    if options.get("core") is not None:
        reason = core_math_unsupported_reason(options["core"])
        if reason is not None:
            pytest.skip(reason)


TOLERANCE = 2e-5  # relative L2 error against the canonical FP32 path


# --------
# Fixtures
# --------
def _water_box(side: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Jittered cubic water box at about 1 g/cm^3 (positions, oxygen flags, cell)."""
    generator = torch.Generator().manual_seed(seed)
    spacing = 3.104
    molecule = torch.tensor([[0.0, 0.0, 0.119], [0.0, 0.757, -0.477], [0.0, -0.757, -0.477]])
    positions = []
    for index in itertools.product(range(side), repeat=3):
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator))
        center = (torch.tensor(index) + 0.5) * spacing + 0.1 * torch.randn(3, generator=generator)
        positions.append(molecule @ rotation.T + center)
    length = side * spacing
    positions = torch.cat(positions) % length
    oxygen = torch.tensor([1, 0, 0] * side**3, dtype=torch.int32)
    return positions, oxygen, torch.eye(3) * length


def _neighbor_matrix(positions: torch.Tensor, cell: torch.Tensor, cutoff: float):
    """Full padded neighbor matrix by brute force over the 27 nearest images."""
    num_atoms = positions.shape[0]
    shifts = torch.tensor(list(itertools.product(range(-1, 2), repeat=3)), dtype=cell.dtype)
    shifts = shifts.to(positions.device) @ cell
    vectors = positions[None, :, None] + shifts[None, None] - positions[:, None, None]
    distances = vectors.norm(dim=-1)
    inside = ((distances < cutoff) & (distances > 0)).flatten(1)
    counts = inside.sum(1)
    width = int(counts.max())
    order = torch.argsort((~inside).to(torch.int8), dim=1, stable=True)[:, :width]
    valid = torch.arange(width, device=positions.device)[None] < counts[:, None]
    vectors = vectors.flatten(1, 2).gather(1, order[..., None].expand(-1, -1, 3))
    vectors = torch.where(valid[..., None], vectors, 0.0)
    neighbors = torch.where(valid, order // shifts.shape[0], num_atoms).to(torch.int32)
    return neighbors, counts.to(torch.int32), vectors


def _layout(
    capacity: int,
    *,
    side: int = 4,
    target: float = 48.0,
    few=((0, 0), (1, 1), (5, 2)),
    slack: int = 37,
) -> tuple[_AttentionLayout, torch.Tensor]:
    """Real token layout: adaptive neighbors on a water box, a few atoms cut to ``few``."""
    positions, oxygen, cell = (t.cuda() for t in _water_box(side))
    cutoff = 7.0
    neighbors, counts, vectors = _neighbor_matrix(positions, cell, cutoff)
    selected = select_adaptive_neighbors_capped(
        neighbors,
        counts,
        vectors,
        None,
        method="solver",
        num_neighbors_adaptive=target,
        max_cutoff=cutoff,
        width=1.0,
        capacity=capacity,
    )
    kept = selected.num_neighbors.clone()
    for atom, count in few:
        kept[atom] = min(count, int(kept[atom]))
    prepared = prepare_neighbor_data(
        oxygen,
        selected.neighbor_matrix,
        kept,
        selected.matrix_vectors,
        selected.matrix_distances,
        cutoff=selected.pair_cutoffs,
        cutoff_width=0.5,
        cutoff_function="bump",
    )
    packed = pack_neighbor_data(prepared, kept, int(kept.sum()) + slack)
    return packed.tokens, kept


def _attention(d_model: int, seed: int = 0) -> PETAttention:
    torch.manual_seed(seed)
    module = PETAttention(d_model, 8, 1.3).cuda().eval().requires_grad_(False)
    with torch.no_grad():
        for parameter in module.parameters():
            if parameter.ndim == 2:
                parameter.normal_(0.0, 0.5 / math.sqrt(d_model))
            else:
                parameter.normal_(0.0, 0.05)
    return module


def _forward_and_grad(module, tokens, layout, weight):
    """Output and the gradients of ``sum(output * weight)`` w.r.t. tokens and attention bias."""
    tokens = tokens.clone().requires_grad_(True)
    # The real attention bias (log of the smooth cutoff) depends on positions.
    bias = layout.attention_bias.clone().requires_grad_(True)
    output = module(tokens, layout._replace(attention_bias=bias), double_backward=False)
    grad, grad_bias = torch.autograd.grad((output * weight).sum(), (tokens, bias))
    return output.detach(), grad, grad_bias


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.double() - expected.double()).norm() / expected.double().norm())


@pytest.fixture(autouse=True)
def _exact_fp32_reference():
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul, cudnn


# Projection precision, core math, and saved versus recomputed QKV.
MODES = {
    "split": {"save_qkv": False},
    "split-saved": {"save_qkv": True, "gemm": None},
    "split-fp32": {"save_qkv": False, "gemm": "fp32"},
    "split-saved-fp32": {"save_qkv": True, "gemm": "fp32"},
    "split-bf16x6": {"save_qkv": False, "gemm": "bf16x6"},
    "split-saved-bf16x6": {"save_qkv": True, "gemm": "bf16x6"},
    # The core defaults to exact FP32; keep the emulated cores covered (FP16x3
    # everywhere, BF16x6 on sm90).
    "split-core16": {"save_qkv": False, "core": "fp16x3"},
    "split-saved-core16": {"save_qkv": True, "core": "fp16x3"},
    "split-core6": {"save_qkv": False, "core": "bf16x6"},
    "split-saved-core6": {"save_qkv": True, "core": "bf16x6"},
}


# --------
# Numerics
# --------
@requires_backend
@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize(
    ("d_model", "capacity"),
    # Vary the slot count to exercise different SM90 FP32 tile configurations.
    [
        pytest.param(256, 15, id="S-16-slots"),
        pytest.param(256, 38, id="S-39-slots"),
        pytest.param(384, 7, id="M-8-slots"),
        pytest.param(384, 23, id="M-24-slots"),
        pytest.param(384, 46, id="M-47-slots"),
        pytest.param(384, 55, id="M-56-slots"),
        pytest.param(384, 63, id="M-64-slots"),
        pytest.param(512, 28, id="L-29-slots"),
        pytest.param(512, 63, id="L-64-slots"),
    ],
)
def test_forward_and_input_gradient_match_canonical(d_model: int, capacity: int, mode: str) -> None:
    _require(MODES[mode])
    layout, kept = _layout(capacity, side=4 if capacity < 63 else 3, target=capacity + 2.0)
    num_atoms, slots = layout.unpack_indices.shape
    assert slots == capacity + 1
    rows = layout.pack_indices.shape[0]
    real_rows = num_atoms + int(kept.sum())
    real = torch.zeros(rows, dtype=torch.bool, device="cuda")
    real[:real_rows] = True
    # The layout covers empty, near-empty and full atoms, and slack rows.
    assert int(kept.min()) == 0 and rows > real_rows
    full = kept == capacity
    if capacity < 63:
        assert bool(full.any())

    module = _attention(d_model)
    fused = FusedPETAttention.from_attention(module, **MODES[mode])
    tokens = torch.randn(rows, d_model, device="cuda")
    # Slack rows are never read downstream, so their cotangent is zero.
    weight = torch.randn(rows, d_model, device="cuda") * real[:, None]
    output, grad, grad_bias = _forward_and_grad(fused, tokens, layout, weight)
    expected, expected_grad, expected_grad_bias = _forward_and_grad(module, tokens, layout, weight)

    assert _relative(output[real], expected[real]) < TOLERANCE
    assert _relative(grad, expected_grad) < TOLERANCE
    # Bias gradient: summed over heads and queries; padded (-inf) slots get zero.
    finite = torch.isfinite(layout.attention_bias)
    assert grad_bias.shape == layout.attention_bias.shape
    assert _relative(grad_bias[finite], expected_grad_bias[finite]) < TOLERANCE
    assert bool((grad_bias[~finite] == 0).all()) and bool(torch.isfinite(grad_bias).all())
    assert bool(torch.isfinite(output).all()) and bool(torch.isfinite(grad).all())
    # Slack rows: zero output and zero gradient.
    assert bool((output[~real] == 0).all()) and bool((grad[~real] == 0).all())

    # Per-atom groups: no neighbors, 1-2 neighbors, and atoms at the K' limit.
    owner = torch.full((rows,), -1, dtype=torch.long, device="cuda")
    slot_rows = layout.unpack_indices.clone()
    slot_rows[:, 1:][layout.unpack_indices[:, 1:] < num_atoms] = -1
    for atom in range(num_atoms):
        owner[slot_rows[atom][slot_rows[atom] >= 0]] = atom
    groups = {"empty": kept == 0, "few": (kept > 0) & (kept <= 2), "full": full}
    for name, atoms in groups.items():
        if not bool(atoms.any()):
            continue
        selected = real & atoms[owner.clamp_min(0)] & (owner >= 0)
        assert _relative(output[selected], expected[selected]) < 5 * TOLERANCE, name
        assert _relative(grad[selected], expected_grad[selected]) < 5 * TOLERANCE, name


@requires_backend
@pytest.mark.parametrize("magnitude", [2.0**-12, 2.0**-4, 8.0], ids=["tiny", "small", "large"])
def test_fp16x3_core_is_scale_invariant(magnitude: float) -> None:
    """FP16 has 5 exponent bits; the core's power-of-two scales must cover any range.

    Rows span ``2^-6 .. 2^6`` on top of a global magnitude, and the FP16x3 core
    must stay as accurate as the device's other core (BF16x6 on sm90, exact FP32
    on sm80), whose operands have FP32's range.
    """
    other = next(
        (core for core in ("bf16x6", "fp32") if core_math_unsupported_reason(core) is None), None
    )
    if other is None:
        pytest.skip("no reference attention core next to fp16x3 on this device")
    options = {"save_qkv": False, "core": other}
    _require(options)
    layout, kept = _layout(46, side=4, target=48.0)
    rows = layout.pack_indices.shape[0]
    real_rows = layout.unpack_indices.shape[0] + int(kept.sum())
    real = torch.zeros(rows, dtype=torch.bool, device="cuda")
    real[:real_rows] = True
    module = _attention(384, seed=2)
    generator = torch.Generator(device="cuda").manual_seed(3)
    row_scale = torch.exp2(
        torch.randint(-6, 7, (rows, 1), device="cuda", generator=generator).float()
    )
    tokens = torch.randn(rows, 384, device="cuda", generator=generator) * row_scale * magnitude
    weight = torch.randn(rows, 384, device="cuda", generator=generator) * real[:, None]
    expected = _forward_and_grad(module, tokens, layout, weight)
    errors = {}
    for core in (other, "fp16x3"):
        fused = FusedPETAttention.from_attention(module, **{**options, "core": core})
        actual = _forward_and_grad(fused, tokens, layout, weight)
        finite = torch.isfinite(layout.attention_bias)
        errors[core] = (
            _relative(actual[0][real], expected[0][real]),
            _relative(actual[1], expected[1]),
            _relative(actual[2][finite], expected[2][finite]),
        )
        assert all(bool(torch.isfinite(t).all()) for t in actual), core
    for index, name in enumerate(("output", "grad", "grad_bias")):
        bound = max(TOLERANCE, 4 * errors[other][index])
        assert errors["fp16x3"][index] < bound, (name, errors)


@requires_backend
@pytest.mark.parametrize("mode", list(MODES))
def test_compiled_fullgraph_matches_eager(mode: str) -> None:
    _require(MODES[mode])
    layout, kept = _layout(46, side=3)
    module = _attention(384, seed=1)
    fused = FusedPETAttention.from_attention(module, **MODES[mode])
    rows = layout.pack_indices.shape[0]
    tokens = torch.randn(rows, 384, device="cuda")
    weight = torch.randn(rows, 384, device="cuda")

    def step(x, bias):
        return fused(x, layout._replace(attention_bias=bias), double_backward=False)

    torch._dynamo.reset()
    compiled = torch.compile(step, fullgraph=True)
    x_eager = tokens.clone().requires_grad_(True)
    x_compiled = tokens.clone().requires_grad_(True)
    b_eager = layout.attention_bias.clone().requires_grad_(True)
    b_compiled = layout.attention_bias.clone().requires_grad_(True)
    eager = step(x_eager, b_eager)
    result = compiled(x_compiled, b_compiled)
    (eager * weight).sum().backward()
    (result * weight).sum().backward()
    torch.testing.assert_close(result, eager, rtol=0, atol=0)
    torch.testing.assert_close(x_compiled.grad, x_eager.grad, rtol=0, atol=0)
    torch.testing.assert_close(b_compiled.grad, b_eager.grad, rtol=0, atol=0)


# -------------
# Edge residual
# -------------
RESIDUAL_MODES = MODES


def _use_mma_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register the sm80/sm120 split path (shared core, ``mma.sync`` FP16x3) for sm90."""
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("simulates the sm80 backends on sm90")
    from nvalchemi_models._kernels.fastf32.fp16x3 import _backends as gemm_backends

    gemm = gemm_backends.GemmBackendSpec(
        "fp16x3_mma_sm90_test",
        (9, 0),
        "nvalchemi_models._kernels.fastf32.common.mma_fp16x3",
        "gemm_fp16x3_mma",
        options={"gpu_arch": "sm_90"},
    )
    core = replace(
        _backends.BACKENDS[(8, 0)], name="fused_attention_mma_sm90_test", capability=(9, 0)
    )
    monkeypatch.setattr(gemm_backends, "BACKENDS", {**gemm_backends.BACKENDS, (9, 0): gemm})
    monkeypatch.setattr(_backends, "BACKENDS", {**_backends.BACKENDS, (9, 0): core})


def _residual_parts_and_grads(fused, tokens, residual, layout, weight, *, split: bool):
    """``(center, edge rows)`` and the gradients of ``sum(cat(...) * weight)``."""
    atoms = layout.unpack_indices.shape[0]
    x = tokens.clone().requires_grad_(True)
    r = residual.clone().requires_grad_(True)
    bias = layout.attention_bias.clone().requires_grad_(True)
    layout = layout._replace(attention_bias=bias)
    if split:
        center, edges = fused.forward_residual(x, layout, r, double_backward=False)
    else:
        output = fused(x, layout, double_backward=False)
        center, edges = output[:atoms], r + output[atoms:]
    output = torch.cat((center, edges))
    grads = torch.autograd.grad((output * weight).sum(), (x, r, bias))
    return (output.detach(), *grads)


@requires_backend
@pytest.mark.parametrize("backend", ["device", "mma-sm90"])
@pytest.mark.parametrize("mode", list(RESIDUAL_MODES))
def test_edge_residual_matches_output_plus_residual(
    mode: str, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``forward_residual`` is the output split at ``N`` plus the residual, bit for bit.

    The FP16x3 fused path stores ``residual + b_out`` in slack rows. The
    FP32 and BF16x6 paths add the residual separately and store it there.
    """
    if backend == "mma-sm90":
        _use_mma_backends(monkeypatch)
    _require(RESIDUAL_MODES[mode])
    layout, kept = _layout(46, side=4, target=48.0)
    atoms = layout.unpack_indices.shape[0]
    rows = layout.pack_indices.shape[0]
    real = torch.zeros(rows, dtype=torch.bool, device="cuda")
    real[: atoms + int(kept.sum())] = True
    assert rows > int(real.sum())
    module = _attention(384, seed=4)
    fused = FusedPETAttention.from_attention(module, **RESIDUAL_MODES[mode])
    assert fused.adds_edge_residual == (fused.gemm == "fp16x3")
    if backend == "mma-sm90":
        assert _backends.backend_for(fused.input_linear.weight.device).name == (
            "fused_attention_mma_sm90_test"
        )
    tokens = torch.randn(rows, 384, device="cuda")
    residual = torch.randn(rows - atoms, 384, device="cuda")
    weight = torch.randn(rows, 384, device="cuda")
    actual = _residual_parts_and_grads(fused, tokens, residual, layout, weight, split=True)
    expected = _residual_parts_and_grads(fused, tokens, residual, layout, weight, split=False)
    torch.testing.assert_close(actual[0][real], expected[0][real], rtol=0, atol=0)
    if fused.adds_edge_residual:
        slack = actual[0][~real] - torch.cat((torch.zeros_like(tokens[:atoms]), residual))[~real]
        bias_out = fused.output_linear.bias.expand_as(slack)
        torch.testing.assert_close(slack, bias_out, rtol=0, atol=2e-6 * float(residual.abs().max()))
    else:
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    for name, value, reference in zip(("tokens", "residual", "bias"), actual[1:], expected[1:]):
        torch.testing.assert_close(value, reference, rtol=0, atol=0, msg=name)
    torch.testing.assert_close(actual[2], weight[atoms:], rtol=0, atol=0)
    # The canonical block, on real rows (it has no slack rows: their cotangent must be zero).
    weight = weight * real[:, None]
    actual = _residual_parts_and_grads(fused, tokens, residual, layout, weight, split=True)
    reference = _residual_parts_and_grads(module, tokens, residual, layout, weight, split=False)
    assert _relative(actual[0][real], reference[0][real]) < TOLERANCE
    assert _relative(actual[1], reference[1]) < TOLERANCE


@requires_backend
@pytest.mark.parametrize(
    ("d_model", "capacity"),
    [pytest.param(384, 46, id="M-47-slots"), pytest.param(512, 28, id="L-29-slots")],
)
def test_edge_residual_compiled_matches_eager(d_model: int, capacity: int) -> None:
    """Under ``torch.compile(fullgraph=True, dynamic=True)``: same bits, rows dynamic."""
    options = RESIDUAL_MODES["split-saved"]
    _require(options)
    module = _attention(d_model, seed=5)
    fused = FusedPETAttention.from_attention(module, **options)

    def step(x, r, bias, layout):
        center, edges = fused.forward_residual(
            x, layout._replace(attention_bias=bias), r, double_backward=False
        )
        return torch.cat((center * 2.0, edges))

    torch._dynamo.reset()
    compiled = torch.compile(step, fullgraph=True, dynamic=True)
    for side in (3, 4):
        layout, _ = _layout(capacity, side=side)
        atoms, rows = layout.unpack_indices.shape[0], layout.pack_indices.shape[0]
        tokens = torch.randn(rows, d_model, device="cuda")
        residual = torch.randn(rows - atoms, d_model, device="cuda")
        weight = torch.randn(rows, d_model, device="cuda")
        results = []
        for run in (step, compiled):
            x = tokens.clone().requires_grad_(True)
            r = residual.clone().requires_grad_(True)
            bias = layout.attention_bias.clone().requires_grad_(True)
            output = run(x, r, bias, layout)
            grads = torch.autograd.grad((output * weight).sum(), (x, r, bias))
            results.append((output.detach(), *grads))
        for value, reference in zip(*results):
            torch.testing.assert_close(value, reference, rtol=0, atol=0)


@requires_backend
def test_edge_residual_opt_out() -> None:
    _require({})
    module = _attention(384)
    assert FusedPETAttention.from_attention(module).adds_edge_residual
    assert not FusedPETAttention.from_attention(module, residual=False).adds_edge_residual


@requires_backend
def test_model_swap_keeps_state_dict_keys() -> None:
    _require({})
    holder = torch.nn.ModuleDict({"attention": _attention(256)})
    keys = set(holder.state_dict())
    replaced = apply_fused_attention(holder)
    assert replaced == ["attention"]
    assert type(holder["attention"]) is FusedPETAttention
    assert set(holder.state_dict()) == keys


# ----------
# Rejections
# ----------
def test_unsupported_shapes_report_a_reason() -> None:
    assert "8 heads" in attention_unsupported_reason(384, 4)
    assert "d_model" in attention_unsupported_reason(128, 8)


@pytest.mark.parametrize("d_model", [256, 384, 512], ids=["S", "M", "L"])
def test_supported_shapes_reach_backend_check(
    d_model: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert attention_unsupported_reason(d_model, 8) == "fused PET attention needs CUDA"


@requires_backend
def test_rejects_unregistered_architecture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    reason = attention_unsupported_reason(384, 8, torch.device("cuda"))
    assert "no backend for sm100" in reason and "sm90" in reason
    with pytest.raises(RuntimeError, match="no backend for sm100"):
        FusedPETAttention.from_attention(_attention(384))


def test_empty_registry_has_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    if not CUDA:
        assert "needs CUDA" in _backends.attention_backend_unsupported_reason()
        return
    monkeypatch.setattr(_backends, "BACKENDS", {})
    reason = _backends.attention_backend_unsupported_reason()
    assert reason is not None and "no backend for sm" in reason
    with pytest.raises(RuntimeError, match="no backend"):
        _backends.backend_for()


@pytest.mark.parametrize("capability", list(_backends.BACKENDS))
def test_registered_backends_export_the_contract(capability) -> None:
    backend = _backends.BACKENDS[capability]
    module = _backends.load_backend(backend)
    for name in _backends.REQUIRED:
        assert callable(getattr(module, name)), name
    assert backend.core_maths[0] == "fp32"
    assert backend.default_gemm == "fp16x3"


@pytest.mark.parametrize("capability", list(_backends.BACKENDS))
def test_core_modes_follow_backend_declaration(capability, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _backends.BACKENDS[capability]
    monkeypatch.setattr(_backends, "BACKENDS", {capability: backend})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(_backends.load_backend(backend), "unavailable_reason", lambda: None)
    if backend.opt_in is not None:
        monkeypatch.setenv(backend.opt_in, "1")

    device = torch.device("cuda:0")
    assert core_math_unsupported_reason("fp32", device) is None
    assert core_math_unsupported_reason("fp16x3", device) is None
    bf16x6_reason = core_math_unsupported_reason("bf16x6", device)
    assert (bf16x6_reason is None) == (capability == (9, 0))


@pytest.mark.parametrize("option", ["forward", "backward", "stages", "backward_stages"])
def test_removed_fused_options_are_rejected(option: str) -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        FusedPETAttention.from_attention(torch.nn.Identity(), **{option: "fused"})


@requires_backend
def test_rejections() -> None:
    _require({})
    module = _attention(384)
    with pytest.raises(TypeError):
        FusedPETAttention.from_attention(torch.nn.Linear(4, 4).cuda())
    with pytest.raises(RuntimeError, match="eval mode"):
        FusedPETAttention.from_attention(copy.deepcopy(module).train())
    with pytest.raises(RuntimeError, match="frozen"):
        FusedPETAttention.from_attention(copy.deepcopy(module).requires_grad_(True))
    with pytest.raises(RuntimeError, match="d_model"):
        FusedPETAttention.from_attention(_attention(128))

    with pytest.raises(ValueError, match="gemm"):
        FusedPETAttention.from_attention(module, gemm="tf32x3")
    with pytest.raises(ValueError, match="attention core"):
        FusedPETAttention.from_attention(module, core="tf32x3")
    fused = FusedPETAttention.from_attention(module)
    # Default: the split paths keep qkv for the backward; False recomputes it.
    assert fused.save_qkv
    assert not FusedPETAttention.from_attention(module, save_qkv=False).save_qkv
    layout, _ = _layout(46, side=3)
    rows = layout.pack_indices.shape[0]
    tokens = torch.randn(rows, 384, device="cuda", requires_grad=True)
    with pytest.raises(RuntimeError, match="double_backward"):
        fused(tokens, layout, double_backward=True)
    with pytest.raises(RuntimeError, match="inference-only"):
        fused.train()
    with pytest.raises(RuntimeError, match="cannot be moved"):
        fused.to(torch.float64)
    with pytest.raises(RuntimeError, match="autocast"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fused(tokens, layout, double_backward=False)

    # A second derivative raises: the dX op has no autograd formula.
    output = fused(tokens, layout, double_backward=False)
    with pytest.raises(RuntimeError):
        (grad,) = torch.autograd.grad(output.sum(), tokens, create_graph=True)
        grad.sum().backward()

    # More than 64 attention slots per atom.
    wide = layout._replace(
        unpack_indices=torch.cat(
            (layout.unpack_indices, layout.unpack_indices[:, :1].expand(-1, 20)), dim=1
        ),
        attention_bias=torch.cat(
            (
                layout.attention_bias,
                torch.full_like(layout.attention_bias[..., :1], -math.inf).expand(-1, -1, -1, 20),
            ),
            dim=-1,
        ),
    )
    with pytest.raises(ValueError, match="slots"):
        fused(tokens.detach(), wide, double_backward=False)

    # Source weights mutated after packing.
    with torch.no_grad():
        module.output_linear.weight.add_(1.0)
    with pytest.raises(RuntimeError, match="weight changed after preparation"):
        fused(tokens.detach(), layout, double_backward=False)


def _attention_module():
    # The copy lifecycle needs the registered projections and plan handle only.
    module = FusedPETAttention.__new__(FusedPETAttention)
    nn.Module.__init__(module)
    module.input_linear = nn.Linear(32, 96).eval().requires_grad_(False)
    module.output_linear = nn.Linear(32, 32).eval().requires_grad_(False)
    module._plans = -1
    module.d_model = 32
    module._register_guard_sentinels()
    return module


@pytest.mark.parametrize("replace", [False, True], ids=["mutate", "replace"])
def test_attention_copy_rejects_stale_sources(replace):
    source = _attention_module()
    clone = copy.deepcopy(source)
    weight = clone.input_linear.weight
    if replace:
        clone.input_linear.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
        assert clone.input_linear.weight._version == weight._version
    else:
        weight.add_(0.0)
    with pytest.raises(RuntimeError, match="changed after|replaced after"):
        clone._check_call(torch.empty(2, 32), double_backward=False)
    with pytest.raises(RuntimeError, match="changed after|replaced after"):
        copy.deepcopy(clone)
    copy.deepcopy(source)


def test_attention_copy_retains_shared_plan_ownership(monkeypatch):
    from nvalchemi_models.models.pet._kernels.attention import module

    events = []
    monkeypatch.setattr(module, "retain_dense_plans", lambda plan: events.append(("retain", plan)))
    monkeypatch.setattr(
        module, "release_dense_plans", lambda plan: events.append(("release", plan))
    )
    source = _attention_module()
    source._plans = 7
    clone = copy.deepcopy(source)
    assert clone._plans == source._plans
    assert events == [("retain", 7)]
    del clone
    assert events == [("retain", 7), ("release", 7)]
    del source
    assert events == [("retain", 7), ("release", 7), ("release", 7)]
