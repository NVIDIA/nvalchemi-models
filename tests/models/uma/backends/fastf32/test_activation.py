# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Native full-stack reference composition; fake plans are not GPU qualification."""

from __future__ import annotations

import copy
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.uma import UMAConfig, UMAModel
from nvalchemi_models.nn._o3 import SO3Gate
from nvalchemi_models.nn._so2.layout import DegreeToOrderLayout
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor


def _model(*, validate_inputs=False):
    return UMAModel(
        UMAConfig(element_table_size=10, num_experts=2, random_gamma=False),
        device="cpu",
        validate_inputs=validate_inputs,
    )


def _batch(*, edges="full", delta=0.0):
    z = torch.tensor([1, 1, 8, 6, 8], dtype=torch.int32)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.1, 1.0, 0.3], [3.0, 0.0, 0.0], [3.0, 1.0, 0.2]]
    )
    positions[1, 1] += delta
    pairs = [[i, j] for group in ([0, 1, 2], [3, 4]) for i in group for j in group if i != j]
    if edges == "empty":
        pairs = []
    elif edges == "partial":
        pairs = pairs[:2]
    return dict(
        atomic_numbers=z,
        positions=positions,
        edge_index=torch.tensor(pairs, dtype=torch.int32).reshape(-1, 2).mT.contiguous(),
        batch_idx=torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32),
        batch_ptr=torch.tensor([0, 3, 5], dtype=torch.int32),
        charge=torch.tensor([0, 1], dtype=torch.int32),
        spin=torch.tensor([0, 1], dtype=torch.int32),
        task_index=torch.tensor(0, dtype=torch.int32),
    )


def _unpack(compact, spec, inverse=False):
    output = compact.new_zeros((compact.shape[0], spec.full_rows, spec.full_rows))
    offset = 0
    for degree in range(spec.lmax + 1):
        start, full = degree * degree, 2 * degree + 1
        retained = 2 * min(degree, spec.mmax) + 1
        keep = slice(
            start + degree - min(degree, spec.mmax), start + degree + min(degree, spec.mmax) + 1
        )
        width = full * retained
        if inverse:
            output[:, start : start + full, keep] = compact[:, offset : offset + width].reshape(
                -1, full, retained
            )
        else:
            output[:, keep, start : start + full] = compact[:, offset : offset + width].reshape(
                -1, retained, full
            )
        offset += width
    return output


def _apply_bank(values, bank, schedule):
    if bank.shape[0] == 1:
        return values @ bank[0]
    table = schedule._table
    rows = torch.arange(values.shape[0])[:, None]
    owners = (rows >= table[:, 0]) & (rows < table[:, 0] + table[:, 1])
    ids = owners.to(torch.long) @ table[:, 2].to(torch.long)
    return torch.bmm(values[:, None], bank[ids])[:, 0]


@pytest.fixture
def fake_backend(monkeypatch):
    import nvalchemi_models._kernels.fastf32.linear as shared
    from nvalchemi_models._kernels.fastf32.linear import route_schedule
    from nvalchemi_models.models.uma._backends.fastf32 import activation
    from nvalchemi_models.models.uma._kernels import (
        _registry,
        conv1,
        dispatch,
        dual_radial_w1,
        edge_degree,
        post_reduce,
        radial_wigner,
        wigner_conv1,
    )

    calls = []
    monkeypatch.setattr(dispatch, "supports_radial_element_partials", lambda *_args: False)
    monkeypatch.setattr(
        activation,
        "_activation_options",
        lambda device, spec: dict(
            block_k=32, backward_block_k=32, forward_cta_cap_per_sm=2, backward_cta_cap_per_sm=1
        ),
    )
    monkeypatch.setattr(
        _registry,
        "get_backend",
        lambda device: SimpleNamespace(name="sm80", conv1_route_tile_rows=64),
    )

    def host_schedule(ptr, route_ids, **kwargs):
        # Use the actual shared table math and opaque capability constructor;
        # only the public wrapper's CUDA-device restriction is bypassed.
        kwargs.setdefault("tile_rows", 64)
        table, sentinel = route_schedule._build_route_row_table(ptr, route_ids, **kwargs)
        return route_schedule.PreparedRouteSchedule(
            table, sentinel, token=route_schedule._CONSTRUCTION_TOKEN, **kwargs
        )

    monkeypatch.setattr(route_schedule, "build_route_row_schedule_device", host_schedule)

    class Dense:
        def __init__(self, weight, bias):
            self.weight, self.bias = weight, bias

        def __call__(self, values):
            return values @ self.weight + self.bias

    def dense(weight, *, bias, **kw):
        calls.append("dense-prepare")
        return Dense(weight, bias)

    monkeypatch.setattr(shared, "prepare_dense_linear", dense)

    class Dual:
        def __init__(self, ew, eb, mw, mb):
            self.ew, self.eb, self.mw, self.mb = ew, eb, mw, mb

        def __call__(self, values):
            return values @ self.ew + self.eb, values @ self.mw + self.mb

    def dual(ew, eb, mw, mb, **kw):
        calls.append("dual-prepare")
        return Dual(ew, eb, mw, mb)

    monkeypatch.setattr(dual_radial_w1, "prepare_uma_dual_radial_w1", dual)

    def producer(values, edges, wigner, radial, *, spec):
        calls.append("producer")
        to_m = DegreeToOrderLayout(spec.lmax, spec.mmax).to_m
        rotation = to_m @ _unpack(wigner, spec)
        gathered = torch.cat((values[edges[0]], values[edges[1]]), -1)
        scaled = torch.bmm(rotation, gathered).split(spec.m_row_counts, 1)
        widths = tuple(
            (spec.lmax + 1 - mode) * 2 * spec.sphere_channels for mode in range(spec.mmax + 1)
        )
        scales = radial.split(widths, 1)
        return tuple(
            (part.reshape(edges.shape[1], 1 if mode == 0 else 2, -1) * scale[:, None]).flatten(1)
            for mode, (part, scale) in enumerate(zip(scaled, scales, strict=True))
        )

    monkeypatch.setattr(wigner_conv1, "uma_wigner_conv1", producer)

    class Radial:
        def __init__(self, plan):
            self.plan = plan

        def __call__(self, source, values, edges, wigner, *, source_row_scale=None):
            assert source_row_scale is None  # This CPU fixture models the SM80 policy.
            calls.append("radial-wigner")
            from nvalchemi_models.models.uma._kernels.spec import UMA_S

            return producer(values, edges, wigner, self.plan(source), spec=UMA_S)

    def radial_factory(cls, plan):
        return Radial(plan)

    monkeypatch.setattr(
        radial_wigner.PreparedRadialWigner, "from_grouped_plan", classmethod(radial_factory)
    )

    class First:
        def __init__(self, banks, bias, spec):
            self.banks, self.bias, self.spec = banks, bias, spec
            self.route_count = banks[0].shape[0]

        def run(self, packed, schedule):
            chunks = [_apply_bank(x, w, schedule) for x, w in zip(packed, self.banks, strict=True)]
            first = chunks[0] + self.bias
            gates, first = first.split((self.spec.lmax * 128, (self.spec.lmax + 1) * 128), 1)
            values = torch.cat(
                (
                    first.reshape(-1, self.spec.lmax + 1, 128),
                    *(
                        x.reshape(-1, rows, 128)
                        for x, rows in zip(chunks[1:], self.spec.m_row_counts[1:], strict=True)
                    ),
                ),
                1,
            )
            return SO3Gate(
                lmax=self.spec.lmax, mmax=self.spec.mmax, num_channels=128, m_prime=True
            )(gates, values)

    def first(banks, bias, *, spec, **kw):
        calls.append("conv1-prepare")
        return First(banks, bias, spec)

    monkeypatch.setattr(conv1, "prepare_uma_conv1", first)

    class Second:
        def __init__(self, banks, bias, spec):
            self.banks, self.bias, self.spec = banks, bias, spec

        def run_boundary(
            self, first, a, b, c, inverse, target_ptr, *, edge_tiles, node_tiles, row_scale=None
        ):
            assert row_scale is None  # SM80 publishes no FP16 scaling metadata.
            calls.append("boundary")
            values = first.run((a, b, c), edge_tiles)
            chunks = values.split(self.spec.m_row_counts, 1)
            chunks = [
                _apply_bank(x.flatten(1), w, edge_tiles)
                for x, w in zip(chunks, self.banks, strict=True)
            ]
            chunks[0] = chunks[0] + self.bias
            message = torch.cat(
                tuple(
                    x.reshape(-1, rows, 128)
                    for x, rows in zip(chunks, self.spec.m_row_counts, strict=True)
                ),
                1,
            )
            to_m = DegreeToOrderLayout(self.spec.lmax, self.spec.mmax).to_m
            rotated = torch.bmm(_unpack(inverse, self.spec, True) @ to_m.mT, message)
            targets = torch.searchsorted(target_ptr[1:], torch.arange(message.shape[0]), right=True)
            return rotated.new_zeros((target_ptr.shape[0] - 1, self.spec.full_rows, 128)).index_add(
                0, targets, rotated
            )

    def second(banks, *, bias, spec, **kw):
        calls.append("conv2-prepare")
        return Second(banks, bias, spec)

    monkeypatch.setattr(post_reduce, "prepare_uma_post_reduce_conv2", second)

    def degree(values, radial, inverse, ptr, targets, key):
        calls.append("edge-degree")
        from nvalchemi_models.models.uma._kernels.spec import get_uma_spec

        spec = get_uma_spec(key)
        columns = [degree * degree + degree for degree in range(spec.lmax + 1)]
        rotated = _unpack(inverse, spec, True)[:, :, columns] @ radial.reshape(
            -1, spec.lmax + 1, 128
        )
        return values.index_add(0, targets, rotated / spec.edge_degree_rescale)

    monkeypatch.setattr(edge_degree, "edge_degree_segmented_op", degree)
    return calls


def test_default_checkpoint_import_stays_lazy(tmp_path):
    checkpoint = tmp_path / "native.safetensors"
    _model().save_checkpoint(checkpoint)
    code = """
import sys
from nvalchemi_models.models.uma import UMAModel
model=UMAModel.from_checkpoint(sys.argv[1], device='cpu')
assert any(parameter.requires_grad for parameter in model.parameters())
assert not any(n.startswith('nvalchemi_models._kernels.fastf32') for n in sys.modules)
assert not any(n.startswith('nvalchemi_models.models.uma._backends') for n in sys.modules)
assert not any(n.startswith('cutlass') for n in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, str(checkpoint)], check=True)  # noqa: S603 - trusted test script


@pytest.mark.parametrize("compiled", [False, True])
def test_prepared_readout_handles_strided_scalar_slice(compiled):
    from nvalchemi_models.models.uma._backends.fastf32.runtime import NativeFastF32, _FP32Linear

    layers = tuple(nn.Linear(128, 128).requires_grad_(False) for _ in range(2))
    plans = tuple(_FP32Linear(layer.weight, layer.bias) for layer in layers)
    final = nn.Linear(128, 1).requires_grad_(False)
    runtime = SimpleNamespace(head=plans)
    readout = SimpleNamespace(energy_block=(None, None, None, None, final), dense=True)
    source = torch.randn(5, 9, 128, requires_grad=True)
    assert not source[:, 0].is_contiguous()

    def call(values):
        return NativeFastF32.readout(runtime, readout, values[:, 0], None)

    run = torch.compile(call, backend="eager", fullgraph=True) if compiled else call
    actual = run(source)
    expected = source[:, 0]
    for plan in plans:
        expected = torch.nn.functional.silu(
            torch.nn.functional.linear(expected, plan.weight, plan.bias)
        )
    expected = final(expected).squeeze(-1)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual.sum(), source)[0]
    expected_grad = torch.autograd.grad(expected.sum(), source)[0]
    torch.testing.assert_close(actual_grad, expected_grad)


def test_scalar_projection_applies_bias_in_fp32():
    from nvalchemi_models.models.uma._backends.fastf32.runtime import NativeFastF32

    final = nn.Linear(3, 1).requires_grad_(False)
    with torch.no_grad():
        final.weight.fill_(1.0)
        final.bias.fill_(1.0)
    runtime = SimpleNamespace(head=())
    readout = SimpleNamespace(energy_block=(None, None, None, None, final), dense=True)
    source = torch.tensor([[16_777_216.0, 0.0, 0.0]], requires_grad=True)
    actual = NativeFastF32.readout(runtime, readout, source, None)
    torch.testing.assert_close(actual, final(source).squeeze(-1), rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), source)[0], torch.ones_like(source)
    )


@pytest.fixture
def host_compiler(monkeypatch):
    """Keep shared capture/deepcopy real, replacing only the final compiler."""
    import nvalchemi_models.compilation as compilation
    import nvalchemi_models.runners as runners

    monkeypatch.setattr(runners, "create_compiled_runner", lambda module, **kw: module)
    monkeypatch.setattr(compilation, "create_compiled_runner", lambda graph, **kw: graph)


def _active_runner(predictor):
    """Inspect the private active runner without extending the public API."""
    return getattr(predictor, "_active", predictor)


def _execution(model=None):
    return prepare_execution(
        _model() if model is None else model, mode="optimized", state="specialized"
    )


def _bound(execution, batch=None):
    from nvalchemi_models.execution import _bind_optimized_execution

    return _bind_optimized_execution(
        execution,
        example_batch=_batch() if batch is None else batch,
        request=PotentialRequest(("energy",)),
    )


def _evaluate(execution, batch):
    """Use the shared raw intake before geometry while retaining input graphs."""
    from nvalchemi_models.runners import _core_inputs

    if isinstance(execution, UMAModel):
        canonical = dict(batch)
        for key in ("atomic_numbers", "batch_idx", "batch_ptr", "edge_index", "task_index"):
            canonical[key] = canonical[key].to(torch.int32)
        inputs, _ = coo_geometry(canonical)
    else:
        inputs, _ = _core_inputs(
            execution._call_model,
            execution.spec,
            batch,
            forces=False,
            stress=False,
            diagnostics=False,
            layout="coo",
            geometry_mode="positions",
            detach_geometry=False,
            optimized=True,
        )
    return execution(inputs)


def test_prepared_head_uses_checkpoint_fp32_operands_and_input_adjoint(fake_backend):
    bound = _bound(_execution())
    model, runtime = bound._call_model.model, bound._call_model.runtime
    values = torch.randn(5, 128, requires_grad=True)
    actual = runtime.readout(model.energy_readout, values, torch.tensor(0))
    expected = values
    for plan, index in zip(runtime.head, (0, 2), strict=True):
        layer = model.energy_readout.energy_block[index]
        assert plan.weight.data_ptr() == layer.weight[0].data_ptr()
        assert plan.bias is layer.bias
        expected = torch.nn.functional.silu(
            torch.nn.functional.linear(expected, layer.weight[0], layer.bias)
        )
    final = model.energy_readout.energy_block[4]
    expected = torch.nn.functional.linear(expected, final.weight[0], final.bias).squeeze(-1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), values)[0],
        torch.autograd.grad(expected.sum(), values)[0],
        atol=0,
        rtol=0,
    )
    duplicate = copy.deepcopy(bound)
    duplicate.validate_state()
    copied_owner = duplicate._call_model
    copied_layer = copied_owner.model.energy_readout.energy_block[0]
    assert copied_owner.runtime.head[0].weight.data_ptr() == copied_layer.weight[0].data_ptr()
    assert copied_layer.weight.data_ptr() != model.energy_readout.energy_block[0].weight.data_ptr()
    with torch.no_grad():
        runtime.head[0].weight.add_(0.01)
    with pytest.raises(RuntimeError, match="modified|changed"):
        bound.validate_state()


def test_head_preparation_requires_highest_fp32_matmul_precision(fake_backend, monkeypatch):
    execution = _execution()
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "high")
    with pytest.raises(ValueError, match="highest float32 matmul precision"):
        _bound(execution)


def test_uma_m_keeps_current_high_degree_native_backbone(fake_backend):
    config = UMAConfig(
        element_table_size=10,
        num_experts=2,
        random_gamma=False,
        lmax=4,
        mmax=2,
        num_interactions=10,
        num_radial_basis=128,
    )
    native = UMAModel(config, device="cpu").eval().requires_grad_(False)
    bound = _bound(_execution(native))
    batch = _batch()
    batch["positions"].requires_grad_()
    actual, expected = _evaluate(bound, batch)["energy"], _evaluate(native, batch)["energy"]
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), batch["positions"], retain_graph=True)[0],
        torch.autograd.grad(expected.sum(), batch["positions"])[0],
        atol=4e-5,
        rtol=4e-5,
    )


@pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
def test_cached_element_stem_uses_live_rbf_and_invocation_owned_ids(
    fake_backend, monkeypatch, index_dtype
):
    from nvalchemi_models.models.uma._kernels import dispatch, radial_element_partials

    class ElementPartials:
        def __init__(self, plan, source, target):
            self.plan, self.source, self.target = plan, source, target

        def __call__(self, rbf, source_ids, target_ids, **_bindings):
            return self.plan(torch.cat((rbf, self.source[source_ids], self.target[target_ids]), 1))

    monkeypatch.setattr(dispatch, "supports_radial_element_partials", lambda *_args: True)
    monkeypatch.setattr(radial_element_partials, "PreparedElementPartials", ElementPartials)
    native = _model().eval().requires_grad_(False)
    execution = _execution(native)
    bound = _bound(execution)

    def forbidden(_values):
        pytest.fail("cached element stem must not gather per-edge embedding modules")

    monkeypatch.setattr(bound._call_model.model.backbone.source_embedding, "forward", forbidden)
    monkeypatch.setattr(bound._call_model.model.backbone.target_embedding, "forward", forbidden)
    batch = _batch()
    batch["edge_index"] = batch["edge_index"].to(index_dtype)
    batch["positions"].requires_grad_()
    reference_batch = copy.deepcopy(batch)
    expected = _evaluate(native, reference_batch)["energy"]
    first = _evaluate(bound, batch)["energy"]
    # Shared intake must clone indices before geometry saves any gather indices.
    batch["edge_index"].copy_(batch["edge_index"].flip(1))
    _evaluate(bound, batch)
    batch["atomic_numbers"][0] = 2
    _evaluate(_bound(execution, batch), batch)
    batch["batch_idx"].zero_()
    torch.testing.assert_close(first, expected, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(
        torch.autograd.grad(first.sum(), batch["positions"])[0],
        torch.autograd.grad(expected.sum(), reference_batch["positions"])[0],
        rtol=3e-5,
        atol=3e-5,
    )
    assert all(parameter.grad is None for parameter in bound._call_model.parameters())


def test_unchanged_predictor_metadata_avoids_host_signature_reads(
    fake_backend, host_compiler, monkeypatch
):
    from nvalchemi_models.models.uma._backends.fastf32 import activation

    batch = _batch()
    predictor = make_predictor(_execution(), batch, PotentialRequest(("energy",)))
    expected = predictor(batch)["energy"]

    def forbidden(*_args, **_kw):
        pytest.fail("unchanged routing metadata must not copy a signature to host")

    monkeypatch.setattr(activation, "public_batch_signature", forbidden)
    batch["positions"][1, 1] += 0.02
    result = predictor(batch)
    assert torch.isfinite(result["energy"]).all()
    assert not torch.equal(result["energy"], expected)


def test_empty_native_call_still_evaluates_distance_expansion(fake_backend):
    bound = _bound(_execution())
    basis = bound._call_model.model.backbone.distance_expansion
    calls = []

    def record(_module, inputs):
        calls.append(inputs[0].shape)

    with basis.register_forward_pre_hook(record):
        result = _evaluate(bound, _batch(edges="empty"))
    assert torch.isfinite(result["energy"]).all()
    assert calls == [(0,)]


def test_complete_native_reference_composition_dynamic_edges_and_first_adjoint(fake_backend):
    native = _model().eval().requires_grad_(False)
    bound = _bound(_execution(native))
    for mode in ("full", "partial", "empty", "full"):
        batch = _batch(edges=mode, delta=0.04)
        positions = batch["positions"].requires_grad_()
        actual, expected = _evaluate(bound, batch), _evaluate(native, batch)
        assert actual["energy"].shape == (2, 1)
        assert actual["atomic_energies"].shape == (5,)
        for key in ("energy", "atomic_energies"):
            torch.testing.assert_close(actual[key], expected[key], atol=2e-6, rtol=2e-6)
        if mode != "empty":
            torch.testing.assert_close(
                torch.autograd.grad(actual["energy"].sum(), positions, retain_graph=True)[0],
                torch.autograd.grad(expected["energy"].sum(), positions)[0],
                atol=3e-5,
                rtol=3e-5,
            )
    assert fake_backend.count("conv1-prepare") == 4
    assert fake_backend.count("conv2-prepare") == 4
    assert fake_backend.count("radial-wigner") == 12
    assert fake_backend.count("boundary") == 12
    assert fake_backend.count("edge-degree") == 3
    runtime = bound._call_model.runtime
    assert not any(
        key in vars(runtime) for key in ("edges", "target_ptr", "edge_rows", "node_rows", "wigner")
    )


@pytest.mark.parametrize(
    "charges, expected_ids",
    [
        ([0], [0]),
        ([0, 0], [0, 0]),
        ([0] * 20, [0] * 20),
        ([0, 1], [0, 1]),
        ([0, 1, 0], [0, 1, 0]),
    ],
)
def test_binding_shares_exact_routes_and_preserves_system_schedules(
    fake_backend, monkeypatch, charges, expected_ids
):
    from nvalchemi_models._kernels.fastf32.linear import route_schedule
    from nvalchemi_models.models.uma._backends.fastf32 import runtime as runtime_module
    from nvalchemi_models.models.uma._backends.fastf32.ownership import plan_objects

    systems = len(charges)
    route_count = max(expected_ids) + 1
    batch = _batch()
    batch.update(
        atomic_numbers=torch.tensor([1, 1, 8] * systems, dtype=torch.int32),
        positions=torch.cat([batch["positions"][:3] + 3 * i for i in range(systems)]),
        batch_idx=torch.arange(systems, dtype=torch.int32).repeat_interleave(3),
        batch_ptr=torch.arange(systems + 1, dtype=torch.int32) * 3,
        charge=torch.tensor(charges, dtype=torch.int32),
        spin=torch.zeros(systems, dtype=torch.int32),
        edge_index=torch.tensor(
            [
                [3 * i + source, 3 * i + target]
                for i in range(systems)
                for source, target in ((0, 1), (1, 0))
            ],
            dtype=torch.int32,
        ).mT.contiguous(),
    )
    original_prepare = runtime_module._prepare_routes

    def bounded_prepare(backbone, coefficients, spec):
        # Check before materializing real banks: B20 must never allocate duplicates.
        assert coefficients.shape[0] == route_count
        return original_prepare(backbone, coefficients, spec)

    monkeypatch.setattr(runtime_module, "_prepare_routes", bounded_prepare)
    native = _model().eval().requires_grad_(False)
    bound = _bound(_execution(native), batch)
    owner = bound._call_model
    runtime = owner.runtime
    assert runtime.route_ids.tolist() == expected_ids
    assert len(runtime.signature) == systems
    assert runtime.reference_counts.shape[0] == systems
    assert runtime.reference_charge.tolist() == charges
    assert runtime.reference_spin.shape == (systems,)
    assert all(first.route_count == route_count for first, _ in runtime.pairs)
    registered = {id(value) for value in (*owner.parameters(), *owner.buffers())}
    assert all(
        id(value) in registered
        for _, value in plan_objects(runtime)
        if isinstance(value, torch.Tensor)
    )
    schedules = []
    original_schedule = route_schedule.build_route_row_schedule_device

    def checked_schedule(*args, **kwargs):
        schedule = original_schedule(*args, **kwargs)
        schedules.append(schedule)
        assert schedule.route_count == route_count
        return schedule

    monkeypatch.setattr(route_schedule, "build_route_row_schedule_device", checked_schedule)
    if systems == 20:
        # Binding is the allocation regression; keep this host test inexpensive.
        return
    positions = batch["positions"].requires_grad_()
    actual, expected = _evaluate(bound, batch), _evaluate(native, batch)
    torch.testing.assert_close(actual["energy"], expected["energy"], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        torch.autograd.grad(actual["energy"].sum(), positions, retain_graph=True)[0],
        torch.autograd.grad(expected["energy"].sum(), positions)[0],
        atol=3e-5,
        rtol=3e-5,
    )
    assert len(schedules) == (2 if route_count > 1 else 0)
    if systems == 3:
        duplicate = copy.deepcopy(bound)
        duplicate.validate_state()
        copied_owner = duplicate._call_model
        assert copied_owner.runtime.route_ids.tolist() == [0, 1, 0]
        assert copied_owner.runtime.route_ids.data_ptr() != runtime.route_ids.data_ptr()
        copied_registered = {
            id(value) for value in (*copied_owner.parameters(), *copied_owner.buffers())
        }
        assert all(
            id(value) in copied_registered
            for _, value in plan_objects(copied_owner.runtime)
            if isinstance(value, torch.Tensor)
        )
        torch.testing.assert_close(_evaluate(duplicate, batch)["energy"], actual["energy"])


@pytest.mark.parametrize("change", ["composition", "charge", "spin", "task"])
def test_bound_system_changes_rejected(fake_backend, change):
    bound = _bound(_execution(_model(validate_inputs=True)))
    batch = _batch()
    if change == "composition":
        batch["atomic_numbers"][0] = 2
    else:
        batch[change if change != "task" else "task_index"] += 1
    with pytest.raises(
        (ValueError, RuntimeError, IndexError), match="bound|outside|range|predictor"
    ):
        bound._call_model._validate_optimized_batch(batch)


def test_late_static_failure_restores_modes_flags_and_unpublished_hooks(fake_backend, monkeypatch):
    import nvalchemi_models._kernels.fastf32.linear as shared

    model = _model()
    model.backbone.blocks[0].eval()
    modes = [(module, module.training) for module in model.modules()]
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    values = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    original = shared.prepare_dense_linear

    def fail(*args, **kwargs):
        if fake_backend.count("dense-prepare") == 2:
            raise RuntimeError("late preparation failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(shared, "prepare_dense_linear", fail)
    with pytest.raises(RuntimeError, match="late preparation"):
        _execution(model)
    assert all(module.training == flag for module, flag in modes)
    assert all(parameter.requires_grad == flag for parameter, flag in flags)
    assert model.backbone._fastf32_backend is None
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, values[name], atol=0, rtol=0)


@pytest.mark.parametrize(
    "change",
    [
        "mutate",
        "rebind",
        "mode",
        "trainable",
        "module",
        "source_embedding",
        "target_embedding",
        "pack",
    ],
)
def test_explicit_audit_guards_all_captured_source_weights(fake_backend, change):
    bound = _bound(_execution())
    model = bound._call_model.model
    layer = model.backbone.blocks[0].edge_wise.so2_conv_1.fc_m0
    if change in {"mutate", "source_embedding", "target_embedding", "pack"}:
        if change in {"source_embedding", "target_embedding"}:
            tensor = getattr(model.backbone, change).weight
        elif change == "pack":
            tensor = bound._call_model.runtime.pairs[0][0].banks[0]
        else:
            tensor = layer.weight
        with torch.no_grad():
            tensor.add_(1)
    elif change == "rebind":
        layer.weight = nn.Parameter(layer.weight.clone(), requires_grad=False)
    elif change == "mode":
        layer.train()
    elif change == "trainable":
        layer.weight.requires_grad_(True)
    else:
        model.backbone.blocks[0].edge_wise.act = nn.Identity()
    with pytest.raises(RuntimeError, match="changed|replaced|inference-only|modified"):
        bound.validate_state()


def test_merged_checkpoint_prepares_route_without_live_experts(fake_backend, tmp_path):
    model = _model().eval()
    native = model.merge_mole(
        atomic_numbers=torch.tensor([1, 1, 8], dtype=torch.int32),
        charge=torch.tensor(0),
        spin=torch.tensor(0),
        task_index=torch.tensor(0, dtype=torch.int32),
    )
    batch = _batch()
    # A merged model requires every system to match its exemplar conditioning.
    batch["atomic_numbers"] = torch.tensor([1, 1, 8, 1, 1, 8], dtype=torch.int32)
    batch["positions"] = torch.cat((batch["positions"][:3], batch["positions"][:3] + 3))
    batch["batch_idx"] = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32)
    batch["batch_ptr"] = torch.tensor([0, 3, 6], dtype=torch.int32)
    batch["charge"].zero_()
    batch["spin"].zero_()
    batch["edge_index"] = torch.tensor([[0, 1, 3, 4], [1, 0, 4, 3]], dtype=torch.int32)
    bound = _bound(_execution(native), batch)
    assert bound._call_model.runtime.pairs is not None
    assert bound._call_model.runtime.head is not None
    assert bound._call_model.runtime.route_ids.tolist() == [0, 0]
    assert len(bound._call_model.runtime.signature) == 2
    torch.testing.assert_close(
        _evaluate(bound, batch)["energy"], _evaluate(native, batch)["energy"], atol=2e-6, rtol=2e-6
    )
    checkpoint = tmp_path / "merged.safetensors"
    native.save_checkpoint(checkpoint)
    restored = UMAModel.from_checkpoint(checkpoint, device="cpu")
    assert restored.is_merged
    assert tuple(restored.state_dict()) == tuple(native.state_dict())
    assert restored.backbone._fastf32_backend is None


def test_route_binding_failure_is_unpublished_and_retryable(fake_backend, monkeypatch):
    from nvalchemi_models.models.uma._kernels import post_reduce

    execution = _execution()
    first = _bound(execution)
    expected = _evaluate(first, _batch())["energy"]
    original = post_reduce.prepare_uma_post_reduce_conv2
    counter = 0

    def fail(*args, **kwargs):
        nonlocal counter
        counter += 1
        if counter == 2:
            raise RuntimeError("route bank failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(post_reduce, "prepare_uma_post_reduce_conv2", fail)
    changed = _batch()
    changed["charge"] += 1
    with pytest.raises(RuntimeError, match="route bank"):
        _bound(execution, changed)
    runtime = execution._call_model.runtime
    assert runtime.signature is None and runtime.pairs is None and runtime.head is None
    torch.testing.assert_close(_evaluate(first, _batch())["energy"], expected)
    monkeypatch.setattr(post_reduce, "prepare_uma_post_reduce_conv2", original)
    replacement = _bound(execution, changed)
    assert replacement._call_model.runtime.signature != first._call_model.runtime.signature
    assert torch.isfinite(_evaluate(replacement, changed)["energy"]).all()


@pytest.mark.parametrize("compile_derivatives", [False, True])
@pytest.mark.parametrize("stress", [False, True])
def test_predictor_binds_example_before_derivative_tracing(
    fake_backend, host_compiler, monkeypatch, compile_derivatives, stress
):
    from torch._dynamo.backends.registry import lookup_backend

    import nvalchemi_models.runners as runners
    from nvalchemi_models._runtime.compile import _RNGPreservingBackend

    def eager_compiler(module, *, preserve_setup_rng=False, **kwargs):
        backend = lookup_backend("eager")
        if preserve_setup_rng:
            backend = _RNGPreservingBackend(backend)
        return torch.compile(module, backend=backend, dynamic=True, **kwargs)

    monkeypatch.setattr(runners, "create_compiled_runner", eager_compiler)
    model = _model().eval()
    model.energy_head.scale.fill_(1.342)
    example = _batch()
    example["cell"] = torch.eye(3)[None].repeat(2, 1, 1) * 12
    example["edge_shifts"] = torch.zeros((example["edge_index"].shape[1], 3), dtype=torch.int32)
    outputs = ("energy", "forces", "stress") if stress else ("energy", "forces")
    predictor = make_predictor(
        _execution(model),
        example,
        PotentialRequest(outputs),
        compile_derivatives=compile_derivatives,
    )
    active = _active_runner(predictor)
    assert active._model.runtime.signature is not None
    assert active._derivative_scale is not None
    assert active._position_cell_stress
    changed = _batch(edges="partial", delta=0.02)
    changed["cell"] = example["cell"]
    changed["edge_shifts"] = torch.zeros((changed["edge_index"].shape[1], 3), dtype=torch.int32)
    result = predictor(changed)
    reference = make_predictor(
        model, example, PotentialRequest(outputs), compile_derivatives=compile_derivatives
    )(changed)
    for name in outputs:
        assert torch.isfinite(result[name]).all()
        assert not result[name].requires_grad
        torch.testing.assert_close(result[name], reference[name], atol=3e-5, rtol=3e-5)
    with torch.no_grad():
        model.backbone.blocks[0].edge_wise.so2_conv_1.fc_m0.weight.add_(0.1)
    for name, value in predictor(changed).items():
        torch.testing.assert_close(value, result[name], atol=0, rtol=0)
    with torch.no_grad():
        _active_runner(predictor)._model.model.backbone.blocks[
            0
        ].edge_wise.so2_conv_1.fc_m0.weight.add_(0.1)
    with pytest.raises(RuntimeError, match="changed|modified"):
        predictor.validate_state()


def test_make_fx_full_native_reference_composition_has_live_geometry(fake_backend):
    from torch.fx.experimental.proxy_tensor import make_fx

    bound = _bound(_execution())
    batch = _batch()

    def energy(positions, neighbors):
        return _evaluate(bound, dict(batch, positions=positions, edge_index=neighbors))["energy"]

    graph = make_fx(energy)(batch["positions"], batch["edge_index"])
    changed = _batch(delta=0.17)
    changed["edge_index"][:, 0] = changed["edge_index"][:, 1]
    actual = graph(changed["positions"], changed["edge_index"])
    torch.testing.assert_close(actual, _evaluate(bound, changed)["energy"])
    assert not torch.equal(actual, _evaluate(bound, batch)["energy"])


def test_unbound_execution_rejected_in_favor_of_guarded_predictor(fake_backend):
    with pytest.raises(RuntimeError, match="binding|make_predictor"):
        _execution()(coo_geometry(_batch())[0])


def test_cross_graph_edges_are_rejected(fake_backend):
    batch = _batch()
    batch["edge_index"][:, 0] = torch.tensor([0, 4], dtype=torch.int32)
    with pytest.raises((ValueError, RuntimeError), match="cross.system|same system"):
        _evaluate(_bound(_execution(), batch), batch)


@pytest.mark.parametrize("geometry_mode", ("positions", "independent_edges"))
def test_predictor_input_validation_rejects_cross_system_edges(
    fake_backend, monkeypatch, geometry_mode
):
    import nvalchemi_models.runners as runners

    monkeypatch.setattr(
        runners,
        "create_compiled_runner",
        lambda module, **kwargs: torch.compile(module, backend="eager", fullgraph=True),
    )
    batch = _batch()
    if geometry_mode == "independent_edges":
        batch, _ = coo_geometry(batch)
    predictor = make_predictor(
        _execution(_model(validate_inputs=True).eval()), batch, PotentialRequest(("energy",))
    )
    expected = predictor(batch)["energy"]
    invalid = dict(batch, edge_index=batch["edge_index"].clone())
    invalid["edge_index"][1, 0] = 4

    with pytest.raises(ValueError, match="edge endpoints must belong to the same system"):
        predictor(invalid)

    torch.testing.assert_close(predictor(batch)["energy"], expected, atol=0, rtol=0)


@pytest.mark.parametrize("capability", [(8, 0), (9, 0)])
def test_exact_architecture_schedule(monkeypatch, capability):
    from nvalchemi_models.models.uma._backends.fastf32.activation import _activation_options
    from nvalchemi_models.models.uma._kernels.spec import UMA_S

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    assert _activation_options(torch.device("cuda:0"), UMA_S)["block_k"] == (
        32 if capability == (8, 0) else 64
    )


def test_cpu_fast_activation_rejected():
    with pytest.raises(ValueError, match="CUDA"):
        _execution()


def test_post_bind_conditioning_does_not_read_values_on_host(fake_backend, monkeypatch):
    from nvalchemi_models.models.uma import _conditioning

    batch = _batch()
    bound = _bound(_execution(), batch)
    bound._call_model._validate_optimized_batch(batch)

    def forbidden(*args, **kwargs):
        pytest.fail("post-bind host value read")

    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "__bool__", forbidden)
    monkeypatch.setattr(_conditioning, "_check_values", forbidden)
    bound._call_model._validate_optimized_batch(batch)


@pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
def test_native_call_keeps_compact_ids_and_csr(fake_backend, monkeypatch, index_dtype):
    from nvalchemi_models.models.uma._backends.fastf32.runtime import NativeFastF32

    native = _model().eval().requires_grad_(False)
    bound = _bound(_execution(native))
    original = NativeFastF32.prepare_call
    observed = []

    def capture(self, backbone, rbf, source_ids, target_ids, wigner, inverse, edges, ptr, nodes):
        call = original(
            self, backbone, rbf, source_ids, target_ids, wigner, inverse, edges, ptr, nodes
        )
        observed.append((source_ids.dtype, target_ids.dtype, edges.dtype, call.target_ptr.dtype))
        return call

    monkeypatch.setattr(NativeFastF32, "prepare_call", capture)
    for edge_mode in ("full", "partial", "empty"):
        batch = _batch(edges=edge_mode)
        batch["edge_index"] = batch["edge_index"].to(index_dtype)
        expected = _evaluate(native, batch)["energy"]
        actual = _evaluate(bound, batch)["energy"]
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
    assert observed == [(torch.int32,) * 4] * 3
