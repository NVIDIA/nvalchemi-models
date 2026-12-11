# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU/fake-tensor contracts; native arithmetic is validated on each GPU."""

from __future__ import annotations

import inspect
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import nvalchemi_models.models.uma._kernels.radial_wigner as radial_wigner
from nvalchemi_models._kernels.fastf32.linear.plan import GroupedLinearPath, _TensorGuard
from nvalchemi_models.models.uma._kernels.radial_wigner import PreparedRadialWigner


def _plan(device: str = "cpu") -> PreparedRadialWigner:
    return PreparedRadialWigner(
        torch.empty((12, 128, 128), dtype=torch.bfloat16, device=device),
        torch.empty((24, 128, 128), dtype=torch.bfloat16, device=device),
        torch.zeros(1536, device=device),
        torch.empty((12, 128, 128), dtype=torch.bfloat16, device=device),
        torch.empty((24, 128, 128), dtype=torch.bfloat16, device=device),
        [],
        [],
    )


@pytest.mark.parametrize("scaled", [False, True])
def test_fake_forward_and_adjoint_keep_only_narrow_radial_source(scaled: bool) -> None:
    with FakeTensorMode():
        # Fake dispatch checks the custom-op/autograd contract without a CUDA
        # device guard, so this test also runs on GPU-less login nodes.
        plan = _plan()
        source = torch.randn(17, 128, requires_grad=True)
        x = torch.randn(5, 9, 128, requires_grad=True)
        wigner = torch.randn(17, 35, requires_grad=True)
        edges = torch.zeros(2, 17, dtype=torch.int64)
        source_scale = torch.ones(17) if scaled else None
        output = plan(source, x, edges, wigner, source_row_scale=source_scale)
        assert len(output) == (4 if scaled else 3)
        if scaled:
            assert output[-1].shape == (17,)
            assert output[-1].dtype == torch.float32
            assert not output[-1].requires_grad
            assert output[-1].grad_fn is None
        modes = output[:3]
        assert [tuple(item.shape) for item in modes] == [
            (17, 768),
            (17, 1024),
            (17, 512),
        ]
        saved = output[0].grad_fn.saved_tensors
        assert any(item is source for item in saved)
        assert any(item is source_scale for item in saved) == scaled
        assert not any(tuple(item.shape) == (17, 1536) for item in saved)
        gradients = torch.autograd.grad(
            modes, (source, x, wigner), tuple(torch.ones_like(item) for item in modes)
        )
        assert [tuple(item.shape) for item in gradients] == [
            (17, 128),
            (5, 9, 128),
            (17, 35),
        ]


@pytest.mark.parametrize("scaled", [False, True])
def test_invocation_owned_outputs_and_matched_adjoint(
    monkeypatch: pytest.MonkeyPatch,
    scaled: bool,
) -> None:
    def forward(source, _fb, _fs, _bias, x, _edges, wigner, *outputs):
        m0, m1, m2, _guards, _sentinels, row_scale, source_row_scale = outputs
        assert source_row_scale is source_scale
        assert (row_scale is not None) == scaled
        if row_scale is not None:
            row_scale.fill_(4)  # A metadata marker, independent of the synthetic arithmetic.
        value = source.sum(dim=1, keepdim=True) * x.sum() * wigner.sum()
        for output in (m0, m1, m2):
            output.copy_(value.expand_as(output))

    def backward(
        gm0,
        gm1,
        gm2,
        source,
        _fb,
        _fs,
        _bias,
        _bb,
        _bs,
        x,
        _edges,
        wigner,
        grad_source,
        grad_wigner,
        grad_x,
        _guards,
        _sentinels,
        source_row_scale,
    ):
        assert source_row_scale is source_scale
        assert torch.count_nonzero(grad_x) == 0
        grad_row = sum(grad.sum(dim=1, keepdim=True) for grad in (gm0, gm1, gm2))
        total = (grad_row * source.sum(dim=1, keepdim=True)).sum()
        grad_source.copy_((grad_row * x.sum() * wigner.sum()).expand_as(source))
        grad_wigner.fill_(total * x.sum())
        grad_x.add_(total * wigner.sum())

    monkeypatch.setattr(radial_wigner, "_radial_wigner_forward_out", forward)
    monkeypatch.setattr(radial_wigner, "_radial_wigner_backward_out", backward)
    plan = _plan()
    # Changed edge counts use the same prepared weights, with new owned buffers.
    for rows in (0, 1, 7, 9):
        source = torch.randn(rows, 128, requires_grad=True)
        x = torch.randn(4, 9, 128, requires_grad=True)
        wigner = torch.randn(rows, 35, requires_grad=True)
        edges = torch.zeros(2, rows, dtype=torch.int64)
        source_scale = torch.ones(rows) if scaled else None
        first = plan(source, x, edges, wigner, source_row_scale=source_scale)
        second = plan(source, x, edges, wigner, source_row_scale=source_scale)
        assert len(first) == len(second) == (4 if scaled else 3)
        if scaled:
            assert not first[-1].requires_grad
            torch.testing.assert_close(first[-1], torch.full((rows,), 4.0))
        if rows:
            assert all(a.data_ptr() != b.data_ptr() for a, b in zip(first, second, strict=True))
        gradients = torch.autograd.grad(first[0].sum(), (source, x, wigner))
        reference = (source.sum(dim=1) * x.sum() * wigner.sum()).sum() * 768
        expected = torch.autograd.grad(reference, (source, x, wigner))
        for actual, target in zip(gradients, expected, strict=True):
            torch.testing.assert_close(actual, target)


@pytest.fixture()
def grouped_radial_plan(monkeypatch):
    tensors = _plan()
    guarded = {
        "weight": torch.zeros(128, 1536),
        "forward_big": tensors.forward_big,
        "forward_small": tensors.forward_small,
        "backward_big": tensors.backward_big,
        "backward_small": tensors.backward_small,
        "forward_work": torch.zeros((12, 4), dtype=torch.int32),
        "backward_work": torch.zeros((1, 26), dtype=torch.int32),
        "source_bias": torch.zeros(1536),
        "bias": tensors.bias,
    }
    guards = tuple(_TensorGuard.capture(name, value) for name, value in guarded.items())
    checks = []

    def check():
        checks.append(True)
        for guard in guards:
            guard.check()

    operands = SimpleNamespace(
        **{name: value for name, value in guarded.items() if name not in ("weight", "source_bias")},
        guard_tensors=tuple(guard.source for guard in guards),
        guard_sentinels=tuple(guard.version_sentinel for guard in guards),
    )
    plan = SimpleNamespace(
        check=check,
        route_count=1,
        input_width=128,
        output_width=1536,
        has_bias=True,
        paths=tuple(GroupedLinearPath(0, i * 128) for i in range(12)),
        operands=lambda: operands,
    )
    monkeypatch.setattr(
        radial_wigner,
        "get_backend",
        lambda _device: SimpleNamespace(
            name="test_backend", radial_wigner_module="test_backend.radial_wigner"
        ),
    )
    return plan, operands, guarded, checks


def test_prepared_plan_checks_dense_layout_and_keeps_only_consumed_guard_pairs(grouped_radial_plan):
    plan, operands, guarded, checks = grouped_radial_plan
    prepared = PreparedRadialWigner.from_grouped_plan(plan)
    assert checks == [True]
    retained = [
        index for index, name in enumerate(guarded) if name not in ("forward_work", "backward_work")
    ]
    assert len(prepared.guards) == len(prepared.sentinels) == 7
    assert [id(value) for value in prepared.guards] == [
        id(operands.guard_tensors[i]) for i in retained
    ]
    assert [id(value) for value in prepared.sentinels] == [
        id(operands.guard_sentinels[i]) for i in retained
    ]
    for name in ("forward_big", "forward_small", "backward_big", "backward_small", "bias"):
        assert getattr(prepared, name) is guarded[name]
    radial_wigner.check_guard_versions(prepared.guards, prepared.sentinels)
    plan.paths = tuple(reversed(plan.paths))
    with pytest.raises(ValueError, match="UMA-S shared FC3"):
        PreparedRadialWigner.from_grouped_plan(plan)


@pytest.mark.parametrize(
    "mutated",
    (
        "weight",
        "forward_big",
        "forward_small",
        "backward_big",
        "backward_small",
        "source_bias",
        "bias",
    ),
)
def test_prepared_radial_wigner_rejects_every_consumed_weight_or_bias_mutation(
    grouped_radial_plan, mutated
):
    plan, _operands, guarded, _checks = grouped_radial_plan
    prepared = PreparedRadialWigner.from_grouped_plan(plan)
    guarded[mutated].add_(1)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        radial_wigner.check_guard_versions(prepared.guards, prepared.sentinels)


@pytest.mark.parametrize("unused", ("forward_work", "backward_work"))
def test_unused_work_mutation_leaves_fused_guards_valid_but_cold_plan_check_rejects_it(
    grouped_radial_plan, unused
):
    plan, _operands, guarded, _checks = grouped_radial_plan
    prepared = PreparedRadialWigner.from_grouped_plan(plan)
    guarded[unused].add_(1)
    radial_wigner.check_guard_versions(prepared.guards, prepared.sentinels)
    with pytest.raises(RuntimeError, match="modified after preparation"):
        PreparedRadialWigner.from_grouped_plan(plan)


def test_unused_work_tables_do_not_enter_fused_forward_or_adjoint_arguments(
    grouped_radial_plan, monkeypatch
):
    plan, _operands, guarded, _checks = grouped_radial_plan
    prepared = PreparedRadialWigner.from_grouped_plan(plan)
    unused = (guarded["forward_work"], guarded["backward_work"])
    calls = []

    def capture(operator, outputs):
        signature = inspect.signature(operator._init_fn)

        def call(*args):
            calls.append(True)
            bound = signature.bind(*args)
            bound.apply_defaults()
            for argument in bound.arguments.values():
                values = argument if isinstance(argument, list) else (argument,)
                assert all(value is not table for value in values for table in unused)
            radial_wigner.check_guard_versions(
                bound.arguments["guards"], bound.arguments["sentinels"]
            )
            for name in outputs:
                bound.arguments[name].zero_()

        return call

    monkeypatch.setattr(
        radial_wigner,
        "_radial_wigner_forward_out",
        capture(radial_wigner._radial_wigner_forward_out, ("m0", "m1", "m2")),
    )
    monkeypatch.setattr(
        radial_wigner,
        "_radial_wigner_backward_out",
        capture(
            radial_wigner._radial_wigner_backward_out, ("grad_source", "grad_wigner", "grad_x")
        ),
    )
    source = torch.zeros(1, 128, requires_grad=True)
    nodes = torch.zeros(2, 9, 128, requires_grad=True)
    wigner = torch.zeros(1, 35, requires_grad=True)
    modes = prepared(source, nodes, torch.zeros(2, 1, dtype=torch.int32), wigner)
    torch.autograd.grad(sum(mode.sum() for mode in modes), (source, nodes, wigner))
    assert calls == [True, True]


def test_registered_out_operators_declare_all_written_buffers() -> None:
    for operator, names in (
        (radial_wigner._radial_wigner_forward_out, {"m0", "m1", "m2", "row_scale"}),
        (
            radial_wigner._radial_wigner_backward_out,
            {"grad_source", "grad_wigner", "grad_x"},
        ),
    ):
        schema = operator._opoverload._schema
        written = {
            argument.name
            for argument in schema.arguments
            if argument.alias_info is not None and argument.alias_info.is_write
        }
        assert written == names


@pytest.mark.parametrize("bad_kind", ["shape", "dtype", "layout", "alignment"])
def test_tensor_metadata_rejected_before_native_launch(bad_kind: str) -> None:
    tensor = torch.zeros(3, 128)
    if bad_kind == "shape":
        tensor = torch.zeros(3, 129)
    elif bad_kind == "dtype":
        tensor = tensor.to(torch.float64)
    elif bad_kind == "layout":
        tensor = torch.zeros(128, 3).T
    else:
        tensor = torch.zeros(3 * 128 + 1)[1:].view(3, 128)
    with pytest.raises(ValueError, match="source"):
        radial_wigner._check_tensor(tensor, (3, 128), torch.float32, torch.device("cpu"), "source")


@pytest.mark.parametrize(
    ("rows", "nodes"),
    [
        (524_161, 3),  # Former conservative SM90 byte-offset edge guard.
        (2_097_153, 3),  # A mode's leading element offset exceeds signed Int32.
        (129, 466_034),  # Former conservative SM90 byte-offset node guard.
        (129, 1_864_137),  # A node's leading element offset exceeds signed Int32.
    ],
)
def test_large_shapes_keep_the_matched_fused_forward_and_adjoint(
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    nodes: int,
) -> None:
    # Fake tensors exercise the public dispatch without multi-GiB allocations.
    # Native high-address arithmetic is checked separately on both GPUs.
    calls = []

    def forward(*args):
        calls.append("fused_forward")

    def backward(*args):
        calls.append("fused_backward")

    monkeypatch.setattr(radial_wigner, "_radial_wigner_forward_out", forward)
    monkeypatch.setattr(radial_wigner, "_radial_wigner_backward_out", backward)
    with FakeTensorMode():
        plan = _plan()
        source = torch.empty(rows, 128, requires_grad=True)
        x = torch.empty(nodes, 9, 128, requires_grad=True)
        wigner = torch.empty(rows, 35, requires_grad=True)
        output = plan(source, x, torch.empty(2, rows, dtype=torch.int64), wigner)
        assert [tuple(item.shape) for item in output] == [
            (rows, 768),
            (rows, 1024),
            (rows, 512),
        ]
        assert not any(
            tuple(item.shape) == (rows, 1536) for item in output[0].grad_fn.saved_tensors
        )
        gradients = torch.autograd.grad(output[0].sum(), (source, x, wigner))
        assert [tuple(item.shape) for item in gradients] == [
            (rows, 128),
            (nodes, 9, 128),
            (rows, 35),
        ]
    assert calls == ["fused_forward", "fused_backward"]


@pytest.mark.parametrize(
    ("rows", "nodes"),
    [((1 << 31) - 127, 1), (0, 1 << 31)],
)
def test_wide_addresses_still_reject_out_of_range_scalar_indices(rows: int, nodes: int) -> None:
    # Global addresses are Int64; dimensions and padded-tile IDs remain Int32.
    source = SimpleNamespace(is_cuda=True, ndim=2, shape=(rows, 128), device=torch.device("cuda:0"))
    x = SimpleNamespace(ndim=3, shape=(nodes, 9, 128))
    with pytest.raises(ValueError, match="int32 index range"):
        radial_wigner._validate_inputs(source, None, None, None, x, None, None)


@pytest.mark.parametrize("sms", [108, 132])
def test_sm80_forward_tail_schedule_covers_every_tile_step_once(
    monkeypatch: pytest.MonkeyPatch, sms: int
) -> None:
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models.models.uma._kernels.sm80.radial_wigner import forward  # noqa: PLC0415

    # _item_map is straight-line host-traced code. Native Python min/max let us
    # check the exact mapping without compiling or launching a CUDA kernel.
    monkeypatch.setattr(forward, "cutlass", SimpleNamespace(min=min, max=max))
    rows_to_check = {1, 2, 95, 96, 97, 191, 192, 193}
    for waves in (1, 2, 3, 4):
        rows_to_check.update(waves * sms * forward.BM + tail for tail in (-1, 0, 1))
    for rows in sorted(rows_to_check):
        tiles = (rows + forward.BM - 1) // forward.BM
        full_items, items_per_tile, steps_per_item = forward._tail_schedule(tiles, sms)
        assert items_per_tile * steps_per_item == forward.NSTEPS
        work_items = full_items + (tiles - full_items) * items_per_tile
        grid = min(work_items, sms)
        assert 1 <= grid <= sms
        if tiles == 1:
            # The size-general kernel must expose all sixteen independent
            # steps, rather than launch just one CTA for this small batch.
            assert grid == forward.NSTEPS
        covered = set()
        for cta in range(grid):
            for item in range(cta, work_items, grid):
                tile, begin, end = forward._item_map(
                    item, full_items, items_per_tile, steps_per_item
                )
                assert 0 <= tile < tiles
                assert 0 <= begin < end <= forward.NSTEPS
                for step in range(begin, end):
                    assert (tile, step) not in covered
                    covered.add((tile, step))
        assert covered == {(tile, step) for tile in range(tiles) for step in range(forward.NSTEPS)}


def test_empty_sm80_forward_does_not_enter_the_tail_scheduler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("cutlass.cute")
    from nvalchemi_models.models.uma._kernels.sm80 import radial_wigner as native  # noqa: PLC0415

    def unexpected_schedule(*args):
        pytest.fail("empty forward must not select a schedule or compile a kernel")

    monkeypatch.setattr(native, "_validate_common", lambda *args: (0, 0, None, (8, 0)))
    monkeypatch.setattr(native, "_check_modes", lambda *args: None)
    monkeypatch.setattr(native.forward, "_tail_schedule", unexpected_schedule)
    monkeypatch.setattr(native, "_get_forward", unexpected_schedule)
    # The wrapper compacts indices before calling the mocked validators.
    edge_index = torch.empty((2, 0), dtype=torch.int32)
    native.run_forward_out(None, None, None, None, None, edge_index, None, None, None, None)


def test_singleton_edges_get_canonical_unit_stride_without_copying():
    edges = torch.tensor([4, 19], dtype=torch.int32).as_strided((2, 1), (1, 47))
    assert edges.is_contiguous()
    normalized = radial_wigner._canonical_edge_layout(edges)
    assert normalized.stride() == (1, 1)
    assert normalized.data_ptr() == edges.data_ptr()
    torch.testing.assert_close(normalized, edges)


def test_empty_sm90_runtime_skips_native_launches(monkeypatch):
    from nvalchemi_models.models.uma._kernels.sm90.radial_wigner import runtime

    monkeypatch.setattr(runtime, "_RUNTIME", object())
    source = torch.empty(0, 128)
    edges = torch.empty(2, 0, dtype=torch.int32)
    runtime.run_forward_out(source, None, None, None, None, edges, None, None, None, None)
    runtime.run_backward_out(
        None, None, None, source, None, None, None, None, None, None, edges, None, None, None, None
    )


@pytest.mark.parametrize("nodes", [3, 1821], ids=["small", "permuted"])
@pytest.mark.parametrize(
    ("emit_row_scale", "scale_source"),
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["neither", "output-only", "source-only", "both"],
)
def test_sm90_runtime_preserves_optional_scale_argument_slots(
    monkeypatch, nodes, emit_row_scale, scale_source
):
    from nvalchemi_models.models.uma._kernels.sm90 import radial_wigner as native
    from nvalchemi_models.models.uma._kernels.sm90.radial_wigner import runtime

    launcher = runtime._Runtime()
    monkeypatch.setattr(launcher, "_key", lambda _: (0, (9, 0)))
    monkeypatch.setattr(launcher, "_sm_count", lambda _: 132)
    monkeypatch.setattr(launcher, "_dyn", lambda tensor, *_: tensor)
    monkeypatch.setattr(launcher, "_stat", lambda tensor: tensor)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    fake_stream = object()
    monkeypatch.setitem(
        sys.modules,
        "cutlass.runtime",
        SimpleNamespace(make_fake_stream=lambda **_: fake_stream),
    )
    leaf = SimpleNamespace(
        cute=SimpleNamespace(compile=object()),
        cutlass=SimpleNamespace(Int32=int),
        RadialWignerFused=lambda use_perm, **flags: (use_perm, flags),
    )
    monkeypatch.setattr(native, "forward", leaf, raising=False)
    monkeypatch.setattr(native, "forward_small", leaf, raising=False)
    monkeypatch.setattr(
        native, "split", SimpleNamespace(MAX_BUCKETS=8, SPLIT_CHUNK=256), raising=False
    )
    # The larger node fixture selects two buckets. Keep its split launches
    # inert so both forward schedules exercise the real host argument assembly.
    launcher._split[(0, (9, 0), 2, True)] = (
        lambda *args: None,
        None,
        lambda *args: None,
    )
    compiles, launches = [], []

    def compile_kernel(_compiler, operation, *args, **kwargs):
        compiles.append(operation)
        assert operation == (
            nodes == 1821,
            {"emit_row_scale": emit_row_scale, "scale_source": scale_source},
        )
        assert args[-2] == 132
        assert args[-1] is fake_stream
        assert kwargs["mRowScale"] is row_scale
        assert kwargs["mSourceScale"] is source_row_scale

        # Match the optional argument names/order of both CuTe entry points;
        # TVM-FFI supplies the current stream outside the positional arguments.
        def launch(
            _source,
            _big,
            _small,
            _bias,
            _x,
            _edges,
            _wigner,
            _perm,
            _m0,
            _m1,
            _m2,
            n_sm,
            mRowScale=None,
            mSourceScale=None,
        ):
            assert n_sm == 132
            launches.append((mRowScale, mSourceScale))

        return launch

    monkeypatch.setattr(runtime, "compile_kernel", compile_kernel)
    arguments = (
        torch.empty(2, 128),
        torch.empty(1536, 128),
        torch.empty(1536, 128),
        torch.empty(1536),
        torch.empty(nodes, 9, 128),
        torch.zeros(2, 2, dtype=torch.int32),
        torch.empty(2, 35),
        *(torch.empty(2, width) for width in (768, 1024, 512)),
    )
    expected = []
    for invocation in range(2):
        row_scale = torch.full((2,), float(invocation + 1)) if emit_row_scale else None
        source_row_scale = torch.full((2,), float(invocation + 10)) if scale_source else None
        expected.append((row_scale, source_row_scale))
        launcher.run_forward(*arguments, row_scale=row_scale, source_row_scale=source_row_scale)
    assert len(compiles) == 1
    assert len(launches) == 2
    for actual, wanted in zip(launches, expected, strict=True):
        assert actual[0] is wanted[0]
        assert actual[1] is wanted[1]
