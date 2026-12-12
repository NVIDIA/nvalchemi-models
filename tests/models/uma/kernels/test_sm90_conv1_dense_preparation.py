# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Cold dense packs and metadata-only SM90 Conv1 dispatch contracts."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from nvalchemi_models.models.uma._kernels.sm90.conv1 import _dense_backward, backward


def test_dense_packs_preserve_every_value_stride_and_canonical_route_prefix(monkeypatch):
    def tagged(shape, offset):
        count = 1
        for size in shape:
            count *= size
        return (torch.arange(count, dtype=torch.int32) + offset).view(shape)

    canonical_real = tagged((7680, 256), 0)
    canonical_complex = tagged((983040,), 2**22)
    dense_real = tagged((7680, 256), 2**23)
    shapes = ((4, 8, 3, 128, 64), (2, 4, 3, 128, 64), (4, 4, 3, 64, 64))
    dense_complex = tuple(
        tagged(shape, (index + 3) * 2**23).permute(3, 4, 2, 1, 0)
        for index, shape in enumerate(shapes)
    )
    fused = tagged((40, 3, 128, 64), 6 * 2**23).permute(2, 3, 1, 0)
    expected = (dense_real, *dense_complex, fused)
    monkeypatch.setattr(_dense_backward, "prepare_dense_weights", lambda *_: expected)
    real, complex_storage = backward._append_dense_weight_packs(
        canonical_real, canonical_complex, None, None
    )
    assert real.shape == (15360, 256)
    assert complex_storage.shape == (3145728,)
    assert torch.equal(real[:7680], canonical_real)
    assert torch.equal(complex_storage[:983040], canonical_complex)
    for index, (actual, reference) in enumerate(
        zip(backward._dense_weight_views(real, complex_storage), expected, strict=True)
    ):
        assert actual.shape == reference.shape
        assert actual.stride() == reference.stride()
        assert torch.equal(actual, reference)
        storage = real if index == 0 else complex_storage
        assert actual.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()


def test_dense_preparation_permutes_both_planes_only_within_k16(monkeypatch):
    for name, value in (("PATH", 128), ("BN", 128), ("BK", 32)):
        monkeypatch.setattr(_dense_backward, name, value, raising=False)
    high = torch.arange(60 * 128 * 128, dtype=torch.float32).view(60, 128, 128)
    low = -high
    seen = []
    complex1 = torch.empty((128, 64, 3, 8, 4))
    complex2 = torch.empty((128, 64, 3, 4, 2))
    resident2 = torch.empty((64, 64, 3, 4, 4))

    def pack(a, b):
        seen.append((a, b))
        return (a, complex1, complex2, resident2)

    monkeypatch.setattr(_dense_backward, "_prepare_packed_weights_unpermuted", pack)
    packed = _dense_backward.prepare_dense_weights(high, low)
    assert len(seen) == 1  # The canonical route bank is already prepared by the owner.
    permutation = torch.tensor(
        [(k & ~15) + (k & 8) + ((k & 7) // 2) + 4 * (k & 1) for k in range(128)]
    )
    assert permutation[:16].tolist() == [0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15]
    for start in range(0, 128, 16):
        assert torch.equal(
            permutation[start : start + 16].sort().values, torch.arange(start, start + 16)
        )
    assert torch.equal(seen[0][0], high.index_select(2, permutation))
    assert torch.equal(seen[0][1], low.index_select(2, permutation))
    assert packed[0] is seen[0][0]
    assert packed[3] is resident2
    assert packed[4].shape == (128, 64, 3, 40)


@pytest.mark.parametrize(
    "routes, extended, routed", [(1, True, True), (3, False, True), (1, False, False)]
)
@pytest.mark.parametrize("scaled", [False, True])
def test_native_routing_keeps_canonical_fp16x3_prefixes(
    monkeypatch, routes, extended, routed, scaled
):
    from nvalchemi_models.models.uma._kernels.spec import UMA_S

    real = torch.empty(((2 if extended else routes) * 7680, 256), dtype=torch.float16)
    complex_storage = torch.empty((3145728 if extended else routes * 983040,), dtype=torch.float16)
    tiles = torch.empty((1, 4), dtype=torch.int32)
    scale = torch.ones(1) if scaled else None
    seen = []
    monkeypatch.setattr(backward, "_validate_common", lambda *_, **__: None)
    monkeypatch.setattr(backward, "_route_tiles_arg", lambda *_, **__: tiles)

    def validate(value, *, shape, **_):
        assert value.shape == shape

    def run_native(*args, routed, packed_weights, row_scale):
        assert row_scale is scale
        seen.append(routed)
        assert args[3] is tiles
        assert packed_weights[0].shape == (routes * 7680, 256)
        assert packed_weights[0].data_ptr() == real.data_ptr()
        assert (
            packed_weights[1].untyped_storage().data_ptr()
            == complex_storage.untyped_storage().data_ptr()
        )
        assert packed_weights[1].shape == (128, 64, 3, 8, routes * 4)
        assert packed_weights[2].shape == (128, 64, 3, 4, routes * 2)

    def unexpected_dense(*_, **__):
        pytest.fail("routed or legacy canonical packs reached the dense schedule")

    monkeypatch.setattr(backward, "_validate_native_weight", validate)
    monkeypatch.setattr(backward, "_run_dx_out_native", run_native)
    monkeypatch.setattr(_dense_backward, "run_dense_dx_out", unexpected_dense)
    rows = [torch.empty((1, width)) for width in UMA_S.conv1_raw_output_widths]
    outputs = [torch.empty((1, width)) for width in UMA_S.conv1_input_widths]
    backward.run_conv1_dx_out(
        *rows,
        None,
        None,
        *outputs,
        spec=UMA_S,
        block_k=32,
        row_tiles=tiles if routed else None,
        route_count=routes,
        native_backward_big=real,
        native_backward_small=complex_storage,
        row_scale=scale,
    )
    assert seen == [routed]


@pytest.mark.parametrize(
    "rows, expected",
    [
        (1, ("real", "complex1", "complex2")),
        (4095, ("real", "complex1", "complex2")),
        (4096, ("small_grid",)),
        (32768, ("small_grid",)),
        (32769, ("real", "complex_fused")),
    ],
)
def test_dense_dispatch_thresholds_and_dynamic_rows_reuse_compiles(monkeypatch, rows, expected):
    module = _dense_backward
    launches, compiles = [], []

    class Tensor:
        def __init__(self, rows, width):
            self.shape = (rows, width)
            self.device = torch.device("cuda:0")

        def stride(self):
            return self.shape[1], 1

    def compile_kernel(_compiler, operation, *args):
        compiles.append(operation.name)

        def launch(*args):
            launches.append(operation.name)

        return launch

    for name, label in (
        ("LEAF0BATCH", "real"),
        ("LEAF1", "complex1"),
        ("LEAF2R", "complex2"),
        ("LEAF_SMALL", "small_grid"),
        ("LEAF12EPI4", "complex_fused"),
    ):
        monkeypatch.setattr(module, name, SimpleNamespace(name=label, num_d=4), raising=False)
    monkeypatch.setattr(module, "BM", 128, raising=False)
    monkeypatch.setattr(module, "_COMPILED", {})
    monkeypatch.setattr(module, "_PAIRED_REAL_COMPILED", {})
    monkeypatch.setattr(module, "_device_info", lambda _: (0, (9, 0), 132))
    monkeypatch.setattr(module, "_t2d", lambda value: value)
    monkeypatch.setattr(module, "from_dlpack", lambda value, **_: value, raising=False)
    monkeypatch.setattr(module, "compile_kernel", compile_kernel)
    monkeypatch.setattr(module, "cute", SimpleNamespace(compile=None), raising=False)
    monkeypatch.setattr(module, "cutlass", SimpleNamespace(Int32=int), raising=False)
    monkeypatch.setattr(module, "cuda", SimpleNamespace(CUstream=int), raising=False)
    monkeypatch.setattr(module, "make_fake_stream", lambda **_: None, raising=False)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=42))
    packs = tuple(Tensor(1, 128) for _ in range(5))
    tiles = Tensor(0, 4)
    # The adjacent row count stays in the same dispatch branch and changes only
    # the dynamic row extent. Its launch must reuse all existing compiled leaves.
    adjacent = rows + 1 if rows not in (4095, 32768) else rows - 1
    for current_rows in (rows, adjacent):
        raw = [Tensor(current_rows, width) for width in (640, 512, 256)]
        outputs = [Tensor(current_rows, width) for width in (768, 1024, 512)]
        module.run_dense_dx_out(*raw, tiles, *outputs, packed_weights=packs)
    assert tuple(launches) == expected + expected
    assert tuple(compiles) == expected


@pytest.mark.exact_capability(9, 0)
@pytest.mark.parametrize("rows", [1, 129, 4095, 4096, 32768, 32769])
def test_dense_schedules_and_tail_rows_match_strict_fp32(rows):
    from nvalchemi_models.models.uma._kernels import dispatch
    from nvalchemi_models.models.uma._kernels.conv1 import prepare_uma_conv1
    from nvalchemi_models.models.uma._kernels.spec import UMA_S

    generator = torch.Generator(device="cuda").manual_seed(8121)

    def random(shape):
        return torch.randn(shape, device="cuda", generator=generator) * 0.02

    weights = []
    for mode, (inputs, outputs) in enumerate(UMA_S.conv1_gemm_shapes):
        if mode == 0:
            weights.append(random((inputs, outputs)))
        else:
            a = random((inputs // 2, outputs // 2))
            b = random(a.shape)
            weights.append(torch.cat((torch.cat((a, b), -1), torch.cat((-b, a), -1)), -2))
    bias = random((640,))
    plan = prepare_uma_conv1(weights, bias, spec=UMA_S)
    sources = [random((rows, width)) for width in UMA_S.conv1_input_widths]
    raw = [random((rows, width)) for width in UMA_S.conv1_raw_output_widths]
    gradients = [torch.full_like(source, float("nan")) for source in sources]
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        output, auxiliary = dispatch.run_conv1_forward(
            *sources,
            plan._weights.forward_big,
            plan._weights.forward_small,
            plan._bias,
            spec=UMA_S,
            block_k=32,
            native_forward=plan._native_forward,
        )
        projected = [source @ weight for source, weight in zip(sources, weights, strict=True)]
        projected[0] = projected[0] + bias
        gates = projected[0][:, : UMA_S.conv1_gate_width].reshape(rows, UMA_S.lmax, 128).sigmoid()
        values = torch.cat((projected[0][:, UMA_S.conv1_gate_width :], *projected[1:]), dim=1)
        values = values.reshape(rows, UMA_S.reduced_rows, 128)
        reference = torch.cat(
            (
                torch.nn.functional.silu(values[:, 0]),
                (values[:, 1:] * gates[:, list(UMA_S.conv1_gate_index)]).flatten(1),
            ),
            dim=1,
        )
        torch.testing.assert_close(output, reference, atol=5e-5, rtol=0)
        assert torch.isfinite(auxiliary).all()
        dispatch.run_conv1_dx_out(
            *raw,
            plan._weights.backward_big,
            plan._weights.backward_small,
            *gradients,
            spec=UMA_S,
            block_k=32,
            native_backward_big=plan._native_backward_big,
            native_backward_small=plan._native_backward_small,
        )
        for source, weight, gradient in zip(raw, weights, gradients, strict=True):
            torch.testing.assert_close(gradient, source @ weight.T, atol=5e-5, rtol=0)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
