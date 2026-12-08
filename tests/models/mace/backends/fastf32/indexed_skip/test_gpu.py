# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM80 and SM90 qualification for MACE's species-indexed BF16x6 kernel."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence

import pytest
import torch

from nvalchemi_models._kernels.fastf32.runtime import require_cute_runtime
from nvalchemi_models.models.mace._kernels.indexed_skip import (
    IndexedLinearPath,
    prepare_indexed_linear,
)

_PATH_WIDTHS = (96, 128)
_RELATIVE_L2_TOLERANCE = 2.0e-5
_MAX_ABS_TOLERANCE = 2.0e-4
_EXPECTED_BACKENDS = {
    (8, 0): "mace_bf16x6_indexed_skip_sm80",
    (9, 0): "mace_bf16x6_indexed_skip_sm90",
}
_ARCHITECTURE_CASES = (
    pytest.param((8, 0), id="sm80", marks=pytest.mark.exact_capability(8, 0)),
    pytest.param((9, 0), id="sm90", marks=pytest.mark.exact_capability(9, 0)),
)

pytestmark = pytest.mark.cuda


@pytest.fixture(params=_ARCHITECTURE_CASES)
def indexed_device(request: pytest.FixtureRequest) -> torch.device:
    """Select one exact architecture supported by the indexed kernel."""
    expected_capability = request.param
    if not torch.cuda.is_available():
        pytest.skip("requires a usable CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        capability = torch.cuda.get_device_capability(device)
    except RuntimeError as error:
        pytest.skip(f"CUDA capability query failed: {error}")
    if capability != expected_capability:
        pytest.skip(
            f"requires exact sm_{expected_capability[0]}{expected_capability[1]}, "
            f"found sm_{capability[0]}{capability[1]}"
        )
    try:
        require_cute_runtime(device)
    except RuntimeError as error:
        if "CuTe DSL import failed" in str(error):
            pytest.skip(str(error))
        raise
    return device


def _strict_fp32(function: Callable[[], torch.Tensor]) -> torch.Tensor:
    """Run a CUDA reference without TF32 substitution."""
    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        return function()
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32


def _assert_bf16x6_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert bool(torch.isfinite(actual).all())
    assert bool(torch.isfinite(expected).all())
    delta = actual.detach().double() - expected.detach().double()
    relative_l2 = torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(
        expected.detach().double()
    ).clamp_min(1.0e-300)
    assert float(relative_l2) <= _RELATIVE_L2_TOLERANCE
    assert float(delta.abs().max()) <= _MAX_ABS_TOLERANCE


def _mace_path_cases() -> tuple[
    tuple[str, int, int, tuple[IndexedLinearPath, ...]],
    ...,
]:
    """Return MPA-width and OFF23-S-width indexed checkpoint layouts."""
    cases: list[tuple[str, int, int, tuple[IndexedLinearPath, ...]]] = []
    for path_width in _PATH_WIDTHS:
        cases.extend(
            (
                (
                    f"full_skip_w{path_width}",
                    16 * path_width,
                    16 * path_width,
                    (
                        IndexedLinearPath(
                            0,
                            0,
                            repeat_count=1,
                            coefficient=0.75,
                            path_width=path_width,
                        ),
                        IndexedLinearPath(
                            path_width,
                            path_width,
                            repeat_count=3,
                            coefficient=-0.5,
                            path_width=path_width,
                        ),
                        IndexedLinearPath(
                            4 * path_width,
                            4 * path_width,
                            repeat_count=5,
                            coefficient=1.25,
                            path_width=path_width,
                        ),
                        IndexedLinearPath(
                            9 * path_width,
                            9 * path_width,
                            repeat_count=7,
                            coefficient=0.625,
                            path_width=path_width,
                        ),
                    ),
                ),
                (
                    f"scalar_skip_w{path_width}",
                    4 * path_width,
                    path_width,
                    (
                        IndexedLinearPath(
                            0,
                            0,
                            coefficient=1.0 / math.sqrt(3.0),
                            path_width=path_width,
                        ),
                    ),
                ),
            )
        )
    return tuple(cases)


def _make_weights(
    paths: Sequence[IndexedLinearPath],
    *,
    device: torch.device,
    generator: torch.Generator,
    route_count: int = 3,
) -> tuple[torch.Tensor, ...]:
    path_width = paths[0].path_width
    assert all(path.path_width == path_width for path in paths)
    return tuple(
        torch.randn(
            (route_count, path_width, path_width),
            dtype=torch.float32,
            device=device,
            generator=generator,
        )
        / math.sqrt(path_width)
        for _ in paths
    )


def _indexed_reference(
    source: torch.Tensor,
    species: torch.Tensor,
    weights: Sequence[torch.Tensor],
    paths: Sequence[IndexedLinearPath],
    *,
    output_width: int,
) -> torch.Tensor:
    output = source.new_zeros((source.shape[0], output_width))
    routes = species.to(torch.int64)
    for weight, path in zip(weights, paths, strict=True):
        selected = torch.index_select(weight, 0, routes) * path.coefficient
        path_width = path.path_width
        for component in range(path.repeat_count):
            input_offset = path.input_offset + component * path_width
            output_offset = path.output_offset + component * path_width
            contribution = torch.bmm(
                source[:, input_offset : input_offset + path_width].unsqueeze(1),
                selected,
            ).squeeze(1)
            output[:, output_offset : output_offset + path_width].copy_(contribution)
    return output


def _indexed_dx_reference(
    grad_output: torch.Tensor,
    species: torch.Tensor,
    weights: Sequence[torch.Tensor],
    paths: Sequence[IndexedLinearPath],
    *,
    input_width: int,
) -> torch.Tensor:
    grad_source = grad_output.new_zeros((grad_output.shape[0], input_width))
    routes = species.to(torch.int64)
    for weight, path in zip(weights, paths, strict=True):
        selected_t = torch.index_select(weight, 0, routes).transpose(1, 2) * path.coefficient
        path_width = path.path_width
        for component in range(path.repeat_count):
            input_offset = path.input_offset + component * path_width
            output_offset = path.output_offset + component * path_width
            contribution = torch.bmm(
                grad_output[:, output_offset : output_offset + path_width].unsqueeze(1),
                selected_t,
            ).squeeze(1)
            grad_source[:, input_offset : input_offset + path_width].copy_(contribution)
    return grad_source


def _assert_case(
    device: torch.device,
    *,
    rows: int,
    full_species_tiles: bool,
    input_width: int,
    output_width: int,
    paths: tuple[IndexedLinearPath, ...],
    seed: int,
) -> None:
    generator = torch.Generator(device=device).manual_seed(seed)
    weights = _make_weights(paths, device=device, generator=generator)
    plan = prepare_indexed_linear(
        weights,
        paths,
        input_width=input_width,
        output_width=output_width,
        block_k=32,
        backward_block_k=32,
    )
    if full_species_tiles:
        species = torch.tensor((0, 1, 2), dtype=torch.int32, device=device).repeat(64)
    else:
        pattern = torch.tensor((0, 2, 1, 0, 1, 2, 0), dtype=torch.int32, device=device)
        repeat_count = (rows + pattern.numel() - 1) // pattern.numel()
        species = pattern.repeat(repeat_count)[:rows].contiguous()
    bound = plan.bind(species)
    source = torch.randn(
        (species.shape[0], input_width),
        dtype=torch.float32,
        device=device,
        generator=generator,
        requires_grad=True,
    )
    grad_output = torch.randn(
        (species.shape[0], output_width),
        dtype=torch.float32,
        device=device,
        generator=generator,
    )

    expected = _strict_fp32(
        lambda: _indexed_reference(
            source.detach(),
            species,
            weights,
            paths,
            output_width=output_width,
        )
    )
    expected_dx = _strict_fp32(
        lambda: _indexed_dx_reference(
            grad_output,
            species,
            weights,
            paths,
            input_width=input_width,
        )
    )
    actual = bound(source)
    (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

    _assert_bf16x6_close(actual, expected)
    _assert_bf16x6_close(actual_dx, expected_dx)
    runtime = bound.runtime_info()
    capability = torch.cuda.get_device_capability(device)
    assert runtime.backend == _EXPECTED_BACKENDS[capability]
    assert runtime.path_width == paths[0].path_width
    assert runtime.all_tiles_full is full_species_tiles
    if output_width < input_width:
        assert torch.count_nonzero(actual_dx[:, output_width:]) == 0


@pytest.mark.parametrize(
    ("case_name", "input_width", "output_width", "paths"),
    _mace_path_cases(),
)
def test_supported_architecture_row_tails_match_strict_fp32_forward_and_dx(
    indexed_device: torch.device,
    case_name: str,
    input_width: int,
    output_width: int,
    paths: tuple[IndexedLinearPath, ...],
) -> None:
    """Exercise shuffled species, partial 64-row tiles, and sparse dX blocks."""
    del case_name
    _assert_case(
        indexed_device,
        rows=129,
        full_species_tiles=False,
        input_width=input_width,
        output_width=output_width,
        paths=paths,
        seed=20_260_909,
    )


@pytest.mark.parametrize(
    ("case_name", "input_width", "output_width", "paths"),
    _mace_path_cases(),
)
def test_supported_architecture_full_species_tiles_match_strict_fp32_forward_and_dx(
    indexed_device: torch.device,
    case_name: str,
    input_width: int,
    output_width: int,
    paths: tuple[IndexedLinearPath, ...],
) -> None:
    """Exercise the unpredicated specialization used by aligned systems."""
    del case_name
    _assert_case(
        indexed_device,
        rows=192,
        full_species_tiles=True,
        input_width=input_width,
        output_width=output_width,
        paths=paths,
        seed=20_260_910,
    )


@pytest.mark.parametrize("path_width", _PATH_WIDTHS)
@pytest.mark.compile
def test_supported_architecture_fullgraph_compile_uses_registered_forward_and_dx(
    indexed_device: torch.device,
    path_width: int,
) -> None:
    """Keep a tail-row indexed forward and its custom adjoint in one full graph."""
    generator = torch.Generator(device=indexed_device).manual_seed(20_260_911)
    input_width = 4 * path_width
    output_width = path_width
    paths = (
        IndexedLinearPath(
            0,
            0,
            coefficient=1.0 / math.sqrt(3.0),
            path_width=path_width,
        ),
    )
    weights = _make_weights(paths, device=indexed_device, generator=generator)
    species = torch.tensor((0, 2, 1, 0, 1, 2, 0), dtype=torch.int32, device=indexed_device)
    species = species.repeat(10)[:65].contiguous()
    bound = prepare_indexed_linear(
        weights,
        paths,
        input_width=input_width,
        output_width=output_width,
    ).bind(species)
    source = torch.randn(
        (species.shape[0], input_width),
        dtype=torch.float32,
        device=indexed_device,
        generator=generator,
        requires_grad=True,
    )
    grad_output = torch.randn(
        (species.shape[0], output_width),
        dtype=torch.float32,
        device=indexed_device,
        generator=generator,
    )
    compiled = torch.compile(bound, fullgraph=True)

    try:
        actual = compiled(source)
        (actual_dx,) = torch.autograd.grad(actual, source, grad_output)
    finally:
        torch.compiler.reset()

    expected = _strict_fp32(
        lambda: _indexed_reference(
            source.detach(),
            species,
            weights,
            paths,
            output_width=output_width,
        )
    )
    expected_dx = _strict_fp32(
        lambda: _indexed_dx_reference(
            grad_output,
            species,
            weights,
            paths,
            input_width=input_width,
        )
    )
    _assert_bf16x6_close(actual, expected)
    _assert_bf16x6_close(actual_dx, expected_dx)
    assert torch.count_nonzero(actual_dx[:, output_width:]) == 0


@pytest.mark.parametrize("path_width", _PATH_WIDTHS)
def test_one_prepared_plan_reuses_dynamic_row_extents_for_forward_and_dx(
    indexed_device: torch.device,
    path_width: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep rows/tasks symbolic and reuse each direction's native compile entry."""
    generator = torch.Generator(device=indexed_device).manual_seed(20_260_912 + path_width)
    # Seven blocks makes this test's forward/dX compile keys unique, so a
    # prior qualification test cannot hide the first native compilation.
    input_width = 7 * path_width
    output_width = path_width
    paths = (IndexedLinearPath(0, 0, path_width=path_width),)
    weights = _make_weights(paths, device=indexed_device, generator=generator)
    plan = prepare_indexed_linear(
        weights,
        paths,
        input_width=input_width,
        output_width=output_width,
    )
    pattern = torch.tensor((0, 2, 1, 0, 1, 2, 0), dtype=torch.int32, device=indexed_device)

    major, minor = torch.cuda.get_device_capability(indexed_device)
    native = importlib.import_module(
        f"nvalchemi_models.models.mace._kernels.sm{major}{minor}.indexed_skip"
    )
    native_compile = native.cute.compile
    compile_calls = 0

    def counted_compile(*args: object, **kwargs: object) -> object:
        nonlocal compile_calls
        compile_calls += 1
        return native_compile(*args, **kwargs)

    monkeypatch.setattr(native.cute, "compile", counted_compile)
    compiles_after_first_extent: int | None = None

    for extent_index, rows in enumerate((65, 129)):
        species = pattern.repeat((rows + pattern.numel() - 1) // pattern.numel())[:rows]
        species = species.contiguous()
        bound = plan.bind(species)
        source = torch.randn(
            (rows, input_width),
            dtype=torch.float32,
            device=indexed_device,
            generator=generator,
            requires_grad=True,
        )
        grad_output = torch.randn(
            (rows, output_width),
            dtype=torch.float32,
            device=indexed_device,
            generator=generator,
        )
        expected = _strict_fp32(
            lambda source=source, species=species: _indexed_reference(
                source.detach(),
                species,
                weights,
                paths,
                output_width=output_width,
            )
        )
        expected_dx = _strict_fp32(
            lambda grad_output=grad_output, species=species: _indexed_dx_reference(
                grad_output,
                species,
                weights,
                paths,
                input_width=input_width,
            )
        )

        actual = bound(source)
        (actual_dx,) = torch.autograd.grad(actual, source, grad_output)

        _assert_bf16x6_close(actual, expected)
        _assert_bf16x6_close(actual_dx, expected_dx)
        assert bound.runtime_info().rows == rows
        if extent_index == 0:
            # Forward and dX have different static matrix shapes and therefore
            # own one native entry each.
            assert compile_calls == 2
            compiles_after_first_extent = compile_calls
        else:
            assert compiles_after_first_extent is not None
            assert compile_calls == compiles_after_first_extent
