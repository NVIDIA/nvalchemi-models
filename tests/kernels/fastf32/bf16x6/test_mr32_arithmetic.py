# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute the device arithmetic composition with a scalar CPU MMA backend.

These checks exercise the actual kernel statements and IEEE FP32 folds. They
do not simulate tensor-core internal precision or replace GPU qualification.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_CORE = Path(__file__).resolve().parents[4] / "nvalchemi_models/_kernels/fastf32"


class _Fragment:
    def __init__(self, values, state=None):
        self.values = np.asarray(values, dtype=np.float32)
        self.state = state if state is not None else SimpleNamespace(pending=False)

    @property
    def shape(self):
        return self.values.shape

    def _readable(self):
        assert not self.state.pending, "WGMMA accumulator read/reset before wait_group(0)"

    def fill(self, value):
        self._readable()
        self.values.fill(value)

    def load(self):
        self._readable()
        return self.values.copy()

    def store(self, values):
        self._readable()
        self.values[...] = values

    def __getitem__(self, coordinate):
        self._readable()
        if isinstance(coordinate, int):
            return self.values.reshape(-1)[coordinate]
        if isinstance(coordinate, tuple):
            coordinate = tuple(slice(None) if item is None else item for item in coordinate)
        value = self.values[coordinate]
        return _Fragment(value, self.state) if isinstance(value, np.ndarray) else value

    def __setitem__(self, coordinate, value):
        self._readable()
        if isinstance(coordinate, int):
            self.values.reshape(-1)[coordinate] = value
        else:
            self.values[coordinate] = value


def _backend(*, asynchronous=False):
    pending = []

    def gemm(_mma, destination, a, b, source, **_metadata):
        # One nonzero product per K16 slice makes the instruction sum exact.
        product = a.values.astype(np.float64) * b.values.astype(np.float64)
        destination.values[...] = np.asarray(source.values + product, dtype=np.float32)
        if asynchronous:
            destination.state.pending = True
            pending.append(destination.state)

    def wait_group(count):
        assert count == 0
        for state in pending:
            state.pending = False
        pending.clear()

    def add(left, right, *, ftz, rounding=None, fastmath=None):
        assert ftz is False
        assert rounding == "rn" or fastmath is False
        return np.asarray(np.asarray(left, dtype=np.float64) + right, dtype=np.float32)

    def append_ones(fragment):
        return _Fragment(np.expand_dims(fragment.values, -1), fragment.state)

    return SimpleNamespace(
        gemm=gemm,
        append_ones=append_ones,
        size=lambda fragment, mode=None: (
            fragment.values.size if mode is None else fragment.shape[mode[0]]
        ),
        idx2crd=lambda index, shape: np.unravel_index(index, shape),
        math=SimpleNamespace(add=add, RoundingMode=SimpleNamespace(NEAREST_EVEN="rn")),
        nvgpu=SimpleNamespace(
            warpgroup=SimpleNamespace(
                fence=lambda: None,
                commit_group=lambda: None,
                wait_group=wait_group,
            )
        ),
    )


def _execute(nodes, namespace):
    tree = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(tree, "<device arithmetic composition>", "exec"), namespace)  # noqa: S102


def _namespace(*, asynchronous=False):
    namespace = {
        "Any": object,
        "cute": _backend(asynchronous=asynchronous),
        "cutlass": SimpleNamespace(range_constexpr=range, const_expr=lambda value: value),
        "tiled_mma": None,
    }
    tree = ast.parse((_CORE / "bf16x6/mma.py").read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    for function in functions:
        function.decorator_list = []
    _execute(functions, namespace)
    return namespace


def _kernel_tree(architecture):
    return ast.parse((_CORE / architecture / "grouped_gemm.py").read_text())


def _mma_loop(architecture):
    return next(
        node
        for node in ast.walk(_kernel_tree(architecture))
        if isinstance(node, ast.For)
        and ast.unparse(node.target) == "k_block"
        and any(
            isinstance(call, ast.Call) and ast.unparse(call.func).startswith("accumulate_bf16x6")
            for call in ast.walk(node)
        )
    )


def _operands(namespace, *, blocks, n_repeats=1):
    namespace.update(
        num_k_blocks=blocks,
        partial=_Fragment(np.zeros((1, 1, 1))),
        accumulators=_Fragment(np.full((1, 1, n_repeats), 16_777_216.0)),
        tArA0=_Fragment(np.ones((1, 1, blocks))),
        tArA1=_Fragment(np.full((1, 1, blocks), 1 / 1024)),
        tArA2=_Fragment(np.zeros((1, 1, blocks))),
    )
    for prefix, rank in (("tCrB", 3), ("tBsB", 4)):
        shape = (1, n_repeats, blocks) + ((1,) if rank == 4 else ())
        for band in range(3):
            namespace[f"{prefix}{band}"] = _Fragment(
                np.ones(shape) if band == 0 else np.zeros(shape)
            )


def test_additive_residual_helper_retains_only_the_five_correction_products():
    namespace = _namespace()
    residual = namespace.get("accumulate_bf16x6_residual")
    assert callable(residual), "MR32 requires an additive five-product helper"
    accumulator = _Fragment([0.0])
    operands = [_Fragment([value]) for value in (2, 3, 5, 7, 11, 13)]
    residual(None, accumulator, *operands)
    assert accumulator.load().item() == 137.0
    namespace["accumulate_bf16x6_tile"](None, accumulator, *operands)
    assert accumulator.load().item() == 288.0  # Existing six-product ABI still adds 151.


@pytest.mark.parametrize("blocks", (2, 4))
def test_sm80_k16_partials_preserve_corrections_before_the_long_sum(blocks):
    namespace = _namespace()
    _operands(namespace, blocks=blocks, n_repeats=2)
    _execute([_mma_loop("sm80")], namespace)
    # Each (1 + 2^-10) K16 partial rounds the long sum upward by two.
    np.testing.assert_array_equal(
        namespace["accumulators"].load(),
        [[[16_777_216.0 + 2 * blocks] * 2]],
    )


@pytest.mark.parametrize("block_k,expected", ((32, 16_777_220.0), (64, 16_777_220.0)))
@pytest.mark.parametrize("contributions", (1, 3))
def test_sm90_partial_folds_retire_wgmma_and_keep_transport_granularity(
    block_k,
    expected,
    contributions,
):
    namespace = _namespace(asynchronous=True)
    _operands(namespace, blocks=block_k // 16)
    namespace["partial"].fill(123.0)
    namespace.update(
        self=SimpleNamespace(block_k=block_k, fp16x3=False), consumer_state=SimpleNamespace(index=0)
    )
    loop = _mma_loop("sm90")
    # Retain production coordinates and all arithmetic/synchronization from the
    # fence onward; A packing and TMA transport are outside this CPU backend.
    fence = next(i for i, node in enumerate(loop.body) if "warpgroup.fence()" in ast.unparse(node))
    loop.body = loop.body[:2] + loop.body[fence:]
    k_tile = next(
        node
        for node in ast.walk(_kernel_tree("sm90"))
        if isinstance(node, ast.For)
        and ast.unparse(node.target) == "k_tile"
        and any("warpgroup.wait_group" in ast.unparse(child) for child in node.body)
    )
    loop_index = next(
        i
        for i, node in enumerate(k_tile.body)
        if isinstance(node, ast.For) and ast.unparse(node.target) == "k_block"
    )
    initial_reset = [
        node for node in k_tile.body[:loop_index] if ast.unparse(node).startswith("partial.fill(")
    ]
    tail = []
    for node in k_tile.body[loop_index + 1 :]:
        if "consumer_release" in ast.unparse(node):
            break
        tail.append(node)
    for _ in range(contributions):
        _execute([*initial_reset, loop, *tail], namespace)
    assert (
        namespace["accumulators"].load().item()
        == 16_777_216.0 + (expected - 16_777_216.0) * contributions
    )


def test_explicit_outer_fold_preserves_fp32_subnormals():
    namespace = _namespace()
    _operands(namespace, blocks=2, n_repeats=2)
    namespace["accumulators"].fill(0.0)
    namespace["tArA0"].fill(2.0**-70)
    namespace["tArA1"].fill(0.0)
    namespace["tCrB0"].fill(2.0**-70)
    _execute([_mma_loop("sm80")], namespace)
    np.testing.assert_array_equal(namespace["accumulators"].load(), [[[2.0**-139] * 2]])
