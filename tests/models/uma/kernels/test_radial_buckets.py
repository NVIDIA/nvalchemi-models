# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Host arithmetic checks for the source-node bucket boundaries."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

_KERNEL = (
    Path(__file__).resolve().parents[4]
    / "nvalchemi_models/models/uma/_kernels/sm90/radial_wigner/split.py"
)


def _bucket_index():
    # Execute the production integer helper without importing GPU-only CuTe.
    # This tests the threshold arithmetic, not device integer code generation.
    module = ast.parse(_KERNEL.read_text())
    owner = next(node for node in module.body if isinstance(node, ast.ClassDef))
    method = next(node for node in owner.body if getattr(node, "name", None) == "_bucket")
    method.decorator_list = []
    namespace = {"cutlass": SimpleNamespace(Int64=int, Int32=int, const_expr=bool)}
    exec(  # noqa: S102 - Only the repository's integer helper is evaluated.
        compile(ast.Module(body=[method], type_ignores=[]), str(_KERNEL), "exec"),
        namespace,
    )
    return namespace["_bucket"]


@pytest.mark.parametrize("buckets", range(1, 9))
@pytest.mark.parametrize("nodes", (1, 2, 3, 7, 65, 1820, 1821, 6000, 100000, 2**31 - 1))
def test_source_bucket_thresholds_equal_exact_integer_partition(buckets, nodes):
    # Probe both sides of every range boundary, including empty buckets and
    # products wider than signed int32. The reference is the defining quotient.
    assert _KERNEL.is_file(), "The stable radial bucket implementation is missing"
    bucket_index = _bucket_index()
    values = {0, nodes - 1, nodes // 2}
    for bucket in range(buckets + 1):
        threshold = (bucket * nodes + buckets - 1) // buckets
        values.update(
            value for value in (threshold - 1, threshold, threshold + 1) if 0 <= value < nodes
        )
    for source in values:
        assert (
            bucket_index(SimpleNamespace(buckets=buckets), source, nodes)
            == source * buckets // nodes
        )
