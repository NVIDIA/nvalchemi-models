# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only flattened-address ABI boundaries; no large tensors are allocated."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from nvalchemi_models.models.mace._kernels.reciprocal_pairs.pair_vjp.specs import (
    descriptor_spec,
)
from nvalchemi_models.models.mace._kernels.tensor_product.specs import (
    forward_spec_for_descriptor,
    vjp_spec_for_descriptor,
)

_KERNELS = Path(__file__).resolve().parents[6] / "nvalchemi_models" / "models" / "mace" / "_kernels"


def _validate(**kwargs: object) -> None:
    validation = importlib.import_module("nvalchemi_models.models.mace._kernels._validation")
    validation._validate_mace_address_ranges(**kwargs)


@pytest.mark.parametrize(
    ("descriptor", "channels", "node_limit", "pair_limit"),
    (
        ("simple_l3_c96", 96, 1_398_101, 5_592_405),
        ("simple_l3_c128", 128, 1_048_575, 4_194_303),
        ("mixed_l3_c128", 128, 419_430, 1_677_721),
    ),
)
@pytest.mark.parametrize(
    "spec_factory", (forward_spec_for_descriptor, vjp_spec_for_descriptor, descriptor_spec)
)
def test_canonical_node_output_and_pair_weight_boundaries(
    descriptor: str,
    channels: int,
    node_limit: int,
    pair_limit: int,
    spec_factory: object,
) -> None:
    """A scalar-int32-only guard misses the first unsafe canonical matrix row."""
    spec = spec_factory(descriptor, channels)
    _validate(spec=spec, node_count=node_limit, pair_count=pair_limit, edge_count=0)
    with pytest.raises(ValueError, match="node outputs.*flattened-address"):
        _validate(spec=spec, node_count=node_limit + 1, pair_count=0, edge_count=0)
    with pytest.raises(ValueError, match="pair weights.*flattened-address"):
        _validate(spec=spec, node_count=0, pair_count=pair_limit + 1, edge_count=0)


@pytest.mark.parametrize(
    ("width_name", "count_name", "pair_features", "label"),
    (
        ("node_width", "node_count", False, "node features"),
        ("output_width", "node_count", False, "node outputs"),
        ("weight_width", "pair_count", False, "pair weights"),
        ("edge_width", "edge_count", False, "directed edge features"),
        ("edge_width", "pair_count", True, "pair features"),
    ),
)
def test_every_matrix_width_is_guarded_independently(
    width_name: str, count_name: str, pair_features: bool, label: str
) -> None:
    """No matrix may accidentally rely on another, wider canonical operand."""
    widths = dict(node_width=1, output_width=1, weight_width=1, edge_width=1)
    widths[width_name] = 16
    kwargs = dict(
        spec=SimpleNamespace(**widths),
        node_count=0,
        pair_count=0,
        edge_count=0,
        pair_features=pair_features,
    )
    kwargs[count_name] = 134_217_727
    _validate(**kwargs)
    kwargs[count_name] = 134_217_728
    with pytest.raises(ValueError, match=f"{label}.*flattened-address"):
        _validate(**kwargs)


@pytest.mark.parametrize("count_name", ("edge_count", "row_pointer_count"))
def test_scalar_topology_extents_have_exact_int32_boundary(count_name: str) -> None:
    """Even unit-width edge indices and row boundaries need an int32 extent."""
    kwargs = dict(
        spec=SimpleNamespace(node_width=1, output_width=1, weight_width=1, edge_width=1),
        node_count=0,
        pair_count=0,
        edge_count=0,
        pair_features=True,
    )
    kwargs[count_name] = 2_147_483_647
    _validate(**kwargs)
    kwargs[count_name] = 2_147_483_648
    with pytest.raises(ValueError, match="flattened-address"):
        _validate(**kwargs)


@pytest.mark.parametrize("pair_features", (False, True))
def test_padded_pair_weight_output_is_checked_independently(pair_features: bool) -> None:
    """A tiny physical pair count must not allow an oversized padded dWeight."""
    kwargs = dict(
        spec=descriptor_spec("mixed_l3_c128", 128),
        node_count=1,
        pair_count=1,
        edge_count=2,
        pair_features=pair_features,
    )
    _validate(**kwargs)
    _validate(**kwargs, output_pair_count=1_677_721)
    with pytest.raises(ValueError, match="pair weight outputs.*flattened-address"):
        _validate(**kwargs, output_pair_count=1_677_722)


@pytest.mark.parametrize(
    ("filename", "function", "allocation", "extra_keywords"),
    (
        ("tensor_product/forward.py", "_validate_inputs", None, {"row_pointer_count"}),
        (
            "tensor_product/forward.py",
            "run_receiver_owned_forward",
            "torch.empty",
            {"row_pointer_count"},
        ),
        ("tensor_product/backward.py", "_validate_launch", None, set()),
        ("tensor_product/backward.py", "run_edge_owned_vjp", "torch.zeros_like", set()),
        ("tensor_product/backward.py", "run_pair_owned_vjp", "torch.zeros_like", set()),
        (
            "tensor_product/i1_fused/forward.py",
            "run_i1_fused_pair_feature_forward",
            "torch.empty",
            {"row_pointer_count"},
        ),
        (
            "reciprocal_pairs/pair_vjp/_cute.py",
            "run_pair_weight_vjp",
            "torch.empty",
            {"output_pair_count"},
        ),
    ),
)
def test_host_boundaries_guard_metadata_before_output_allocation(
    filename: str, function: str, allocation: str | None, extra_keywords: set[str]
) -> None:
    """GPU-free wiring contract: no launcher may omit or delay the ABI guard."""
    tree = ast.parse((_KERNELS / filename).read_text(encoding="utf-8"))
    launch = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function
    )
    calls = [node for node in ast.walk(launch) if isinstance(node, ast.Call)]
    guards = [node for node in calls if ast.unparse(node.func) == "_validate_mace_address_ranges"]
    assert len(guards) == 1, f"{function} must guard its flattened-address metadata"
    assert {"spec", "node_count", "pair_count", "edge_count", "pair_features"} | extra_keywords <= {
        keyword.arg for keyword in guards[0].keywords
    }
    if allocation is not None:
        allocations = [node for node in calls if ast.unparse(node.func) == allocation]
        assert allocations
        assert guards[0].lineno < min(node.lineno for node in allocations)
