# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete optimized MACE calculations reuse symbolic edge-count variants."""

import pytest
import torch

import nvalchemi_models.compilation as compilation
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests._support.model_api import batch as periodic_batch
from tests.models.mace.test_optimized_geometry import _execution
from tests.models.mace.test_optimized_owner import backend as _owner_backend


@pytest.fixture
def backend(monkeypatch):
    yield from _owner_backend.__wrapped__(monkeypatch)


@pytest.mark.parametrize(
    "counts", ((2, 4, 6, 2, 4), (1, 1, 1, 1, 1)), ids=("dynamic_even", "singleton_pair")
)
def test_complete_calculation_reuses_one_variant_for_live_reciprocal_edge_counts(
    backend, monkeypatch, counts
):
    """Only GPU pack setup/backend execution are doubled, not FX or guard reuse."""
    graphs = []

    def compile_graph(graph, **kwargs):
        graphs.append(graph)
        return torch.compile(graph, backend="eager", fullgraph=True, dynamic=True)

    monkeypatch.setattr(compilation, "create_compiled_runner", compile_graph)
    batch = periodic_batch()
    example = {
        **batch,
        "edge_index": batch["edge_index"].repeat(1, counts[0]),
        "edge_shifts": batch["edge_shifts"].repeat(counts[0], 1),
    }
    predictor = make_predictor(
        _execution(),
        example,
        PotentialRequest(("energy", "forces", "stress")),
        compile_derivatives=True,
        auto_convert_inputs=True,
    )
    # General MD counts E=4,8,12 must share a variant. P=1 (E=2) is also
    # supported/reused, separately: Torch specializes singleton slice strides.
    # Zero-edge graphs are deliberately not a supported reuse case.
    changes = ((1.0, 1), (1.2, 2), (0.9, 0), (1.1, 3), (1.0, 1))
    for count, (factor, image) in zip(counts, changes, strict=True):
        live = {
            **batch,
            "edge_index": batch["edge_index"].flip(1).repeat(1, count),
            "edge_shifts": batch["edge_shifts"].flip(0).repeat(count, 1) * image,
            "cell": batch["cell"] * factor,
        }
        result = predictor(live)
        d = live["positions"][1] - live["positions"][0] + image * live["cell"][0, 0]
        model = predictor._model.packs.model
        scale = model.scale.detach()
        torch.testing.assert_close(
            result["energy"], (2 * count * scale * d.square().sum() + model.offset).reshape(1, 1)
        )
        torch.testing.assert_close(
            result["forces"], count * torch.stack((4 * scale * d, -4 * scale * d))
        )
        torch.testing.assert_close(
            result["stress"],
            (count * 4 * scale * torch.outer(d, d) / torch.linalg.det(live["cell"][0]).abs())[None],
        )
        assert all(not value.requires_grad for value in result.values())
    assert len(graphs) == 1
