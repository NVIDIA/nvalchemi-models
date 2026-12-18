# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay captured AIMNet2-NSE predictors with updated static inputs."""

from __future__ import annotations

import pytest
import torch
from torch._inductor import config as inductor_config

from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor
from tests._support.families import AIMNET2
from tests._support.families.aimnet2 import (
    canonical_aimnet2_outputs,
    make_optimized_aimnet2,
    require_optimized_aimnet2,
)
from tests._support.family_test_data import TWO_ATOM_PERIODIC

_REQUEST = PotentialRequest(("energy", "forces", "stress", "charges", "spin_charges"))
_TOLERANCES = {"rtol": 1e-3, "atol": 1e-5}


@pytest.mark.cuda
@pytest.mark.compile
@pytest.mark.parametrize("mode", ("canonical", "optimized"))
@inductor_config.patch({"triton.cudagraphs": False})
def test_nse_compiled_predictor_replays_cuda_graph_with_changed_inputs(mode: str) -> None:
    device = torch.device("cuda")
    if mode == "optimized":
        require_optimized_aimnet2(device, variant="aimnet2-nse")
    torch.manual_seed(1729)
    model = make_optimized_aimnet2(device)
    first = AIMNET2.encode(TWO_ATOM_PERIODIC, device, "lattice_shifts")
    first["charge"].fill_(0.25)
    first["spin"].fill_(1.0)
    second = {**first, "positions": first["positions"].clone()}
    second["positions"][1, 0] += 0.4
    second["cell"] = first["cell"] * 1.1
    second["charge"] = first["charge"].new_full((1,), -0.4)
    second["spin"] = first["spin"].new_full((1,), -0.5)
    references = [canonical_aimnet2_outputs(model, batch, _REQUEST) for batch in (first, second)]
    for name in _REQUEST.outputs:
        assert not torch.allclose(references[0][name], references[1][name], **_TOLERANCES), name

    static = {name: value.clone() for name, value in first.items()}
    execution = prepare_execution(model, mode=mode)
    with torch.no_grad():
        predictor = make_predictor(execution, static, _REQUEST, compile_derivatives=True)
    assert predictor.report.mode == mode
    if mode == "optimized":
        assert predictor.report.selected_implementations == ("cute", "cute")

    # Warm the compiled derivative and external launches on the capture stream.
    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    with torch.no_grad(), torch.cuda.stream(stream):
        for _ in range(3):
            predictor(static)
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
        assert torch.cuda.is_current_stream_capturing()
        captured = predictor(static)

    for batch, expected in zip((first, second), references, strict=True):
        for name in ("positions", "cell", "charge", "spin"):
            static[name].copy_(batch[name])
        graph.replay()
        for name in _REQUEST.outputs:
            assert not captured[name].requires_grad
            torch.testing.assert_close(captured[name], expected[name], **_TOLERANCES)
