# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The force-vjp CUDA graph trains a subset of the parameters: all of them, the heads and the embedding, the heads only, one head tensor
(the backbone frozen). A graph train step runs end to end, the loss is finite and only the trainable parameters get a gradient."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.cuda

SUBSETS = ["all", "heads_and_embedding", "heads_only", "one_head_tensor"]


def _trainable(model, subset):
    names = [n for n, _ in model.named_parameters()]
    heads = [n for n in names if n.startswith("heads.")]
    embed = [n for n in names if n.startswith("model.embed_tokens")]
    return {
        "all": set(names),
        "heads_and_embedding": set(heads) | set(embed),
        "heads_only": set(heads),
        "one_head_tensor": {heads[-1]},
    }[subset]


def _loss(out):
    return sum(
        t.float().square().sum()
        for task in out.values()
        if isinstance(task, dict)
        for t in task.values()
        if torch.is_tensor(t) and t.is_floating_point() and t.requires_grad
    )


@pytest.mark.parametrize("subset", SUBSETS)
def test_a_graph_train_step_runs_with_a_trainable_subset(subset):
    from nvalchemi_models.models.chi.training import CompiledForceVjp, ForceVjpCudaGraph
    from tests.models.chi.conftest import make_synthetic_packed_batch
    from tests.models.chi.training.test_force_vjp import _two_slot_model

    model = _two_slot_model("cuda").train()
    keep = _trainable(model, subset)
    for name, p in model.named_parameters():
        p.requires_grad_(name in keep)
    CompiledForceVjp(compile=True, head_in_region="auto").apply(model)
    ForceVjpCudaGraph(force=True).apply(model)
    batch = make_synthetic_packed_batch(device="cuda")
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-9)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(model(batch))
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)
    for name, p in model.named_parameters():
        assert p.grad is None or name in keep, f"a frozen parameter got a gradient: {name}"
