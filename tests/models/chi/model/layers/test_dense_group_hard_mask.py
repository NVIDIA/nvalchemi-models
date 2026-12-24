# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The torch dense-group bias follows the fused list layer's contract."""

from __future__ import annotations

import pytest
import torch

from nvalchemi_models.models.chi._layers.attention.features import (
    LIST_HARD_MASK,
    smooth_dense_scores,
)
from tests.models.chi import _kernel_fixtures as kf


def test_dense_group_scores_values():
    """Inside the cutoff and below the taper: ``s + m (1 - env)``; beyond it (env == 0): the -1e4 mask, whatever s."""
    env = torch.tensor([1.0, 0.5, 1e-3, 0.0, 0.0], dtype=torch.float64).view(1, 1, 5)
    d = torch.tensor([0.0, 1.0, 2.0, 3.5, 9.0], dtype=torch.float64).view(1, 1, 5)
    s = torch.full((1, 1, 1, 5), 50.0, dtype=torch.float64)
    m = -23.0
    z = smooth_dense_scores(
        s, env, d, torch.tensor(3.0, dtype=torch.float64), min_value=m, delta=0.5
    )[0, 0, 0]
    torch.testing.assert_close(z[:3], 50.0 + m * (1.0 - env[0, 0, :3]))
    assert torch.all(z[3:] == LIST_HARD_MASK) and LIST_HARD_MASK == -1.0e4


def _model(reference: bool, state=None):
    from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
    from nvalchemi_models.models.chi._settings import ChiSettings

    cfg = kf.list_model_cfg(128, grad=False, dense_on=True)
    cfg.update(head_group_cutoff_init=[5.0, 3.0])  # most dense pairs beyond c1
    if not reference:
        # a list capacity below the fused list layer's 1024 (``ChiSettings.uses_list_attention``): the dense torch attention; a
        # 10-atom molecule's list holds far fewer images, so the function is the same
        cfg.update(lattice_max_neighbors=512)
    torch.manual_seed(0)
    model = ChiForAtomisticsBase(ChiSettings(**cfg)).double().eval()
    if state is not None:
        model.load_state_dict(state)
    return model


def _amplify(model) -> None:
    """Open the zero-init gate and blow up q.k (the QK-norm gains are shared by the heads: x6 on q and on k), as the
    trained H model's massive dense channels do."""
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for layer in model.model.layers:
            att = layer.self_attn
            att.rad_q.weight.copy_(
                torch.randn(att.rad_q.weight.shape, generator=g, dtype=torch.float64) * 0.1
            )
            att.q_norm.weight.mul_(6.0)
            att.k_norm.weight.mul_(6.0)


@pytest.fixture(autouse=True)
def _reference_route():
    from nvalchemi_models.models.chi._layers.attention import list_attention as ref_mod
    from nvalchemi_models.models.chi._layers.attention import state as las

    yield
    ref_mod.set_operand_rounding(True)
    las.set_keyside_dtype(None)


def _energy(model, batch) -> torch.Tensor:
    with torch.no_grad():
        return model(batch)["energy"]["energy"].double().reshape(-1)


def test_torch_dense_bias_equals_the_fused_list_layer_under_the_hard_mask():
    batch = kf.list_model_batch(10, 128, "molecule")
    torch_hard = _model(reference=False)
    _amplify(torch_hard)
    state = torch_hard.state_dict()
    kf.setup_list_reference("fp64")
    ref = _model(reference=True, state=state)
    e_ref = _energy(ref, batch)
    e_hard = _energy(torch_hard, batch)
    gap_hard = float((e_hard - e_ref).abs().max())
    print(f"|E_torch - E_reference|: hard mask {gap_hard:.3e} (E {float(e_ref.abs().max()):.3e})")
    # (the floor arm that showed the test's sensitivity went with lattice_bias_hard_mask=False, the helper-level
    # case above still separates the two)
    assert gap_hard <= 1e-6 * (1.0 + float(e_ref.abs().max())), gap_hard


def test_a_layout_outside_the_list_contract_takes_the_dense_attention_and_matches_the_list_layer(
    monkeypatch,
):
    """Which attention a layer runs is derived from its config (``ChiSettings.uses_list_attention``, no knob): the v3 list contract
    holds -> the fused list layer; a layout outside it (here a list capacity of 512) -> the dense torch attention, with no
    error. Pins both sides of that switch: the out-of-contract model never enters the fused list layer, and its energy
    equals the in-contract model's on a molecule whose list fits both capacities."""
    from nvalchemi_models.models.chi._network import ChiAttention

    batch = kf.list_model_batch(10, 128, "molecule")
    dense = _model(reference=False)
    _amplify(dense)
    state = dense.state_dict()
    kf.setup_list_reference("fp64")
    listed = _model(reference=True, state=state)
    assert (
        listed.config.uses_list_attention() and listed.config.list_attn_contract_violation() is None
    )
    assert not dense.config.uses_list_attention()
    assert "lattice_max_neighbors" in (dense.config.list_attn_contract_violation() or "")
    assert all(layer.self_attn.fused_list_attn for layer in listed.model.layers)
    assert not any(layer.self_attn.fused_list_attn for layer in dense.model.layers)

    calls = []
    real = ChiAttention._list_group_attention_fused

    def spy(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(ChiAttention, "_list_group_attention_fused", spy)
    e_dense = _energy(dense, batch)
    assert calls == [], "the out-of-contract layout entered the fused list layer"
    e_list = _energy(listed, batch)
    assert len(calls) == len(listed.model.layers), calls
    gap = float((e_dense - e_list).abs().max())
    assert gap <= 1e-6 * (1.0 + float(e_list.abs().max())), gap
