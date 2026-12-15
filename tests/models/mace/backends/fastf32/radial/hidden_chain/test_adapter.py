# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-safe lifecycle tests for the production SM80 hidden radial adapter."""

from __future__ import annotations

from typing import Any

import pytest
from torch import nn
from torch.nn import functional as F

import nvalchemi_models.models.mace._backends.fastf32.radial.hidden_chain.adapter as adapter
from nvalchemi_models.models.mace._backends.fastf32.reciprocal_pairs.adapter import (
    _PairRowsFullyConnectedNet,
)
from nvalchemi_models.nn._o3.nonlinear import FullyConnectedNet


class _PreparedRadial(_PairRowsFullyConnectedNet):
    """Stand in for the direct-pair radial wrapper."""

    def __init__(self, hs: list[int], act: Any) -> None:
        FullyConnectedNet.__init__(self, hs, act)


class _Interaction(nn.Module):
    def __init__(self, output_width: int) -> None:
        super().__init__()
        self.conv_tp_weights = _PreparedRadial([10, 64, 64, 64, output_width], F.silu)
        object.__setattr__(self.conv_tp_weights, "_fastf32_direct_pair_features", True)
        self.conv_tp_weights.requires_grad_(False)
        self.conv_tp_weights.eval()


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.interactions = nn.ModuleList((_Interaction(512), _Interaction(1280)))


def test_wrapper_reuses_every_registered_child() -> None:
    source = _PreparedRadial([10, 64, 64, 64, 512], F.silu)
    source.requires_grad_(False)
    source.eval()
    children = tuple(source.children())

    wrapper = adapter._HiddenRadialMLP.from_source(source, object())

    assert isinstance(wrapper, _PairRowsFullyConnectedNet)
    assert tuple(wrapper.children()) == children
    assert all(
        wrapper.get_parameter(f"layer{index}.weight")
        is source.get_parameter(f"layer{index}.weight")
        for index in range(4)
    )
    assert tuple(wrapper.state_dict()) == tuple(source.state_dict())


def test_native_preflight_and_composable_source_use_distinct_root_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = FullyConnectedNet([10, 64, 64, 64, 512], F.silu)
    native.requires_grad_(False)
    native.eval()
    prepared = _PreparedRadial([10, 64, 64, 64, 512], F.silu)
    prepared.requires_grad_(False)
    prepared.eval()
    checked: list[nn.Module] = []
    monkeypatch.setattr(
        adapter,
        "_validate_hidden_layer_contract",
        lambda _name, source, _width: checked.append(source),
    )

    adapter._validate_native_hidden_layers("radial", native, 512)
    adapter._validate_hidden_layers("radial", prepared, 512)

    assert checked == [native, prepared]
    with pytest.raises(
        adapter._UnsupportedHiddenRadialConfiguration,
        match="native FullyConnectedNet",
    ):
        adapter._validate_native_hidden_layers("radial", prepared, 512)


def test_plain_fully_connected_net_is_not_a_composable_source() -> None:
    source = FullyConnectedNet([10, 64, 64, 64, 512], F.silu)
    source.requires_grad_(False)
    source.eval()

    with pytest.raises(
        adapter._UnsupportedHiddenRadialConfiguration,
        match="reciprocal-pair radial MLP",
    ):
        adapter._validate_hidden_layers("radial", source, 512)


@pytest.mark.parametrize("error_type", (RuntimeError, KeyboardInterrupt))
def test_installer_rolls_back_when_final_validation_raises(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
) -> None:
    model = _Model()
    modules_before = dict(model.named_modules())
    state_before = dict(model.state_dict(keep_vars=True))
    roots_before = tuple(interaction.conv_tp_weights for interaction in model.interactions)
    monkeypatch.setattr(adapter, "_validate_prerequisites", lambda _model: "sm80")
    monkeypatch.setattr(adapter, "_validate_source", lambda *_args: None)
    monkeypatch.setattr(adapter, "_prepare_plan", lambda *_args: object())

    def reject_final_validation(_model: nn.Module) -> Any:
        raise error_type("synthetic final validation failure")

    monkeypatch.setattr(
        adapter,
        "validate_fastf32_hidden_radial_chain",
        reject_final_validation,
    )

    with pytest.raises(error_type, match="synthetic final validation failure"):
        adapter.install_fastf32_hidden_radial_chain(model)

    assert tuple(interaction.conv_tp_weights for interaction in model.interactions) == roots_before
    assert dict(model.named_modules()).keys() == modules_before.keys()
    assert all(dict(model.named_modules())[name] is value for name, value in modules_before.items())
    assert dict(model.state_dict(keep_vars=True)).keys() == state_before.keys()
    assert all(
        dict(model.state_dict(keep_vars=True))[name] is value
        for name, value in state_before.items()
    )
    assert not hasattr(model, adapter._INSTALL_ATTRIBUTE)
