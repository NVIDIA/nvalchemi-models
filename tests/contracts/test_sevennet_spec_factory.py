# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public SevenNet spec construction without model allocation."""

from __future__ import annotations

import pytest

from nvalchemi_models.models import sevennet
from nvalchemi_models.models.sevennet import SevenNetConfig, SevenNetModel, make_spec
from nvalchemi_models.models.sevennet import model as sevennet_model


def test_make_spec_is_public_and_describes_metadata_without_model_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SevenNetConfig(atomic_numbers=(1, 8), hidden_channels=4)

    def reject_model_allocation(*args: object, **kwargs: object) -> None:
        raise AssertionError("make_spec must not allocate a SevenNetModel")

    monkeypatch.setattr(SevenNetModel, "__init__", reject_model_allocation)
    spec = make_spec(config)

    assert sevennet.make_spec is make_spec
    assert sevennet_model.make_spec is make_spec
    assert "make_spec" in sevennet.__all__
    assert "make_spec" in sevennet_model.__all__
    assert spec.representation.name == "ordinary"
    assert "task_index" not in spec.required_inputs
    assert spec.outputs["energy"].tensor.shape == "[B,1]"
    assert not hasattr(spec, "family")


def test_make_spec_keeps_omni_and_nano_task_contracts_distinct() -> None:
    nano = make_spec(SevenNetConfig(atomic_numbers=(1,), hidden_channels=4))
    omni = make_spec(
        SevenNetConfig(
            atomic_numbers=(1,),
            hidden_channels=4,
            task_names=("omat", "mpa"),
        )
    )

    assert nano.representation.name == "ordinary"
    assert "task_index" not in nano.required_inputs
    assert omni.representation.name == "multimodal"
    assert "task_index" in omni.required_inputs
    assert omni.conditioning["task_index"].omission == "forbidden"
    assert omni.conditioning["task_index"].domain == "integer task index in [0, 2)"


def test_model_stores_the_spec_produced_by_the_public_factory(
    naive_sevennet_backend: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SevenNetConfig(atomic_numbers=(1,), hidden_channels=4)
    expected = make_spec(config)
    calls: list[SevenNetConfig] = []

    def tracked_factory(actual_config: SevenNetConfig):
        calls.append(actual_config)
        return expected

    monkeypatch.setattr(sevennet_model, "make_spec", tracked_factory)
    model = SevenNetModel(config, device="cpu")

    assert calls == [config]
    assert model.spec is expected
