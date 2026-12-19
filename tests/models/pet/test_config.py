# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pydantic
import pytest

from nvalchemi_models.models.pet import PETConfig


class TestPETConfig:
    def test_default_hyperparameters(self):
        config = PETConfig(atomic_numbers=(1, 6, 8))
        assert (config.d_pet, config.d_node, config.d_head, config.d_feedforward) == (
            128,
            256,
            128,
            256,
        )
        assert (config.num_heads, config.num_attention_layers, config.num_gnn_layers) == (8, 2, 2)
        assert config.cutoff == 4.5 and config.cutoff_width == 0.5
        assert config.num_species == 3
        assert config.head_dim == 16

    def test_is_frozen(self):
        config = PETConfig(atomic_numbers=(1,))
        with pytest.raises(pydantic.ValidationError):
            config.cutoff = 5.0

    def test_rejects_unknown_fields(self):
        with pytest.raises(pydantic.ValidationError):
            PETConfig(atomic_numbers=(1,), zbl=True)

    def test_rejects_indivisible_heads(self):
        with pytest.raises(pydantic.ValidationError, match="divisible"):
            PETConfig(atomic_numbers=(1,), d_pet=100, num_heads=8)

    @pytest.mark.parametrize("numbers", [(), (6, 1), (1, 1), (0, 1)])
    def test_rejects_invalid_atomic_numbers(self, numbers):
        with pytest.raises(pydantic.ValidationError):
            PETConfig(atomic_numbers=numbers)

    def test_rejects_mismatched_reference_energies(self):
        with pytest.raises(pydantic.ValidationError, match="self_atomic_energies"):
            PETConfig(atomic_numbers=(1, 6), self_atomic_energies=(-13.6,))

    def test_rejects_width_not_below_cutoff(self):
        with pytest.raises(pydantic.ValidationError, match="cutoff_width"):
            PETConfig(atomic_numbers=(1,), cutoff=1.0, cutoff_width=1.0)

    def test_unimplemented_features_raise(self):
        with pytest.raises(NotImplementedError):
            PETConfig(atomic_numbers=(1,), featurizer_type="residual")

    def test_adaptive_cutoffs_default_to_solver(self):
        assert PETConfig(atomic_numbers=(1,)).num_neighbors_adaptive is None
        config = PETConfig(atomic_numbers=(1,), cutoff=8.0, num_neighbors_adaptive=24)
        assert config.adaptive_cutoff_method == "solver"
        assert config.adaptive_cutoff_width == 1.0

    @pytest.mark.parametrize("cutoff", [0.4, 0.5])
    def test_grid_adaptive_cutoff_needs_at_least_one_probe(self, cutoff):
        options = dict(atomic_numbers=(1,), cutoff=cutoff, cutoff_width=0.2)
        with pytest.raises(pydantic.ValidationError, match="grid adaptive cutoffs"):
            PETConfig(**options, num_neighbors_adaptive=1, adaptive_cutoff_method="grid")
        PETConfig(**options, adaptive_cutoff_method="grid")
        PETConfig(**options, num_neighbors_adaptive=1)

    def test_loads_legacy_adaptive_cutoff_width(self):
        config = PETConfig.model_validate({"atomic_numbers": (1,), "cutoff_width_adaptive": 0.75})
        dumped = config.model_dump()
        assert dumped["adaptive_cutoff_width"] == 0.75
        assert "cutoff_width_adaptive" not in dumped
