# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools

import pytest
import torch

from nvalchemi_models.models.pet._layers import PETTransformer
from nvalchemi_models.models.pet._neighbors import _AttentionLayout

_NORMS = {"rms_norm": "RMSNorm", "layer_norm": "LayerNorm"}
_ACTIVATIONS = {"swiglu": "SwiGLU", "silu": "SiLU"}
_TRANSFORMER_TYPES = {"pre_ln": "PreLN", "post_ln": "PostLN"}


def _full_layout(bias: torch.Tensor) -> _AttentionLayout:
    """Layout with one buffer row for every slot, padded ones included."""
    num_atoms, width = bias.shape[0], bias.shape[-1]
    atoms = torch.arange(num_atoms)
    edge_rows = torch.arange(num_atoms * (width - 1)).view(num_atoms, -1)
    slots = atoms[:, None] * width + torch.arange(1, width)
    return _AttentionLayout(
        attention_bias=bias,
        unpack_indices=torch.cat((atoms[:, None], num_atoms + edge_rows), dim=1),
        pack_indices=torch.cat((atoms * width, slots.flatten())),
    )


class TestPETTransformer:
    @pytest.mark.parametrize(
        ("transformer_type", "d_node", "activation", "normalization"),
        list(itertools.product(_TRANSFORMER_TYPES, (16, 32), _ACTIVATIONS, _NORMS)),
    )
    @pytest.mark.parametrize("double_backward", [False, True])
    def test_matches_reference_transformer(
        self, transformer_type, d_node, activation, normalization, double_backward
    ):
        reference_module = pytest.importorskip("metatrain.pet.modules.transformer")
        torch.manual_seed(0)
        num_atoms, max_neighbors, d_model = 5, 6, 16
        reference = reference_module.Transformer(
            d_model,
            2,
            4,
            d_node,
            24,
            _NORMS[normalization],
            _ACTIVATIONS[activation],
            _TRANSFORMER_TYPES[transformer_type],
            1.3,
        )
        native = PETTransformer(
            2,
            d_model=d_model,
            d_node=d_node,
            d_feedforward=24,
            num_heads=4,
            temperature=1.3,
            normalization=normalization,
            activation=activation,
            transformer_type=transformer_type,
        )
        native.load_state_dict(reference.state_dict(), strict=True)

        node = torch.randn(num_atoms, d_node)
        edges = torch.randn(num_atoms, max_neighbors, d_model)
        factors = torch.rand(num_atoms, max_neighbors)
        factors[:, -2:] = 0.0  # two padded slots per atom
        token_factors = torch.cat((torch.ones(num_atoms, 1), factors), dim=1)
        reference_factors = token_factors[:, None, :].repeat(1, max_neighbors + 1, 1)
        bias = torch.log(token_factors.clamp_min(1e-15)).masked_fill(
            token_factors <= 0.0, float("-inf")
        )[:, None, None, :]

        reference_node, reference_edges = reference(
            node[:, None, :], edges, reference_factors, double_backward
        )
        native_node, native_edges = native(
            node, edges.flatten(0, 1), _full_layout(bias), double_backward=double_backward
        )
        native_edges = native_edges.view_as(edges)

        # The reference keeps a log(1e-15) bias on padded keys where we use
        # -inf; real outputs agree, padded edge outputs are never read.
        torch.testing.assert_close(native_node, reference_node.squeeze(1))
        torch.testing.assert_close(native_edges[:, :-2], reference_edges[:, :-2])

    def test_operation_paths_follow_module_names(self):
        native = PETTransformer(
            2,
            d_model=8,
            d_node=8,
            d_feedforward=8,
            num_heads=2,
            temperature=1.0,
            normalization="rms_norm",
            activation="silu",
            transformer_type="pre_ln",
        )
        seen = []

        def record(path):
            def attention(query, key, value, bias, scale, *, double_backward):
                seen.append(path)
                return value

            return attention

        paths = [f"trans.layers.{index}.attention" for index in range(2)]
        table = {path: record(path) for path in paths}
        module_names = {name for name, _ in native.named_modules(prefix="trans")}
        assert all(path in module_names for path in paths)

        bias = torch.zeros(3, 1, 1, 5)
        native(
            torch.randn(3, 8),
            torch.randn(12, 8),
            _full_layout(bias),
            double_backward=False,
            operation_table=table,
            operation_path="trans",
        )
        assert seen == paths
