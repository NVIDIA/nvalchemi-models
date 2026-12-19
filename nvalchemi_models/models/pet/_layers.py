# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention, transformer, and message-passing modules for PET.

Every numerically heavy step looks up an optional replacement through
``operation_table`` before running its canonical PyTorch implementation.
The replacements apply per call.
"""

from __future__ import annotations

__all__ = (
    "PETAttention",
    "PETFeedForward",
    "PETGNNLayer",
    "PETTransformer",
    "PETTransformerLayer",
    "attention_core",
    "make_norm",
)

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from nvalchemi_models.nn._mlp import MLP

if TYPE_CHECKING:
    from nvalchemi_models.models.pet._neighbors import _AttentionLayout, _PackedNeighbors

OperationTable = Mapping[str, Callable[..., Any]]

# Atom chunk size for scaled dot-product attention when gradients are needed,
# based on CUDA's grid limit along the y and z axes.
MAX_CUDA_GRID_DIM = 65535


def _selected_operation(
    operation_table: OperationTable | None,
    operation_path: str | None,
    canonical: Callable[..., Any],
) -> Callable[..., Any]:
    """Select a path-local replacement or keep the canonical operation.

    Parameters
    ----------
    operation_table : mapping of str to callable or None
        Invocation-local alternatives supplied by prepared execution.
    operation_path : str or None
        Exact operation path for the current call, e.g.
        ``"gnn_layers.0.trans.layers.1.attention"``.
    canonical : callable
        The default PyTorch implementation.

    Returns
    -------
    callable
        The replacement registered under ``operation_path``, else
        ``canonical``.

    Notes
    -----
    Follows ``_selected_operation`` in ``nvalchemi_models/models/mace/_layers.py``.
    """
    if operation_table is None or operation_path is None:
        return canonical
    return operation_table.get(operation_path, canonical)


class _RMSNorm(nn.RMSNorm):
    """``nn.RMSNorm`` that computes the formula from plain ops in training.

    On CUDA, ``nn.RMSNorm`` runs a fused kernel whose double-backward formula
    takes concrete sizes, so tracing a training step (forces in the loss) with
    exact adaptive sizing's data-dependent ``N + E`` rows fails. Inference
    keeps the kernel; ``torch.compile`` lowers it to this same formula.
    """

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return super().forward(features)
        eps = torch.finfo(features.dtype).eps if self.eps is None else self.eps
        dims = tuple(range(-len(self.normalized_shape), 0))
        scale = torch.rsqrt(features.square().mean(dim=dims, keepdim=True) + eps)
        normalized = features * scale
        return normalized if self.weight is None else normalized * self.weight


def make_norm(kind: Literal["rms_norm", "layer_norm"], width: int) -> nn.Module:
    """Build the transformer normalization layer.

    Parameters
    ----------
    kind : {"rms_norm", "layer_norm"}
        Normalization type from :class:`PETConfig`.
    width : int
        Feature width.

    Returns
    -------
    torch.nn.Module
        ``RMSNorm`` (weight only) or ``LayerNorm`` (weight and bias).
    """
    if kind == "rms_norm":
        return _RMSNorm(width)
    return nn.LayerNorm(width)


def attention_core(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    scale: float,
    *,
    double_backward: bool,
) -> torch.Tensor:
    """Compute biased multi-head attention over one atom's tokens.

    This is the single numerical entry point for attention. A fused per-atom
    kernel replaces this function through the operation table.

    Parameters
    ----------
    query, key, value : torch.Tensor, shape (N, H, K+1, head_dim)
        Per-head projections.
    bias : torch.Tensor, shape (N, 1, 1, K+1)
        Additive log-cutoff key bias from :class:`_PreparedNeighbors`. Excluded
        keys are ``-inf``; the central key is always finite.
    scale : float
        Logit scale, ``1 / (sqrt(head_dim) * temperature)``.
    double_backward : bool
        Selects the explicit softmax path instead of SDPA: for a second
        derivative (training on forces), and for exact adaptive sizing, whose
        data-dependent token count the CUDA SDPA backward cannot compile.

    Returns
    -------
    torch.Tensor, shape (N, H, K+1, head_dim)
        Attention output.

    Notes
    -----
    The SDPA path splits CUDA batches along the atom dimension when ``N``
    exceeds ``MAX_CUDA_GRID_DIM`` and gradients are needed.
    """
    if double_backward:
        logits = (query @ key.transpose(-2, -1)) * scale + bias
        return logits.softmax(dim=-1).to(value.dtype) @ value

    if (
        query.is_cuda
        and query.size(0) > MAX_CUDA_GRID_DIM
        and torch.is_grad_enabled()
        and (query.requires_grad or key.requires_grad or value.requires_grad or bias.requires_grad)
    ):
        outputs = []
        for start in range(0, query.size(0), MAX_CUDA_GRID_DIM):
            chunk = slice(start, start + MAX_CUDA_GRID_DIM)
            outputs.append(
                F.scaled_dot_product_attention(
                    query[chunk], key[chunk], value[chunk], attn_mask=bias[chunk], scale=scale
                )
            )
        return torch.cat(outputs, dim=0)

    return F.scaled_dot_product_attention(query, key, value, attn_mask=bias, scale=scale)


class PETFeedForward(nn.Module):
    """Two-layer feed-forward block with SwiGLU or SiLU activation.

    Parameters
    ----------
    d_model : int
        Input and output width.
    d_feedforward : int
        Hidden width. SwiGLU doubles the input projection to produce the gate.
    activation : {"swiglu", "silu"}
        Hidden activation.
    """

    def __init__(
        self, d_model: int, d_feedforward: int, activation: Literal["swiglu", "silu"]
    ) -> None:
        super().__init__()
        self.activation = activation
        in_width = 2 * d_feedforward if activation == "swiglu" else d_feedforward
        self.w_in = nn.Linear(d_model, in_width)
        self.w_out = nn.Linear(d_feedforward, d_model)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward block.

        Parameters
        ----------
        features : torch.Tensor, shape (..., d_model)
            Normalized input features.

        Returns
        -------
        torch.Tensor, shape (..., d_model)
            Block output, without the residual.
        """
        hidden = self.w_in(features)
        if self.activation == "swiglu":
            value, gate = hidden.chunk(2, dim=-1)
            hidden = value * gate.sigmoid()
        else:
            hidden = F.silu(hidden)
        return self.w_out(hidden)


class PETAttention(nn.Module):
    """Multi-head self-attention over the central and neighbor tokens.

    Parameters
    ----------
    d_model : int
        Token width.
    num_heads : int
        Number of heads; must divide ``d_model``.
    temperature : float
        Divides the attention logits.
    """

    def __init__(self, d_model: int, num_heads: int, temperature: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / (self.head_dim**0.5 * temperature)
        self.input_linear = nn.Linear(d_model, 3 * d_model)
        self.output_linear = nn.Linear(d_model, d_model)

    def forward(
        self,
        tokens: torch.Tensor,
        layout: _AttentionLayout,
        *,
        double_backward: bool,
        operation_table: OperationTable | None = None,
        operation_path: str | None = None,
    ) -> torch.Tensor:
        """Apply self-attention to each atom's central token and neighbor-edge tokens.

        Parameters
        ----------
        tokens : torch.Tensor, shape (N+E, d_model)
            Normalized token buffer: central tokens, then packed edge rows.
        layout : _AttentionLayout
            Maps buffer rows to each atom's ``K+1`` attention slots.
        double_backward : bool
            Passed to :func:`attention_core`.
        operation_table : mapping of str to callable or None, optional
            Optional per-call operation replacements.
        operation_path : str or None, optional
            This module's path in ``operation_table``.

        Returns
        -------
        torch.Tensor, shape (N+E, d_model)
            Attention output in buffer order, without the residual.

        Notes
        -----
        The input and output projections run on packed rows so they process
        fewer tokens when the packed buffer is smaller than the padded attention
        layout. The projected queries, keys, and values are unpacked to
        ``[N, K+1]`` slots for attention, then the output is packed again.
        """
        qkv = self.input_linear(tokens)
        unpack_indices = layout.unpack_indices
        # Flatten the index map to gather one packed QKV row per attention slot.
        qkv = qkv.index_select(0, unpack_indices.flatten())
        # Group QKV by atom and slot: [N, K+1, 3*d_model].
        qkv = qkv.view(*unpack_indices.shape, qkv.shape[-1])
        qkv = qkv.unflatten(-1, (3, self.num_heads, self.head_dim))
        # Each of Q, K, and V has shape [N, num_heads, K+1, head_dim].
        query, key, value = qkv.transpose(1, 3).unbind(dim=2)

        core = _selected_operation(operation_table, operation_path, attention_core)
        # Exact sizing makes K' data dependent. The explicit softmax compiles
        # for any K'; the CUDA SDPA efficient-attention backward does not.
        explicit = double_backward or (layout.exact_rows and core is attention_core)
        attended = core(
            query, key, value, layout.attention_bias, self.scale, double_backward=explicit
        )

        attended = attended.transpose(1, 2).flatten(-2).flatten(0, 1)
        attended = attended.index_select(0, layout.pack_indices)
        return self.output_linear(attended)


class PETTransformerLayer(nn.Module):
    """One PET transformer layer over a central token and its edge tokens.

    Parameters
    ----------
    d_model : int
        Token width (``d_pet``).
    d_node : int
        Node-feature width. When it differs from ``d_model``, the node is
        contracted to a ``d_model`` central token before attention and the
        result is expanded back with a residual and a feed-forward block.
    d_feedforward : int
        Hidden width of the token feed-forward block.
    num_heads : int
        Attention heads.
    temperature : float
        Attention temperature.
    normalization : {"rms_norm", "layer_norm"}
        Normalization type.
    activation : {"swiglu", "silu"}
        Feed-forward activation.
    transformer_type : {"pre_ln", "post_ln"}
        Transformer variant: normalize each block's input (Pre-LN) or its
        residual sum (Post-LN).
    """

    def __init__(
        self,
        *,
        d_model: int,
        d_node: int,
        d_feedforward: int,
        num_heads: int,
        temperature: float,
        normalization: Literal["rms_norm", "layer_norm"],
        activation: Literal["swiglu", "silu"],
        transformer_type: Literal["pre_ln", "post_ln"],
    ) -> None:
        super().__init__()
        self.transformer_type = transformer_type
        self.attention = PETAttention(d_model, num_heads, temperature)
        self.norm_attention = make_norm(normalization, d_model)
        self.norm_mlp = make_norm(normalization, d_model)
        self.mlp = PETFeedForward(d_model, d_feedforward, activation)
        self.expanded_node_features = d_node != d_model
        if self.expanded_node_features:
            self.center_contraction = nn.Linear(d_node, d_model)
            self.center_expansion = nn.Linear(d_model, d_node)
            self.norm_center_features = make_norm(normalization, d_node)
            self.center_mlp = PETFeedForward(d_node, 2 * d_node, activation)
        else:
            self.center_contraction = None
            self.center_expansion = None
            self.norm_center_features = None
            self.center_mlp = None

    def forward(
        self,
        node: torch.Tensor,
        edges: torch.Tensor,
        layout: _AttentionLayout,
        *,
        double_backward: bool,
        operation_table: OperationTable | None = None,
        operation_path: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the node features and edge tokens.

        Parameters
        ----------
        node : torch.Tensor, shape (N, d_node)
            Node features.
        edges : torch.Tensor, shape (E, d_model)
            Packed edge tokens.
        layout : _AttentionLayout
            Token buffer layout and attention bias.
        double_backward : bool
            Whether attention must support a second derivative.
        operation_table : mapping of str to callable or None, optional
            Optional per-call operation replacements.
        operation_path : str or None, optional
            This layer's path prefix in ``operation_table``.

        Returns
        -------
        tuple of torch.Tensor
            Updated node features ``(N, d_node)`` and edge tokens ``(E, d_model)``.

        Notes
        -----
        In ``"pre_ln"``, the residuals and the feed-forward block update only
        the edges. Without node expansion, the new node is the raw attention
        output of the central token, with no residual. This matches the
        reference PET.
        """
        num_atoms = node.shape[0]
        center_contraction = self.center_contraction
        tokens = _concat_rows(
            node if center_contraction is None else center_contraction(node),
            edges,
            exact_rows=layout.exact_rows,
        )
        attention_path = None if operation_path is None else f"{operation_path}.attention"
        pre_ln = self.transformer_type == "pre_ln"
        attended = self.attention(
            self.norm_attention(tokens) if pre_ln else tokens,
            layout,
            double_backward=double_backward,
            operation_table=operation_table,
            operation_path=attention_path,
        )
        if pre_ln:
            new_center = attended[:num_atoms]
            edges = edges + attended[num_atoms:]
            edges = edges + self.mlp(self.norm_mlp(edges))
        else:
            tokens = self.norm_attention(tokens + attended)
            tokens = self.norm_mlp(tokens + self.mlp(tokens))
            new_center, edges = tokens[:num_atoms], tokens[num_atoms:]

        if self.expanded_node_features:
            node = node + self.center_expansion(new_center)
            node = node + self.center_mlp(self.norm_center_features(node))
        else:
            node = new_center
        return node, edges


class PETTransformer(nn.Module):
    """Stack of transformer layers inside one GNN layer.

    Parameters
    ----------
    num_layers : int
        Number of :class:`PETTransformerLayer` modules.
    **layer_options
        Keyword arguments forwarded to every :class:`PETTransformerLayer`.
    """

    def __init__(self, num_layers: int, **layer_options: Any) -> None:
        super().__init__()
        self.layers = nn.ModuleList(PETTransformerLayer(**layer_options) for _ in range(num_layers))

    def forward(
        self,
        node: torch.Tensor,
        edges: torch.Tensor,
        layout: _AttentionLayout,
        *,
        double_backward: bool,
        operation_table: OperationTable | None = None,
        operation_path: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run every transformer layer in order.

        Parameters
        ----------
        node : torch.Tensor, shape (N, d_node)
            Node features.
        edges : torch.Tensor, shape (E, d_model)
            Packed edge tokens.
        layout : _AttentionLayout
            Token buffer layout and attention bias.
        double_backward : bool
            Whether attention must support a second derivative.
        operation_table : mapping of str to callable or None, optional
            Optional per-call operation replacements.
        operation_path : str or None, optional
            This module's path prefix in ``operation_table``.

        Returns
        -------
        tuple of torch.Tensor
            Updated node features ``(N, d_node)`` and edge tokens
            ``(E, d_model)``.
        """
        for index, layer in enumerate(self.layers):
            node, edges = layer(
                node,
                edges,
                layout,
                double_backward=double_backward,
                operation_table=operation_table,
                operation_path=(
                    None if operation_path is None else f"{operation_path}.layers.{index}"
                ),
            )
        return node, edges


def _concat_rows(
    head: torch.Tensor, tail: torch.Tensor, *, exact_rows: bool = False
) -> torch.Tensor:
    """``torch.cat((head, tail))`` along rows.

    With ``exact_rows`` under ``torch.compile``, ``tail`` has a data-dependent
    row count. Inductor may allocate the concatenation buffer while computing
    ``head``, before the operation that computes ``tail``'s row count has run.
    The generated wrapper then reads the count before it's assigned, raising
    ``UnboundLocalError``. Adding the two zero-padded inputs gives the same
    result as ``cat`` and defers output allocation until both inputs exist.
    """
    if exact_rows and torch.compiler.is_compiling():
        return F.pad(head, (0, 0, 0, tail.shape[0])) + F.pad(tail, (0, 0, head.shape[0], 0))
    return torch.cat((head, tail), dim=0)


class PETGNNLayer(nn.Module):
    """One PET message-passing layer.

    Parameters
    ----------
    d_model : int
        Token width (``d_pet``).
    num_species : int
        Size of the neighbor species embedding.
    num_attention_layers : int
        Transformer layers in this GNN layer.
    is_first : bool
        The first layer has no neighbor species embedding, so its ``compress``
        input is ``2 * d_model`` instead of ``3 * d_model``.
    **layer_options
        Remaining :class:`PETTransformerLayer` options (``d_node``,
        ``d_feedforward``, ``num_heads``, ``temperature``, ``normalization``,
        ``activation``, ``transformer_type``).
    """

    def __init__(
        self,
        *,
        d_model: int,
        num_species: int,
        num_attention_layers: int,
        is_first: bool,
        **layer_options: Any,
    ) -> None:
        super().__init__()
        self.is_first = is_first
        self.trans = PETTransformer(num_attention_layers, d_model=d_model, **layer_options)
        self.edge_embedder = nn.Linear(4, d_model)
        num_merged = 2 if is_first else 3
        self.compress = MLP((num_merged * d_model, d_model, d_model), activation=nn.SiLU)
        self.neighbor_embedder = None if is_first else nn.Embedding(num_species, d_model)
        self.folded_edge_tokens: nn.Module | None = None

    def forward(
        self,
        node: torch.Tensor,
        messages: torch.Tensor,
        neighbors: _PackedNeighbors,
        *,
        double_backward: bool,
        operation_table: OperationTable | None = None,
        operation_path: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed edges, then run the transformer over each atom's tokens.

        Parameters
        ----------
        node : torch.Tensor, shape (N, d_node)
            Node features.
        messages : torch.Tensor, shape (E, d_model)
            Incoming messages for each packed edge row.
        neighbors : _PackedNeighbors
            Shared per-call neighbor tensors.
        double_backward : bool
            Whether attention must support a second derivative.
        operation_table : mapping of str to callable or None, optional
            Optional per-call operation replacements.
        operation_path : str or None, optional
            This layer's path prefix in ``operation_table``.

        Returns
        -------
        tuple of torch.Tensor
            Updated node features ``(N, d_node)`` and edge outputs
            ``(E, d_model)``.

        Notes
        -----
        The node enters the transformer as the central token with zero
        attention bias.
        """
        edges = self.edge_tokens(neighbors.geometry_features, neighbors.neighbor_species, messages)
        return self.trans(
            node,
            edges,
            neighbors.tokens,
            double_backward=double_backward,
            operation_table=operation_table,
            operation_path=None if operation_path is None else f"{operation_path}.trans",
        )

    def edge_tokens(
        self,
        geometry_features: torch.Tensor,
        neighbor_species: torch.Tensor,
        messages: torch.Tensor,
    ) -> torch.Tensor:
        """Merge geometry, neighbor species, and messages into edge tokens.

        Parameters
        ----------
        geometry_features : torch.Tensor, shape (E, 4)
            ``(x, y, z, r)`` of each edge row.
        neighbor_species : torch.Tensor, shape (E,)
            Species index of each neighbor. Unused by the first layer.
        messages : torch.Tensor, shape (E, d_model)
            Incoming messages.

        Returns
        -------
        torch.Tensor, shape (E, d_model)
            ``compress(cat(edge_embedder(geometry), neighbor_embedder(species),
            messages))``, without the species block in the first layer.

        Notes
        -----
        The first ``compress`` linear acts blockwise on the concatenation, so
        a folded inference path can compose its geometry block with
        ``edge_embedder`` into one ``Linear(4 -> d)``, turn its species block
        into a ``[num_species, d]`` lookup, and skip the concatenation.
        """
        folded = self.folded_edge_tokens
        if folded is not None:
            return folded(geometry_features, neighbor_species, messages)

        parts = [self.edge_embedder(geometry_features)]
        if self.neighbor_embedder is not None:
            parts.append(self.neighbor_embedder(neighbor_species))
        parts.append(messages)
        return self.compress(torch.cat(parts, dim=-1))
