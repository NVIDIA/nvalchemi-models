# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact algebraic weight folding for frozen PET inference.

``prepare_execution(model, mode="optimized")`` folds before installing the
fused attention and FP16x3 kernels. ``apply_inference_folding`` returns a
standalone frozen :class:`PETModel` copy.
The rewrites preserve energies and forces up to FP32 rounding. Tables and
weights are computed in float64 and stored in float32.

``"edge_tokens"`` composes the geometry projections and precomputes a species table.
``"combination"`` shares normalization and projection work across reverse edges.

State dict
----------
Folding replaces the edge token and combination modules on the copy.
Save canonical checkpoints and fold after loading.
``apply_matmul_precision(..., fold=True)`` folds before swapping Linears or
fusing blocks.
"""

from __future__ import annotations

__all__ = (
    "FOLDING_REWRITES",
    "FoldedCombination",
    "FoldedEdgeTokens",
    "apply_inference_folding",
    "fold_inference_weights_",
)

from typing import Literal

import torch
import torch._inductor.decomposition as _inductor_decomposition
import torch.nn.functional as F
from torch import nn

from nvalchemi_models.models.pet._layers import PETGNNLayer
from nvalchemi_models.models.pet._neighbors import permute_rows
from nvalchemi_models.models.pet.model import PETModel

FoldingRewrite = Literal["edge_tokens", "combination"]
FOLDING_REWRITES: tuple[FoldingRewrite, ...] = ("edge_tokens", "combination")


def _f64(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(torch.float64)


def _frozen_linear(weight: torch.Tensor, bias: torch.Tensor | None) -> nn.Linear:
    """Build a frozen FP32 ``nn.Linear`` from float64 values."""
    out_features, in_features = weight.shape
    linear = nn.Linear(
        in_features, out_features, bias=bias is not None, device=weight.device, dtype=torch.float32
    )
    with torch.no_grad():
        linear.weight.copy_(weight)
        if bias is not None:
            linear.bias.copy_(bias)
    return linear.eval().requires_grad_(False)


# ------------------
# Edge token folding
# ------------------


class FoldedEdgeTokens(nn.Module):
    """``PETGNNLayer.edge_tokens`` with the geometry and species blocks folded.

    The original path concatenates width-``d`` input blocks before running
    the ``compress`` MLP (``Linear -> SiLU -> Linear``).

    - The first GNN layer concatenates embedded geometry and the incoming
      message, which is a species embedding. Its first Linear maps
      ``2d -> d``.
    - Later layers concatenate embedded geometry, a separate neighbor
      species embedding, and the previous layer's message. Their first
      Linear maps ``3d -> d``.

    Folding replaces concatenation and the first Linear with a sum of
    geometry, species, and message contributions.

    - The geometry projection combines ``edge_embedder`` and the geometry
      weights of the first Linear into one ``4 -> d`` map.
    - A ``[num_species, d]`` lookup table holds the projected neighbor
      species embedding and biases.
    - First-layer messages depend only on species, so their contribution
      also goes into the table. Later layers project incoming messages
      with a ``d -> d`` Linear.

    SiLU and the original second Linear follow the sum.

    Parameters
    ----------
    layer : PETGNNLayer
        Canonical layer; its ``edge_embedder``, ``neighbor_embedder`` and
        ``compress`` weights are folded.
    message_embedder : torch.nn.Embedding or None
        ``PETModel.edge_embedder`` for the first layer, whose input messages
        are this embedding of the neighbor species; ``None`` otherwise.
    """

    def __init__(self, layer: PETGNNLayer, message_embedder: nn.Embedding | None) -> None:
        super().__init__()
        compress_in, activation, compress_out = layer.compress
        if not isinstance(activation, nn.SiLU) or len(layer.compress) != 3:
            raise TypeError("compress must be Linear, SiLU, Linear")
        d_model = compress_out.in_features
        weight = _f64(compress_in.weight)
        w_geometry, w_rest = weight[:, :d_model], weight[:, d_model:]
        w_messages = w_rest[:, -d_model:]
        geometry_weight = w_geometry @ _f64(layer.edge_embedder.weight)  # [d, 4]
        bias = _f64(compress_in.bias) + w_geometry @ _f64(layer.edge_embedder.bias)
        table = bias.expand(1, -1)
        if layer.neighbor_embedder is not None:
            table = table + _f64(layer.neighbor_embedder.weight) @ w_rest[:, :d_model].T
        if message_embedder is not None:
            table = table + _f64(message_embedder.weight) @ w_messages.T
            self.message_linear = None
        else:
            self.message_linear = _frozen_linear(w_messages, None)
        self.register_buffer("table", table.to(torch.float32).contiguous())
        self.register_buffer(
            "geometry_weight", geometry_weight.T.to(torch.float32).contiguous()
        )  # [4, d]
        self.output_linear = compress_out

    def forward(
        self,
        geometry_features: torch.Tensor,
        neighbor_species: torch.Tensor,
        messages: torch.Tensor,
        prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build edge tokens from the species lookup and folded projections.

        The geometry projection uses four multiply-adds per output feature,
        which Inductor can fuse with the species lookup. Add the message
        projection when present, then apply SiLU and the final Linear.
        With a prefix, append the final Linear's output to the existing rows.
        """
        w = self.geometry_weight
        g = geometry_features
        hidden = self.table.index_select(0, neighbor_species)
        if self.message_linear is not None:
            hidden = hidden + self.message_linear(messages)
        hidden = hidden + g[:, 0:1] * w[0] + g[:, 1:2] * w[1] + g[:, 2:3] * w[2] + g[:, 3:4] * w[3]
        if prefix is None:
            return self.output_linear(F.silu(hidden))
        if getattr(self.output_linear, "supports_fused_output", False):
            return self.output_linear(F.silu(hidden), prefix=prefix)
        return torch.cat((prefix, self.output_linear(F.silu(hidden))), dim=0)


# --------------------------------
# Reverse-edge combination folding
# --------------------------------
# Each edge and its reverse produce two rows with swapped feature halves,
# [x | y] and [y | x]. Folding computes their shared LayerNorm statistics
# once and uses two narrower projections to halve the first Linear's work.
# The MLP runs with each pair's rows adjacent before returning to edge order.


def _pair_plan(reverse_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Find which two edge rows should share LayerNorm statistics.

    Map the reverse pairs to a static buffer with ``ceil(E / 2)`` pair slots.

    Returns
    -------
    pair_rows : torch.Tensor, shape (2 * ceil(E / 2),), int64
        Row ``2k`` is the lower row of pair slot ``k`` and row ``2k + 1`` its
        upper row (``lower < upper``); ``-1`` for unused pair slots.
    row_pairs : torch.Tensor, shape (E,), int64
        Inverse of ``pair_rows``: the pair-buffer position of every paired
        row, ``-1`` for dead rows.

    Unpaired and slack rows map to ``-1`` and contribute zero to the MLP.
    Fixed capacity keeps the output shape static. ``pair_rows`` and
    ``row_pairs`` map between edge order and adjacent pair order.
    """
    num_rows = reverse_index.shape[0]
    # Room for every edge row (see _slot_rows), not only the pairs.
    num_pairs = (num_rows + 1) // 2
    reverse = reverse_index.long()
    rows = torch.arange(num_rows, device=reverse.device)
    paired = (reverse != rows) & (reverse.index_select(0, reverse) == rows)
    is_lower = paired & (rows < reverse)
    lower_slot = torch.cumsum(is_lower, dim=0) - 1
    # Dead rows write to a discarded extra slot.
    target = torch.where(is_lower, lower_slot, num_pairs)
    lower = torch.full((num_pairs + 1,), -1, dtype=torch.long, device=reverse.device)
    lower = lower.scatter(0, target, rows)[:num_pairs]
    upper = torch.where(lower >= 0, reverse.index_select(0, lower.clamp_min(0)), -1)
    row_pairs = torch.where(
        is_lower,
        2 * lower_slot,
        torch.where(paired, 2 * lower_slot.index_select(0, reverse) + 1, -1),
    )
    return torch.stack((lower, upper), dim=1).flatten(), row_pairs


def _slot_rows(row_pairs: torch.Tensor, num_slots: int) -> torch.Tensor:
    """Map each MLP output row to the edge row where its result belongs.

    Paired rows use their pair-buffer positions. Unpaired rows fill the
    remaining slots in edge order. Any unused slot is ``-1``.
    """
    dead = row_pairs < 0
    num_paired = row_pairs.shape[0] - dead.sum()
    slots = torch.where(dead, num_paired + torch.cumsum(dead, dim=0) - 1, row_pairs)
    rows = torch.arange(row_pairs.shape[0], dtype=torch.int32, device=row_pairs.device)
    empty = torch.full((num_slots,), -1, dtype=torch.int32, device=row_pairs.device)
    return empty.scatter(0, slots, rows)


# These custom ops replace LayerNorm and SiLU on both rows of each reverse
# pair. Their custom backwards save only the outputs needed for those gradients.
# Inductor decomposes them so they still fuse with neighboring work.


def _pair_norm(pairs: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the shared LayerNorm statistics for ``[x | y]`` and ``[y | x]``.

    Return the normalized halves' sum and difference for the folded linear,
    plus ``rstd`` for its backward pass.
    """
    d_model = pairs.shape[1]
    x, y = pairs.view(-1, 2, d_model).unbind(1)
    mean = (x.sum(-1, keepdim=True) + y.sum(-1, keepdim=True)) / (2 * d_model)
    dx, dy = x - mean, y - mean
    var = (dx.square().sum(-1, keepdim=True) + dy.square().sum(-1, keepdim=True)) / (2 * d_model)
    rstd = torch.rsqrt(var + eps)  # Saved for the backward pass.
    return (dx + dy) * rstd, (x - y) * rstd, rstd


@torch.library.custom_op("nvalchemi_pet::pair_norm", mutates_args=())
def _pair_norm_op(
    pairs: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _pair_norm(pairs, eps)


@_pair_norm_op.register_fake
def _fake_pair_norm(
    pairs: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    half = pairs.new_empty((pairs.shape[0] // 2, pairs.shape[1]))
    return half, torch.empty_like(half), pairs.new_empty((half.shape[0], 1))


def _pair_norm_setup_context(ctx, inputs, output) -> None:
    ctx.save_for_backward(*output)


def _pair_norm_backward(ctx, grad_sum, grad_difference, grad_rstd):
    # With a = (s + t) / 2 and b = (s - t) / 2 the normalized halves and
    # g_a = g_s + g_t, g_b = g_s - g_t their gradients, the LayerNorm backward
    # rstd * (g - mean(g) - xhat * mean(g * xhat)) over the 2d row has
    # mean(g) = sum(g_s) / d and g_a a + g_b b = g_s s + g_t t.
    # rstd also contributes when differentiating this backward.
    total, difference, rstd = ctx.saved_tensors
    d_model = total.shape[1]
    mean_grad = grad_sum.sum(-1, keepdim=True) / d_model
    mean_projection = (grad_sum * total + grad_difference * difference).sum(-1, keepdim=True) / (
        2 * d_model
    )
    # d(rstd)/dx is -rstd² * xhat / (2d), with xhat = (s ± t) / 2.
    projection = 0.5 * rstd * (mean_projection + grad_rstd * rstd / (2 * d_model))
    grad_x = rstd * (grad_sum + grad_difference - mean_grad) - (total + difference) * projection
    grad_y = rstd * (grad_sum - grad_difference - mean_grad) - (total - difference) * projection
    return torch.stack((grad_x, grad_y), dim=1).view(-1, d_model), None


_pair_norm_op.register_autograd(_pair_norm_backward, setup_context=_pair_norm_setup_context)
_inductor_decomposition.register_decomposition(torch.ops.nvalchemi_pet.pair_norm.default)(
    _pair_norm
)


def _pair_silu(plus: torch.Tensor, minus: torch.Tensor) -> torch.Tensor:
    hidden = torch.stack((plus + minus, plus - minus), dim=1)
    return F.silu(hidden).view(-1, plus.shape[1])


@torch.library.custom_op("nvalchemi_pet::pair_silu", mutates_args=())
def _pair_silu_op(plus: torch.Tensor, minus: torch.Tensor) -> torch.Tensor:
    return _pair_silu(plus, minus)


@_pair_silu_op.register_fake
def _fake_pair_silu(plus: torch.Tensor, minus: torch.Tensor) -> torch.Tensor:
    return plus.new_empty((2 * plus.shape[0], plus.shape[1]))


def _pair_silu_setup_context(ctx, inputs, output) -> None:
    ctx.save_for_backward(*inputs)


def _silu_grad(z: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    sigmoid = torch.sigmoid(z)
    return grad * sigmoid * (1 + z * (1 - sigmoid))


def _pair_silu_backward(ctx, grad: torch.Tensor):
    plus, minus = ctx.saved_tensors
    grad_sum, grad_difference = grad.view(-1, 2, plus.shape[1]).unbind(1)
    grad_sum = _silu_grad(plus + minus, grad_sum)
    grad_difference = _silu_grad(plus - minus, grad_difference)
    return grad_sum + grad_difference, grad_sum - grad_difference


_pair_silu_op.register_autograd(_pair_silu_backward, setup_context=_pair_silu_setup_context)
_inductor_decomposition.register_decomposition(torch.ops.nvalchemi_pet.pair_silu.default)(
    _pair_silu
)


class FoldedCombination(nn.Module):
    """``PETModel._combine`` computing each reverse pair once.

    Parameters
    ----------
    norm : torch.nn.LayerNorm
        Canonical ``combination_norms[i]`` over ``2d``.
    mlp : MLP
        Canonical ``combination_mlps[i]`` (``Linear(2d, 2d)``, SiLU,
        ``Linear(2d, d)``).

    Notes
    -----
    Let ``x`` and ``y`` be the features of a directed edge and its reverse,
    each of width ``d``. PET forms the rows ``[x | y]`` and ``[y | x]``.
    These rows are permutations of each other, so they share the same
    LayerNorm mean ``mu`` and variance ``var``. With the shared inverse
    standard deviation ``r = 1 / sqrt(var + eps)``, the normalized halves
    are ``a = r * (x - mu)`` and ``b = r * (y - mu)``.

    Split the first Linear's weight as ``W = [A | B]`` and call its bias
    ``c0``. Split LayerNorm's scale and bias by the same input positions
    into ``(gamma1, beta1)`` and ``(gamma2, beta2)``. Folding LayerNorm's
    scale and bias into the first Linear gives::

        A' = A diag(gamma1)
        B' = B diag(gamma2)
        c  = c0 + A beta1 + B beta2

    The first Linear's outputs, before SiLU, are::

        z_x = A' a + B' b + c
        z_y = A' b + B' a + c

    Reversing the edge swaps ``a`` and ``b``. Their sum ``t = a + b``
    stays the same, and their difference ``q = a - b`` changes sign.
    Taking the half-sum and half-difference of the preactivations gives::

        P = (z_x + z_y) / 2 = (A' + B') t / 2 + c
        Q = (z_x - z_y) / 2 = (A' - B') q / 2

    ``FoldedCombination`` computes ``P`` and ``Q`` with two width-``d``
    projections without forming the concatenated rows. It reconstructs
    the first Linear's outputs as ``P + Q`` and ``P - Q``, then applies SiLU.
    With ``output_linear`` denoting the original second Linear, the final
    edge outputs are::

        out_x = output_linear(silu(P + Q))
        out_y = output_linear(silu(P - Q))

    ``_pair_plan`` builds maps between edge order and pair order from
    ``reverse_index``. ``permute_rows`` uses them to place each paired edge
    next to its reverse. Unused ``-1`` slots become zero rows. ``_pair_norm``
    computes ``t`` and ``q`` and returns ``r`` for its backward pass.
    ``__init__`` defines ``plus_linear`` and ``minus_linear``; ``forward``
    applies them to ``t`` and ``q`` to compute ``P`` and ``Q``. Then
    ``_pair_silu`` reconstructs and activates the first Linear's outputs.
    The pair rows are restored to edge order afterward.
    """

    #: Whether ``output_linear`` adds the residual and scatters to edge order.
    fused_residual = False

    def __init__(self, norm: nn.LayerNorm, mlp: nn.Sequential) -> None:
        super().__init__()
        first, activation, second = mlp
        if not isinstance(activation, nn.SiLU) or len(mlp) != 3:
            raise TypeError("combination MLP must be Linear, SiLU, Linear")
        if type(norm) is not nn.LayerNorm or norm.weight is None or norm.bias is None:
            raise TypeError("combination norm must be an affine nn.LayerNorm")
        width = first.in_features
        d_model = width // 2
        weight = _f64(first.weight)
        gamma, beta = _f64(norm.weight), _f64(norm.bias)
        bias = _f64(first.bias) + weight @ beta
        weight = weight * gamma
        weight_a, weight_b = weight[:, :d_model], weight[:, d_model:]
        self.plus_linear = _frozen_linear(0.5 * (weight_a + weight_b), bias)
        self.minus_linear = _frozen_linear(0.5 * (weight_a - weight_b), None)
        self.output_linear = second
        self.eps = float(norm.eps)
        self.d_model = d_model

    def forward(
        self, messages: torch.Tensor, edges: torch.Tensor, reverse_index: torch.Tensor
    ) -> torch.Tensor:
        """Return ``messages + edges + mlp(norm(cat(edges, edges[reverse])))``."""
        pair_rows, row_pairs = _pair_plan(reverse_index)
        if self.fused_residual:
            rows = _slot_rows(row_pairs, pair_rows.shape[0])
            # The same map as pair_rows (the pairs fill the first buffer rows),
            # read from ``rows``, which the GEMM needs anyway: Inductor then
            # gathers inside the norm kernel instead of writing the pair buffer.
            positions = torch.arange(rows.shape[0], device=rows.device)
            pair_rows = torch.where(positions < (row_pairs >= 0).sum(), rows, -1).long()
        pairs = permute_rows(edges, pair_rows, row_pairs)
        total, difference, _ = torch.ops.nvalchemi_pet.pair_norm(pairs, self.eps)
        hidden = torch.ops.nvalchemi_pet.pair_silu(
            self.plus_linear(total), self.minus_linear(difference)
        )
        if self.fused_residual:
            return self.output_linear._forward_mapped(hidden, rows, (messages, edges))
        mixed = self.output_linear(hidden)
        return messages + edges + permute_rows(mixed, row_pairs, pair_rows)


# ---------------
# Inference setup
# ---------------


def fold_inference_weights_(
    model: PETModel, rewrites: tuple[FoldingRewrite, ...] = FOLDING_REWRITES
) -> None:
    """Apply the folding rewrites to a frozen canonical ``PETModel`` in place.

    Parameters
    ----------
    model : PETModel
        Canonical FP32 model in eval mode, with frozen parameters and no
        fused or swapped blocks yet.
    rewrites : tuple of {"edge_tokens", "combination"}, optional
        Rewrites to apply; all by default.
    """
    if type(model) is not PETModel:
        raise TypeError(f"expected a canonical PETModel, got {type(model).__name__}")
    if getattr(model, "_inference_folding", None) is not None:
        raise ValueError("model is already folded; fold the canonical model instead")
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("fold a frozen eval-mode model (see apply_inference_folding)")
    unknown = set(rewrites) - set(FOLDING_REWRITES)
    if unknown:
        raise ValueError(f"unknown folding rewrites {sorted(unknown)}")

    if "edge_tokens" in rewrites:
        for index, layer in enumerate(model.gnn_layers):
            # The forward feeds the first layer edge_embedder(neighbor_species).
            embedder = model.edge_embedder if index == 0 else None
            if index == 0 and layer.neighbor_embedder is not None:
                raise RuntimeError("unexpected neighbor embedder in the first GNN layer")
            layer.folded_edge_tokens = FoldedEdgeTokens(layer, embedder)
            del layer.edge_embedder, layer.compress, layer.neighbor_embedder

    if "combination" in rewrites:
        model.folded_combinations = nn.ModuleList(
            FoldedCombination(norm, mlp)
            for norm, mlp in zip(model.combination_norms, model.combination_mlps, strict=True)
        )
        del model.combination_norms, model.combination_mlps

    # New modules start in training mode; the folded model is inference-only.
    model.eval()
    model._inference_folding = tuple(rewrites)


def apply_inference_folding(
    model: PETModel, rewrites: tuple[FoldingRewrite, ...] = FOLDING_REWRITES
) -> PETModel:
    """Return a frozen, folded inference copy of ``model``; ``model`` is unchanged.

    Parameters
    ----------
    model : PETModel
        Canonical model.
    rewrites : tuple of {"edge_tokens", "combination"}, optional
        Rewrites to apply; all by default.

    Returns
    -------
    PETModel
        Folded copy (energies and first derivatives only). Its
        state dict differs from the canonical one (see the module notes).

    Notes
    -----
    To combine with tensor-core precision or fused blocks, use
    ``apply_matmul_precision(model, scheme, fold=True)``, which folds first.
    """
    if getattr(model, "_inference_folding", None) is not None:
        raise ValueError("model is already folded; fold the canonical model instead")
    device = next(model.parameters()).device
    folded = PETModel.from_construction(
        model.export_construction(), device=device, validate_inputs=model.validate_inputs
    )
    folded.load_state_dict(model.state_dict())
    folded.eval().requires_grad_(False)
    fold_inference_weights_(folded, rewrites)
    return folded
