# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiler-visible receiver grouping shared by both MPA interactions."""

from __future__ import annotations

import torch
from torch import Tensor


def build_receiver_csr_scatter_add(
    receiver: Tensor,
    *,
    node_count: int,
) -> tuple[Tensor, Tensor]:
    """Build a stable exact-size receiver CSR from the current COO graph.

    All operations intentionally remain ordinary PyTorch operations. Dynamo can
    place and schedule them with the surrounding model instead of entering an
    opaque Python custom-op body. The fixed ``node_count``-row histogram uses
    integer scatter-add instead of ``bincount``; it requires no value-dependent
    output sizing or host readback.

    The graph is rebuilt on every call. Nothing here caches topology, assumes
    fixed edge identities, or contributes N/E/P to a CuTe compilation key.
    """
    receiver64 = receiver.to(dtype=torch.int64)
    counts = torch.scatter_add(
        torch.zeros(
            (node_count,),
            dtype=torch.int32,
            device=receiver.device,
        ),
        0,
        receiver64,
        torch.ones_like(receiver, dtype=torch.int32),
    )
    row_ptr = torch.cat(
        (
            torch.zeros((1,), dtype=torch.int32, device=receiver.device),
            torch.cumsum(counts, dim=0, dtype=torch.int32),
        )
    )
    edge_ids = torch.argsort(receiver, stable=True).to(dtype=torch.int32)
    return row_ptr, edge_ids


__all__ = ("build_receiver_csr_scatter_add",)
