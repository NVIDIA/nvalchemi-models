# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Developed using SevenNet source as an implementation reference:
# https://github.com/MDIL-SNU/SevenNet
# Upstream provenance and retained notices: .licenses/Third_party_attr_source.txt.

"""SevenNet modal task feature helper."""

from __future__ import annotations

import torch

__all__ = ("modal_one_hot",)


def modal_one_hot(
    task_index: torch.Tensor,
    *,
    num_tasks: int,
    num_nodes: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Broadcast one scalar int32 task index to per-node one-hot features.

    Parameters
    ----------
    task_index : torch.Tensor
        Scalar task selector with dtype ``torch.int32``.
    num_tasks : int
        Number of task classes in the one-hot representation.
    num_nodes : int
        Number of rows to produce.
    dtype : torch.dtype
        Output floating-point dtype.

    Returns
    -------
    torch.Tensor
        One-hot task features with shape ``(num_nodes, num_tasks)``.

    Raises
    ------
    ValueError
        If ``task_index`` is not an int32 scalar or if ``num_tasks`` is
        non-positive. Task-value range checking belongs to the optional model
        input diagnostics.
    """
    if task_index.dtype != torch.int32 or task_index.ndim != 0:
        raise ValueError("task_index must be an int32 scalar tensor")
    if num_tasks < 1:
        raise ValueError("num_tasks must be positive")
    task_features = (
        torch.arange(num_tasks, dtype=torch.int32, device=task_index.device) == task_index
    )
    return task_features.to(dtype=dtype).expand(num_nodes, -1)
