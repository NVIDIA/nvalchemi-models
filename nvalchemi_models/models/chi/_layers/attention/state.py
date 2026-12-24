# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The list-attention layout constants and helpers the torch reference model reads, without the kernel package.

* The layout constants and pure-torch helpers (``LIST_ATTN_SLOTS``, ``LIST_ATTN_FAR``, ``LIST_ATTN_FIXED_WIDTH_MAX_ROWS``,
  :func:`pad_list_to_capacity`, :func:`tile_cols_rect`); ``list_fused_attention`` imports them from here.
* The precision line's dtypes of a call (:func:`keyside_dtype`, :func:`ref_dtype`): the caller names its model's line
  (``model.kernel_precision``, bound on the modules at build; :func:`set_model_kernel_precision` re-points a built model).
  The packed key side's dtype override for tests: :func:`set_keyside_dtype`.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "KERNEL_PRECISIONS",
    "LIST_ATTN_BASIS",
    "LIST_ATTN_FAR",
    "LIST_ATTN_HEADS",
    "LIST_ATTN_HEAD_DIM",
    "LIST_ATTN_LIST_HEADS",
    "LIST_ATTN_MAX_LIST_HEADS",
    "LIST_ATTN_MIN_LIST_HEADS",
    "LIST_ATTN_LIST_HEAD_STEP",
    "LIST_ATTN_SLOTS",
    "LIST_ATTN_FIXED_WIDTH_MAX_ROWS",
    "keyside_dtype",
    "list_head_geometry_reason",
    "pad_list_to_capacity",
    "ref_dtype",
    "set_keyside_dtype",
    "set_model_kernel_precision",
    "tile_cols_rect",
]

LIST_ATTN_SLOTS = 1024  # image-list capacity the kernels are compiled for (the DEFAULT / maximum kernel capacity C)
LIST_ATTN_FAR = (
    12.0  # padding-slot distance (2 x the 6 A list clamp); the kernels' live test is ``dist < 12``
)
LIST_ATTN_FIXED_WIDTH_MAX_ROWS = (
    131_072  # rows above which an unset ``model.list_slots`` is built at the live width
)
KERNEL_PRECISIONS = ("bf16", "six_term")

LIST_ATTN_HEAD_DIM = 128
LIST_ATTN_BASIS = 64  # 4 shells x 16 real SH
LIST_ATTN_HEADS = 24
LIST_ATTN_LIST_HEADS = 12
LIST_ATTN_MIN_LIST_HEADS = 4
LIST_ATTN_MAX_LIST_HEADS = 16
LIST_ATTN_LIST_HEAD_STEP = 4


def list_head_geometry_reason(heads: int, list_heads: int) -> str | None:
    """Why ``(H, HL)`` is outside the list kernels' head contract (``None`` = inside): dense heads == list heads
    (``H == 2 HL``), ``HL % 4 == 0``, ``4 <= HL <= 16`` (the backward limit; the forward alone takes up to 24)."""
    if heads != 2 * list_heads:
        return f"num_attention_heads={heads} != 2 x list heads ({list_heads}): dense heads must equal list heads"
    if (
        list_heads % LIST_ATTN_LIST_HEAD_STEP
        or not LIST_ATTN_MIN_LIST_HEADS <= list_heads <= LIST_ATTN_MAX_LIST_HEADS
    ):
        return (
            f"list heads HL={list_heads} (H={heads}) must be a multiple of {LIST_ATTN_LIST_HEAD_STEP} in "
            f"[{LIST_ATTN_MIN_LIST_HEADS}, {LIST_ATTN_MAX_LIST_HEADS}] (H in "
            f"{sorted(2 * x for x in range(LIST_ATTN_MIN_LIST_HEADS, LIST_ATTN_MAX_LIST_HEADS + 1, LIST_ATTN_LIST_HEAD_STEP))}; "
            f"the first-order / double backward kernels cap HL at {LIST_ATTN_MAX_LIST_HEADS})"
        )
    return None


def set_model_kernel_precision(model, precision: str) -> None:
    """Re-point an ALREADY BUILT model at the precision line ``precision``: its config and every module that bound the line at build time
    (``ChiAttention``, ``DispBasisEmbedding``) pass it on each call. For a deliberate change after the build (the inference precision class on a
    loaded export, a debug re-run on the six_term line)."""
    precision = str(precision).strip().lower()
    if precision not in KERNEL_PRECISIONS:
        raise ValueError(f"kernel_precision must be one of {KERNEL_PRECISIONS}, got {precision!r}")
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "kernel_precision"):
        cfg.kernel_precision = precision
    for m in model.modules():
        if "kernel_precision" in vars(m):
            m.kernel_precision = precision


_KEYSIDE_DTYPE: torch.dtype | None = None


def set_keyside_dtype(dtype: torch.dtype | None) -> None:
    """Override the dtype of the packed attention key side (``ChiAttention.keyside_packed``; ``None``: the kernel line's, :func:`keyside_dtype`)."""
    global _KEYSIDE_DTYPE
    _KEYSIDE_DTYPE = dtype


def keyside_dtype(precision: str) -> torch.dtype:
    """The key side's dtype: the override, else the kernels' operand dtype of ``precision`` (the calling model's line): fp32 on the
    six_term line, bf16 otherwise."""
    if _KEYSIDE_DTYPE is not None:
        return _KEYSIDE_DTYPE
    return torch.float32 if precision == "six_term" else torch.bfloat16


def ref_dtype(dt: torch.dtype, precision: str) -> torch.dtype:
    """Compute dtype of the torch references, class-aware like the attention reference: the high-precision line
    (``kernel_precision == "six_term"``) accumulates in fp64; the default-class (bf16) line keeps ``dt``. ``precision``: the calling model's line."""
    return torch.float64 if (dt == torch.float32 and precision == "six_term") else dt


def pad_list_to_capacity(
    nbr_disp: Tensor,
    nbr_dist: Tensor,
    nbr_col: Tensor,
    capacity: int = LIST_ATTN_SLOTS,
    far: float = LIST_ATTN_FAR,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    """The image list in the kernels' layout: fp32 ``disp / dist`` (``dtype``: fp64 for the torch reference of an
    fp64 model), int32 ``col``, exactly ``capacity`` slots (``data_preprocess`` may have truncated the capacity to the
    batch's live prefix; the tail is padding: ``dist = far``, ``disp = 0``, ``col = 0``)."""
    c = nbr_dist.shape[-1]
    if c > capacity:
        raise ValueError(
            f"list_attn: the image list has {c} slots per row, the kernels take at most {capacity}"
        )
    disp = nbr_disp.to(dtype)
    dist = nbr_dist.to(dtype)
    col = nbr_col.to(torch.int32)
    if c < capacity:
        pad = capacity - c
        disp = torch.nn.functional.pad(disp, (0, 0, 0, pad))
        dist = torch.nn.functional.pad(dist, (0, pad), value=float(far))
        col = torch.nn.functional.pad(col, (0, pad))
    return disp.contiguous(), dist.contiguous(), col.contiguous()


def tile_cols_rect(tile_cols: Tensor, n_rows: int, n_cols: int, tile: int = 128) -> Tensor:
    """
    ``T = ceil(n_cols / tile)`` column tiles of the columns the kernel receives -- under the halo exchange the LOCAL
    columns): the -1 tail is truncated when wider (a CSR re-indexed from the global ``TR * T_global`` width; the packed
    entries never exceed ``TR * T``) and padded with -1 when narrower (a compact CSR)."""
    width = ((int(n_rows) + tile - 1) // tile) * ((int(n_cols) + tile - 1) // tile)
    tc = tile_cols.to(torch.int32)
    w = int(tc.shape[1])
    if w > width:
        tc = tc[:, :width]
    elif w < width:
        tc = torch.nn.functional.pad(tc, (0, width - w), value=-1)
    return tc.contiguous()
