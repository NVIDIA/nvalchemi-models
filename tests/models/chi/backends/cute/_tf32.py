# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TF32 off for the fp64-oracle GPU tests, on every torch generation."""

import torch


class _PrecisionDict(dict):
    def __setitem__(self, key, value):
        torch.set_float32_matmul_precision(value)
        super().__setitem__(key, value)


def disable_tf32(monkeypatch) -> None:
    holder = _PrecisionDict(precision=torch.get_float32_matmul_precision())
    monkeypatch.setitem(
        holder, "precision", "highest"
    )  # undo: holder["precision"] = the previous value
