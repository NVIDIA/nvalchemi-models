# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualified matrix widths shared by the fused full radial chain."""

from ..exact_k64.shapes import SUPPORTED_OUTPUT_WIDTHS

SUPPORTED_INPUT_WIDTHS = frozenset({8, 10})

__all__ = ("SUPPORTED_INPUT_WIDTHS", "SUPPORTED_OUTPUT_WIDTHS")
