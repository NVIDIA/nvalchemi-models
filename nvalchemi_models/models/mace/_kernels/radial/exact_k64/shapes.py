# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared qualified matrix shapes for the exact-K64 radial projection."""

INPUT_WIDTH = 64
SUPPORTED_OUTPUT_WIDTHS = frozenset({384, 512, 1280})

__all__ = ("INPUT_WIDTH", "SUPPORTED_OUTPUT_WIDTHS")
