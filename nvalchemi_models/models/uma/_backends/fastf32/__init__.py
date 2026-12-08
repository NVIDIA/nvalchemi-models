# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Frozen full-stack UMA execution using native conditioning and model layers."""

from nvalchemi_models.models.uma._backends.fastf32.activation import prepare_optimized_execution

__all__ = ("prepare_optimized_execution",)
