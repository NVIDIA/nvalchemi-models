# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit registration of the currently supported family test cases."""

from .aimnet2 import CASE as AIMNET2
from .mace import CASE as MACE
from .sevennet import CASE as SEVENNET
from .uma import CASE as UMA

FAMILY_CASES = (AIMNET2, MACE, SEVENNET, UMA)

__all__ = ("AIMNET2", "FAMILY_CASES", "MACE", "SEVENNET", "UMA")
