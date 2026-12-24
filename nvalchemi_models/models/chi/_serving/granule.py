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

"""The pack-size rule of the inference path: rows per pack for a structure whose largest sample has ``n_atoms`` atoms.

ONE function so the standard system builder (``tests.models.chi._systems``), ChiModel
(:class:`~nvalchemi_models.models.chi.model.ChiModel`) and the gates cannot disagree on the bucket a system runs in.
A sample of at most ``SMALL_PACK_ROWS`` (64) atoms packs into 64 rows, anything larger rounds up to a multiple of
``PACK_GRANULE`` (128). The kernels' own row granule is 16; the 64-row class saves the padding half of a 128-row tile on
the smallest systems.
"""

from __future__ import annotations

__all__ = ["PACK_GRANULE", "SMALL_PACK_ROWS", "pack_rows"]

PACK_GRANULE = 128
SMALL_PACK_ROWS = 64


def pack_rows(n_atoms: int) -> int:
    """Rows per pack for a largest sample of ``n_atoms`` atoms: 64 up to 64 atoms, else the next multiple of 128."""
    n = int(n_atoms)
    if n <= SMALL_PACK_ROWS:
        return SMALL_PACK_ROWS
    return -(-n // PACK_GRANULE) * PACK_GRANULE
