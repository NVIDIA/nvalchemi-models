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

"""The Hopper / Ampere registry rows of the ported moments_fwd / col_segsum internals (one code path: the arch is a row)."""

from __future__ import annotations

import pytest

from nvalchemi_models.models.chi._backends.cute.planning import (
    ARCH_SM80,
    ARCH_SM90,
    ARCH_SM100A,
    ARCH_SM103A,
    Internal,
    internal_spec,
)
from nvalchemi_models.models.chi._backends.cute.planning.contracts import _stage

PORTED = (Internal.MOMENTS_FWD, Internal.MOMENTS_BWD, Internal.COL_SEGSUM)


@pytest.mark.parametrize("arch", [ARCH_SM90, ARCH_SM80])
@pytest.mark.parametrize("internal", PORTED)
def test_ported_internals_are_native_on_hopper_ampere(arch, internal):
    spec = internal_spec(internal, arch)
    assert spec.available and spec.validated
    assert _stage(internal, arch, {"slots": 128}).impl == "native"


@pytest.mark.parametrize("arch", [ARCH_SM90, ARCH_SM80])
def test_moments_fwd_keeps_the_blackwell_capacity_limit(arch):
    assert (
        internal_spec(Internal.MOMENTS_FWD, arch).max_slots
        == internal_spec(Internal.MOMENTS_FWD, ARCH_SM103A).max_slots
        == 1024
    )


@pytest.mark.parametrize("arch", [ARCH_SM103A, ARCH_SM100A])
@pytest.mark.parametrize("internal", PORTED)
def test_blackwell_rows_unchanged(arch, internal):
    spec = internal_spec(internal, arch)
    assert spec.available and spec.validated
