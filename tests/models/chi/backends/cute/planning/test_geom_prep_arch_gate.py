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

"""One code path across archs: the ported ``geom_prep`` rows of Hopper / Ampere differ from Blackwell only by a registry limit (the list capacities the ported ``list_images`` routes serve); the planner refuses a larger capacity through the same ``max_slots`` check every internal uses, with no arch branch in the runtime."""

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
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import _PORTED_MAX_SLOTS


@pytest.mark.parametrize("arch", [ARCH_SM103A, ARCH_SM100A])
def test_blackwell_rows_have_no_list_capacity_limit(arch):
    assert internal_spec(Internal.GEOM_PREP, arch).max_slots is None


@pytest.mark.parametrize("arch", [ARCH_SM90, ARCH_SM80])
def test_hopper_ampere_rows_limit_the_list_capacity(arch):
    assert internal_spec(Internal.GEOM_PREP, arch).max_slots == _PORTED_MAX_SLOTS == 2048
    for slots in (
        32,
        96,
        128,
        511,
        512,
        1024,
        1088,
        2048,
    ):  # inference (32 .. 128), the C >= 512 capacities and the limit itself
        assert _stage(Internal.GEOM_PREP, arch, {"slots": slots}).impl == "native"
    for slots in (2049, 4096):  # above the evidenced capacities: the reference, with the reason
        st = _stage(Internal.GEOM_PREP, arch, {"slots": slots})
        assert st.impl == "reference" and "slots=" in st.reason


@pytest.mark.parametrize("arch", [ARCH_SM103A, ARCH_SM100A])
def test_blackwell_native_at_every_capacity(arch):
    assert _stage(Internal.GEOM_PREP, arch, {"slots": 1024}).impl == "native"


@pytest.mark.parametrize("arch", [ARCH_SM103A, ARCH_SM100A, ARCH_SM90, ARCH_SM80])
def test_rows_per_call_unlimited_on_every_arch(arch):
    """No rows-per-call limit: the large_rows rb 64..128 routes are ported on sm_90 / sm_80 too."""
    assert internal_spec(Internal.GEOM_PREP, arch).max_pack_rows is None
    assert _stage(Internal.GEOM_PREP, arch, {"slots": 64, "pack_rows": 1 << 22}).impl == "native"


@pytest.mark.parametrize(
    ("arch", "want"),
    [(ARCH_SM103A, (None, None)), (ARCH_SM90, (None, None)), (ARCH_SM80, (None, None))],
)
def test_list_call_rows_follow_the_row(monkeypatch, arch, want):
    import torch

    from nvalchemi_models.models.chi._backends.cute.periodic_dense import (
        step as periodic_dense_step,
    )
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_table as _kernels
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_table as registry

    monkeypatch.setattr(_kernels, "native_ok", lambda internal, device: True)
    monkeypatch.setattr(registry, "device_arch", lambda device=None: arch)
    assert periodic_dense_step.list_call_rows(torch.device("cuda"), 64) == want
    assert (
        periodic_dense_step.list_call_rows(torch.device("cuda"), 1024) == want
    )  # within the capacities every arch serves
    rows, why = periodic_dense_step.list_call_rows(torch.device("cuda"), 4096)
    assert (rows, why) == want if arch == ARCH_SM103A else (rows is None and "slots=4096" in why)
