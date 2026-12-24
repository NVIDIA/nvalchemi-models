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

"""One code path across archs: the ported ``postlayer_mid`` (the head) row of Hopper differs from Blackwell only by registry limits (rows and rows per pack); the planner refuses a larger shape through the same ``_stage`` limit check every internal uses, with no arch branch in the runtime."""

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
from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT


@pytest.mark.parametrize("arch", [ARCH_SM103A, ARCH_SM100A])
def test_blackwell_row_limits_rows_to_the_head_contract(arch):
    sp = internal_spec(Internal.POSTLAYER_MID, arch)
    assert sp.available and (sp.max_rows, sp.max_pack_rows) == (131072, None)
    assert (
        _stage(Internal.POSTLAYER_MID, arch, {"rows": 131072, "packs": 1, "pack_rows": 131072}).impl
        == "native"
    )
    st = _stage(
        Internal.POSTLAYER_MID, arch, {"rows": 131072 + 16, "packs": 1, "pack_rows": 131072 + 16}
    )
    assert (
        st.impl == "reference" and "rows=" in st.reason
    )  # a whole owned set above the contract is not served by the kernel


def test_rows_outside_the_head_scope_fall_back_to_the_reference():
    from nvalchemi_models.models.chi._backends.cute.planning import BundleUnsupported, head_fwd_plan
    from tests.models.chi.backends.cute.output_heads.test_head import DEFAULT, spec

    assert head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=48).route == "kernel_mid"
    assert head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=131072).route == "kernel_mid"
    for rows in (
        8,
        16,
        24,
        32,
        131072 + 16,
    ):  # a tiny / ragged last chunk (below the 48-row floor), a whole owned set above the contract: the torch reference, never an error
        p = head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=rows)
        assert (
            p.route == "reference"
            and p.max_rows == rows
            and "outside the head kernel scope" in p.stages[0].reason
        ), rows
        with pytest.raises(BundleUnsupported):
            head_fwd_plan(spec(), DEFAULT, ARCH_SM103A, rows=rows, require_native=True)


def test_hopper_row_limits_rows_and_pack_rows():
    sp = internal_spec(Internal.POSTLAYER_MID, ARCH_SM90)
    assert sp.available and (sp.max_rows, sp.max_pack_rows) == (131072, None)
    for rows, packs in (
        (64, 1),
        (1024, 1),
        (2048, 2),
        (2048, 8),
        (8192, 1),
        (16384, 2),
        (65536, 1),
        (131072, 2),
    ):  # up to Blackwell's 131072 rows
        assert (
            _stage(
                Internal.POSTLAYER_MID,
                ARCH_SM90,
                {"rows": rows, "packs": packs, "pack_rows": rows // packs},
            ).impl
            == "native"
        )
    st = _stage(
        Internal.POSTLAYER_MID, ARCH_SM90, {"rows": 131072 + 64, "packs": 4, "pack_rows": 32784}
    )  # above 131072 rows
    assert st.impl == "reference" and "rows=" in st.reason


def test_ampere_row_limits_rows_and_pack_rows():
    sp = internal_spec(Internal.POSTLAYER_MID, ARCH_SM80)
    assert sp.available and (sp.max_rows, sp.max_pack_rows) == (131072, None)
    for rows, packs in (
        (64, 1),
        (1024, 1),
        (2048, 2),
        (2048, 8),
        (8192, 1),
        (16384, 2),
        (65536, 1),
        (131072, 2),
    ):  # up to Blackwell's 131072 rows
        st = _stage(
            Internal.POSTLAYER_MID,
            ARCH_SM80,
            {"rows": rows, "packs": packs, "pack_rows": rows // packs},
        )
        assert st.impl == "native"
    st = _stage(
        Internal.POSTLAYER_MID, ARCH_SM80, {"rows": 131072 + 64, "packs": 4, "pack_rows": 32784}
    )
    assert st.impl == "reference" and "rows=" in st.reason


def test_arch_entry_loads_each_capability_once_across_threads(monkeypatch):
    """ONE module copy: several host threads reaching the first call together load the per-arch module once (lock), and the sibling stays resident."""
    import importlib.util
    import threading
    import time

    import torch

    path = KERNELS_ROOT / "common/output_heads/entry.py"
    spec = importlib.util.spec_from_file_location("lmx_arch_entry_test", str(path))
    ae = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ae)
    loads = []

    def slow_load(tag, p, extra):
        loads.append(tag)
        time.sleep(0.05)
        return lambda x, *a: "ran"

    monkeypatch.setattr(ae, "_load", slow_load)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    out = []
    ts = [threading.Thread(target=lambda: out.append(ae.run(torch.zeros(1)))) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out == ["ran"] * 8 and loads == ["_postlayer_mid_bw"]
    ae.preload()  # idempotent: no second load
    assert loads == ["_postlayer_mid_bw"]


def test_arch_entry_serializes_first_calls_of_a_shape_only(monkeypatch):
    """The first call of a shape (the CuTe compile) never overlaps another first call; a shape already compiled runs without the lock."""
    import importlib.util
    import threading
    import time

    import torch

    path = KERNELS_ROOT / "common/output_heads/entry.py"
    spec = importlib.util.spec_from_file_location("lmx_arch_entry_test2", str(path))
    ae = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ae)
    active, overlap = [0], []

    def kernel(x, *a):
        active[0] += 1
        overlap.append(active[0])
        time.sleep(0.03)
        active[0] -= 1
        return x.shape[0]

    monkeypatch.setattr(ae, "_load", lambda tag, p, e: kernel)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    ts = [
        threading.Thread(target=lambda n=n: ae.run(torch.zeros(n, 4), 1)) for n in (16, 32, 48, 64)
    ]  # four new shapes at once
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert max(overlap) == 1  # compiles serialized
    overlap.clear()
    ts = [
        threading.Thread(target=lambda: ae.run(torch.zeros(16, 4), 1)) for _ in range(4)
    ]  # a compiled shape: no lock
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert max(overlap) > 1
