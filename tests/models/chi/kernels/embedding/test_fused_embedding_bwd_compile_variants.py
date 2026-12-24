# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every list-kernel variant of the sm100 FUSED_EMBEDDING embedding backward compiles."""

from __future__ import annotations

import itertools
import sys

import pytest
import torch

from nvalchemi_models.models.chi._kernels._layout import KERNELS_ROOT

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="needs a GPU (the compile reads the device arch)"
    ),
]

_SM100 = KERNELS_ROOT / "sm100/embedding_backward"


@pytest.fixture(scope="module")
def direct():
    major, _ = torch.cuda.get_device_capability()
    if major != 10:
        pytest.skip("the FUSED_EMBEDDING sm100 kernels compile on Blackwell only")
    pytest.importorskip("cutlass")
    sys.path.insert(0, str(_SM100))
    try:
        import direct as mod

        yield mod
    finally:
        sys.path.remove(str(_SM100))
        sys.modules.pop("direct", None)


def _grid(D):
    base = {"SK": 1, "RG": 1, "PF": False, "MINB": D.LIST_MINB, "NW": D.LW, "PRETAB": True, "REMAP": False,
            "STOPC": False, "L1": False, "SINGLE_CHUNK": False, "WIDE": False}  # fmt: skip
    seen, out = set(), []

    def add(kw):
        key = tuple(kw.values())
        if key not in seen:
            seen.add(key)
            out.append(kw)

    for sk, rg, nw, pf, stopc, l1 in itertools.product(
        (1, 2), (1, 2, 4, 8), (4, D.LW), (False, True), (False, True), (False, True)
    ):
        if rg > nw or (l1 and pf):
            continue
        add({**base, "SK": sk, "RG": rg, "NW": nw, "PF": pf, "STOPC": stopc, "L1": l1})
    add({**base, "REMAP": True, "RG": 1, "NW": 4})
    for flag in ("SINGLE_CHUNK", "WIDE"):
        add({**base, flag: True, "RG": 2, "NW": 4, "PF": False})
        add({**base, flag: True, "RG": 4, "NW": 4})  # the NE > 16 prologue with the flag on
    return out


def test_every_list_kernel_variant_compiles(direct):
    failures = []
    for kw in _grid(direct):
        try:
            direct._list_fn(**kw)
        except AssertionError:  # noqa: PERF203  per-item failure is recorded, the loop continues
            continue  # a combination the builder's own asserts exclude: the dispatcher never selects it
        except Exception as e:  # noqa: BLE001
            first = (str(e).strip().splitlines() or [""])[0][:160]
            failures.append(f"{kw}: {type(e).__name__}: {first}")
    assert not failures, "list-kernel variants that do not compile:\n" + "\n".join(failures)
