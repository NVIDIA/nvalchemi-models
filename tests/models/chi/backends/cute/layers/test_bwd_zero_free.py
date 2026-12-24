# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The memset-free geometry accumulators of the release backward: the first backward layer reads a zero twin and writes the accumulators, only when the layer chain accumulates inside the attention kernel (CPU, structure only)."""

from __future__ import annotations

from types import SimpleNamespace

from nvalchemi_models.models.chi._backends.cute.layers.stage import bwd_accumulates_in_kernel


def _plan(acc, nc=64, n=64):
    return SimpleNamespace(
        runtime=SimpleNamespace(attn=SimpleNamespace(acc_in_kernel=acc)),
        dims=SimpleNamespace(NC=nc, N=n),
    )


def test_native_accumulating_chain_is_zero_free():
    assert bwd_accumulates_in_kernel(_plan(True)) is True


def test_reference_or_reverse_exchange_keeps_the_memset():
    assert (
        bwd_accumulates_in_kernel(_plan(False)) is False
    )  # acc_geom adds need zeroed accumulators
    assert (
        bwd_accumulates_in_kernel(_plan(True, nc=96, n=64)) is False
    )  # graph parallelism: the row sums come from the exchange


def test_missing_runtime_is_not_zero_free():
    assert (
        bwd_accumulates_in_kernel(SimpleNamespace(runtime=None, dims=SimpleNamespace(NC=1, N=1)))
        is False
    )
