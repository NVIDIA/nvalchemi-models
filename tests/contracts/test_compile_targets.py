# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A trivial CuTe kernel compiles for each target architecture, with no GPU.

These tests carry no capability marker: they compile and never launch, so they
run on every machine, GPU or not.
"""

from __future__ import annotations

import pytest

cutlass = pytest.importorskip("cutlass")
cute = pytest.importorskip("cutlass.cute")


@cute.kernel
def _copy_kernel(src: cute.Tensor, dst: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()
    dst[tidx] = src[tidx]


@cute.jit
def _copy(src: cute.Tensor, dst: cute.Tensor):
    _copy_kernel(src, dst).launch(grid=[1, 1, 1], block=[32, 1, 1])


def _compile_trivial_kernel(dump_dir):
    from cutlass.cute.runtime import make_fake_compact_tensor

    fake = make_fake_compact_tensor(cutlass.Float32, (32,))
    return cute.compile(_copy, fake, fake, options=f"--keep-ptx --dump-dir={dump_dir}")


@pytest.mark.parametrize(
    ("fixture", "target"),
    [("target_sm80", "sm_80"), ("target_sm90", "sm_90a"), ("target_sm120", "sm_120a")],
)
def test_trivial_kernel_compiles_for_target(fixture, target, request, tmp_path):
    request.getfixturevalue(fixture)
    # --keep-ptx keeps the PTX so the test can read the target; --dump-dir keeps it out of the cwd.
    kernel = _compile_trivial_kernel(tmp_path)
    assert f".target {target}\n" in str(kernel.__ptx__)
