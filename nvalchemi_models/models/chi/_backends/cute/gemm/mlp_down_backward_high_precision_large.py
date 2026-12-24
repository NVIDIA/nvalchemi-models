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

"""The high_precision (three_term) large-M route of mlp_down_backward (``down_bwd``), the backward linear whose only fused hook is the P3 prologue.

The P3 rows kernel of the small-M bundle (``rows_shared``: ``dy`` fp32 into the workspace + ``dt_out``) runs first, then the plain
``large_m_gemm_three_term`` GEMM (``trans`` 1: ``dy @ W``, the weight buffer as the ``(K, N)`` operand it already is). Same-allocation A/B
: 0.82-0.96 of the small-M kernel's time, which runs the same rows pass inside
its entry; the outputs match the fp64 reference as closely as the small-M kernel's (5e-7, often bit-identical to it).

Not attention_output_backward (``o_dv_bwd``): its ``gd`` columns (``hl 24``, below the bundle's N contract) need a second GEMM on a padded weight and a copy of
the live columns out of the product tile; that copy is a stray torch op in the captured step (the zero-stray-torch-op gate forbids
it), and with the copy counted the win is gone at M < 4096. The other linears keep the small-M kernels (their fused epilogues /
prologues have no kernel on this route). Imports only torch and ``nvalchemi_models.models.chi._cute`` (never the training kernels: the release path must not depend on them).
"""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._backends.cute.gemm.plan import GemmImpl
from nvalchemi_models.models.chi._backends.cute.gemm.runners import FusedPhaseRunner
from nvalchemi_models.models.chi._backends.cute.gemm.spec import Precision
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import ARCH_SM80, ARCH_SM90
from nvalchemi_models.models.chi._kernels._loading import BUNDLES, LOCK, import_bundle

__all__ = [
    "LargeMEcEntries",
    "LargeMEcImpl",
    "LargeMEcRunner",
    "build_row",
    "build_row_sm80",
    "build_row_sm90",
    "large_m_high_precision_available",
]


_CACHE: dict = {}
K_ALIGN, K_MIN, K_MAX, N_ALIGN, N_MIN, N_MAX, M_MAX = 64, 256, 16384, 128, 256, 32768, 524288
LONG_RANGE_D, LONG_RANGE_LO = (
    2048,
    512,
)  # hidden width (the widest configuration's class) from which the window starts at LONG_RANGE_LO rows instead of the table's lower bound


def load_run():
    """``run(a, w, trans, y)`` of the ``large_m_gemm_three_term`` bundle through its bundle-local ``kernel/arch_entry.py`` (cc 8.x: ``sm80/``; else the
    flat Blackwell kernel), imported once, siblings isolated like the other rows."""
    with LOCK:
        hit = _CACHE.get("run")
        if hit is None:
            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA device")
            hit = _CACHE["run"] = import_bundle(
                BUNDLES / "common" / "mlp_down_backward_high_precision_large" / "entry.py"
            ).run
        return hit


def admits(m: int, n: int, k: int) -> str | None:
    """None when the bundle takes ``(m, k) @ (k, n)`` (its host contract), else the reason it declines."""
    if not 1 <= m <= M_MAX:
        return f"M {m} outside [1, {M_MAX}]"
    if k % K_ALIGN or not K_MIN <= k <= K_MAX:
        return f"K {k} not a multiple of {K_ALIGN} in [{K_MIN}, {K_MAX}]"
    if n % N_ALIGN or not N_MIN <= n <= N_MAX:
        return f"N {n} not a multiple of {N_ALIGN} in [{N_MIN}, {N_MAX}]"
    if m * k >= 2**31 or m * n >= 2**31:
        return f"M x K / M x N >= 2^31 (int32 offsets): {m} x {k} / {m} x {n}"
    return None


def large_m_high_precision_available(device) -> str | None:
    """None on a CUDA device (the arch predicate is the plan's; a bundle that does not load makes the plan take the next row)."""
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    return None if dev.type == "cuda" else "no CUDA device"


class LargeMEcEntries:
    """``run_down_bwd`` over the large-M bundle's ``run(a, w, trans, y)`` (the composed-prologue entry form:
    no ``p3=``; the runner launches the rows kernel in front)."""

    STRIDED_A = False

    def __init__(self) -> None:
        self.name = "kernel:mlp_down_backward_high_precision_large"
        self._run = None

    def run_fn(self, device):
        if self._run is None:
            self._run = load_run()
        return self._run

    def run_down_bwd(self, dy, w_d, dh, *, pdl=False):
        """``dh (M, I) = dy (M, D) @ W (D, I)``: the pack's ``(D, I)`` buffer is the ``(K, N)`` weight of ``trans`` 1."""
        self.run_fn(dy.device)(dy, w_d, 1, dh)


class LargeMEcRunner(FusedPhaseRunner):
    """mlp_down_backward on the large-M bundle behind the composed rows pre-pass of :class:`FusedPhaseRunner`."""

    def __init__(self, rows) -> None:
        super().__init__(LargeMEcEntries(), rows=rows)


class LargeMEcImpl(GemmImpl):
    """:class:`GemmImpl` whose predicate adds the large-M bundle's contract (K % 64 in [256, 16384], N % 128 in [256, 32768],
    int32 offsets) on the GEMM of the instance."""

    def reason(self, spec, rows, arch, model, device=None):
        # the wide-width window (the widest model's class, hidden >= LONG_RANGE_D): the bundle beats the small-M kernel from LONG_RANGE_LO rows (same-allocation A/B;
        # it loses at 256 and below, and for the narrower smaller models up to 2048)
        lo = (self.windows or {}).get(spec.name, (0, 0))[0]
        wide = LONG_RANGE_LO <= rows < lo and spec.p("d") >= LONG_RANGE_D
        why = super().reason(spec, lo if wide else rows, arch, model, device)
        if why is not None:
            return why
        return admits(rows, spec.p("N"), spec.p("d"))


def build_row(rows_loader, windows) -> LargeMEcImpl:
    return LargeMEcImpl(
        "kernel-large-m-high_precision", Precision.THREE_TERM, True, frozenset({"mlp_down_backward"}), lambda: LargeMEcRunner(rows_loader),
        fuses=frozenset({"P3"}), heads=(8, 16, 24, 32), max_dims=(4096, 12288), windows=windows,
        available=large_m_high_precision_available,
        note="mlp_down_backward_high_precision_large behind the shared P3 rows kernel (mlp_down_backward only: the other linears keep their fused epilogues; attention_output_backward's gd copy would be a stray op)",
    )  # fmt: skip


def _shared_rows():
    """The shared row entries (``rows_shared.SharedRows``) of the H/A large-M mlp_down_backward row: the P3 rows pre-pass is the arch bundle's native ``P.run_p3`` (a call the kernel's contract excludes is the typed refusal ``rows_not_native``)."""
    from nvalchemi_models.models.chi._backends.cute.gemm.kernels import load_rows_kernel

    return load_rows_kernel()


def _build_row_arch(name, arch, windows, what) -> LargeMEcImpl:
    return LargeMEcImpl(
        name, Precision.THREE_TERM, True, frozenset({"mlp_down_backward"}), lambda: LargeMEcRunner(_shared_rows),
        fuses=frozenset({"P3"}), heads=(8, 16, 24, 32), max_dims=(4096, 12288), windows=windows, archs=(arch,),
        available=large_m_high_precision_available,
        note=f"mlp_down_backward_high_precision_large/kernel/{what} behind the shared P3 rows kernel (mlp_down_backward only)",
    )  # fmt: skip


def build_row_sm80(windows) -> LargeMEcImpl:
    """The Ampere (sm_80) twin of :func:`build_row`: the bundle's ``kernel/sm80`` kernel behind the shared rows pre-pass
    (the shared P3 rows kernel of the arch: ``rows_shared.SharedRows``)."""
    return _build_row_arch(
        "kernel-large-m-high_precision-sm80", ARCH_SM80, windows, "sm80 (nme5mn2a)"
    )


def build_row_sm90(windows) -> LargeMEcImpl:
    """The Hopper (sm_90a) twin: ``kernel/sm90`` behind the shared rows pre-pass."""
    return _build_row_arch(
        "kernel-large-m-high_precision-sm90", ARCH_SM90, windows, "sm90 (90xbnq33)"
    )
