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

"""The default implementation table of ``gemm_core``: today's installed kernels mapped onto the instances.

===================== ========== ========================================== =============================================
row class instances serves
===================== ========== ========================================== =============================================
kernel-small-m-fwd default F4-F7 small_m_gemm_fwd (H 8-32; every phase to 131072 rows)
kernel-small-m-bwd default B4-B7 small_m_gemm_bwd (Blackwell, every row count up to MAX_ROWS)
cublaslt-bwd-sm9/8 default B4-B7 H / A: CuTe prologue + cuBLASLt GEMM
torch-default default F4-F7, B4-B7 cuBLAS bf16 + torch epilogues
kernel-three_term-high_precision high_precision F4-F7, B4-B7 small_m_gemm_three_term_{fwd,bwd}
torch-high_precision high_precision F4-F7, B4-B7 fp32 activations x bf16-valued weights
gemm-core-x6 x6 embedding_readout_in, embedding_node_linear_backward true-fp32 torch matmul + torch glue
reference all all 17 fp64 :func:`~..reference.reference`
===================== ========== ========================================== =============================================

P2 / P3 are SPLIT on every row today (the shared row-kernel pre-pass, :func:`~..plan.register_rows_impl`); Imports only stdlib, torch and
``nvalchemi_models.models.chi._cute``.
"""

from __future__ import annotations

from nvalchemi_models.models.chi._backends.cute.gemm import kernels as K
from nvalchemi_models.models.chi._backends.cute.gemm import six_term as SIX_TERM
from nvalchemi_models.models.chi._backends.cute.gemm.kernels import BWD_GATED_ROWS, MAX_ROWS
from nvalchemi_models.models.chi._backends.cute.gemm.mlp_down_backward_high_precision_large import (
    build_row as _large_m_high_precision_row,
)
from nvalchemi_models.models.chi._backends.cute.gemm.mlp_down_backward_high_precision_large import (
    build_row_sm80 as _large_m_high_precision_row_sm80,
)
from nvalchemi_models.models.chi._backends.cute.gemm.mlp_down_backward_high_precision_large import (
    build_row_sm90 as _large_m_high_precision_row_sm90,
)
from nvalchemi_models.models.chi._backends.cute.gemm.plan import (
    BLACKWELL_ARCHS,
    GemmImpl,
    RowsImpl,
    register_gemm_impl,
    register_rows_impl,
)
from nvalchemi_models.models.chi._backends.cute.gemm.runners import (
    FusedPhaseRunner,
    ReferenceRunner,
)
from nvalchemi_models.models.chi._backends.cute.gemm.spec import Precision
from nvalchemi_models.models.chi._backends.cute.gemm.torch_rows import (
    Ec32GemmPhases,
    TorchGemmPhases,
    TorchRowPhases,
)
from nvalchemi_models.models.chi._backends.cute.planning.kernel_table import ARCH_SM80, ARCH_SM90

__all__ = ["install_defaults"]

_FWD = frozenset({"attention_qkv", "attention_output", "mlp_gate_up", "mlp_down"})
_BWD = frozenset(
    {
        "attention_qkv_backward",
        "attention_output_backward",
        "mlp_gate_up_backward",
        "mlp_down_backward",
    }
)
_PRO = frozenset({"P2", "P3"})


def _six_term_core_available(device) -> str | None:
    return SIX_TERM.core_available(device or "cpu")


def _six_term_pair_available(device) -> str | None:
    return (
        None
        if SIX_TERM.pair_available(device or "cpu")
        else "no six_term pair kernel (CPU / no DSL / not sm100 / sm90 / sm80)"
    )


def _native_rows():
    """The rows kernel when a CUDA device exists, else the torch rows (the composed prologue of the torch GEMM rows)."""
    try:
        return K.load_rows_kernel()
    except Exception:  # noqa: BLE001 -- no device / no DSL
        return TorchRowPhases


# Row floor of the high_precision three_term chain (kernel-three_term-high_precision): 64, the pack-64 granule (nvalchemi_models.models.chi._serving.granule: no inference front end plans fewer rows).
# Rows 16 / 32 / 48 plan the torch-high_precision row (fp32 matmul against the bf16-valued weights); the swap-AB engines of those rows were pruned
# . The default small_m bundles keep their floor of 16.
HIGH_PRECISION_MIN_ROWS = 64


# the x6 family has an engine per arch:
_SIX_TERM_ARCHS = (*BLACKWELL_ARCHS, ARCH_SM90, ARCH_SM80)


def install_defaults() -> None:
    from nvalchemi_models.models.chi._backends.cute.gemm.six_term_runners import (
        Fp32TorchRunner,
        RowsOnlyRunner,
        SixTermCoreRunner,
        SixTermPairRunner,
    )

    default, high_precision, x6 = Precision.BF16, Precision.THREE_TERM, Precision.SIX_TERM
    register_rows_impl(RowsImpl("torch", False, lambda: TorchRowPhases, "torch reference"))
    register_rows_impl(
        RowsImpl(
            "cute-rows", True, K.load_rows_kernel, "the fused bundles' row kernels (rows_shared)"
        )
    )
    allrows = _FWD | _BWD
    six_term_all = frozenset(
        {
            "embedding_readout_in",
            "embedding_readout_out",
            "embedding_node_linear",
            "embedding_node_linear_backward",
        }
    )
    # the universal fallback: the fp64 reference of every instance, last
    register_gemm_impl(
        None,
        GemmImpl(
            "reference",
            None,
            False,
            frozenset(INSTANCE_NAMES),
            ReferenceRunner,
            note="fp64 reference",
        ),
    )
    register_gemm_impl(
        None,
        GemmImpl(
            "torch-fp32", x6, False, six_term_all, lambda: Fp32TorchRunner(), note="true-fp32 torch"
        ),
        first=True,
    )
    register_gemm_impl(None, GemmImpl("torch-high_precision", high_precision, False, allrows, lambda: FusedPhaseRunner(Ec32GemmPhases, native=False, rows=lambda: TorchRowPhases, native_rows=_native_rows), fuses=_PRO,
                                      note="torch reference (fp32 activations x bf16-valued weights; torch rows composed)"), first=True)  # fmt: skip
    register_gemm_impl(None, GemmImpl("torch-default", default, False, allrows, lambda: FusedPhaseRunner(TorchGemmPhases, native=False, rows=lambda: TorchRowPhases, native_rows=_native_rows), fuses=_PRO,
                                      note="torch reference (cuBLAS bf16; torch rows composed)"), first=True)  # fmt: skip
    # ---- native rows, appended ahead of the torch rows in REVERSE priority order
    register_gemm_impl(None, GemmImpl("six_term-pair", x6, True, frozenset({"embedding_readout_in", "embedding_readout_out", "embedding_node_linear"}),
                                      lambda: SixTermPairRunner(), available=_six_term_pair_available, archs=_SIX_TERM_ARCHS,
                                      note="the model's pre-split pair kernel + torch glue"))  # fmt: skip
    # first_layer_input_norm_backward (layer 0's input-norm backward) is a ROWS op in v3: every release call site runs part="pre" only. Native on every x6 arch, ahead of the pair / torch rows,
    # so the plan reads native (and a typed-refusal pass does not trip on a GEMM that never runs); its GEMM half raises NoGemmError.
    register_gemm_impl("embedding_node_linear_backward", GemmImpl("rows-only", None, True, frozenset({"embedding_node_linear_backward"}), lambda: RowsOnlyRunner(), archs=_SIX_TERM_ARCHS,
                                      note="first_layer_input_norm_backward: the rows pre-pass only (no GEMM in v3)"))  # fmt: skip
    register_gemm_impl(None, GemmImpl("gemm-core-x6", x6, True, frozenset({"embedding_readout_in", "embedding_readout_out"}),
                                      lambda: SixTermCoreRunner(), available=_six_term_core_available, archs=_SIX_TERM_ARCHS,
                                      note="gemm_core head / embedding GEMMs: E1 / E4 fused"))  # fmt: skip
    register_gemm_impl(None, GemmImpl("kernel-three_term-high_precision", high_precision, True, allrows, lambda: FusedPhaseRunner(K.load_high_precision()), fuses=_PRO, heads=(8, 16, 24, 32),
                                      max_dims=(4096, 12288), max_rows_default=MAX_ROWS, min_rows=HIGH_PRECISION_MIN_ROWS,
                                      note="layer_gemm_forward_high_precision / _bwd"))  # fmt: skip
    register_gemm_impl(None, GemmImpl("kernel-small-m-bwd", default, True, _BWD,
                                      lambda: FusedPhaseRunner(K.load_bwd(), rows=K.load_rows_kernel), fuses=_PRO, heads=(8, 16, 24, 32), max_dims=(2048, 8192),
                                      max_rows_default=BWD_GATED_ROWS,
                                      note="layer_gemm_backward: qkv_norm / o_dv / gate_up / down (P3 fused in o_dv, down), admitted to the layer cap"))  # fmt: skip
    register_gemm_impl(None, GemmImpl("kernel-small-m-fwd", default, True, _FWD, lambda: FusedPhaseRunner(K.load_fwd(), rows=K.load_rows_kernel), fuses=_PRO, heads=(8, 16, 24, 32),
                                      max_dims=(2048, 8192),
                                      max_rows_default=MAX_ROWS,
                                      note="layer_gemm_forward: every phase (o_dv, down included) to the layer cap 131072"))  # fmt: skip
    # ---- Hopper (sm_90a): the same named entries as the Blackwell row (arch eligibility is this row's data)
    register_gemm_impl(None, GemmImpl("kernel-small-m-fwd-sm90", default, True, _FWD_SERVED_SM90, lambda: FusedPhaseRunner(K.load_fwd_sm90()), fuses=_PRO,
                                      heads=(8, 16, 24, 32), max_dims=(2048, 8192), max_rows_default=SM90_FWD_ROWS, archs=(ARCH_SM90,),
                                      note="sm90/layer_gemm_forward: wgmma + TMA, P2 prologue and epilogues fused, gated to MAX_ROWS (131072)"))  # fmt: skip
    register_gemm_impl(None, GemmImpl("kernel-three_term-high_precision-sm90", high_precision, True, _HIGH_PRECISION_SERVED_SM90, lambda: FusedPhaseRunner(K.load_high_precision_sm90()), fuses=_PRO,
                                      heads=(8, 16, 24, 32), max_dims=(2048, 8192), max_rows_default=SM90_HIGH_PRECISION_FWD_ROWS, archs=(ARCH_SM90,),
                                      note="small_m_gemm_three_term_{fwd,bwd}/kernel/sm90: wgmma three_term, P2 / P3 fused, gated to MAX_ROWS (131072)"))  # fmt: skip
    register_gemm_impl(None, GemmImpl("cublaslt-bwd-sm90", default, True, _BWD, lambda: FusedPhaseRunner(K.load_cublas_bwd_sm90(), rows=K.load_rows_kernel), fuses=_PRO,
                                      heads=(8, 16, 24, 32), max_dims=(2048, 8192), max_rows_default=SM90_FWD_ROWS, archs=(ARCH_SM90,),
                                      note="B4-B7 default on Hopper: CuTe prologues (sm90/layer_gemm_backward run_p5_bf16 / run_p4_bf16, the rows kernel's P3) + cuBLASLt GEMM"))  # fmt: skip
    register_gemm_impl(None, GemmImpl("kernel-small-m-fwd-sm80", default, True, _FWD_SERVED_SM80, lambda: FusedPhaseRunner(K.load_fwd_sm80()), fuses=_PRO,
                                      heads=(8, 16, 24, 32), max_dims=(2048, 8192), max_rows_default=SM90_FWD_ROWS, archs=(ARCH_SM80,),
                                      note="sm80/layer_gemm_forward: mma.sync + cp.async, P2 prologue and epilogues fused, gated to MAX_ROWS (131072)"))  # fmt: skip
    register_gemm_impl(None, GemmImpl("cublaslt-bwd-sm80", default, True, _BWD, lambda: FusedPhaseRunner(K.load_cublas_bwd_sm80(), rows=K.load_rows_kernel), fuses=_PRO,
                                      heads=(8, 16, 24, 32), max_dims=(2048, 8192), max_rows_default=SM90_FWD_ROWS, archs=(ARCH_SM80,),
                                      note="B4-B7 default on Ampere: CuTe prologues (sm80/layer_gemm_backward run_p5_bf16 / run_p4_bf16, the rows kernel's P3) + cuBLASLt GEMM; mlp_gate_up_backward is one bf16 product"))  # fmt: skip
    register_gemm_impl(None, GemmImpl("kernel-three_term-high_precision-sm80", high_precision, True, _HIGH_PRECISION_SERVED_SM80, lambda: FusedPhaseRunner(K.load_high_precision_sm80()), fuses=_PRO,
                                      heads=(8, 16, 24, 32), max_dims=(2048, 8192), max_rows_default=SM90_HIGH_PRECISION_FWD_ROWS, archs=(ARCH_SM80,),
                                      note="small_m_gemm_three_term_{fwd,bwd}/kernel/sm80: mma.sync three_term, P2 / P3 fused, gated to MAX_ROWS (131072)"))  # fmt: skip
    # high_precision mlp_down_backward on the large-M bundle (registered AFTER kernel-three_term-high_precision: first wins). Windows = the rows where it beat the small-M
    # kernel in the same-allocation A/B on the four shipped shapes
    # the Hopper / Ampere twins carry the SAME M window (routing is frozen: no per-arch crossover); arch-disjoint, behind the Blackwell row
    register_gemm_impl(None, _large_m_high_precision_row_sm90(LARGE_M_HIGH_PRECISION_WINDOWS))
    register_gemm_impl(None, _large_m_high_precision_row_sm80(LARGE_M_HIGH_PRECISION_WINDOWS))
    register_gemm_impl(
        None, _large_m_high_precision_row(K.load_rows_kernel, LARGE_M_HIGH_PRECISION_WINDOWS)
    )


# Same-allocation sweep M = 2048 .. 16384: mlp_down_backward large-M / small-M
# time 0.82-0.96 from 2048 up (attention_output_backward is not routed: see _backends/cute/gemm/mlp_down_backward_high_precision_large.py).
#  route pruned to `down_dispatch`:
# within 5 % of cuBLAS (fp32 out, A100 graph replays, the four shipped models' timed rows, single / batched / large-M);
_FWD_SERVED_SM80 = frozenset({"attention_qkv", "attention_output", "mlp_gate_up", "mlp_down"})
# sm90 mlp_down joined the same day: every regime >= 0.95x of cuBLAS (H100 graph replays, 56 shapes:
# single 1.45x, batched 0.98x, large-M 0.96x); 20 of 56 shapes stay more than 5 % slower than cuBLAS (listed in the install note); torch-free on Hopper inference.
_FWD_SERVED_SM90 = frozenset({"attention_qkv", "attention_output", "mlp_gate_up", "mlp_down"})
# default backward on Hopper / Ampere: the per-atom energy offset that random-weight models show with the GEMM on does not
# appear with trained weights. There the per-atom GEMM energy increment (E_on - E_off) / N is below Blackwell's.
_HIGH_PRECISION_SERVED_SM90 = frozenset(
    {
        "attention_qkv",
        "attention_output",
        "mlp_gate_up",
        "mlp_down",
        "attention_qkv_backward",
        "attention_output_backward",
        "mlp_gate_up_backward",
        "mlp_down_backward",
    }
)
_HIGH_PRECISION_SERVED_SM80 = frozenset(
    {
        "attention_qkv",
        "attention_output",
        "mlp_gate_up",
        "mlp_down",
        "attention_qkv_backward",
        "attention_output_backward",
        "mlp_gate_up_backward",
        "mlp_down_backward",
    }
)
SM90_HIGH_PRECISION_FWD_ROWS = MAX_ROWS  # the Blackwell row limit (131072)
SM90_FWD_ROWS = MAX_ROWS
LARGE_M_HIGH_PRECISION_WINDOWS = {"mlp_down_backward": (2048, MAX_ROWS)}

INSTANCE_NAMES = (
    "embedding_readout_in",
    "embedding_readout_out",
    "embedding_node_linear",
    "attention_qkv",
    "attention_output",
    "mlp_gate_up",
    "mlp_down",
    "embedding_node_linear_backward",
    "attention_qkv_backward",
    "attention_output_backward",
    "mlp_gate_up_backward",
    "mlp_down_backward",
)
