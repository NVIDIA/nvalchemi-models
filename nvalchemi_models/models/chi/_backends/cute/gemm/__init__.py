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

"""``gemm_core``, the package ``gemm``: ONE templated GEMM for every release linear (the registry internal and the bundle names keep the name ``gemm_core``).

``Y = epilogue(prologue(A) @ W^T)`` (``trans_w``: ``@ W``) over a CLOSED hook set, against ONE resident :class:`WeightPack` per
linear. The 12 instances (F1-F7, B3-B7) are :class:`GemmSpec` constructors (:mod:`.instances`); :func:`plan` picks an
implementation row per instance from a table (today's kernels, the rows pre-pass for P2 / P3, torch rows, the fp64
:func:`reference`); :func:`run` is destination passing."""

from nvalchemi_models.models.chi._backends.cute.gemm import spec as instances
from nvalchemi_models.models.chi._backends.cute.gemm.fp64 import reference
from nvalchemi_models.models.chi._backends.cute.gemm.pack import WeightPack, prepare
from nvalchemi_models.models.chi._backends.cute.gemm.plan import (
    GemmImpl,
    GemmPlan,
    RowsImpl,
    chain_ok,
    check_live_head_pack,
    impls_for,
    live_head_pack,
    plan,
    register_gemm_impl,
    register_rows_impl,
    rows_for,
    run,
    run_chain,
    unregister_gemm_impl,
)
from nvalchemi_models.models.chi._backends.cute.gemm.spec import (
    BWD_INSTANCES,
    FWD_INSTANCES,
    INSTANCES,
    Accumulate,
    Act,
    Bias,
    Gather,
    GemmSpec,
    HeadNorm,
    HeadNormBwd,
    Load,
    OutSeg,
    Precision,
    ResNorm,
    ResNormBwd,
    RowStats,
    Swiglu,
    SwigluBwd,
    Zero,
)
from nvalchemi_models.models.chi._backends.cute.gemm.tables import install_defaults

install_defaults()

__all__ = [
    "BWD_INSTANCES",
    "FWD_INSTANCES",
    "INSTANCES",
    "Accumulate",
    "Act",
    "Bias",
    "Gather",
    "GemmImpl",
    "GemmPlan",
    "GemmSpec",
    "HeadNorm",
    "HeadNormBwd",
    "Load",
    "OutSeg",
    "Precision",
    "ResNorm",
    "ResNormBwd",
    "RowStats",
    "RowsImpl",
    "Swiglu",
    "SwigluBwd",
    "WeightPack",
    "Zero",
    "chain_ok",
    "impls_for",
    "instances",
    "plan",
    "check_live_head_pack",
    "live_head_pack",
    "prepare",
    "reference",
    "register_gemm_impl",
    "register_rows_impl",
    "rows_for",
    "run",
    "run_chain",
    "unregister_gemm_impl",
]
