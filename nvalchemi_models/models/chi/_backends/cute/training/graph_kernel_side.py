# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kernel-side hooks of CUDA-graph recording: the workspace hold and the cache warm-up the graph routes call.

Importing this module registers the kernels' hooks with the graph guard, so an enabled graph route can record.
"""

from nvalchemi_models.models.chi._backends.cute.gemm.six_term_matmul import warm_cache_tensors
from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import hold_for_process
from nvalchemi_models.models.chi._training.cuda_graph_guard import register_kernel_side

register_kernel_side(hold_for_process=hold_for_process, warm_cache_tensors=warm_cache_tensors)
