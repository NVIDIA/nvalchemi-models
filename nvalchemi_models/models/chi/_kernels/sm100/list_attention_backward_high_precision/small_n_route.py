# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which calls of the six_term reach backward the small-N kernel (``list_bwd_six_term_small_n.py``) serves."""

DH = 128
NB = 64
CD = 24
SMALL_N_MAX = 256
SMALL_C_HARD = 384
SMALL_C_MAX = 384


def handles(q, k, gq, nbr_dist, dD, params, row0):
    """The class this module serves: P == 1, N == NR <= 256, row0 == 0, H == 2 HL with HL a multiple of 4, DH 128, NB 64, CD 24, C <= 384, fp32 operands, the bundle's 8-float params or the release pipeline's 16-float tailed form (only the leading 8 are read)."""
    P, H, NR, Dh = (int(s) for s in q.shape)
    N = int(k.shape[2])
    HL = int(gq.shape[2])
    C = int(nbr_dist.shape[-1])
    return (P == 1 and NR == N and N <= SMALL_N_MAX and int(row0) == 0 and Dh == DH and int(gq.shape[3]) == NB
            and int(dD.shape[3]) == CD and H == 2 * HL and HL >= 4 and HL % 4 == 0 and C % 32 == 0 and C <= SMALL_C_MAX
            and int(params.numel()) in (8, 16) and str(q.dtype) == "torch.float32")  # fmt: skip
