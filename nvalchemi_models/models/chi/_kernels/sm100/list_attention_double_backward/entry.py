# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Entry of ``list_attention_double_backward`` on sm_100: the 43-argument double-backward contract (``row0`` after ``tile_cols``, rows may be rectangular) onto ``kernel._run_one``, the kernel's host function in the production argument order."""

import os  # noqa: F401

import kernel as _k  # sibling file (the registry loader puts kernel/ on sys.path while it imports)


def _check_delta():
    """The kernels fold the taper width in at import (``CM_DELTA`` of the kernel module), while ``set_attn_cutoff_delta`` documents it
    as a runtime value: a call made after the process delta changed would return silently wrong gradients, so it raises."""
    from nvalchemi_models.models.chi._layers.attention import cutoff as _cutoff_mode

    dl = float(_cutoff_mode.attn_cutoff_delta())
    if dl != _k.CM_DELTA:
        raise RuntimeError(
            f"list_attention_double_backward: attn_cutoff_delta is {dl} but the kernels were compiled at import with "
            f"{_k.CM_DELTA}; the taper width of this bundle is fixed per process (set it before the first import)"
        )


def run(*args):
    """``run(<20 inputs>, row0, o32, lse, go, dD, <8 dd_*>, <10 g2_* outputs>)`` -- 43 arguments, any ``row0 / NR / N``."""
    if len(args) != 43:
        raise TypeError(
            f"list_attention_double_backward run takes 43 arguments (33 inputs + 10 outputs), got {len(args)}"
        )
    _check_delta()
    return _k._run_one(*args)
