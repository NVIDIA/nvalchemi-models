# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Allowed weight-only Gaussian windows with conservative distance-bin spans."""

import weakref

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Float64, Int32
from cutlass.cute.runtime import from_dlpack
from norm_init_windows_pruned import _support_half
from norm_init_windows_recip import _prepare_windows

BIN_COUNT = 256


@cute.jit
def _prepare_group_bins(
    windows: cute.Tensor,
    env_params: cute.Tensor,
    bins: cute.Tensor,
    thread,
    GROUP: cutlass.Constexpr,
):
    cutoff = Float64(env_params[GROUP, 0])
    for piece in cutlass.range_constexpr(BIN_COUNT // 128):
        index = thread + piece * 128
        left = cutoff * Float64(index - 1) / Float64(BIN_COUNT)
        right = cutoff * Float64(index + 2) / Float64(BIN_COUNT)
        begin_low = Int32(0)
        begin_high = Int32(128)
        end_low = Int32(0)
        end_high = Int32(128)
        for step in cutlass.range_constexpr(8):
            if begin_low < begin_high:
                middle = (begin_low + begin_high) // 2
                upper_bound = windows[GROUP, 2, middle]
                if upper_bound < left:
                    begin_low = middle + 1
                else:
                    begin_high = middle
            if end_low < end_high:
                middle = (end_low + end_high) // 2
                lower_bound = windows[GROUP, 3, middle]
                if lower_bound <= right:
                    end_low = middle + 1
                else:
                    end_high = middle
        bins[GROUP, index, 0] = begin_low
        bins[GROUP, index, 1] = end_low


@cute.kernel
def _prepare_model(
    centres: cute.Tensor,
    widths: cute.Tensor,
    env_params: cute.Tensor,
    windows: cute.Tensor,
    support: cute.Tensor,
    bins: cute.Tensor,
    model_records: cute.Tensor,
    bin_scales: cute.Tensor,
):
    thread, _, _ = cute.arch.thread_idx()
    _prepare_windows(centres, widths, windows, thread)
    record = cute.make_rmem_tensor((2,), Float32)
    for group in cutlass.range_constexpr(2):
        record[0] = centres[group, thread]
        record[1] = Float32(windows[group, 4, thread])
        cute.autovec_copy(record, model_records[group, thread, None])
    if thread == 0:
        for group in cutlass.range_constexpr(env_params.shape[0]):
            cutoff = (env_params.iterator + group * 3).load()
            bin_scale = Float64(0.0)
            if cutoff > Float32(0.0):
                bin_scale = Float64(BIN_COUNT) / Float64(cutoff)
            bin_scales[group] = bin_scale
    cute.arch.sync_threads()
    _prepare_group_bins(windows, env_params, bins, thread, 0)
    _prepare_group_bins(windows, env_params, bins, thread, 1)
    if thread < 32:
        s00 = _support_half(centres, widths, env_params, thread, 0, 0)
        s01 = _support_half(centres, widths, env_params, thread, 0, 1)
        s10 = _support_half(centres, widths, env_params, thread, 1, 0)
        s11 = _support_half(centres, widths, env_params, thread, 1, 1)
        if thread == 0:
            support[0] = Int32(s00) | (Int32(s01) << 1) | (Int32(s10) << 2) | (Int32(s11) << 3)


@cute.jit
def _prepare_host(
    centres: cute.Tensor,
    widths: cute.Tensor,
    env_params: cute.Tensor,
    windows: cute.Tensor,
    support: cute.Tensor,
    bins: cute.Tensor,
    model_records: cute.Tensor,
    bin_scales: cute.Tensor,
    stream,
):
    _prepare_model(
        centres, widths, env_params, windows, support, bins, model_records, bin_scales
    ).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)


_PREP_CODE = {}
_MODEL_STATE = {}
_retired = []


def cached_model_state(centres, widths, env_params, eps):
    parameters = (centres, widths, env_params)
    try:
        versions = tuple(parameter._version for parameter in parameters)
    except RuntimeError:
        versions = None
    shapes = tuple(
        (tuple(parameter.shape), str(parameter.dtype), parameter.device) for parameter in parameters
    )
    key = (tuple(id(parameter) for parameter in parameters), float(eps), shapes)
    entry = _MODEL_STATE.get(key)
    same_parameters = entry is not None and all(
        ref() is parameter for ref, parameter in zip(entry[0], parameters)
    )
    if same_parameters and versions is not None and entry[1] == versions:
        return entry[2]

    if same_parameters:
        windows, support, bins, model_records, bin_scales = entry[2]
    else:
        windows = torch.empty(
            (centres.shape[0], 5, centres.shape[1]), device=centres.device, dtype=torch.float64
        )
        support = torch.empty((1,), device=centres.device, dtype=torch.int32)
        bins = torch.empty(
            (centres.shape[0], BIN_COUNT, 2), device=centres.device, dtype=torch.int32
        )
        model_records = torch.empty(
            (centres.shape[0], centres.shape[1], 2), device=centres.device, dtype=torch.float32
        )
        bin_scales = torch.empty((env_params.shape[0],), device=centres.device, dtype=torch.float64)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    args = tuple(
        from_dlpack(tensor, assumed_align=16)
        for tensor in (*parameters, windows, support, bins, model_records, bin_scales)
    )
    fn = _PREP_CODE.get(shapes)
    if fn is None:
        fn = cute.compile(_prepare_host, *args, stream)
        _PREP_CODE[shapes] = fn
    fn(*args, stream)

    def release_model_parameter(ref, cachekey=key):
        saved = _MODEL_STATE.get(cachekey)
        if saved is not None and any(reference() is None for reference in saved[0]):
            # the weights died: dropped, not retired. Whatever can still replay a graph over this entry holds those weights
            # (a held capture replays bit for bit after its wrapper is dropped), so no such graph is left
            _MODEL_STATE.pop(cachekey, None)

    refs = tuple(weakref.ref(parameter, release_model_parameter) for parameter in parameters)
    prepared = (windows, support, bins, model_records, bin_scales)
    if key in _MODEL_STATE:
        _retired.append(_MODEL_STATE.pop(key))
    _MODEL_STATE[key] = (refs, versions, prepared)
    return prepared
