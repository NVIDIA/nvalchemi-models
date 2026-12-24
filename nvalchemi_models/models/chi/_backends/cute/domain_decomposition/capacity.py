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

"""Capacity budgets of a domain-decomposed step, as pure functions (no collectives): the per-rank GPU peak and the pinned host bytes a decomposition needs,
and the limits they are compared with. ``DomainStep._agree_budget`` all-reduces the inputs and raises ``MemoryBudgetRefused`` on every rank alike.

The GPU prediction applies to one configuration only (gradient head, row chunk 65536, layer inputs checkpointed every second layer, owned inputs, offloaded
kept inputs); the offload pins (kept layers + 1) buffers of owned atoms x hidden fp32 per rank. A configuration outside that has no GPU prediction
(``None``): only the host budget applies to it. The defaults of :class:`~.options.DomainDecompositionOptions` that feed the limits (``ranks_per_node=4``,
``gpu_memory_fraction=0.98``, ``host_memory_fraction=0.85``) describe a node with four GPUs and a host that is shared by its ranks, the node type the prediction was
fitted on; set them for another node type.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace

from .options import DomainDecompositionOptions

__all__ = [
    "CapacityLimits",
    "auto_limits",
    "host_snapshot_gib",
    "pinned_gib_per_rank",
    "predict_gpu_peak_gib",
]

GIB = 2**30

# Allocated peak of the worst rank, modelled as linear in its key columns: alloc = FIXED + SLOPE x (columns x hidden x 4 bytes in GiB); FIXED and SLOPE are the
# fitted coefficients. The NEED of the step is the allocated peak plus a small margin: the reserved peak holds cached-free blocks and is not a need.
# Fitted on a water droplet of 1.0e9 atoms (gradient head, hidden 768, 6 layers, the configuration above) on GB300 GPUs, four per node: 72 ranks (worst rank 19.83 M key
# columns) allocated 207.8 GiB; 64 ranks (about 21.8 M columns) 226.2 GiB; and one node of 4 M atoms (1.484 M columns) 41.65 GiB. One line through the 72-rank
# and one-node points predicts the 64-rank point within 0.5 GiB. Other GPUs, models and systems are not calibrated: the prediction is an estimate there.
ALLOC_FIXED_GIB = 28.2
ALLOC_SLOPE = 3.166
NEED_MARGIN_GIB = 3.0
CALIBRATED_ROW_CHUNK_SIZE = 65536
CALIBRATED_CKPT_EVERY = 2


@dataclass(frozen=True)
class CapacityLimits:
    """What a rank may use. ``device_gib`` None = no GPU-memory check; ``host_limit_gib`` None = no host check (the node's usable bytes, the OOM
    killer's limit times ``host_frac``); ``gpu_frac`` is the share of the device a predicted reserved peak may take."""

    device_gib: float | None = None
    host_limit_gib: float | None = None
    ranks_per_node: int = 4
    gpu_frac: float = 0.98
    cap_gib: float | None = (
        None  # an explicit per-process cap: the tighter of it and the device applies
    )

    def gpu_limit_gib(self) -> float | None:
        """The GPU memory a rank may need: the explicit cap, else ``gpu_frac`` of the device (the smaller if both are set); None = no check."""
        lims = [
            x
            for x in (
                self.cap_gib,
                None if self.device_gib is None else self.gpu_frac * self.device_gib,
            )
            if x is not None
        ]
        return min(lims) if lims else None

    @staticmethod
    def off() -> CapacityLimits:
        return CapacityLimits()


def pinned_gib_per_rank(
    spec, nr: int, ckpt_every: int, offload: bool, streamed: bool = True
) -> float:
    """Pinned host bytes of one rank's input offload, GiB: buffers of (owned atoms, hidden) fp32 -- the kept layers (layer 0's copy is rebuilt on the
    streamed stack) plus the stage buffer. 0 without the offload."""
    if not offload:
        return 0.0
    kept = [
        layer for layer in range(int(spec.layers)) if ckpt_every <= 1 or layer % ckpt_every == 0
    ]
    return (len(kept) - (1 if streamed else 0) + 1) * int(nr) * int(spec.hidden) * 4 / GIB


def predict_gpu_peak_gib(
    spec, n_cols: int, *, row_chunk_size: int, ckpt_every: int, owned_inputs: bool, offload: bool
) -> tuple[float, float] | None:
    """(allocated peak, need) GiB predicted for a rank with ``n_cols`` key columns in the gradient step -- need = allocated + a small margin -- or None
    when the configuration is not the modelled one (gradient head, chunk 65536, ``ckpt_every`` 2, owned inputs, offload). The slope is per column x
    hidden; the layer count is not scaled."""
    if not (
        getattr(spec, "head_kind", "") == "gradient"
        and row_chunk_size == CALIBRATED_ROW_CHUNK_SIZE
        and ckpt_every == CALIBRATED_CKPT_EVERY
        and owned_inputs
        and offload
    ):
        return None
    alloc = ALLOC_FIXED_GIB + ALLOC_SLOPE * int(n_cols) * int(spec.hidden) * 4 / GIB
    return alloc, alloc + NEED_MARGIN_GIB


def host_snapshot_gib() -> SimpleNamespace:
    """This process's RSS and the node's usable limit (min of MemTotal and the job cgroup's limit), GiB; NaN where the file is absent."""

    def kb(path: str, key: str) -> float:
        try:
            with open(path) as fh:
                return next(int(ln.split()[1]) for ln in fh if ln.startswith(key)) / 2**20
        except (OSError, StopIteration, ValueError):
            return float("nan")

    cg = float("inf")
    for base, fn in (
        ("/sys/fs/cgroup", "memory.max"),
        ("/sys/fs/cgroup/memory", "memory.limit_in_bytes"),
    ):
        try:
            with open(os.path.join(base, fn)) as fh:
                v = fh.read().strip()
            cg = float("inf") if v == "max" else min(int(v) / GIB, 1e6)
            break
        except (OSError, ValueError):
            continue
    total = kb("/proc/meminfo", "MemTotal:")
    return SimpleNamespace(
        rss_gib=kb("/proc/self/status", "VmRSS:"),
        limit_gib=min(total, cg) if total == total else cg,
    )


def auto_limits(device, options: DomainDecompositionOptions) -> CapacityLimits:
    """The limits of this process's device and node: the CUDA device's total memory (None off CUDA) and ``options.host_memory_fraction`` of
    min(MemTotal, cgroup limit) (None when unreadable or unbounded); ``ranks_per_node``, ``gpu_memory_fraction`` and ``gpu_memory_limit_gib`` from the options.
    ``options.check_memory_budget=False`` gives :meth:`CapacityLimits.off`."""
    import torch

    if not options.check_memory_budget:
        return CapacityLimits.off()
    dev_gib = None
    if torch.cuda.is_available() and getattr(device, "type", str(device)) == "cuda":
        dev_gib = torch.cuda.get_device_properties(device).total_memory / GIB
    lim = host_snapshot_gib().limit_gib
    host = options.host_memory_fraction * lim if lim == lim and lim < 1e5 else None
    return CapacityLimits(
        device_gib=dev_gib,
        host_limit_gib=host,
        ranks_per_node=options.ranks_per_node,
        gpu_frac=options.gpu_memory_fraction,
        cap_gib=options.gpu_memory_limit_gib,
    )
