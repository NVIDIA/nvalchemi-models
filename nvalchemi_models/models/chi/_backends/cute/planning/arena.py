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

"""Workspace arena of a bundle plan: ONE allocation, named slices, nothing allocated inside ``run``.

``plan`` returns an :class:`ArenaLayout` (named byte requests, aligned); :class:`Arena` allocates the layout once, on
the plan's device, and hands out views. There is no cache keyed on the system size ``N``: a plan owns its arena for its
life (the buckets of the adapter are the only thing that changes shapes, each bucket having its own plan and arena), so a
captured CUDA graph keeps stable addresses. Slices are disjoint (branch-private workspaces of concurrent graph branches
never alias). ``release`` drops the storage once the graphs that captured it are gone.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import torch

__all__ = [
    "ALIGN",
    "Arena",
    "ArenaLayout",
    "SliceSpec",
    "device_available_bytes",
    "largest_requests",
]

ALIGN = 256  # bytes: every slice offset; any dtype view and any TMA / vector access is aligned


def _round_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


def device_available_bytes(device: torch.device | str) -> int | None:
    """Bytes a new allocation on ``device`` can still get: the device's free memory plus what the caching allocator holds reserved but
    unused. ``None`` off CUDA: nothing to check."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    free, _ = torch.cuda.mem_get_info(dev)
    return int(free + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))


def arena_available_bytes(device: torch.device | str, need: int) -> int | None:
    """Bytes ONE new allocation of ``need`` bytes can get. :func:`device_available_bytes` counts the caching allocator's unused reserve as
    available, but blocks in a CUDA-graph private pool (or fragmented segments) cannot back a large allocation. When ``need`` is above the device's
    free memory the unused cache is returned first and only the real free memory counts."""
    avail = device_available_bytes(device)
    if avail is None or need > avail:
        return avail
    dev = torch.device(device)
    if need <= torch.cuda.mem_get_info(dev)[0]:
        return avail
    torch.cuda.empty_cache()
    return int(torch.cuda.mem_get_info(dev)[0])


def largest_requests(requests: Mapping[str, int], k: int = 3) -> tuple[tuple[str, int], ...]:
    """The ``k`` biggest ``(name, nbytes)`` requests, largest first."""
    return tuple(sorted(((n, int(b)) for n, b in requests.items()), key=lambda nb: -nb[1])[:k])


@dataclass(frozen=True)
class SliceSpec:
    """One named slice: ``nbytes`` requested, placed at ``offset`` (a multiple of its alignment)."""

    name: str
    nbytes: int
    offset: int
    align: int = ALIGN

    @property
    def end(self) -> int:
        return self.offset + self.nbytes


class ArenaLayout:
    """Immutable named layout (build with :meth:`from_requests`); ``total_bytes`` is the one allocation size."""

    def __init__(self, slices: Iterable[SliceSpec]) -> None:
        self._slices = {s.name: s for s in slices}
        self.total_bytes = max((_round_up(s.end, ALIGN) for s in self._slices.values()), default=0)

    @classmethod
    def from_requests(
        cls,
        requests: Mapping[str, int] | Iterable[tuple[str, int]],
        *,
        align: int = ALIGN,
        overlay: Iterable[Iterable[str]] = (),
    ) -> ArenaLayout:
        """Place ``name -> nbytes`` requests back to back (insertion order), each ``align``-aligned.

        ``overlay``: groups of slice names whose live ranges are DISJOINT in time (stage-lifetime aliasing: e.g. the embedding's
        scratch is dead before the first layer runs). The names of every group are taken out of the main placement and each group
        is placed back to back from ONE common base after it: the region costs the largest group, not their sum. The caller
        guarantees that no slice of one group is read after any slice of another group is first written."""
        items = list(requests.items()) if isinstance(requests, Mapping) else list(requests)
        groups = [list(g) for g in overlay]
        overlaid = {n for g in groups for n in g}
        sizes = {name: int(nbytes) for name, nbytes in items}
        missing = overlaid - sizes.keys()
        if missing:
            raise ValueError(f"overlay names without a request: {sorted(missing)[:4]}")
        if sum(len(g) for g in groups) != len(overlaid):
            raise ValueError("a slice is in two overlay groups")
        seen: set[str] = set()
        slices: list[SliceSpec] = []
        off = 0
        for name, nbytes in items:
            if name in seen:
                raise ValueError(f"duplicate arena slice {name!r}")
            seen.add(name)
            if int(nbytes) < 0:
                raise ValueError(f"arena slice {name!r}: negative size {nbytes}")
            if name in overlaid:
                continue
            off = _round_up(off, align)
            slices.append(SliceSpec(name, int(nbytes), off, align))
            off += int(nbytes)
        base = _round_up(off, align)
        for g in groups:
            goff = base
            for name in g:
                goff = _round_up(goff, align)
                slices.append(SliceSpec(name, sizes[name], goff, align))
                goff += sizes[name]
        return cls(slices)

    def __contains__(self, name: str) -> bool:
        return name in self._slices

    def __getitem__(self, name: str) -> SliceSpec:
        return self._slices[name]

    def __iter__(self):
        return iter(self._slices.values())

    def __len__(self) -> int:
        return len(self._slices)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._slices)


class Arena:
    """The single allocation of a plan. Views only: :meth:`tensor` / :meth:`raw` never allocate storage.

    Args:
        layout: The plan's layout.
        device: Allocation device.
        zero: Zero the storage once at construction (never again: kernels write before read).
    """

    def __init__(
        self, layout: ArenaLayout, device: torch.device | str = "cpu", *, zero: bool = False
    ) -> None:
        self.layout = layout
        self.device = torch.device(device)
        self._buf: torch.Tensor | None = torch.empty(
            layout.total_bytes, dtype=torch.uint8, device=self.device
        )
        if zero:
            self._buf.zero_()
        self._ptr = self._buf.data_ptr()
        self._raw = {s.name: self._buf[s.offset : s.end] for s in layout}
        self.keepalive: dict[
            int, object
        ] = {}  # objects a captured graph of this arena's session reads (kernel workspaces); dropped with the arena

    @property
    def nbytes(self) -> int:
        return self.layout.total_bytes

    @property
    def data_ptr(self) -> int:
        """Base address; constant for the arena's life (what a captured graph baked in)."""
        return self._ptr

    @property
    def released(self) -> bool:
        return self._buf is None

    def _check(self) -> None:
        if self._buf is None:
            raise RuntimeError("arena storage was released")

    def raw(self, name: str) -> torch.Tensor:
        """The slice as a ``uint8`` view of exactly its requested bytes."""
        self._check()
        return self._raw[name]

    def tensor(self, name: str, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor:
        """The slice viewed as ``dtype`` / ``shape`` (must fit the slice; no copy, no allocation)."""
        self._check()
        need = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        spec = self.layout[name]
        if need > spec.nbytes:
            raise ValueError(
                f"arena slice {name!r}: {shape} {dtype} needs {need} B, the slice has {spec.nbytes}"
            )
        return self._raw[name][:need].view(dtype).view(shape)

    def release(self) -> None:
        """Drop the storage (call after every graph that captured it is destroyed)."""
        self._buf = None
        self._raw = {}
        self.keepalive = {}
