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
"""Process plumbing of the multi-rank tests: gloo ranks on a file rendezvous (no port to race for), results handed back by value."""

from __future__ import annotations

import os
import pickle
import tempfile
import time
from collections.abc import Callable
from queue import Empty
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def put_by_value(queue: Any, obj: Any) -> None:
    """``queue.put(obj)`` as plain pickle bytes: no torch storage crosses the processes as a shared fd / shm handle (a rank that exits right after its put
    takes its resource sharer with it, and the parent's unpickle then dies in ``resource_sharer.get_connection``). Pair with :func:`get_by_value`."""
    queue.put(pickle.dumps(obj))


def get_by_value(queue: Any, timeout: float | None = None) -> Any:
    """The object a rank sent with :func:`put_by_value`."""
    return pickle.loads(queue.get(timeout=timeout))  # noqa: S301  pickle of data this test itself queued


def init_gloo(rank: int, world: int, rendezvous: str) -> None:
    """The gloo process group of one rank of :func:`run_ranks`."""
    torch.set_num_threads(
        1
    )  # many ranks run at once under the parallel test workers: one thread each, no oversubscription
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world)


def run_ranks(
    worker: Callable[..., None], world: int, *args: Any, timeout: float = 1800
) -> list[Any]:
    """Spawn ``world`` processes running ``worker(rank, world, rendezvous, queue, *args)`` and return what each put on the queue (one object per rank,
    in arrival order). The worker calls :func:`init_gloo` itself and ends with ``put_by_value(queue, ...)``."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as d:
        rendezvous = os.path.join(d, "rdv")
        procs = [
            ctx.Process(target=worker, args=(r, world, rendezvous, queue, *args))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        rows: list[Any] = []
        deadline = time.monotonic() + timeout
        try:
            while len(rows) < world:
                try:
                    rows.append(get_by_value(queue, timeout=2.0))
                except Empty:
                    dead = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
                    if dead:
                        raise RuntimeError(
                            f"a rank exited with code {dead[0]} before sending its result "
                            f"({len(rows)} of {world} results); its traceback is in the captured stderr"
                        ) from None
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"{len(rows)} of {world} ranks answered in {timeout} s"
                        ) from None
        finally:
            for p in procs:
                if p.is_alive() and len(rows) < world:
                    p.terminate()
            for p in procs:
                p.join()
    return rows
