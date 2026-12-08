# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Common compile-cache coordination with explicit per-cache maintenance."""

from __future__ import annotations

import logging
from functools import wraps
from typing import TYPE_CHECKING, NamedTuple, ParamSpec, Protocol, TypeVar, cast

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

_LOGGER = logging.getLogger("nvalchemi_models._kernels.fastf32")
_P = ParamSpec("_P")
_Kernel = TypeVar("_Kernel")
_Key = TypeVar("_Key")
_KeyContra = TypeVar("_KeyContra", contravariant=True)
_KernelCo = TypeVar("_KernelCo", covariant=True)


class KernelCompileCacheInfo(NamedTuple):
    """Snapshot of the number of live compiled handles in a family cache."""

    currsize: int


class _CachedKernel(Protocol[_KeyContra, _KernelCo]):
    def __call__(self, key: _KeyContra, /) -> _KernelCo: ...

    def cache_info(self) -> KernelCompileCacheInfo: ...

    def clear(self) -> None:
        """Discard cached handles after the caller has quiesced their use."""


def compile_kernel(compiler: Callable[_P, _Kernel], *args: _P.args, **kwargs: _P.kwargs) -> _Kernel:
    """Log one cold compile attempt, forwarding all of the compiler's arguments."""
    operation = args[0] if args else None
    name = getattr(operation, "__qualname__", type(operation).__qualname__)
    _LOGGER.info("Compiling FastF32 %s (%s)", name, kwargs.get("options", "default target"))
    return compiler(*args, **kwargs)


def cached_kernel(
    cache: dict[_Key, _Kernel],
    lock: AbstractContextManager[object],
) -> Callable[[Callable[[_Key], _Kernel]], _CachedKernel[_Key, _Kernel]]:
    """Reuse the caller's keyed cache and serialize compile-once misses.

    A warm hit does not acquire the compile lock. Misses use the caller's lock
    and recheck the key before compiling. Exceptions propagate without caching.
    Only the decorator should write the caller's dictionary while calls are
    in flight. Use `cache_info()` for a size snapshot. There is no automatic
    eviction. Before calling `clear()`, stop concurrent use of the cache,
    complete GPU work using its handles, and retire any CUDA graphs that can
    replay them. Clearing does not synchronize devices or coordinate launches.
    """

    def decorate(compile_for_key: Callable[[_Key], _Kernel]) -> _CachedKernel[_Key, _Kernel]:
        @wraps(compile_for_key)
        def get(key: _Key) -> _Kernel:
            compiled = cache.get(key)
            if compiled is not None:
                return compiled
            with lock:
                compiled = cache.get(key)
                if compiled is None:
                    compiled = compile_for_key(key)
                    cache[key] = compiled
                return compiled

        def cache_info() -> KernelCompileCacheInfo:
            return KernelCompileCacheInfo(currsize=len(cache))

        def clear() -> None:
            """Discard this cache's handles; the caller has quiesced use."""
            with lock:
                cache.clear()

        get.cache_info = cache_info  # type: ignore[attr-defined]
        get.clear = clear  # type: ignore[attr-defined]
        return cast("_CachedKernel[_Key, _Kernel]", get)

    return decorate
