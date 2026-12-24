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

"""Path 2 of the Chi code paths: the release inference entry point.

HF export -> :class:`ModelSpec` + weight packs -> :class:`~nvalchemi_models.models.chi._backends.cute.planning.OptimizedPipeline` (the kernel
package, reached only through the ``nvalchemi_models.models.chi._kernels`` seam), with the precision class chosen at load, P >= 1 batching, a
plan / CUDA-graph cache per size bucket, and typed refusals (no fallback): canonical execution (``ChiForAtomisticsBase.predict``, the torch reference) serves
only the explicit reference run ``release_bundles='reference'``; no kernel package, a non-CUDA device or an unsupported GPU is a typed
refusal naming that remedy.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

# the names resolve lazily (a reference-only process imports no kernel seam / loader through this package)
if TYPE_CHECKING:
    from nvalchemi_models.models.chi._backends.cute.loader import (  # noqa: F401
        load_release,
    )
    from nvalchemi_models.models.chi._backends.cute.runtime import (
        LateCapacityOverflow,
        OptimizedRuntime,
    )
    from nvalchemi_models.models.chi._serving.runtime import (
        OptimizedNotWarm,
        OptimizedOptions,
        OptimizedResult,
    )
    from nvalchemi_models.models.chi._serving.spec import precision_key

_LAZY = {
    "LateCapacityOverflow": "nvalchemi_models.models.chi._backends.cute.runtime",
    "OptimizedNotWarm": "nvalchemi_models.models.chi._serving.runtime",
    "OptimizedOptions": "nvalchemi_models.models.chi._serving.runtime",
    "OptimizedResult": "nvalchemi_models.models.chi._serving.runtime",
    "OptimizedRuntime": "nvalchemi_models.models.chi._backends.cute.runtime",
    "load_release": "nvalchemi_models.models.chi._backends.cute.loader",
    "precision_key": "nvalchemi_models.models.chi._serving.spec",
}

__all__ = [
    "LateCapacityOverflow",
    "OptimizedNotWarm",
    "OptimizedOptions",
    "OptimizedResult",
    "OptimizedRuntime",
    "load_release",
    "precision_key",
]


def __getattr__(name: str) -> Any:
    # imported on first use: the loader / runtime / kernel seam stay out of ``import nvalchemi_models.models.chi._backends.cute.<leaf>``
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(mod), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
