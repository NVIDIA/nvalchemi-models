# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Chi kernel selection as a table, per GPU capability (no device needed: every function takes the capability).

For each capability: the bundles' arch folder, whether the CuTe package accepts the
capability, every bundle's arch refusal (``None`` = loads), the release table's arch listing and which internals have a native kernel.
``python -m tests.models.chi.kernels.loader._selection --out F.json`` records it; ``test_selection_unchanged.py`` compares the live table
with the recorded baseline, so a change in how a capability resolves is a test failure, never a silent drift.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CAPABILITIES = ((8, 0), (8, 6), (9, 0), (10, 0), (10, 3), (12, 0))


def _bundle_refusal(registry, bundle: str, cap: tuple[int, int]) -> str | None:
    """The refusal the RUNTIME gate (``_check_device``) gives: each spec of the bundle checks the capability with its own
    ``extra_capabilities`` (the arches a spec declares on top of the bundle's folders); the bundle loads when any spec serves it."""
    specs = [sp for sp in registry.CUTE_SPECS.values() if sp.subdir == bundle]
    first = None
    for sp in specs or [None]:
        why = registry.bundle_arch_refusal(
            bundle, cap=cap, extra=() if sp is None else sp.extra_capabilities
        )
        if why is None:
            return None
        first = first or why
    return first


def selection_table() -> dict:
    from nvalchemi_models.models.chi._backends.cute.planning import kernel_table as rreg
    from nvalchemi_models.models.chi._kernels import _layout as bundle_layout
    from nvalchemi_models.models.chi._kernels import _operations as registry
    from nvalchemi_models.models.chi._kernels import (  # noqa: F401  (register the training bundles' specs, as the runtime does)
        _training_operations,
        _weight_gradient_operations,
    )

    bundles = sorted(
        {
            p.name
            for d in Path(registry._CUTE).iterdir()
            if d.is_dir() and not d.name.startswith("_")
            for p in d.iterdir()
            if p.is_dir() and not p.name.startswith("_")
        }
    )  # the op directories under <root>/<arch>/
    out = {}
    for cap in CAPABILITIES:
        out[f"sm{cap[0]}{cap[1]}"] = {
            "arch_dir": bundle_layout.arch_dir_name(cap),
            "accepted": cap in registry._ACCEPTED_CAPABILITIES,
            "bundle_refusal": {b: _bundle_refusal(registry, b, cap) for b in bundles},
            "release_listed": rreg.arch_listed(cap),
            "native_internals": sorted(str(i) for i in rreg.native_internals(cap)),
            "periodic_dense_release": cap in registry.PERIODIC_DENSE_RELEASE_ARCHS,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = selection_table()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(t, indent=1, sort_keys=True) + "\n")
    print(f"SELECTION_TABLE {len(t)} rows -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
