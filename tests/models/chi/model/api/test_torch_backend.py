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

"""The torch model (the canonical execution) is pure torch at run time and compile-able."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]

_RUN = r"""
import json, sys
sys.path[:0] = [{src!r}, {repo!r}]
sys.modules["cutlass"] = None
import torch
from tests.models.chi._systems import builder_args, make_system, pack_systems
from tests.models.chi._v3_builders import build_model
res = []
for grad in (False, True):
    for mode in ("crystal", "molecule"):
        args = builder_args(n_atoms=40, mode=mode, hidden=64, intermediate=128, layers=2, grad_force=grad)
        model = build_model(args)
        model.eval()
        batch = pack_systems([make_system(args, "cpu")], args.n_padded)
        with torch.no_grad() if not grad else torch.enable_grad():
            out = model.predict(batch)
        leaves = [v for v in out.values() if torch.is_tensor(v)] + [v for d in out.values() if isinstance(d, dict) for v in d.values() if torch.is_tensor(v)]
        res.append([mode, grad, bool(leaves) and all(bool(torch.isfinite(v.float()).all()) for v in leaves)])
bundles = sorted(str(getattr(m, "__file__", "")) for m in list(sys.modules.values())
                 if m is not None and "/models/chi/_kernels/" in str(getattr(m, "__file__", "")))
print(json.dumps({{"runs": res, "bundles": bundles, "cutlass": sys.modules.get("cutlass") is not None}}))
"""

# Host-side sizing of the image lists / embedding (list capacities, cutoffs, the builder dispatch): the only allowed break sites.
_ALLOWED_BREAK_FILES = (
    "nvalchemi_models/models/chi/_geometry/disp_basis.py",
    "nvalchemi_models/models/chi/_geometry/list_images.py",
    "nvalchemi_models/models/chi/_geometry/preprocess.py",
    "nvalchemi_models/models/chi/_layers/attention/capacity.py",  # moved from the kernel package
)
_MAX_BREAK_SITES = 5  # disp_basis 173 / 528, list_capacity 205, list_images 361 (the builder) / 373 -- lower it, never raise it


def _subprocess(code: str) -> dict:
    proc = subprocess.run(  # noqa: S603  fixed argv, no untrusted input
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=900, cwd=REPO
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_torch_backend_runs_without_cute():
    r = _subprocess(_RUN.format(src=str(REPO / "src"), repo=str(REPO)))
    assert [x[2] for x in r["runs"]] == [True] * 4, r["runs"]
    assert r["bundles"] == [], r["bundles"]
    assert not r["cutlass"]


def test_torch_backend_graph_breaks():
    torch = pytest.importorskip("torch")
    import torch._dynamo as dyn  # noqa: PLC0415

    sys.path.insert(0, str(REPO))
    from tests.models.chi._systems import (  # noqa: PLC0415
        builder_args,
        make_system,
        pack_systems,
    )
    from tests.models.chi._v3_builders import build_model  # noqa: PLC0415

    args = builder_args(n_atoms=40, mode="crystal", hidden=64, intermediate=128, layers=2)
    model = build_model(args)
    model.eval()
    batch = pack_systems([make_system(args, "cpu")], args.n_padded)
    dyn.reset()
    with torch.no_grad():
        exp = dyn.explain(model.predict)(batch)
    sites, outside = set(), []
    for b in exp.break_reasons:
        frame = b.user_stack[-1] if b.user_stack else None
        where = f"{frame.filename.split('/src/')[-1]}:{frame.lineno}" if frame else "?"
        sites.add(where)
        # the package path, wherever the tree lives (dev src/, an export, a re-rooted package): match it inside the full filename
        if not (frame and any(a in frame.filename for a in _ALLOWED_BREAK_FILES)):
            outside.append((where, str(b.reason).splitlines()[0][:120]))
    assert not outside, f"graph breaks outside the host-side list / embedding sizing: {outside}"
    assert len(sites) <= _MAX_BREAK_SITES, (
        f"{len(sites)} distinct break sites (ratchet {_MAX_BREAK_SITES}): {sorted(sites)}"
    )
