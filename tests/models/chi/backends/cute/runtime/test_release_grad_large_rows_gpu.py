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

"""B300 gate rows: the release default-class gradient above the int32 pair-record limit of the bf16 list backward."""

from __future__ import annotations

import pytest
import torch

BOUND = 0.012
# (hidden, mlp, layers, heads): the release models' decoder shapes (random weights)
MODELS = {"small": (768, 3072, 6, 8), "teacher": (2048, 8192, 20, 24)}


def _batch(spec, rows):
    """One pack of one fcc crystal of ``rows`` atoms (``rows`` a multiple of 128: the packer's row granule)."""
    import tests.models.chi._v3_builders as vb
    from nvalchemi_models.models.chi._inputs.packing import pack_batch
    from tests.models.chi._batches import stack_systems

    hid, mlp, layers, heads = spec
    a = vb.builder_args(
        hidden=hid,
        intermediate=mlp,
        layers=layers,
        num_heads=heads,
        n_atoms=rows,
        mode="crystal",
        seed=0,
        n_padded=rows,
    )
    a.structure = "fcc"
    a.elements = "6"  # carbon fcc (the model has the shipped 110-element table; kept C for continuity with the measured numbers)
    batch = pack_batch(
        stack_systems([vb.make_system(a, torch.device("cuda"))]),
        max_atoms_per_pack=rows, fixed_num_packs=1, max_num_samples=1, dataset_id_to_name={0: "test_ds"},
    )  # fmt: skip
    return batch.to("cuda")


def _gpu_ok() -> bool:
    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) not in (
        (10, 3),
        (10, 0),
        (9, 0),
        (8, 0),
    ):
        return False
    from nvalchemi_models.models.chi._kernels._operations import cute_usable

    return cute_usable()


def _cells():
    """The cells by arch. B300 / GB300: teacher past its int32 limit (22528 > 21845) and at 65536, small at 131072 (> 65535). The 80 GB H100
    refuses the teacher at 65536 typed (stage_oom: the attention backward's per-call workspace): teacher 22528, small 69632 and 131072. The
    80 GB A100 also cannot hold the high-precision anchor of the small model past 65535 rows (the sm80 six_term backward OOMs at 69632; 131072 refuses
    arena_capacity): the teacher's boundary cell only."""
    cc = tuple(torch.cuda.get_device_capability()) if torch.cuda.is_available() else (10, 0)
    if cc[0] >= 10:
        return [("teacher", 22528), ("teacher", 65536), ("small", 131072)]
    if cc[0] == 9:
        return [("teacher", 22528), ("small", 69632), ("small", 131072)]
    return [("teacher", 22528)]


@pytest.mark.skipif(not _gpu_ok(), reason="needs the CuTe bundles on a B300 / GB300 / H100 / A100")
@pytest.mark.parametrize(("model_name", "rows"), _cells())
def test_gradient_above_the_int32_limit_matches_high_precision(model_name, rows):
    import tests.models.chi._v3_builders as vb
    from nvalchemi_models.models.chi._backends.cute import OptimizedOptions, load_release

    spec = MODELS[model_name]
    args = vb.builder_args(
        hidden=spec[0], intermediate=spec[1], layers=spec[2], num_heads=spec[3], n_atoms=64, grad_force=True,
        mode="crystal", structure="fcc", n_padded=64,
    )  # fmt: skip
    torch.manual_seed(0)
    # the SHIPPED embedding dims (tests/_v3_builders.SHIPPED_EMBED_DIMS: 110 elements, G / NB / HD = 2 / 128 / 512): the default builder dims
    # (20 elements, readout hidden 128) miss the fused FUSED_EMBEDDING row (fused.py _reason) and land on the readout torch glue, which the release default
    # refuses; the shipped models take the fused row
    model = vb.build_shipped_model(args).to("cuda").eval()
    model.requires_grad_(False)
    opts = OptimizedOptions(high_precision=True, cuda_graph=False, slots=1024)
    batch = _batch(spec, rows)
    default = load_release(model=model, high_precision=False, device="cuda", options=opts)
    with torch.no_grad():
        r = default.predict(batch)
    assert r.path == "release"
    default._drop_all()
    f = r.forces.detach().double().clone()
    assert bool(torch.isfinite(f).all())
    del default
    torch.cuda.empty_cache()
    high_precision = load_release(model=model, high_precision=True, device="cuda", options=opts)
    with torch.no_grad():
        fe = high_precision.predict(batch).forces.detach().double()
    rel = float((f - fe).pow(2).mean().sqrt() / fe.pow(2).mean().sqrt())
    high_precision._drop_all()
    del high_precision, batch, model, fe, f, r
    import gc

    gc.collect()
    torch.cuda.empty_cache()  # the next parametrised cell starts from a clean allocator (a 131072-row cell OOMs behind a teacher cell's arenas)
    assert rel < BOUND, (
        f"{model_name} {rows} rows: default-class vs high-precision relative rms {rel:.5f} (bound {BOUND})"
    )
