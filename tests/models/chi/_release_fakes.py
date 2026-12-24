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

"""CPU stand-ins for the release runtime's tests: a tiny model, a fake ``OptimizedPipeline``, a packed batch and a runtime over the fake pipeline;
the native ``ChiModel`` on a network's weights and its input mapping (``make_spec``) from a test batch."""

from __future__ import annotations

import torch

from nvalchemi_models.models.chi._backends.cute import load_release
from nvalchemi_models.models.chi._backends.cute.spec import kernel_package
from tests.models.chi.conftest import make_tiny_atomistics, make_tiny_stacked_heads
from tests.models.chi.data import make_batch

__all__ = ["_FakePipeline", "_model", "_native", "_packed", "_runtime", "_serve_fake", "chi_inputs"]


def _model(heads=None, **kw):
    kw = {"head_cutoff_caps": [6.0, 12.0], "embed_cutoff_caps": [6.0, 12.0], **kw}
    return make_tiny_atomistics(heads or make_tiny_stacked_heads(), **kw).eval()


class _FakePipeline:
    """Stands in for ``OptimizedPipeline`` (no GPU kernels here): constant energy / force per slot, an overflow on demand."""

    def __init__(self, k, native=True, overflow_first=0, partial=False, live=(40,), words_first=0):
        self.words_left = words_first
        self.k, self.native, self.overflow_left, self.partial = k, native, overflow_first, partial
        self.plans, self.runs, self.released = [], 0, 0
        self.live, self.measures = (
            list(live),
            0,
        )  # measured live maxima, one per measure_live_slots call (last repeats)

    def plan(self, rows, packs, samples, slots, gradient=False, **kw):
        from types import SimpleNamespace

        self.plans.append((rows, packs, samples, slots, kw))
        stages = {"layer_fwd": SimpleNamespace(native=self.native)}
        if self.partial:
            stages["head_fwd"] = SimpleNamespace(
                native=True
            )  # one stage native, one on the reference
        return SimpleNamespace(
            key=(rows, packs, samples, slots), native=self.native, stage_plans=stages,
            skip_reasons={} if self.native else {"layer_fwd": "no native kernel"},
        )  # fmt: skip

    def run(self, inputs, plan=None):
        from types import SimpleNamespace

        self.runs += 1
        p, n = inputs.pos.shape[:2]
        s = inputs.cell.shape[0]
        e = torch.arange(s * self.k, dtype=torch.float64).reshape(s, self.k)
        f = (
            torch.arange(self.k, dtype=torch.float32)
            .reshape(1, 1, self.k, 1)
            .expand(1, p * n, self.k, 3)
            .clone()
        )
        ovf = torch.zeros(1, dtype=torch.int32)
        if self.words_left > 0:  # deferred-check route: the overflow bit rides in the output words
            self.words_left -= 1
            ovf[0] = 1
        return SimpleNamespace(energy=e, forces=f, stress=None, overflow=ovf)

    def measure_live_slots(self, inputs):
        self.measures += 1
        return self.live[min(self.measures, len(self.live)) - 1]

    def capture(self, inputs, plan=None):
        raise RuntimeError("no graphs on CPU")

    def check_overflow(self, out):
        if self.overflow_left > 0:
            self.overflow_left -= 1
            raise kernel_package()[0].CapacityOverflow(1, 1)

    def release(self):
        self.released += 1

    def evict(self, key):
        self.released += 1


def _packed(model, counts=(3,)):
    from nvalchemi_models.models.chi._inputs.adapters import adapt_chi_input

    return adapt_chi_input(
        make_batch(counts, dataset_ids=(0,) * len(counts)),
        config=model.config,
        heads=model.heads,
    )


def _runtime(model, pipeline, **opts):
    opts.setdefault(
        "release_bundles", "reference"
    )  # CPU: the loader builds no pipeline; the fake one is set below
    rt = load_release(model=model, device="cpu", **opts)
    rt.pipeline = pipeline
    # a fake CUDA pipeline: not the CPU reference run
    rt.unavailable_reason = None
    return rt


def _native(model, *, device="cpu", **serving):
    """A ``ChiModel`` serving the weights of the network ``model`` (``ChiServing`` fields as keywords)."""
    from nvalchemi_models.models.chi import ChiModel
    from nvalchemi_models.models.chi.checkpoint import ChiServing

    native = ChiModel(
        model.config.construction,
        serving=ChiServing(
            **{"high_precision": True, **serving}
        ),  # the tests' class unless they pass one
        device=device,
    )
    native.potential.load_state_dict(model.state_dict(), strict=True)
    return native.eval()


def _serve_fake(native, pipeline, **opts):
    """Bind a CPU runtime over the fake ``pipeline`` to a kernel-path ``native`` model's optimized serving, as its first call would
    (``OptimizedServing._ensure_runtime``); call it with ``OptimizedServing.of(native).run(inputs, "auto")``."""
    from nvalchemi_models.models.chi._backends.cute.activation import OptimizedServing

    rt = _runtime(native.potential, pipeline, **opts)
    rt.options.overflow_check_every = 1  # as ChiModel: every returned result is overflow-checked
    serving = OptimizedServing.of(native)
    serving._init_packer(
        rt,
        default_dataset=None,
        default_charge=0.0,
        default_spin=1.0,
        preset=None,
        pack_size=None,
    )
    return serving.runtime


def chi_inputs(batch) -> dict[str, torch.Tensor]:
    """The ``make_spec`` mapping of a test batch (``tests.models.chi._batches.stack_systems``: long indices, per-system fields with a
    leading system axis, ``spin`` the multiplicity): int32 indices, ``spin`` as 2S, ``dataset_id`` as ``dataset_index``."""
    b = int(batch["batch_ptr"].numel()) - 1
    out = {
        "atomic_numbers": batch["atomic_numbers"].to(torch.int32),
        "positions": batch["positions"].to(torch.float32),
        "batch_idx": batch["batch_idx"].to(torch.int32),
        "batch_ptr": batch["batch_ptr"].to(torch.int32),
        "cell": batch["cell"].reshape(b, 3, 3).to(torch.float32),
        "pbc": batch["pbc"].reshape(b, 3).to(torch.bool),
    }
    if "charge" in batch:
        out["charge"] = batch["charge"].reshape(b).round().to(torch.int32)
    if "spin" in batch:
        out["spin"] = (batch["spin"].reshape(b) - 1.0).round().to(torch.int32)  # multiplicity -> 2S
    if "dataset_id" in batch:
        out["dataset_index"] = batch["dataset_id"].reshape(b).to(torch.int32)
    return out
