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

"""The path-2 runtime: packed batch -> release pipeline -> physical energy / forces / stress, falling back to canonical execution.

:class:`OptimizedRuntime` owns the loaded HF model (canonical execution, the reference), the :class:`OptimizedPipeline` (optimized execution) and the
per-bucket plan cache. ``predict(ChiBatch)`` returns the physical result of each sample's OWNING head slot:

* Buckets are keyed ``(P, N, S, slots, gradient)``: the pack shape of the batch. A bucket plans once (host), captures one
  CUDA graph of the whole step, and replays it while only the positions (and the cell) change -- the workload of a
  relaxation or an MD run. Anything else that enters the graph (species, sample ids, dataset ids, charge, spin, pbc)
  changing re-plans / re-captures.
* The image-list capacity (``slots``) is a parameter of the kernels, sized from the system: the first time a pack shape
  plans, the live maximum (periodic images inside the list cutoff, any row) is measured ONCE with the list builder
  (``OptimizedPipeline.measure_live_slots``: one launch, one host sync, at plan time only) and the bucket plans
  ``slots_for_live(max_live)`` = ``round_up(max(1.25 x max_live, max_live + 32), 32)``. A structure change re-measures. A
  later frame whose row needs more (``check_overflow``, the existing per-step read) re-measures and re-plans at the larger
  capacity -- never a dropped image; MD systems are fixed, so this is rare. ``OptimizedOptions.slots`` (an int) overrides the
  initial capacity; it still grows on overflow.
* Path 1 (``model.predict``, the torch reference) runs only when it is asked for: ``release_bundles='reference'`` (the model's canonical execution). Everything optimized execution cannot serve (no kernel
  package, a non-CUDA device, an unsupported GPU, a model outside the pipeline's contract, a plan refusal ``BundleUnsupported``, a
  non-native stage, an envelope edge, exhausted image-list overflow retries, a capture failure) raises its TYPED refusal
  (``route_report.RuntimeRefused`` and subclasses, with a ``code``) whose message names the remedy (``release_bundles='reference'``).

Runs under ``torch.no_grad``; the gradient head's forces come out of the pipeline's backward chain.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import importlib
import logging
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from nvalchemi_models.models.chi._serving.runtime import (
    OptimizedNotWarm,
    OptimizedResult,
    ServingRuntime,
    _capturing,
    _layout_ok,
)

__all__ = [
    "REFERENCE_REMEDY",
    "LateCapacityOverflow",
    "OptimizedRuntime",
]

logger = logging.getLogger("nvalchemi_models.models.chi._backends.cute")

REFERENCE_REMEDY = "canonical execution runs the torch reference"


def with_remedy(message: str) -> str:
    """``message`` naming the remedy of a release refusal (:data:`REFERENCE_REMEDY`), once: every typed refusal the runtime raises to the
    user goes through here (``_runtime_refusal``, ``_periodic_dense_refusal``, the envelope refusals, the loader's
    ``pipeline_refusal``, the strict raises)."""
    return message if REFERENCE_REMEDY in message else f"{message} ({REFERENCE_REMEDY})"


class KernelPackageAbsent(RuntimeError):
    """The release refusal when the kernel package itself is absent (its ``route_report.RuntimeRefused`` cannot be imported): a
    ``RuntimeError`` with the same ``code`` attribute (``kernel_package_absent``), its message naming the remedy."""

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code or "kernel_package_absent"


def _runtime_refusal(reason: str, code: str | None, cause: BaseException | None) -> Exception:
    """A refusal ``predict`` may not fall back from, as the TYPED ``route_report.RuntimeRefused`` (a ``RuntimeError``) carrying ``code``
    (``plan_refused`` when the refusal had none) and ``cause``, its message naming the remedy (:func:`with_remedy`); recorded in the
    process-wide refusal list. :class:`KernelPackageAbsent` (a ``RuntimeError`` with the code) when the kernel package itself is absent."""
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    reason = with_remedy(reason)
    R, _ = kernel_package()
    if R is None:
        return KernelPackageAbsent(reason, code)
    rrm = importlib.import_module(f"{R.__name__}.route_report")
    out = rrm.RuntimeRefused(reason, code=code or "plan_refused")
    out.__cause__ = cause
    rrm.record_refusal(out)
    return out


def kernel_switches() -> Any | None:
    """The kernel package's process-switch registry (``nvalchemi_models.models.chi._backends.cute.switches``), or ``None`` when the package is absent."""
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    if kernel_package()[0] is None:
        return None
    return importlib.import_module("nvalchemi_models.models.chi._backends.cute.switches")


def _under_own_switches(fn):
    """Run a predict entry under the process switches its model was loaded with (``loader.bind_own_switches``), and put the process's back
    afterwards (``switches.use``). The switches are process-wide and the LAST model built or loaded wins: without the scope a second runtime
    loaded in the same process (two models, an A/B, an ensemble) made the first one's release path read the other model's
    switches (its attention cutoff taper). Host work only (module globals; no torch op): a no-op body where the process
    already carries this model's switches."""

    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        model = getattr(self, "model", None)
        sw = None if model is None else kernel_switches()
        snap = None if sw is None else sw.bound(getattr(model, "config", model))
        if (
            snap is None
        ):  # a model never loaded through ``load_release`` (a stand-in model / runtime): nothing to scope
            return fn(self, *args, **kwargs)
        with sw.use(snap):
            return fn(self, *args, **kwargs)

    return run


class _EvictedForMemory(Exception):
    """INTERNAL: a bucket's stage ran out of device memory and the other cached buckets were evicted (:meth:`OptimizedRuntime._run`); ``predict_release``
    plans the bucket again and runs it once more. ``__cause__`` is the original typed refusal, raised if the second run refuses too."""


class LateCapacityOverflow(RuntimeError):
    """The image list overflowed its slot capacity in a call (or calls) whose result was already returned.

    Raised by a deferred overflow check (``OptimizedOptions.overflow_check_every`` != 1, or
    :meth:`OptimizedRuntime.check_overflow`): the runtime has ALREADY re-planned at a larger capacity, so the next call is
    valid, but the ``calls_affected`` calls since the last read may have used a truncated image list (a dropped far image).
    The caller rewinds (``md_graph.CapturedBlock`` does it itself) or restarts from its last good state.

    It need NOT be about the call that raised it: the overflow words are kept per bucket, and an unread window is also read when its
    bucket is evicted by ANOTHER bucket's call (LRU, a regrowth). So the exception names the ORIGINAL bucket (``bucket_key`` =
    ``(P, N, S, slots, gradient)``) and the runtime call numbers (``first_call`` .. ``last_call``, ``OptimizedRuntime.call_count``)
    that produced the overflowed results, and ``current_call``, the call that was running when it was raised. Only the results of
    ``first_call .. last_call`` of that bucket are suspect; ``current_call`` is valid unless it is in that range.
    """

    def __init__(
        self,
        calls_affected: int,
        slots_before: int,
        slots_after: int,
        *,
        bucket_key: tuple | None = None,
        first_call: int | None = None,
        last_call: int | None = None,
        current_call: int | None = None,
    ) -> None:
        self.calls_affected, self.slots_before, self.slots_after = (
            calls_affected,
            slots_before,
            slots_after,
        )
        self.bucket_key, self.first_call, self.last_call, self.current_call = (
            bucket_key,
            first_call,
            last_call,
            current_call,
        )
        where = ""
        if bucket_key is not None:
            where = (
                f" of bucket {bucket_key} (runtime calls {first_call}..{last_call}; raised during call {current_call}"
                f"{'' if first_call is None or current_call is None or first_call <= current_call <= last_call else ', which is NOT among them'})"
            )
        # how many calls before the raising call the FIRST affected result was returned: a harness discards exactly the last
        # ``first_affected_back + 1`` results of that bucket's calls (``first_call .. last_call`` in the runtime's own numbering)
        self.first_affected_back = (
            None if first_call is None or current_call is None else int(current_call - first_call)
        )
        back = (
            ""
            if self.first_affected_back is None
            else f"; the first affected result was returned {self.first_affected_back} call(s) before this one"
        )
        super().__init__(
            f"image-list capacity overflow in {calls_affected} unchecked call(s){where} (slots {slots_before} -> {slots_after}){back}: "
            "the runtime re-planned; results of those calls may be WRONG (wrong forces, NaN), discard them and rewind to the last checked state"
        )


class _InputsAsBatch:
    """The few batch fields ``_grow_slots`` reads, taken from a bucket's static inputs."""

    def __init__(self, inp) -> None:
        self.pos, self.cell, self.pbc, self.atomic_numbers = (
            inp.pos,
            inp.cell,
            inp.pbc,
            inp.atomic_numbers,
        )
        self.sample_id, self.dataset_id, self.charge, self.spin = (
            inp.sample_id,
            inp.dataset_id,
            inp.charge,
            inp.spin,
        )


@dataclass
class _Bucket:
    key: tuple
    plan: Any
    inputs: Any  # the static EmbeddingFwdInputs
    struct_key: Any = None
    captured: Any = None
    calls: int = 0
    step: Any = None  # the compiled step (options.compile)
    slot_s: Any = (
        None  # (S,) int32 owning slot per sample (the MD finish gather), built at plan time
    )
    slot_a: Any = None  # (P N,) int32 owning slot per packed row: the direct heads' per-slot MD finish gather, built at plan time
    struct_ref: Any = None  # the six structure fields' bytes (``_same_structure``), built on the first structure check
    ovf_acc: Tensor | None = (
        None  # overflow words of THIS bucket's calls (its folded word, or its own accumulator)
    )
    ovf_unchecked: int = 0  # calls accumulated since the last read
    ovf_force: bool = True  # read at the next call (fresh plan / first call)
    ovf_first: int = 0  # runtime call numbers of the unchecked window
    ovf_last: int = 0


@dataclass
class OptimizedRuntime(ServingRuntime):
    """See the module docstring: the optimized runtime, a :class:`~nvalchemi_models.models.chi._serving.runtime.ServingRuntime` with the
    release pipeline, its buckets and its routes (``_predict_model`` / ``_non_release`` are the base's hooks). Build with
    :func:`nvalchemi_models.models.chi._backends.cute.load_release`."""

    md_unfused: dict[str, int] = field(
        default_factory=dict
    )  # MD glue fold off for a bucket: reason -> calls
    partial_reasons: dict[str, str] = field(
        default_factory=dict
    )  # bundle -> reason of a stage on the torch reference
    partial_logged: set = field(default_factory=set, repr=False)
    arena_evictions: int = 0  # cached buckets evicted because a new bucket's arena did not fit (_evict_others_for_arena)
    _arena_warned: set = field(
        default_factory=set, repr=False
    )  # pack shapes whose arena eviction was logged as a warning
    _buckets: dict = field(default_factory=dict, repr=False)
    _slots: dict = field(
        default_factory=dict, repr=False
    )  # (P, N, S) -> image-list capacity of the bucket
    _live: dict = field(
        default_factory=dict, repr=False
    )  # (P, N, S) -> measured live maximum (auto sizing)
    _ovf_acc: Tensor | None = field(
        default=None, repr=False
    )  # the CURRENT bucket's overflow word (what read_overflow / overflow_word serve)
    owned_fused: bool = (
        True  # test hook: False = the torch ``_owned`` chain; production never sets it
    )
    call_count: int = 0  # predict_release calls so far (the numbering of LateCapacityOverflow.first_call / last_call)

    @_under_own_switches
    def predict(
        self,
        batch,
        structure_key: Any = None,
        md_io: dict | None = None,
        *,
        stress_3x3: bool = False,
    ) -> OptimizedResult:
        """:meth:`ServingRuntime.predict <nvalchemi_models.models.chi._serving.runtime.ServingRuntime.predict>` under this model's own process
        switches (:func:`_under_own_switches`)."""
        return super().predict(batch, structure_key, md_io, stress_3x3=stress_3x3)

    @_under_own_switches
    def predict_torch(self, batch) -> OptimizedResult:
        """Path 1 (the torch reference model) as the explicit reference run of this runtime: a kernel the model's bf16-weight linears reach
        and this GPU lacks takes its torch reference inside it instead of refusing (``route_report.reference_allowed``)."""
        from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

        R, _ = kernel_package()
        ctx = (
            importlib.import_module(f"{R.__name__}.route_report").reference_allowed(
                "canonical execution (release_bundles='reference')"
            )
            if R is not None
            else contextlib.nullcontext()
        )
        with ctx:
            return super().predict_torch(batch)

    def set_slot_override(self, slot: int | None) -> None:
        """Return head slot ``slot`` for every sample (``None``: each dataset's owning slot). DIRECT heads only: every slot's prediction is
        computed (energy ``(S, K)``, forces ``(P, N, K, 3)``, stress ``(K, S, 6)``) and normalised per (slot, dataset), so slot ``k`` is the model
        at slot ``k``'s level of theory; a gradient head's backward differentiates the owning slot's energy only (another slot's forces would be
        zero). Fixed before the first call: the slot indices are cached per structure and per bucket."""
        if slot is not None:
            if self.gradient:
                raise ValueError(
                    "OptimizedRuntime.set_slot_override: a gradient head differentiates the owning slot's energy only; another slot has no forces"
                )
            k = int(self.spec.head_slots)
            if not 0 <= int(slot) < k:
                raise ValueError(
                    f"OptimizedRuntime.set_slot_override: slot {slot} outside the model's {k} head slots"
                )
            slot = int(slot)
        if slot != self.slot_override and (
            self._buckets or getattr(self, "_owned_cache", None) is not None or self.call_count
        ):
            raise RuntimeError(
                "OptimizedRuntime.set_slot_override: set it before the first call (slot indices are cached per structure / bucket)"
            )
        self.slot_override = slot
        self._d2s = None

    @staticmethod
    def _host_datasets(batch) -> list[int]:
        ids = batch.meta.get("dataset_id_list") if getattr(batch, "meta", None) else None
        if ids is None:
            ids = batch.dataset_id[batch.sample_mask].tolist()
        return [int(i) for i in ids]

    def _dense_dead(self, batch) -> bool:
        ids = self._host_datasets(batch)
        return bool(ids) and all(self.facts.dense_dead[i] for i in ids)

    def _check_slots_loaded(self, batch) -> None:
        """Refuse (typed, ``slot_not_loaded``) a sample whose dataset's head slot was not built: a runtime loaded for a preset holds only that
        preset's slot(s) (``HeadFacts.kept_slots``). Plan time only (host data, once per structure)."""
        if getattr(self.facts, "kept_slots", None) is None:
            return
        bad = sorted(
            {
                i
                for i in self._host_datasets(batch)
                if not 0 <= i < len(self.facts.dataset_to_slot) or self.facts.dataset_to_slot[i] < 0
            }
        )
        if bad:
            names = [
                self.facts.dataset_names[i] if 0 <= i < len(self.facts.dataset_names) else str(i)
                for i in bad
            ]
            raise _Refused(
                f"dataset(s) {names} are served by head slots this runtime did not load (loaded for preset {getattr(self, 'loaded_preset', None)!r}, "
                f"model slots {list(self.facts.kept_slots)}): load the model for the preset that serves them",
                SLOT_NOT_LOADED,
            )

    def _check_dense_not_periodic(self, batch) -> None:
        """Refuse a periodic sample whose dataset has the dense head group on (``head_group_datasets``; the shared
        :func:`~nvalchemi_models.models.chi._backends.cute.planning.pipeline.check_dense_not_periodic`, which every pipeline entry also calls). The HF path checks it in
        ``data_preprocess``; checked here at plan time (host data, once per structure) and on the world-1 route. Only for models with a
        ``head_group_datasets`` table."""
        cfg = getattr(self.model, "config", None)
        if not getattr(cfg, "head_group_datasets", None) or getattr(batch, "pbc", None) is None:
            return
        from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

        R = kernel_package()[0]
        dense_live = torch.tensor(
            [not d for d in self.facts.dense_dead], dtype=torch.bool, device=batch.pbc.device
        )
        try:
            R.pipeline.check_dense_not_periodic(
                dense_live,
                batch.dataset_id.reshape(-1),
                batch.pbc.reshape(-1, 3),
                batch.sample_mask.reshape(-1),
            )
        except ValueError as cause:
            # typed in every mode (canonical execution refuses it too) and on every route that reaches here
            rrm = importlib.import_module(f"{R.__name__}.route_report")
            mode = self._dense_periodic_mode() if hasattr(self, "_dense_periodic_mode") else "plain"
            exc = rrm.DensePeriodicRefused(
                f"{cause} [dense_periodic={mode!r}]", limit="dense_periodic: image_sum"
            )
            report = getattr(
                self, "route_report", None
            )  # (a stand-in runtime of the unit tests has none)
            if report is not None:
                report.note_refusal(exc)
            raise exc from cause

    def _drop_all(self) -> None:
        """Destroy every captured graph, then the arenas they pinned (the pipeline's sessions are shared)."""
        for b in self._buckets.values():
            if b.step is not None:
                b.step.close()
        self._buckets.clear()
        self._ovf_acc = None
        gc.collect()
        if self.pipeline is not None:
            self.pipeline.release()

    def _evict_bucket(self, key: tuple) -> None:
        """Evict ONE bucket: destroy its graph / compiled step, then drop its pipeline session (the other buckets keep theirs).

        Overflow words it accumulated and nobody read yet are read first (a late raise, never a lost overflow)."""
        b = self._buckets.get(key)
        if b is None:
            return
        if b.ovf_unchecked:
            self._read_acc(
                b,
                _InputsAsBatch(b.inputs),
                b.key[:3],
                b.key[3],
                int(b.inputs.cell.shape[0]),
                this_call_only=False,
            )
        self._buckets.pop(key)
        if b.step is not None:
            b.step.close()
        plan_key = getattr(b.plan, "key", None)
        b.captured = b.step = None
        del b
        gc.collect()  # the graph's finalizer unpins the session
        if self.pipeline is not None and plan_key is not None and hasattr(self.pipeline, "evict"):
            self.pipeline.evict(plan_key)

    def _evict_others_for_arena(self, keep: tuple, exc: Exception) -> bool:
        """A new bucket did not fit in device memory (``arena_capacity``; also ``stage_oom`` and a CUDA-graph capture failure): the memory is held by the OTHER cached buckets, whose captured graphs pin
        their sessions (arena + graph pool) out of the pipeline's reach. Evict every other bucket (they re-plan / re-capture on their next
        call), log the bytes each one returned, and report whether anything was evicted (then the caller retries the run once)."""
        keys = [k for k in self._buckets if k != keep]
        if not keys:
            return False
        cuda = self.device.type == "cuda"

        def free() -> int:
            if not cuda:
                return 0
            torch.cuda.empty_cache()
            return int(torch.cuda.mem_get_info(self.device)[0])

        before = free()
        freed, last = [], before
        for key in keys:
            arena = int(getattr(self._buckets[key].plan, "workspace_bytes", 0) or 0)
            self._evict_bucket(key)
            now = free()
            freed.append(
                f"{key[:3]} arena {arena / 2**30:.2f} GiB, returned {(now - last) / 2**30:.2f} GiB"
            )
            last = now
        self.arena_evictions += len(keys)
        log = (
            logger.debug if keep[:3] in self._arena_warned else logger.warning
        )  # once per pack shape (alternation: every call)
        self._arena_warned.add(keep[:3])
        log(
            "nvalchemi_models.models.chi._backends.cute: arena of bucket %s needs %.2f GiB, %.2f GiB free: evicted %d cached bucket(s) [%s]; %.2f GiB free now "
            "(arena_evictions=%d)",
            keep[:3], getattr(exc, "needed", 0) / 2**30, before / 2**30, len(keys), "; ".join(freed), last / 2**30, self.arena_evictions,
        )  # fmt: skip
        return True

    def _evict_oldest(self) -> None:
        """Evict the least recently used bucket."""
        self._evict_bucket(next(iter(self._buckets)))

    def _invalidate(self, key3: tuple) -> None:
        """A regrown capacity / changed structure of one pack shape ``key3 = (P, N, S)``: drop the buckets of THAT shape (any capacity;
        their ``_slots`` / ``_live`` entries are what changed) and keep every other bucket's graph and session. ``_slots`` / ``_live`` are
        per ``key3`` and the overflow words per bucket, so nothing else is shared with the regrown state."""
        for key in [k for k in self._buckets if k[:3] == key3]:
            b = self._buckets[key]
            b.ovf_unchecked, b.ovf_acc = (
                0,
                None,
            )  # the caller re-plans and re-runs: its stale words are the reason we are here
            self._evict_bucket(key)

    def release(self) -> None:
        """Drop every plan / graph / arena, and the capacities sized so far (the next call measures again)."""
        self._drop_all()
        self._slots.clear()
        self._live.clear()
        self.reset_periodic_dense()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _overflow_gate(self, out, b: _Bucket, batch, key3: tuple) -> None:
        """The overflow read of one call. ``overflow_check_every == 1``: read now (host sync), raise ``CapacityOverflow`` for the
        caller's transparent re-plan + re-run. Otherwise accumulate on the device and read every ``N`` calls (and at the first
        call after a plan): a hit on the call itself re-plans transparently, a hit on EARLIER unchecked calls raises
        :class:`LateCapacityOverflow` (after re-planning). The words are kept PER BUCKET (``_ovf_acc`` points at the current
        bucket's word for ``read_overflow`` / ``overflow_word``)."""
        n = int(self.options.overflow_check_every)
        ovf = out.overflow
        acc_b = (
            getattr(b.inputs, "ovf_acc", None) if b is not None else None
        )  # folded: the overflow kernel ORs into this word itself
        if acc_b is not None:
            if ovf is not None and acc_b.numel() < ovf.numel():
                raise RuntimeError(
                    f"bound overflow word has {acc_b.numel()} words, the plan writes {ovf.numel()}"
                )
            b.ovf_acc = acc_b
        if _capturing():  # inside an outer capture: accumulate into the warm-up's word only, no host read (read_overflow)
            if ovf is None or acc_b is not None:
                self._ovf_acc = b.ovf_acc
                return
            if b.ovf_acc is None or b.ovf_acc.shape != ovf.shape or b.ovf_acc.device != ovf.device:
                raise OptimizedNotWarm(
                    "the overflow word was not allocated by an eager warm-up call of this bucket"
                )
            b.ovf_acc |= ovf
            self._ovf_acc = b.ovf_acc
            return
        if (
            acc_b is None
            and ovf is not None
            and (
                b.ovf_acc is None or b.ovf_acc.shape != ovf.shape or b.ovf_acc.device != ovf.device
            )
        ):
            b.ovf_acc = torch.zeros_like(
                ovf
            )  # allocated eagerly for every bucket: a later capture accumulates into it
        self._ovf_acc = b.ovf_acc
        if n == 1:
            # No reset of the folded word (``acc_b``): this call's own bits are 0 when the read passes (an overflow raises above and the
            # re-plan builds a new bucket with a fresh word), so a reset would only drop bits an outer capture's replays left for the
            # caller's ``read_overflow``.
            self.pipeline.check_overflow(out)
            return
        if ovf is None:
            return
        if acc_b is None:
            b.ovf_acc |= ovf
        b.ovf_unchecked += 1
        if b.ovf_unchecked == 1:
            b.ovf_first = self.call_count
        b.ovf_last = self.call_count
        if b.ovf_force or (n > 0 and b.ovf_unchecked >= n):
            self._read_acc(
                b,
                _InputsAsBatch(b.inputs),
                key3,
                b.key[3],
                out.energy.shape[0],
                this_call_only=b.ovf_unchecked == 1,
            )  # the static inputs hold THIS frame (refilled / written in-kernel)

    def _read_acc(
        self, b: _Bucket, batch, key3: tuple, slots: int, samples: int, *, this_call_only: bool
    ) -> None:
        from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

        R = kernel_package()[0]
        acc, k = b.ovf_acc, b.ovf_unchecked
        b.ovf_force = False
        try:
            R.CapacityOverflow.check(acc, samples)
        except R.CapacityOverflow:
            b.ovf_acc, b.ovf_unchecked = None, 0
            if self._ovf_acc is acc:
                self._ovf_acc = None
            if this_call_only:
                raise  # only the current frame: the caller re-plans and re-runs it
            self._grow_slots(batch, key3, slots, R)
            new = self._slots[key3]
            self._invalidate(key3)
            raise LateCapacityOverflow(
                k,
                slots,
                new,
                bucket_key=b.key,
                first_call=b.ovf_first,
                last_call=b.ovf_last,
                current_call=self.call_count,
            ) from None
        acc.zero_()
        b.ovf_unchecked = 0

    def check_overflow(self, batch=None) -> None:
        """Read the accumulated overflow flags NOW (one host sync): the deferred check of ``overflow_check_every != 1``. Raises
        :class:`LateCapacityOverflow` (after re-planning) when an unchecked call overflowed; no-op without accumulated calls.
        ``batch``: the packed batch of the structure (needed to re-measure); default each bucket's static inputs."""
        for b in [b for b in self._buckets.values() if b.ovf_unchecked and b.ovf_acc is not None]:
            if b.key not in self._buckets:  # evicted by an earlier bucket's late overflow handling
                continue
            self._read_acc(
                b, _InputsAsBatch(b.inputs) if batch is None else batch, b.key[:3], b.key[3], int(b.inputs.cell.shape[0]),
                this_call_only=False,
            )  # fmt: skip

    def overflow_word(self) -> Tensor | None:
        """The device ``int32`` overflow accumulator calls OR their image-list overflow words into (stable storage from the
        first eager call of a bucket on; ``None`` for a plan without overflow words). Captured calls only accumulate; read and
        clear it with :meth:`read_overflow`."""
        return self._ovf_acc

    def read_overflow(self) -> bool:
        """ONE host read: did any call since the last read overflow its image-list capacity? Clears the accumulator. For a
        driver that replays captured blocks of calls: read once per block AFTER the replay; on ``True`` the block's forces
        used a truncated list -- restore the block's start state, :meth:`grow_and_replan`, re-warm eagerly, re-capture,
        re-run. Not allowed inside a capture. Eager calls in between (``overflow_check_every == 1``) read their own words only and leave the
        accumulator alone, so the bits of earlier replays are still reported here."""
        if _capturing():
            raise RuntimeError(
                "read_overflow is a host read: call it after the replay, not inside the capture"
            )
        acc = self._ovf_acc
        if acc is None:
            return False
        hit = bool(acc.any())
        acc.zero_()
        for b in self._buckets.values():
            if b.ovf_acc is acc:
                b.ovf_unchecked = 0
        return hit

    def grow_and_replan(self) -> None:
        """After :meth:`read_overflow` returned ``True``: re-measure the image-list width on the last bucket's static
        positions (the overflowing frame), raise its capacity, and drop every plan and inner graph. The next eager calls
        re-plan and re-capture (warm up again before an outer capture). Not allowed inside a capture."""
        if _capturing():
            raise RuntimeError(
                "grow_and_replan re-plans on the host: call it after the replay, not inside the capture"
            )
        if not self._buckets:
            return
        from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

        R = kernel_package()[0]
        b = next(reversed(self._buckets.values()))
        self._grow_slots(_InputsAsBatch(b.inputs), b.key[:3], b.key[3], R)
        self._invalidate(b.key[:3])

    def _owned_fused(self, R, batch, out, p: int, n: int, *, stress_3x3: bool = False):
        """:meth:`_owned` for a release step in ONE launch (``geom_glue.owned``: no torch gather / multiply / cast; and the overflow guard: an
        overflowed sample's energy / forces / stress are NaN, so a truncated step of a deferred check is never a valid result). The torch
        chain stays only where the kernel cannot run: CPU tensors (the torch reference stages, i.e. the fake-pipeline tests) and canonical execution
        (:meth:`predict_torch`, the torch reference model, any device / dtype). A CUDA release step whose outputs break the kernel's
        contract (dtype / layout) raises ``ValueError`` instead of silently taking a second path."""
        per_slot = not self.gradient
        forces = out.forces.reshape(p, n, self.spec.head_slots, 3) if per_slot else out.forces
        ix = self._owned_index(batch, int(out.energy.shape[0]), per_slot, forces.dtype)
        if not (self.owned_fused and forces.is_cuda):
            return self._owned(
                batch, out.energy, forces, out.stress, per_slot_forces=per_slot
            )  # (S, 6): the front end converts
        return R.owned_outputs(
            forces, ix.get("slot_a"), ix["mask"], out.energy, ix["slot_s"], out.stress,
            out.overflow, None if out.overflow is None else batch.sample_id, per_slot, stress_3x3=stress_3x3,
        )  # fmt: skip

    @staticmethod
    def _inputs_of(batch, R):
        return R.EmbeddingFwdInputs(
            pos=batch.pos.detach().clone().contiguous(),
            # the geometry kernels' layout (geom_prep refuses others): ONE clone when it already holds (the shipped entry points, the op the
            # wrapper_torch_ops records pin here), the cast only otherwise (an fp64 cell)
            cell=(batch.cell.detach().clone() if _layout_ok(batch.cell, torch.float32) else batch.cell.detach().to(torch.float32).contiguous()),
            pbc=batch.pbc.clone() if batch.pbc.is_contiguous() else batch.pbc.contiguous(),
            atomic_numbers=batch.atomic_numbers.clone(), sample_id=batch.sample_id.clone(),
            dataset_id=batch.dataset_id.clone(), charge=batch.charge.clone(), spin=batch.spin.clone(),
        )  # fmt: skip

    _STRUCT_FIELDS = ("atomic_numbers", "sample_id", "dataset_id", "charge", "spin", "pbc")

    @staticmethod
    def _struct_bytes(src) -> torch.Tensor:
        """The six structure fields of ``src`` as ONE flat byte tensor (one ``cat``): one compare instead of six."""
        return torch.cat(
            [getattr(src, k).reshape(-1).view(torch.uint8) for k in OptimizedRuntime._STRUCT_FIELDS]
        )

    @staticmethod
    def _same_structure(b, batch) -> bool:
        """Whether ``batch`` has the structure bucket ``b`` was planned for: ONE device compare (one host sync) of the six fields'
        bytes against the bucket's cached reference bytes, after a host-only shape / dtype / device check (a shape mismatch is a
        miss without touching the device; a dtype or device mismatch takes the per-field ``torch.equal`` loop, the old semantics).
        Byte equality is element equality for the integer / bool fields; a float field compares conservatively (``-0.0`` vs ``0.0``
        is a miss: a re-plan, never a wrong hit)."""
        inp = b.inputs
        pairs = [(getattr(inp, k), getattr(batch, k)) for k in OptimizedRuntime._STRUCT_FIELDS]
        if any(x.shape != y.shape for x, y in pairs):
            return False
        if any(x.dtype != y.dtype or x.device != y.device for x, y in pairs):
            return all(torch.equal(x, y) for x, y in pairs)
        if b.struct_ref is None:
            b.struct_ref = OptimizedRuntime._struct_bytes(inp)
        return torch.equal(b.struct_ref, OptimizedRuntime._struct_bytes(batch))

    def _plan(self, batch, slots: int):
        p, n = batch.pos.shape[:2]
        s = int(batch.cell.shape[0])
        return self.pipeline.plan(
            p * n, p, s, slots, gradient=self.gradient, dense_dead=self._dense_dead(batch)
        )

    @property
    def live_slots(self) -> dict:
        """``(P, N, S) -> measured live maximum`` of the image lists (auto sizing), and ``slots`` -> the planned capacity."""
        return {k: (self._live.get(k), v) for k, v in self._slots.items()}

    def _slots_ceiling(self, R) -> int:
        """The release envelope's list-slot ceiling (every arch): ``contracts.RELEASE_MAX_SLOTS``."""
        return int(R.contracts.RELEASE_MAX_SLOTS)

    def _slots_refusal(self, R, what: str) -> _Refused:
        c = self._slots_ceiling(R)
        return _Refused(
            f"slots={what}: above the release envelope maximum of {c} list slots", "slots_above_max"
        )

    def _measured_slots(self, batch, inputs, key3: tuple, R) -> int:
        """The capacity of a new bucket: the explicit option, else sized from the live maximum measured on ``inputs``
        (one launch + one host sync, here at plan time). A capacity above the envelope ceiling is a typed refusal
        (``slots_above_max``)."""
        ceiling = self._slots_ceiling(R)
        if self.options.slots is not None:
            if int(self.options.slots) > ceiling:
                raise self._slots_refusal(R, f"{int(self.options.slots)} (OptimizedOptions.slots)")
            return int(self.options.slots)
        live = self._measure_live(inputs, R)
        self._live[key3] = live
        if live > ceiling:
            raise self._slots_refusal(R, f"{live} (a row has {live} images)")
        slots = min(
            ceiling,
            R.slots_for_live(
                live, margin=self.options.slots_margin, headroom=self.options.slots_headroom
            ),
        )
        logger.info(
            "nvalchemi_models.models.chi._backends.cute: bucket %s image list: live max %d -> slots %d",
            key3,
            live,
            slots,
        )
        return slots

    def _measure_live(self, inputs, R) -> int:
        """The plan-time live-slot probe: a shape the native list build cannot serve is the pipeline's typed refusal
        (``measure_live_slots_not_native``), except under ``allow_reference_stages`` (the explicit opt-in: the torch build, as the plan's stages)."""
        if not self.options.allow_reference_stages:
            return int(self.pipeline.measure_live_slots(inputs))
        rrm = importlib.import_module(f"{R.__name__}.route_report")
        with rrm.reference_allowed("OptimizedOptions.allow_reference_stages"):
            return int(self.pipeline.measure_live_slots(inputs))

    def _grow_slots(self, batch, key3: tuple, slots: int, R) -> None:
        """An overflow at ``slots``: re-measure the frame and plan a larger capacity (never a dropped image); past the envelope ceiling
        a typed refusal (``slots_above_max``)."""
        ceiling = self._slots_ceiling(R)
        if slots >= ceiling:
            raise self._slots_refusal(R, f"> {ceiling} (image-list overflow at {slots})")
        live = self._measure_live(self._inputs_of(batch, R), R)
        self._live[key3] = max(live, self._live.get(key3, 0))
        if live > ceiling:
            raise self._slots_refusal(R, f"{live} (a row has {live} images)")
        need = R.slots_for_live(
            live, margin=self.options.slots_margin, headroom=self.options.slots_headroom
        )
        new = min(ceiling, max(need, slots + R.SLOT_GRANULE))
        logger.info(
            "nvalchemi_models.models.chi._backends.cute: bucket %s image list overflowed %d slots (live max %d): re-plan at %d",
            key3, slots, live, new,
        )  # fmt: skip
        self._slots[key3] = new

    def _bucket(self, batch, key3: tuple, struct_key, R, md_io: dict | None = None) -> _Bucket:
        if _capturing():  # outer capture: only an existing, warmed bucket of the SAME structure (no planning, no device compare)
            if struct_key is None:
                raise OptimizedNotWarm(
                    "a call inside a capture needs a structure_key (ChiModel passes its pack counter)"
                )
            slots = self._slots.get(key3)
            b = self._buckets.get((*key3, slots, self.gradient)) if slots is not None else None
            if b is None or b.struct_key != struct_key or b.captured is None:
                raise OptimizedNotWarm(
                    f"no warmed bucket for pack {key3} / structure {struct_key!r}: call the model eagerly "
                    f"{int(self.options.capture_on_call)} times with this structure before the capture"
                )
            return b
        slots = self._slots.get(key3)
        if slots is not None:
            key_b = (*key3, slots, self.gradient)
            b = self._buckets.get(key_b)
            if b is not None:
                self._buckets[key_b] = self._buckets.pop(key_b)  # LRU: most recent last
                if struct_key is not None:
                    same = b.struct_key == struct_key
                else:
                    same = self._same_structure(b, batch)
                if same and self._binding_ok(b, md_io):
                    return b
                self._invalidate(
                    key3
                )  # the structure changed: re-plan / re-capture this pack shape (other buckets keep their graphs)
                if self.options.slots is None:
                    slots = None  # ... and re-size: another system of this pack shape has another list width
        while self._buckets and len(self._buckets) >= self.options.max_cached_buckets:
            self._evict_oldest()
        self._md_to_packed(
            batch, md_io
        )  # plan-time only: the capacity is measured on THIS frame, not the pack's stale positions
        self._check_slots_loaded(batch)
        self._check_dense_not_periodic(batch)
        inputs = self._inputs_of(batch, R)
        if struct_key is not None:
            # a front end's structure-keyed pack (the packer): its cell buffer is per structure and refreshed in place every call, so the
            # bucket reads it directly (no second per-call copy, ``_refill``); a new structure is a new key, hence a new bucket
            inputs = dataclasses.replace(inputs, cell=batch.cell)
        if slots is None:
            slots = self._slots[key3] = self._measured_slots(batch, inputs, key3, R)
        key = (*key3, slots, self.gradient)
        plan = self._plan(batch, slots)
        self._report_reference_stages(plan, R)
        if not plan.native:
            # a bundle that is only PARTLY native counts (sm_90 / sm_80: the ported gemm_core layer phases + the geometry stage run native, the rest are references)
            native_any = any(
                p.native or any(st.impl == "native" for st in getattr(p, "stages", ()))
                for p in plan.stage_plans.values()
            )
            if not native_any:
                # a GPU with no release registry row (sm_86, sm_89, sm_120, ...): named, typed
                arch_why = arch_unsupported_reason(
                    R, getattr(self.pipeline, "arch", None), self.device
                )
                if arch_why is not None:
                    raise _Refused(arch_why, ARCH_UNSUPPORTED)
                raise _Refused(
                    f"plan has no native route: {plan.skip_reasons or 'unknown'}", "native"
                )
            if (
                not self.options.allow_reference_stages
            ):  # the default: reference stages are never run silently inside optimized execution
                raise _Refused(
                    f"plan has no native route for every stage (reference stages refused; allow_reference_stages=False): "
                    f"{plan.skip_reasons or 'unknown'}",
                    "native",
                )
            self.partial_reasons.update(plan.skip_reasons)
            key_txt = f"{key[:3]}: {plan.skip_reasons}"
            if key_txt not in self.partial_logged:
                self.partial_logged.add(key_txt)
                logger.info(
                    "nvalchemi_models.models.chi._backends.cute: bucket %s runs with reference stages: %s",
                    key[:3],
                    plan.skip_reasons,
                )
        inputs = self._bind(inputs, plan, batch, md_io)
        b = _Bucket(key, plan, inputs, struct_key)
        if md_io is not None:
            b.slot_s = (
                self._slot_table()[batch.dataset_id.clamp(min=0)].to(torch.int32).contiguous()
            )
            if (
                not self.gradient
            ):  # direct heads: the stacked (P, N, K, 3) forces are read at each row's owning slot
                b.slot_a = b.slot_s[batch.sample_id.clamp(min=0).reshape(-1)].contiguous()
        self._buckets[key] = b
        return b

    def _report_reference_stages(self, plan, R) -> None:
        """Every stage of the plan that runs on its torch reference (a bundle of the declared arch that did not load, a shape outside its
        table ...) goes through ``route_report.report_torch_route``: ``KernelFallback`` on a CUDA device (no eager fallback; a
        CPU / ``kernel_impl=reference`` run is the reference run and is counted in ``route_report.fallback_reasons``). A plan with a reference stage is never served silently."""
        rrm = importlib.import_module(f"{R.__name__}.route_report")
        with (
            self.route_report.active(),
            rrm.reference_allowed("OptimizedOptions.allow_reference_stages"),
        ):
            for bundle, bp in plan.stage_plans.items():
                rrm.note_plan_stages(bundle, bp, getattr(self, "device", None))

    @staticmethod
    def _md_to_packed(batch, md_io) -> None:
        """An md_io call does not refresh the packed batch's positions per call (the kernels read the caller's tensor): before anything
        that measures the frame on the packed batch (planning, capacity growth), scatter the caller's rows into it."""
        if md_io is not None:
            with torch.no_grad():
                batch.pos.view(-1, 3)[md_io["f2p"]] = md_io["src_pos"].to(batch.pos.dtype)
                fold = md_io.get("cell_fold")
                if (
                    fold is not None
                ):  # the MD cell fold: the packer skipped its per-call cell refresh, so refresh the planning frame here
                    src, b = fold["src_cell"].view(-1, 3, 3), int(fold["src_cell"].shape[0])
                    if fold["mode"] == 1:
                        batch.cell.data[:b].copy_(src)
                    else:
                        torch.addcmul(fold["fill"], src, fold["mask"], out=batch.cell.data[:b])

    @staticmethod
    def _glue_fold_ok(plan) -> bool:
        """Can this plan's geometry glue kernel gather the caller's positions? Only the native ``geom_prep`` route (the reference /
        external routes build their geometry elsewhere and would read a stale ``pos``)."""
        impl = getattr(plan.embedding_fwd, "options", {}).get("impl", {})
        return impl.get("geom_prep") == "native"

    def _bind(self, inputs, plan, batch, md_io):
        """The bucket's static inputs, BOUND to the caller's positions / an overflow word when ``md_io`` asks and the plan allows."""
        if md_io is None:
            return inputs
        if not self._glue_fold_ok(plan) or self.options.compile is not None:
            reason = "plan geometry not native geom_prep (reference) or the compile route"
            if not self.options.allow_reference_stages:
                # the unbound bucket would scatter the caller's positions with a torch op on EVERY call;
                # only the explicit reference opt-in keeps that route (counted below)
                raise _Refused(
                    f"MD glue fold unavailable ({reason}): an md_io call would scatter the caller's positions with torch every step",
                    MD_UNBOUND,
                )
            n = self.md_unfused.get(reason, 0)
            self.md_unfused[reason] = n + 1  # buckets planned unbound
            if n == 0:
                logger.warning(
                    "nvalchemi_models.models.chi._backends.cute: MD glue fold off for this bucket (%s): the caller's positions are scattered into the static "
                    "input (one torch op per call); the outputs still come from geometry_prep.finish (counted in OptimizedRuntime.md_unfused)",
                    reason,
                )
            if md_io.get("cell_fold") is not None:
                md_io["cell_fold"]["state"]["bound"] = False
            return inputs
        from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

        overflow_mask_words = kernel_package()[0].contracts.overflow_mask_words
        fold = md_io.get("cell_fold")
        if (
            fold is not None
        ):  # the bucket's cell_geometry reads the caller's cell: the packer stops its per-call refresh
            fold["state"]["bound"] = True
            inputs = dataclasses.replace(
                inputs, src_cell=fold["src_cell"], src_cell_mode=int(fold["mode"])
            )

        words = overflow_mask_words(int(batch.cell.shape[0]))
        acc = torch.zeros(words, dtype=torch.int32, device=inputs.pos.device)
        return dataclasses.replace(
            inputs, src_pos=md_io["src_pos"], src_map=md_io["src_map"], ovf_acc=acc
        )

    @staticmethod
    def _binding_ok(b: _Bucket, md_io) -> bool:
        """A bound bucket serves only the SAME caller tensors (their storage is in its plan / graph); an md_io call needs the bucket's
        slot table; a plain call is served by any bucket."""
        if b.inputs.src_pos is not None:
            fold = md_io.get("cell_fold") if md_io is not None else None
            src_cell = fold["src_cell"] if fold is not None else None
            return (
                md_io is not None and md_io["src_pos"] is b.inputs.src_pos and md_io["src_map"] is b.inputs.src_map
                and src_cell is b.inputs.src_cell
            )  # fmt: skip
        return md_io is None or b.slot_s is not None

    def _refill(self, b: _Bucket, batch, md_io) -> None:
        """The per-call input refill: the cell always; the positions by the geometry kernel itself when the bucket is BOUND to the caller's
        tensor (``inputs.src_pos``), else scattered from the caller's rows (``md_io``) or copied from the packed batch."""
        if (
            b.inputs.cell is not batch.cell
        ):  # bound to the packer's per-structure cell buffer (``_bucket``): nothing to copy
            b.inputs.cell.copy_(batch.cell)
        if b.inputs.src_pos is not None:
            return
        if (
            md_io is not None
        ):  # an unbound bucket of an md_io call (logged once at its plan): one scatter per call, counted
            self.md_unfused["scatter_calls"] = self.md_unfused.get("scatter_calls", 0) + 1
            b.inputs.pos.view(-1, 3)[md_io["f2p"]] = md_io["src_pos"]
            return
        b.inputs.pos.copy_(batch.pos)

    def _run(self, b: _Bucket, batch, md_io=None):
        if _capturing() and b.captured is None:
            raise OptimizedNotWarm(
                "this bucket has no captured stage DAG (cuda_graph off / compile route): nothing to re-issue in a capture"
            )
        if (
            self.options.compile is not None
            and self.device.type == "cuda"
            and hasattr(self.pipeline, "compiled_step")
        ):
            if b.step is None:
                b.step = self.pipeline.compiled_step(b.inputs, b.plan)
                mode = None if self.options.compile == "default" else self.options.compile
                b.step.compile(mode)
            with torch.no_grad():
                if (
                    md_io is not None
                ):  # the compiled step reads the packed positions: scatter the caller's rows into them first
                    batch.pos.view(-1, 3)[md_io["f2p"]] = md_io["src_pos"]
                return b.step(batch.pos, batch.cell)
        if b.captured is not None:
            with torch.no_grad():
                self._refill(b, batch, md_io)
                if _capturing():  # an outer capture records the stage DAG itself: same kernels / arena / outputs as the inner graph
                    g = b.captured.graph
                    g.dag.run_branched(g.streams)
                    return b.captured.outputs
            return b.captured.replay()
        b.calls += 1
        with torch.no_grad():
            self._refill(b, batch, md_io)
            try:
                out = self.pipeline.run(b.inputs, b.plan)
            except Exception as exc:
                code = getattr(exc, "code", None)
                if (
                    code == "stage_oom"
                ):  # DeviceOutOfMemory: this shape's bucket (session, buffers) is dropped, the runtime stays usable
                    self._evict_bucket(b.key)
                    if self._evict_others_for_arena(
                        b.key, exc
                    ):  # the other cached buckets hold the memory: free them, plan this shape again once
                        raise _EvictedForMemory() from exc
                    raise
                if code != "arena_capacity" or not self._evict_others_for_arena(b.key, exc):
                    raise
                out = self.pipeline.run(
                    b.inputs, b.plan
                )  # a genuinely too-large arena still refuses, typed
            if (
                self.options.cuda_graph
                and self.device.type == "cuda"
                and b.calls >= int(self.options.capture_on_call)
            ):
                try:
                    try:
                        b.captured = self.pipeline.capture(b.inputs, b.plan)
                    except Exception as first:  # noqa: BLE001
                        if not self._evict_others_for_arena(b.key, first):
                            raise
                        b.captured = self.pipeline.capture(
                            b.inputs, b.plan
                        )  # the other buckets' graphs held the memory: free them, capture once more
                    out = b.captured.replay()
                except Exception as exc:  # noqa: BLE001 -- a capture blocker: a TYPED refusal, never a silent eager run (2-10x slower)
                    b.captured = None
                    raise _runtime_refusal(
                        f"CUDA-graph capture failed ({type(exc).__name__}: {str(exc)[:200]}): no eager fallback "
                        "(pass cuda_graph=False to run this model eagerly)",
                        GRAPH_CAPTURE_FAILED,
                        exc,
                    ) from exc
        return out

    @_under_own_switches
    def predict_release(
        self,
        batch,
        structure_key: Any = None,
        md_io: dict | None = None,
        *,
        stress_3x3: bool = False,
    ) -> OptimizedResult:
        """``md_io`` (ChiModel's MD binding, gradient and direct heads): ``src_pos`` (T, 3) fp32 -- the caller's positions, read in-kernel
        through ``src_map`` (P * N,) int32 instead of a scatter into ``batch.pos`` + a copy --, ``f2p`` (T,) int64 and the outputs
        ``forces_out`` (T, 3) fp32 / ``energy_out`` (B,) fp64, written by ONE ``geom_glue.finish`` launch in the caller's layout (the result's
        energy / forces ARE these buffers). Bitwise the plain route."""
        from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

        R, why = kernel_package()
        if R is None:
            raise _Refused(why, "kernel_package_absent")
        p, n = batch.pos.shape[:2]
        s = int(batch.cell.shape[0])
        key3 = (p, n, s)
        self.call_count += 1
        evicted_for_memory = False
        for _ in range(8):  # capacity-growth retries
            b = self._bucket(batch, key3, structure_key, R, md_io)
            try:
                out = self._run(b, batch, md_io)
            except _EvictedForMemory as evicted:
                if evicted_for_memory:
                    raise evicted.__cause__ from None  # still out of memory with every other bucket gone: the typed refusal
                evicted_for_memory = True
                continue
            try:
                self._overflow_gate(out, b, batch, key3)
            except R.CapacityOverflow as exc:
                self._md_to_packed(batch, md_io)  # re-measure on this frame
                try:
                    self._grow_slots(batch, key3, b.key[3], R)
                except _Refused as refused:
                    raise _Refused(f"{refused} ({exc})", refused.code) from exc
                self._invalidate(key3)
                continue
            if (
                md_io is not None
            ):  # the caller-layout outputs in one launch (the torch gathers of _owned + the wrapper's gather)
                R.md_finish(
                    out.forces
                    if self.gradient
                    else out.forces.reshape(p, n, self.spec.head_slots, 3),
                    md_io["f2p"],
                    md_io["forces_out"],
                    out.energy,
                    b.slot_s,
                    md_io["energy_out"],
                    out.overflow,
                    None if out.overflow is None else batch.sample_id,
                    None if self.gradient else b.slot_a,
                )  # an overflowed sample's energy / forces are NaN (a deferred check never lets a truncated step pass as valid)
                # the stress as a fresh tensor (the buffer is the step's): (S, 6), or (S, 3, 3) written by one launch
                if out.stress is None:
                    st = None
                elif self.gradient:
                    st = R.stress_3x3(out.stress) if stress_3x3 else out.stress.clone()
                else:  # direct heads: the stacked (K, S, 6) stress at each sample's owning slot (geom_glue.owned, one launch)
                    st = self._owned_fused(R, batch, out, p, n, stress_3x3=stress_3x3)[2]
                self.last_path = "release"
                return OptimizedResult(md_io["energy_out"], md_io["forces_out"], st, "release")
            e, f, st = self._owned_fused(R, batch, out, p, n, stress_3x3=stress_3x3)
            self.last_path = "release"
            return OptimizedResult(e, f, st, "release")
        raise _Refused("image-list capacity retries exhausted", "capacity_retries_exhausted")

    def _dense_periodic_mode(self) -> str:
        m = self.options.dense_periodic
        if m is None:
            m = getattr(getattr(self.model, "config", None), "dense_periodic", None) or "plain"
        return str(m)

    @staticmethod
    def _host_fp(*ts) -> tuple:
        """Host-only fingerprint ``(data_ptr, _version, shape)`` of ``ts`` (no device access): an in-place edit bumps ``_version``, a re-assigned
        tensor changes ``data_ptr``."""
        return tuple(None if t is None else (t.data_ptr(), t._version, tuple(t.shape)) for t in ts)

    def _pd_struct_fp(self, batch) -> tuple:
        """The fields the periodic dense route decision and its sid read (pbc, dataset ids, sample / atom masks), fingerprinted on the host."""
        return self._host_fp(
            getattr(batch, "pbc", None),
            batch.dataset_id,
            getattr(batch, "sample_mask", None),
            batch.atom_mask,
        )

    def _periodic_dense_route(self, batch, structure_key) -> bool:
        """:meth:`_periodic_dense_ok`, decided ONCE per structure when the caller passes a ``structure_key``. Sound by
        :meth:`predict`'s contract (the key changes whenever anything but ``pos`` / ``cell`` changes; the packer's key is its ``_pack_count``,
        bumped by every repack, and any change of pbc / dataset ids / sample membership repacks), and checked: the cached decision also
        carries a host fingerprint of the fields it read, so an in-place edit or a re-assigned tensor under the SAME key re-decides instead of
        serving a stale route. Refusals are never cached (they raise again). Without a key: decided per call, as before."""
        if structure_key is None:
            return self._periodic_dense_ok(batch)
        fp = (structure_key, self._pd_struct_fp(batch))
        c = getattr(self, "_pd_route_cache", None)
        if c is not None and c[0] == fp:
            return c[1]
        ok = bool(self._periodic_dense_ok(batch))
        # the cache holds the tensors it fingerprinted, so their storage cannot be recycled under the same address (like ``_pd_sid_cache``)
        self._pd_route_cache = (
            fp,
            ok,
            (
                getattr(batch, "pbc", None),
                batch.dataset_id,
                getattr(batch, "sample_mask", None),
                batch.atom_mask,
            ),
        )
        return ok

    def _periodic_dense_ok(self, batch) -> bool:
        """A batch with a periodic sample whose dataset runs the dense head group, under ``dense_periodic: image_sum`` (host data: the
        datasets' dense facts and pbc, once per call). Refuses, with a stable code, what the release route does not cover: an architecture
        outside ``PERIODIC_DENSE_RELEASE_ARCHS`` (``periodic_dense_arch``), a dense head count the kernels do not take
        (``periodic_dense_heads``), more than one system per call (``periodic_dense_one_system``)."""
        if (
            self.pipeline is None
            or getattr(batch, "pbc", None) is None
            or self._dense_periodic_mode() != "image_sum"
        ):
            return False
        pbc = batch.pbc.reshape(-1, 3).bool().any(-1)
        live = [not self.facts.dense_dead[i] for i in self._host_datasets(batch)]
        ids = (
            batch.dataset_id.reshape(-1)[batch.sample_mask.reshape(-1)]
            if hasattr(batch, "sample_mask")
            else batch.dataset_id
        )
        per = pbc[batch.sample_mask.reshape(-1)] if hasattr(batch, "sample_mask") else pbc
        if not (bool(per.any()) and any(live)):
            return False
        if not any(
            bool(p) and not self.facts.dense_dead[int(i)]
            for p, i in zip(per.tolist(), ids.tolist(), strict=True)
        ):
            return False
        from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

        R, why = kernel_package()
        if R is None:
            raise _Refused(why, "kernel_package_absent")
        pd = importlib.import_module(
            "nvalchemi_models.models.chi._backends.cute.periodic_dense.route"
        )
        if not pd.periodic_dense_arch_ok(getattr(self.pipeline, "arch", None)):
            raise _Refused(
                f"periodic dense release route: not gated on {getattr(self.pipeline, 'arch', None)} "
                f"(PERIODIC_DENSE_RELEASE_ARCHS = {sorted(pd.PERIODIC_DENSE_RELEASE_ARCHS)})",
                PERIODIC_DENSE_ARCH,
            )
        why_not = dense_heads_error(getattr(self.model, "config", None))
        if why_not:
            raise _Refused(why_not, PERIODIC_DENSE_HEADS)
        p, s = int(batch.pos.shape[0]), int(batch.cell.shape[0])
        if p != 1 or s != 1:
            raise _Refused(
                f"periodic dense release route: one periodic system per call (got {p} packs, {s} samples)",
                PERIODIC_DENSE_ONE_SYSTEM,
            )
        if hasattr(self, "_check_slots_loaded"):  # (a stand-in runtime of the unit tests has none)
            self._check_slots_loaded(batch)
        return True

    @_under_own_switches
    def predict_periodic_dense(
        self,
        batch,
        md_io: dict | None = None,
        structure_key: Any = None,
        *,
        stress_3x3: bool = False,
    ) -> OptimizedResult:
        """:meth:`predict` of ONE periodic system with live dense heads on the exact image-sum route (``PeriodicDenseSession``: the route
        from ``options.periodic_route``, a captured step per structure under ``cuda_graph``). The image-list capacity grows on a list
        overflow; a refusal of the route (size / memory / band, capacity exhausted) is the typed ``PeriodicDenseRouteRefused``."""
        from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

        R, why = kernel_package()
        if R is None:
            raise _Refused(why, "kernel_package_absent")
        pd = importlib.import_module(
            "nvalchemi_models.models.chi._backends.cute.periodic_dense.route"
        )
        contracts = importlib.import_module(f"{R.__name__}.contracts")
        n = int(batch.pos.shape[1])
        sid = self._pd_sid(batch, structure_key)  # once per structure (setup), not per step
        charge = getattr(batch, "charge", None)
        spin = getattr(batch, "spin", None)
        args = (
            batch.pos[0],
            batch.cell[0],
            batch.pbc[0],
            batch.atomic_numbers[0],
            batch.dataset_id.reshape(-1)[:1],
        )
        kw = {
            "charge": None if charge is None else charge.reshape(-1)[:1],
            "spin": None if spin is None else spin.reshape(-1)[:1],
        }
        self._pd_check_inputs(
            args, kw
        )  # views only: a wrong dtype / layout is the typed refusal, never a per-step cast
        sess = None
        try:
            sess = self.pd_session(
                pd
            )  # inside the try: a route refusal at the session build (periodic_route_tiles_unavailable) is typed like the call's
            with torch.no_grad():
                if self.gradient:
                    out = sess.run_grad(
                        *args, **kw, want_stress=bool(self.spec.with_stress), sid=sid,
                        key=self._pd_session_key(batch, structure_key),
                    )  # fmt: skip
                    forces = out.forces.reshape(1, n, 3)
                else:
                    out = sess.run(*args, **kw, sid=sid)
                    forces = out.forces.reshape(1, n, self.spec.head_slots, 3)
                e, f, st = self._pd_outputs(R, batch, out, forces, md_io, stress_3x3)
        except (
            contracts.BundleUnsupported
        ) as exc:  # a size / memory / band refusal, capacity exhausted, any plan refusal
            raise _Refused(str(exc), getattr(exc, "code", None)) from exc
        finally:
            if sess is not None:
                self._pd_step = sess.step  # the gate's route proof reads the step
        self.last_path = "periodic_dense"
        return OptimizedResult(e, f, st, "periodic_dense")

    def _pd_sid(self, batch, structure_key) -> Tensor:
        """The periodic dense step's packed-row sample ids (0 = atom, -1 = padding), built ONCE per structure under a ``structure_key``, keyed like :meth:`_periodic_dense_route` (the key + a host fingerprint of the
        atom mask). The cache holds the mask it fingerprinted, so its storage cannot be recycled under the same address."""
        if structure_key is None:
            return torch.where(batch.atom_mask[0].bool(), 0, -1).to(torch.int32)
        fp = (structure_key, self._host_fp(batch.atom_mask))
        c = getattr(self, "_pd_sid_cache", None)
        if c is not None and c[0] == fp:
            return c[1]
        sid = torch.where(batch.atom_mask[0].bool(), 0, -1).to(torch.int32)
        self._pd_sid_cache = (fp, sid, batch.atom_mask)
        return sid

    def _pd_session_key(self, batch, structure_key):
        """The periodic dense session's structure key for its captured steps: the CONTENT of every tensor the session's own key covered
        (pbc / dataset ids / sample and atom masks (-> sid) / z / charge / spin), read on the host ONCE per structure instead of the session's
        per-call hash. The read is redone only when the caller's ``structure_key`` or a tensor's
        ``(_version, shape)`` changes (:meth:`predict`'s contract: any change but pos / cell is a new key; an in-place edit bumps the
        version), so an MD run pays it once. Content, not the caller's key, is what the session keys its captures by: a structure the
        caller REVISITS under a new key replays its captured step again, as with the per-call hash. ``None``
        without a key (the session hashes, as before)."""
        if structure_key is None:
            return None
        ts = (
            getattr(batch, "pbc", None), batch.dataset_id, getattr(batch, "sample_mask", None), batch.atom_mask,
            batch.atomic_numbers, getattr(batch, "charge", None), getattr(batch, "spin", None),
        )  # fmt: skip
        fp = (structure_key, tuple(None if t is None else (t._version, tuple(t.shape)) for t in ts))
        c = getattr(self, "_pd_skey_cache", None)
        if c is not None and c[0] == fp:
            return c[1]
        key = tuple(
            None if t is None else (str(t.dtype), tuple(t.shape), tuple(t.reshape(-1).tolist()))
            for t in ts
        )
        self._pd_skey_cache = (fp, key)
        return key

    def _pd_outputs(self, R, batch, out, forces: Tensor, md_io, stress_3x3: bool):
        """The periodic dense step's owning-slot results through the release output kernels, bitwise the torch chain
        of :meth:`_owned`:

        * with ``md_io`` (ChiModel): ``geom_glue.finish`` writes the caller-layout forces / energy into ``md_io``'s buffers in ONE
          launch (the owned gather + the wrapper's ``forces[f2p]`` gather), and the gradient stress is converted to ``(S, 3, 3)``
          by ONE launch (``stress_3x3``, which also gives the fresh tensor the old clone did);
        * else ``geom_glue.owned`` (one launch, ``stress_3x3`` honoured);
        * CPU tensors (the fake-pipeline tests' torch reference stages): the torch chain, as :meth:`_owned_fused`."""
        per_slot = not self.gradient
        energy, stress = out.energy, out.stress
        if not forces.is_cuda:
            return self._owned(batch, energy, forces, stress, per_slot_forces=per_slot)
        ix = self._owned_index(batch, int(energy.shape[0]), per_slot, forces.dtype)
        if md_io is not None and (stress is None or stress.dim() == 2):
            R.md_finish(
                forces, md_io["f2p"], md_io["forces_out"], energy, ix["slot_s"], md_io["energy_out"],
                None, None, ix["slot_a"].reshape(-1) if per_slot else None,
            )  # fmt: skip
            st = None
            if stress is not None:
                st = R.stress_3x3(stress.contiguous()) if stress_3x3 else stress.clone()
            return md_io["energy_out"], md_io["forces_out"], st
        return R.owned_outputs(
            forces.contiguous(), ix.get("slot_a"), ix["mask"], energy, ix["slot_s"],
            None if stress is None else stress.contiguous(), None, None, per_slot,
            stress_3x3=stress_3x3,
        )  # fmt: skip

    _PD_INPUTS = (
        ("pos", torch.float32), ("cell", torch.float32), ("pbc", torch.bool), ("atomic_numbers", torch.int64), ("dataset_id", torch.int64),
    )  # fmt: skip

    def _pd_check_inputs(self, args, kw) -> None:
        """Refuse (typed, code ``periodic_dense_inputs``) a periodic dense call whose packed inputs are not the route's dtype / contiguous layout."""
        bad = [
            f"{name} {t.dtype}{'' if t.is_contiguous() else ' non-contiguous'} (want {want})"
            for (name, want), t in zip(self._PD_INPUTS, args, strict=True)
            if t.dtype != want or not t.is_contiguous()
        ]
        bad += [
            f"{name} {t.dtype}{'' if t.is_contiguous() else ' non-contiguous'} (want torch.float32)"
            for name, t in kw.items()
            if t is not None and (t.dtype != torch.float32 or not t.is_contiguous())
        ]
        if bad:
            raise _Refused(
                f"periodic dense release route: packed inputs outside the route's contract: {', '.join(bad)}",
                PERIODIC_DENSE_INPUTS,
            )

    def pd_session(self, pd=None):
        """The periodic dense session (route + per-structure captured steps), built on first use from the options."""
        sess = getattr(self, "_pd_session", None)
        if sess is None:
            if pd is None:
                from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

                R, why = kernel_package()
                if R is None:
                    raise _Refused(why, "kernel_package_absent")
                pd = importlib.import_module(
                    "nvalchemi_models.models.chi._backends.cute.periodic_dense.route"
                )
            o = self.options
            sess = self._pd_session = pd.PeriodicDenseSession(
                self.pipeline, route=o.periodic_route, slots=int(o.slots or 256), cuda_graph=bool(o.cuda_graph) and o.compile is None,
                capture_on_call=int(o.capture_on_call), max_cached=int(o.max_cached_buckets),
            )  # fmt: skip
        return sess

    def reset_periodic_dense(self) -> None:
        """Drop the periodic dense session (its step and captured graphs) and, when no CUDA graph is live in the process, the kernel bundles'
        cached workspaces (``bundle_state.release_all``): the next call rebuilds them from the current options."""
        sess = getattr(self, "_pd_session", None)
        if sess is not None:
            sess.close()
        self._pd_session = self._pd_step = None
        from nvalchemi_models.models.chi._backends.cute.planning.kernel_state import release_all

        release_all()  # the kernel bundles' cached workspaces, when no counted CUDA graph is live in the process

    @property
    def pd_stats(self) -> dict:
        """The periodic dense session's counters (route, captures, re-captures, replays, discarded replays, eager calls,
        capture refusals); empty before the first periodic dense call."""
        sess = getattr(self, "_pd_session", None)
        return {} if sess is None else {"route": sess.reason, "graph": sess.graph, **sess.stats}

    def _predict_model(
        self, batch, structure_key: Any, md_io: dict | None, *, stress_3x3: bool = False
    ) -> OptimizedResult:
        """:meth:`predict` past the spin check and the isolated-atom table: the model's routes."""
        if self.pipeline is None:
            if (
                self.options.release_bundles == "reference"
            ):  # the explicit reference run: asked for, not a failure
                return self._non_release(batch, md_io, self.predict_torch)
            # the loader raises every other no-pipeline case (no package / no CUDA / arch / contract): a runtime built by hand without one
            raise _runtime_refusal(
                self.unavailable_reason or "release pipeline not built", "pipeline_not_built", None
            )
        if _capturing():  # outer capture: the warmed release path or a loud error, never a fallback / world-1 route
            return self.predict_release(batch, structure_key, md_io, stress_3x3=stress_3x3)
        try:
            if self._periodic_dense_route(batch, structure_key):
                return self._non_release(
                    batch,
                    md_io,
                    lambda b: self.predict_periodic_dense(
                        b, md_io=md_io, structure_key=structure_key, stress_3x3=stress_3x3
                    ),
                )
        except _Refused as exc:
            typed = _periodic_dense_refusal(exc)
            raise typed from typed.__cause__  # the route's own BundleUnsupported / MemoryBudgetExceeded, not the _Refused wrapper
        bucket_key = (*batch.pos.shape[:2], int(batch.cell.shape[0]))
        code: str | None = None
        try:
            return self.predict_release(batch, structure_key, md_io, stress_3x3=stress_3x3)
        except _Refused as exc:
            reason = str(exc)
            cause: BaseException = exc
            code = exc.code
        except Exception as exc:  # noqa: BLE001
            R_exc = _plan_refusal(exc)
            if R_exc is None:
                raise
            reason = R_exc
            cause = exc
            code = getattr(exc, "code", None)
        if code is not None and self._envelope_code(code):
            self._refuse_envelope(
                code, reason, cause, bucket_key
            )  # raises the typed envelope refusal
        raise _runtime_refusal(reason, code, cause) from cause

    @staticmethod
    def _envelope_code(code: str) -> bool:
        from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

        R, _ = kernel_package()
        # the three codes ``_refuse_envelope`` names a limit for
        return R is not None and code in R.contracts.ENVELOPE_CODES

    @property
    def route_report(self):
        """The runtime's :class:`~nvalchemi_models.models.chi._backends.cute.planning.route_report.RouteReport`: ``refusals`` lists every envelope-edge refusal
        (code, entry, message, limit), one entry per distinct (bucket, code)."""
        rr = getattr(self, "_route_report", None)
        if rr is None:
            from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

            R, _ = kernel_package()
            rr = self._route_report = importlib.import_module(
                f"{R.__name__}.route_report"
            ).RouteReport("release_runtime")
        return rr

    def _refuse_envelope(self, code: str, reason: str, cause: BaseException, bucket_key) -> None:
        """A shape at an edge of the release envelope (``rows_below_min`` / ``rows_above_max`` / ``slots_above_max``): record it as a REFUSAL
        in the route report (never silent, never by-design), warn once per (code, model) naming the code and the limit, and RAISE the typed
        :class:`ReleaseEnvelopeRefused`."""
        from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

        R, _ = kernel_package()
        rrm = importlib.import_module(f"{R.__name__}.route_report")
        limit = {
            "rows_below_min": R.contracts.RELEASE_MIN_ROWS,
            "rows_above_max": R.contracts.MAX_ROWS,
            "slots_above_max": R.contracts.RELEASE_MAX_SLOTS,
        }[code]
        exc = rrm.ReleaseEnvelopeRefused(with_remedy(reason), code=code, limit=limit)
        exc.__cause__ = cause
        seen = self.__dict__.setdefault("_envelope_seen", set())
        if (bucket_key, code) not in seen:
            seen.add((bucket_key, code))
            self.route_report.note_refusal(exc)
        said = self.__dict__.setdefault("_envelope_said", set())
        if code not in said:
            said.add(code)
            logger.warning(
                "nvalchemi_models.models.chi._backends.cute: refused %s (envelope limit %s): %s", code, limit, reason
            )  # fmt: skip
        raise exc from cause

    @staticmethod
    def _non_release(batch, md_io, route):
        """A route other than the bound release path reads the PACKED positions: scatter the caller's rows into them first (``md_io``);
        its result is in the packed layout (the wrapper sees ``res.forces is not md_io['forces_out']``)."""
        if md_io is not None:
            with torch.no_grad():
                if batch.pos.is_cuda and md_io.get("src_map") is not None:
                    # ONE CuTe launch: packed row r <- caller row src_map[r] (-1 = padding, untouched), bitwise the index_put
                    from nvalchemi_models.models.chi._backends.cute.layers import strided_copy as SC

                    SC.gather_rows_(batch.pos.view(-1, 3), md_io["src_pos"], md_io["src_map"])
                else:
                    batch.pos.view(-1, 3)[md_io["f2p"]] = md_io["src_pos"].to(batch.pos.dtype)
        return route(batch)


PERIODIC_DENSE_HEADS_MULTIPLE = 4  # the dense periodic attention kernels take any dense head count that is a multiple of 4 (4, 8 or 12 in the shipped configurations)


def dense_heads_error(config) -> str | None:
    """Why the periodic dense release route cannot serve this model, or None. The attention kernels (sm80 / sm90 / sm100) are parametrised by the
    dense head count but take multiples of 4 only (the sparse kernel's four warps own HD / 4 heads each); another count is refused here (typed, code
    ``periodic_dense_heads``) instead of a shape error inside the kernel."""
    sizes = (
        tuple(getattr(config, "head_group_sizes_resolved", ()) or ()) if config is not None else ()
    )
    if sizes and (int(sizes[-1]) <= 0 or int(sizes[-1]) % PERIODIC_DENSE_HEADS_MULTIPLE):
        return (
            f"periodic dense release route: the dense attention kernels take a dense head count that is a multiple of {PERIODIC_DENSE_HEADS_MULTIPLE}, "
            f"this model's dense (last) head group has {int(sizes[-1])} (head_group_sizes {tuple(sizes)})"
        )
    return None


# stable refusal codes of the runtime itself (the kernel side's ``BundleUnsupported.code`` values are carried through unchanged)
ARCH_UNSUPPORTED = "arch_unsupported"  # a GPU with no release registry row
DSL_VERSION_UNSUPPORTED = (
    "dsl_version_unsupported"  # an installed CuTe DSL outside the gated releases
)
GRAPH_CAPTURE_FAILED = "graph_capture_failed"  # the whole-step CUDA-graph capture raised
SLOT_NOT_LOADED = "slot_not_loaded"  # a dataset whose head slot a preset-sliced runtime did not build (load_release(preset=))
PERIODIC_DENSE_ARCH = (
    "periodic_dense_arch"  # the periodic dense release route is not gated on this arch
)
PERIODIC_DENSE_HEADS = (
    "periodic_dense_heads"  # a dense head count the periodic dense kernels do not take
)
PERIODIC_DENSE_ONE_SYSTEM = (
    "periodic_dense_one_system"  # more than one system in a periodic dense call
)
PERIODIC_DENSE_INPUTS = "periodic_dense_inputs"  # packed inputs outside the periodic dense route's dtype / layout contract (no per-step cast)
MD_UNBOUND = "md_unbound"  # an md_io (MD binding) call whose bucket cannot bind the caller's positions (no per-step torch scatter)


def arch_unsupported_reason(R, arch, device) -> str | None:
    """Why the release kernels cannot serve ``arch`` at all (the release registry has no row for it: sm_86, sm_89 L4 / L40, sm_120, ...),
    naming the GPU and its compute capability; ``None`` for a listed arch, a CPU device or no arch."""
    if R is None or torch.device(device).type != "cuda":
        return None
    reg = importlib.import_module(
        "nvalchemi_models.models.chi._backends.cute.planning.kernel_table"
    )
    if arch is None:
        arch = reg.device_arch(device)
    if arch is None or reg.arch_listed(arch):
        return None
    major, minor = int(arch[0]), int(arch[1])
    try:
        name = torch.cuda.get_device_name(device)
    except Exception:  # noqa: BLE001 -- the name is diagnostics only
        name = "this GPU"
    listed = ", ".join(reg.arch_name(a) for a in reg.RELEASE_ARCHS)
    return f"no release kernels for {name} (compute capability {major}.{minor}, sm_{major}{minor}): the release registry lists {listed}"


class _Refused(Exception):
    """Path 2 cannot serve this bucket (reason in the message): canonical execution does. ``code``: the stable envelope code
    (``contracts.ENVELOPE_CODES``) when the refusal is an edge of the release envelope, ``native`` for a plan that is not fully native
    (``OptimizedOptions.allow_reference_stages``), a route's own code, else ``None``."""

    def __init__(self, message: str = "", code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


def pipeline_refusal(exc: BaseException) -> Exception:
    """``load_release``: the model is outside the pipeline's contract (``build_model_spec`` /
    ``build_pipeline`` raised), as the TYPED ``RuntimeRefused`` (code: the exception's own ``code``, else ``pipeline_not_built``) with
    ``exc`` as the cause and the remedy in the message."""
    reason = f"release pipeline not built ({type(exc).__name__}: {str(exc)[:300]})"
    return _runtime_refusal(reason, getattr(exc, "code", None) or "pipeline_not_built", exc)


def _periodic_dense_refusal(exc: _Refused) -> Exception:
    """The periodic dense route's refusal of one system as the TYPED ``route_report.PeriodicDenseRouteRefused`` (a ``RuntimeError``) carrying
    the route's code (``exc.code``: ``memory_budget`` for the kernel side's ``MemoryBudgetExceeded``, ...); the route's original
    ``BundleUnsupported`` / ``MemoryBudgetExceeded`` stays the ``__cause__`` (catch this class for the code, read the cause for the kernel
    side's type); recorded in the process-wide refusal list. :class:`KernelPackageAbsent` (a ``RuntimeError`` with the code) when the kernel package itself is absent.
    The memory edge: a large high-precision system (for example a water box of 16k atoms) needs more memory than an 80 GB card
    (H100 / A100) holds, and that card gets this refusal (code ``memory_budget``)."""
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    R, _ = kernel_package()
    if R is None:
        return RuntimeError(with_remedy(f"periodic dense release route refused: {exc}"))
    rrm = importlib.import_module(f"{R.__name__}.route_report")
    code = exc.code or rrm.PeriodicDenseRouteRefused.code
    out = rrm.PeriodicDenseRouteRefused(
        with_remedy(f"periodic dense release route refused ({code}): {exc}"), code=code
    )
    out.__cause__ = exc.__cause__ or exc
    rrm.record_refusal(out)
    return out


def stage_oom_refusal(exc: BaseException, stage: str, rows: int, what: str) -> Exception:
    """A raw ``torch.OutOfMemoryError`` that escaped a release-path stage OUTSIDE the pipeline's own typed conversion
    (``OptimizedPipeline.run`` already turns a stage OOM into ``DeviceOutOfMemory``), as the same TYPED memory refusal: ``DeviceOutOfMemory``
    (an ``ArenaCapacityError`` / ``BundleUnsupported``, code ``stage_oom``) naming the ``stage``, the ``rows`` and ``what`` (the shape),
    with the OOM as ``__cause__``; the caching allocator's unused blocks are returned first. ``exc`` itself when the kernel package is absent
    (canonical execution: nothing to type it with)."""
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    R, _ = kernel_package()
    if R is None:
        return exc  # type: ignore[return-value]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    out = R.contracts.DeviceOutOfMemory(
        f"device out of memory inside {stage} ({what}): {str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__}",
        stage,
        int(rows),
    )
    out.__cause__ = exc
    return out


def _plan_refusal(exc: Exception) -> str | None:
    """The reason text when ``exc`` is a plan-time refusal of the kernel package (a ``BundleUnsupported``, including
    ``MemoryBudgetExceeded`` / ``ArenaCapacityError`` / ``DeviceOutOfMemory``), else ``None``: a real error that propagates. A call-time
    ``ImportError`` / ``NotImplementedError`` is NOT a refusal (treating it as one would serve a silent canonical execution; see ``_strict``)."""
    from nvalchemi_models.models.chi._backends.cute.spec import kernel_package

    R, _ = kernel_package()
    if R is not None and isinstance(exc, R.BundleUnsupported):  # includes MemoryBudgetExceeded
        return f"plan refused ({getattr(exc, 'code', 'unsupported')}): {exc}"
    return None
