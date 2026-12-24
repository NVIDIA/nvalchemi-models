# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimized Chi execution: the owner ``prepare_execution(model, mode="optimized")`` builds on the specialized snapshot, and the
snapshot's serving (:class:`OptimizedServing`: the release packer and runtime, built on the first call)."""

from __future__ import annotations

import warnings
import weakref
from collections.abc import Mapping

import torch
from torch import nn

from nvalchemi_models.execution import OperationBinding, OperationCandidate
from nvalchemi_models.models.chi._backends.cute.packer import InputPacker
from nvalchemi_models.models.chi._kernels._backend_contract import BackendSpec
from nvalchemi_models.models.chi._kernels._registry import get_backend

__all__ = (
    "ChiOptimizedOwner",
    "OptimizedServing",
    "prepare_optimized_execution",
    "require_fp32_matmul",
)

_NUMERICAL_POLICY = {
    True: "Chi CuTe high precision: three-term linears, six-term list attention, FP64 energy reduction",
    False: "Chi CuTe: BF16 linears and list attention, FP64 energy reduction",
}


def require_fp32_matmul() -> None:
    """The optimized execution's numerical precondition, the caller's to set (Chi never changes process-wide numerics): true fp32
    matmuls (``torch.set_float32_matmul_precision("highest")``, TF32 off). The release path's small-row and head GEMMs run as fp32 torch
    / cuBLAS matmuls next to the CuTe kernels; under TF32 they would silently lose precision.

    Raises
    ------
    RuntimeError
        If the float32 matmul precision is not ``"highest"``.
    """
    if torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError(
            "Chi optimized execution requires highest float32 matmul precision "
            f"(torch.set_float32_matmul_precision('highest'); now {torch.get_float32_matmul_precision()!r})"
        )


class OptimizedServing(InputPacker):
    """The optimized serving of one specialized snapshot (a ``ChiModel``): the release packer (structure cache, cell copy-in, MD binding,
    Hilbert placement) over the release runtime (weight packs, plans, captured graphs), built on the first call. It is DERIVED state of the
    snapshot (``ChiModel._drop_runtime`` drops it with the reference run's on ``load_state_dict`` / ``.to()`` / ``select_preset``): get it
    with :meth:`of`. ``zero_copy_outputs``: return the MD binding's persistent buffers instead of copies (default ``False``)."""

    def __init__(self, model: nn.Module) -> None:
        # a WEAK reference: the serving lives in the snapshot's ``__dict__``, so a strong one would make a snapshot <-> serving cycle that
        # only the garbage collector frees (a dropped model must free its device memory by refcount)
        self._model_ref = weakref.ref(model)
        self.runtime = None
        self._cache = None
        self.zero_copy_outputs = False

    @property
    def model(self) -> nn.Module:
        model = self._model_ref()
        if model is None:
            raise RuntimeError("the Chi snapshot this optimized serving belonged to was dropped")
        return model

    @classmethod
    def of(cls, model: nn.Module) -> OptimizedServing:
        """The snapshot's serving, created on first use (kept in the snapshot's ``__dict__``, never module state)."""
        serving = model.__dict__.get("_optimized")
        if serving is None:
            serving = model.__dict__["_optimized"] = cls(model)
        return serving

    def _ensure_runtime(self, periodic_route: str):
        if self.runtime is None:
            from nvalchemi_models.models.chi._backends.cute import load_release
            from nvalchemi_models.models.chi._presets import resolve_preset
            from nvalchemi_models.models.chi._serving.class_weights import ClassWeightsWarning

            model = self.model
            serving = model.serving
            served = model._served_model(reference=False)
            # canonical_weights='stored': the served module is the snapshot's own potential for a base preset, and its fp32 masters are
            # what a later LoRA fold reads (fold first, round after: the trained function), so this load must not round them in place.
            # The optimized runtime computes from its bf16 layer pack (built from the module, rounded there) and never executes the
            # module's decoder weights (canonical execution needs release_bundles='reference'), so the served function is unchanged. The
            # 'stored' warning is about canonical execution, which this runtime does not serve.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ClassWeightsWarning)
                rt = load_release(
                    model=served,
                    # the served preset's head slot(s) only (the load-time slice, as the release front ends load a preset); no preset:
                    # every slot
                    preset=(
                        resolve_preset(model.potential.config, model.served_preset).name
                        if model.served_preset is not None
                        else None
                    ),
                    high_precision=serving.high_precision,
                    device=model.device,
                    release_bundles="auto",
                    **(
                        {"dense_periodic": serving.dense_periodic}
                        if serving.dense_periodic is not None
                        else {}
                    ),
                    periodic_route=periodic_route,
                    canonical_weights="stored",
                )
            rt.options.overflow_check_every = (
                1  # every returned result is overflow-checked (no deferred window here)
            )
            self._init_packer(
                rt,
                default_dataset=None,
                default_charge=0.0,
                default_spin=1.0,
                preset=model.served_preset,
                pack_size=None,
            )
        return self.runtime

    @torch.no_grad()
    def run(self, inputs: Mapping[str, torch.Tensor], periodic_route: str):
        """The optimized route of the snapshot: the CuTe kernels of the device's backend."""
        model = self.model
        model._check_call(inputs, None)
        rt = self._ensure_runtime(periodic_route)
        data = model._tensor_batch(inputs)
        packed, key, md_io = self._pack(data)
        res = rt.predict(packed, structure_key=key, md_io=md_io)
        return dict(self._unpack(data, res, md_io, stress="stress" in model.spec.outputs))


class ChiOptimizedOwner(nn.Module):
    """One specialized Chi snapshot served by the CuTe kernels of one native backend.

    Parameters
    ----------
    model : ChiModel
        The specialized snapshot (frozen parameters) that ``prepare_execution`` reconstructed.
    backend : BackendSpec
        The native backend of the snapshot's device.
    """

    def __init__(self, model: nn.Module, backend: BackendSpec) -> None:
        super().__init__()
        if not isinstance(backend, BackendSpec):
            raise TypeError("backend must be a Chi BackendSpec")
        self.model = model
        self.backend = backend
        self.periodic_route = (
            "auto"  # the release's per-arch default (the tiles route on every arch)
        )
        self.spec = model.spec
        self.validate_inputs = bool(model.validate_inputs)
        self.canonical_derivatives = model.canonical_derivatives
        self.canonical_transforms = model.canonical_transforms
        self.eval()

    @property
    def serving(self) -> OptimizedServing:
        """The snapshot's optimized serving (its release runtime is ``serving.runtime`` after the first call)."""
        return OptimizedServing.of(self.model)

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        self.model.validate_prepared_inputs(inputs, check_values=check_values)

    def _forward_cute(self, inputs):
        require_fp32_matmul()
        return self.serving.run(inputs, self.periodic_route)

    def _build_execution_operations(self, *, mode, state, example_inputs):
        del mode, state, example_inputs
        model = self.model
        return (
            OperationBinding(
                path="chi",
                canonical_name="chi.reference",
                canonical=model.forward,
                alternatives=(
                    OperationCandidate(
                        name="chi.cute",
                        operation=self._forward_cute,
                        eligibility="eligible",
                        derivatives=model.canonical_derivatives,
                        transforms=model.canonical_transforms,
                        restrictions=(f"native backend {self.backend.name}",),
                        numerical_policy=_NUMERICAL_POLICY[model.serving.high_precision],
                    ),
                ),
            ),
        )

    def _forward_with_operations(self, inputs, *, operation_table, halo=None):
        if halo is not None:
            raise ValueError(
                "Chi does not support halo exchange (canonical_transforms.halo is False)"
            )
        return operation_table["chi"](inputs)

    def forward(self, inputs, *, halo=None):
        if halo is not None:
            raise ValueError(
                "Chi does not support halo exchange (canonical_transforms.halo is False)"
            )
        return self._forward_cute(inputs)


def prepare_optimized_execution(
    model: nn.Module, *, example_inputs: Mapping[str, torch.Tensor] | None
) -> ChiOptimizedOwner:
    """Resolve the device's native backend and return the optimized owner of ``model`` (a specialized snapshot).

    Raises
    ------
    ValueError
        If the model's device is not CUDA.
    RuntimeError
        If no native backend is installed for the device's exact capability, or the float32 matmul precision is not
        ``"highest"`` (:func:`require_fp32_matmul`).
    """
    del example_inputs
    backend = get_backend(torch.device(model.device))
    require_fp32_matmul()
    return ChiOptimizedOwner(model, backend)
