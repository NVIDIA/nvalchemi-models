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
"""Chi as an nvalchemi-models native model (the ``NativeModel`` protocol, structurally).

:class:`ChiModel` takes one prepared tensor mapping (:func:`make_spec`) and returns energy / forces (/ stress) as DIRECT outputs:
the forces and stress come out of the release backward (the CuTe kernel path), so there is no torch graph through ``positions`` for a
runner to differentiate. The model is graph-free (``neighbors=()``): it builds its own image lists from positions + cell.

* State: the submodule ``potential`` (the ``ChiForAtomisticsBase``) holds the BASE weights (the shared embedding envelope
  is one module under two names, a declared tie), and ``variants`` (:class:`VariantAdapters`) the LoRA adapters of every variant of the
  one-file release, unfolded. The canonical inventory is those two, nothing derived.
* Presets: the served preset is chosen by name (``select_preset`` / ``from_checkpoint(preset=)``; the construction's
  ``serving.preset`` after a load). A LoRA preset serves from a COPY of the potential with its adapter folded in (``fold_adapters``, the
  release loader's op order); a base or head-only preset serves the potential itself.
* Serving: the reference run's serving (packer + runtime, ``nvalchemi_models.models.chi.model``) and an optimized execution's are DERIVED
  state, built on the first call and dropped by ``load_state_dict`` and any ``.to()`` / ``_apply``, so a restored model never serves stale state.
* Packing: the canonical :class:`~nvalchemi_models.models.chi._serving.packer.ServingPacker` (structure cache, cell copy-in), reading the mapping
  through a :class:`~nvalchemi_models.models.chi._inputs.tensor_batch.TensorBatch` view in the packer's conventions (public ``spin`` = 2S,
  converted once to the multiplicity the model was trained with).
* Casts: ``.to(device)`` moves the model; any dtype cast (``.to(dtype)``, ``.double()``, ``.half()``, ``.float()``) raises: the GEMM
  weights are bf16 and the energy tables fp64, a cast would silently change the function.
* Execution: a call (the canonical mode) runs the torch reference of the class (``nvalchemi_models.models.chi.model``), on CPU or
  CUDA. ``nvalchemi_models.execution.prepare_execution(model, mode="optimized")`` runs the native backend of the device where one is
  installed (:meth:`ChiModel._prepare_optimized_execution`); a device without one raises, nothing falls back.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from nvalchemi_models._runtime.graph_inputs import skip_eager_validation
from nvalchemi_models._runtime.model import NativeModelBase, resolve_default_device
from nvalchemi_models.execution import DerivativeSupport, TransformSupport
from nvalchemi_models.models.chi._inputs.tensor_batch import TensorBatch
from nvalchemi_models.models.chi._network import ChiForAtomisticsBase
from nvalchemi_models.models.chi._serving.packer import ServingPacker
from nvalchemi_models.models.chi._settings import ChiRuntimeOptions, ChiSettings
from nvalchemi_models.models.chi.checkpoint import (
    CONSTRUCTION_VERSION,
    MODEL_TYPE,
    ChiConstruction,
    ChiServing,
)
from nvalchemi_models.models.chi.config import ChiConfig
from nvalchemi_models.models.chi.spec import make_spec
from nvalchemi_models.potentials import PotentialOutputs, PotentialRequest
from nvalchemi_models.registry import register_model_type
from nvalchemi_models.specs import ModelSpec

# The plain-torch reference run (canonical execution) of the native model.
#
# ``ChiModel``'s call (the canonical execution mode) runs here. This module
# imports no kernel package and no transformers, so it builds and runs where no kernel package is installed. The model runs
# ``ChiForAtomisticsBase.predict`` (the torch reference) on the packed batch. The decoder weights are the class's bf16 values on a
# COPY (``canonical_weights="class"``), the function the optimized execution computes.
#
# The packing, the owner-slot selection and the unpacking are the canonical packer's (``_serving.packer.ServingPacker``, which an
# optimized backend's packer subclasses), so the reference and an optimized execution agree on the cells, the defaults and the typed
# refusals of a preset. The reference runs in the caller's atom order (the base packer's placement: no sort).

if TYPE_CHECKING:
    from nvalchemi_models.models.chi._inputs.tensor_batch import TensorBatch


class ReferenceServing(ServingPacker):
    """One reference run of a served potential: the packer's structure cache plus the canonical ``ServingRuntime``.

    Parameters
    ----------
    served : torch.nn.Module
        The potential to run (a copy of the model's: the class rounding of the decoder weights writes into it).
    high_precision : bool
        The high-precision numerics (picks the list-attention line the torch model binds).
    preset : str or None
        The served preset name (its dataset is the default of a call without ``dataset_index``).
    """

    def __init__(
        self,
        served: torch.nn.Module,
        *,
        high_precision: bool,
        preset: str | None,
    ) -> None:
        from nvalchemi_models.models.chi._serving.loader import load_reference

        device = next(served.parameters()).device
        runtime = load_reference(
            model=served,
            high_precision=high_precision,
            device=device,
            release_bundles="reference",
            canonical_weights="class",
        )
        runtime.options.overflow_check_every = (
            1  # every returned result is overflow-checked (no deferred window)
        )
        self._init_packer(
            runtime,
            default_dataset=None,
            default_charge=0.0,
            default_spin=1.0,
            preset=preset,
            pack_size=None,
        )
        self.zero_copy_outputs = False

    @torch.no_grad()
    def run(self, data: TensorBatch, *, stress: bool) -> OrderedDict[str, torch.Tensor]:
        """Evaluate one prepared batch: ``energy [B,1]`` fp64, ``forces [N,3]`` in the caller's atom order and dtype and, with
        ``stress``, ``stress [B,3,3]``."""
        packed, key, md_io = self._pack(data)
        res = self.runtime.predict(packed, structure_key=key, md_io=md_io)
        return self._unpack(data, res, md_io, stress=stress)


__all__ = (
    "ChiModel",
    "make_spec",
    "ReferenceServing",
    "registered_model_type",
    "VariantAdapters",
)

_INDEX_KEYS = ("atomic_numbers", "batch_idx", "batch_ptr")
_SYSTEM_KEYS = ("charge", "spin", "dataset_index")


class VariantAdapters(nn.Module):
    """The LoRA adapters of a one-file release (format 2, ``release_format``): for every variant of the construction with a ``lora``
    spec, one float32 buffer per stored tensor, shaped by the spec on this model (``layers.lora.lora_adapter_shapes``: the selection
    rule of ``apply_lora``, per-target ranks included). A buffer is the checkpoint's ``variants.<name>.<module path>.lora_A / _B``
    with the module path's dots as ``/`` (a buffer name holds no dot): state key ``variants.<name>.<module/path>.lora_A``."""

    def __init__(self, potential: nn.Module, variants: Mapping[str, Any] | None) -> None:
        super().__init__()
        from nvalchemi_models.models.chi._layers.lora import (
            LoRAConfig,
            lora_adapter_shapes,
        )

        dev = next(potential.parameters()).device
        for name, spec in sorted(dict(variants or {}).items()):
            lora = dict(spec or {}).get("lora")
            if lora is None:  # a head-only variant: rows of the stacked heads, no adapter
                continue
            holder = nn.Module()
            for key, shape in lora_adapter_shapes(
                potential, LoRAConfig.from_cfg(dict(lora))
            ).items():
                holder.register_buffer(
                    key.replace(".", "/"), torch.zeros(shape, dtype=torch.float32, device=dev)
                )
            self.add_module(name, holder)

    def names(self) -> list[str]:
        return [n for n, _ in self.named_children()]

    def adapters(self, variant: str) -> dict[str, torch.Tensor]:
        """``{<module path>.lora_A / .lora_B: tensor}`` of ``variant`` (the ``fold_adapters`` / release-file layout)."""
        return {
            k.replace("/", "."): v for k, v in getattr(self, variant).named_buffers(recurse=False)
        }


# The run-time options a ChiModel builds its potential with: the released checkpoints' own inference settings where they change what the
# torch model computes or accepts. A native record carries the construction only, so without this every option took the default: a
# 256-image list capacity (the releases serve 1024; below it the v3 list layer falls outside the fused list layer's contract and the
# canonical call took the dense torch attention, quadratic in memory where the list contract is linear).
INFERENCE_RUNTIME = ChiRuntimeOptions(lattice_max_neighbors=1024)


class ChiModel(NativeModelBase):
    """Chi native model (see the module docstring).

    Parameters
    ----------
    config : ChiConfig
        The model record (architecture, heads, datasets, release presets).
    serving : ChiServing, optional
        Precision class, served preset and dense periodic mode (default ``ChiServing()``).
    device : torch.device or str or None, optional
        Device of the fresh weights. ``None`` selects the current CUDA device; CPU is explicit (the reference run).
    validate_inputs : bool, default=False
        Whether calls run the eager value checks of :meth:`validate_prepared_inputs`.
    """

    def __init__(
        self,
        config: ChiConfig,
        *,
        serving: ChiServing | None = None,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> None:
        NativeModelBase.__init__(self, validate_inputs=bool(validate_inputs), family_name="Chi")
        if not isinstance(config, ChiConfig):
            raise TypeError(f"ChiModel needs a ChiConfig, got {type(config).__name__}")
        serving = ChiServing() if serving is None else serving
        if not isinstance(serving, ChiServing):
            raise TypeError(f"ChiModel needs a ChiServing, got {type(serving).__name__}")
        device = resolve_default_device(device)
        self._config = config
        self._serving = serving
        self._spec = make_spec(config)
        self.potential = self._build_potential(torch.device(device))
        self.potential.release_variant = (
            None  # the stored weights are the BASE; a LoRA preset serves from a folded copy
        )
        # the LoRA adapters of every variant of the one-file release, stored as they are (never folded into module state)
        self.variants = VariantAdapters(self.potential, config.variants)
        self._preset = serving.preset
        self._reference: Any = None  # the reference run's serving (``nvalchemi_models.models.chi.model``), built on the first call
        self._converted: tuple | None = None
        self.register_load_state_dict_post_hook(lambda module, _keys: module._drop_runtime())

    # ------------------------------------------------------------------------------------------- the protocol's properties
    # ``config`` (the ChiConfig record), ``device`` and ``validate_inputs`` come from NativeModelBase.
    @property
    def serving(self) -> ChiServing:
        """The serving record (precision class, served preset, dense periodic mode)."""
        return self._serving

    @property
    def spec(self) -> ModelSpec:
        return self._spec

    @property
    def canonical_derivatives(self) -> DerivativeSupport:
        """Direct forces / stress from the release backward, no input adjoints, no parameter gradients."""
        return DerivativeSupport(
            forward=True,
            input_adjoints=False,
            parameter_gradients=False,
            force_stress_parameter_gradients=False,
        )

    @property
    def canonical_transforms(self) -> TransformSupport:
        """No FX tracing / torch.compile (the runtime captures its own CUDA graphs, from the second call of a structure), no halo."""
        return TransformSupport(
            dynamic_fx=False,
            compilation=False,
            halo=False,
            fullgraph_forward_required=False,
            fullgraph_derivatives_required=False,
        )

    # ------------------------------------------------------------------------------------------- construction / checkpoints
    def export_construction(self) -> ChiConstruction:
        return ChiConstruction(model=self._config, serving=self._serving)

    @classmethod
    def from_construction(
        cls,
        construction: ChiConstruction,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
    ) -> ChiModel:
        return cls(
            construction.model,
            serving=construction.serving,
            device=device,
            validate_inputs=validate_inputs,
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: torch.device | str | None = None,
        validate_inputs: bool = False,
        preset: str | None = None,
    ) -> ChiModel:
        """Restore one native Chi checkpoint in evaluation mode; ``preset`` selects the served preset (default: the file's)."""
        from nvalchemi_models.registry import _load_registered_model

        model = _load_registered_model(
            path, device=device, validate_inputs=validate_inputs, expected_model_type=cls
        )
        if preset is not None:
            model.select_preset(preset)
        return model

    @property
    def served_preset(self) -> str | None:
        """The preset NAME calls are served for (``select_preset``; the construction's ``serving.preset`` after a load). The serving
        packer's ``preset`` is its resolved :class:`~nvalchemi_models.models.chi._presets.Preset`."""
        return self._preset

    def select_preset(self, name: str) -> None:
        """Serve ``name`` (a preset of the release, or a member dataset name of a base preset) from the next call on. A LoRA preset
        serves from a COPY of the model with its variant's adapter folded in (``fold_adapters``, the op order of the release loader's
        fold), so the module state, and so ``save_model``, stay the base weights plus the adapters. The construction's
        ``serving.preset`` records the selection (a specialized snapshot and a saved file serve it)."""
        from nvalchemi_models.models.chi._presets import resolve_preset

        resolve_preset(
            self.potential.config, name
        )  # an unknown name raises PresetError here, listing the presets
        self._preset = name
        self._serving = self._serving.model_copy(update={"preset": name})
        self._drop_runtime()

    def make_predictor(
        self,
        example_batch: Mapping[str, torch.Tensor | int],
        request: PotentialRequest,
        *,
        compile_derivatives: bool = False,
        freeze_parameters: bool = True,
        auto_convert_inputs: bool = False,
    ) -> Callable[[Mapping[str, torch.Tensor | int]], PotentialOutputs]:
        """Build an inference callable for this model and request (the shared ``nvalchemi_models.runners.make_predictor``).

        Parameters
        ----------
        example_batch : mapping of str to torch.Tensor or int
            A prepared Chi mapping (:func:`make_spec`) used to select the execution.
        request : PotentialRequest
            Requested outputs: ``energy``, ``forces`` and / or ``stress`` (direct outputs of the kernel path).
        compile_derivatives : bool, default=False
            Not read: Chi has no compiled derivatives (forces and stress are direct outputs).
        freeze_parameters : bool, default=True
            Freeze parameters in place before preparing prediction.
        auto_convert_inputs : bool, default=False
            Enable only input conversions declared by the model specification.

        Returns
        -------
        Callable
            Callable accepting compatible prepared Chi mappings and returning only the requested outputs: energy ``float64 [B,1]``
            in eV, forces ``float32 [N,3]`` in eV/Angstrom, stress ``float32 [B,3,3]`` in eV/Angstrom^3.
        """
        from nvalchemi_models.runners import make_predictor

        return make_predictor(
            self,
            example_batch,
            request,
            compile_derivatives=compile_derivatives,
            freeze_parameters=freeze_parameters,
            auto_convert_inputs=auto_convert_inputs,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        """Save this model through the shared native checkpoint codec."""
        from nvalchemi_models.registry import save_model

        save_model(self, path)

    # ------------------------------------------------------------------------------------------- casts / derived state
    def _build_potential(
        self, device: torch.device, *, dense_periodic: str | None = None
    ) -> ChiForAtomisticsBase:
        """A fresh potential of the construction (no weights loaded), eval mode. Built, never deep-copied: the modules bind ITS config's
        values at build. ``dense_periodic`` (the serving record's, not None) builds the copy under
        that dense periodic mode: a routing choice, no weight depends on it."""
        runtime = INFERENCE_RUNTIME
        if (
            self._serving.linear_gemm_impl is not None
        ):  # a per-model option the checkpoint's serving record carries
            runtime = runtime.model_copy(
                update={"linear_gemm_impl": self._serving.linear_gemm_impl}
            )
        construction = (
            self._config
            if dense_periodic is None
            else self._config.model_copy(update={"dense_periodic": dense_periodic})
        )
        cfg = ChiSettings.from_construction(construction, runtime)
        cfg.use_compile = False  # an inference model never compiles its training forward
        return ChiForAtomisticsBase(cfg).to(device).eval()

    def _drop_runtime(self) -> None:
        self._reference = None
        self._converted = None
        self.__dict__.pop("_served", None)  # the serving copies (never module state)
        self.__dict__.pop("_served_reference", None)
        self.__dict__.pop(
            "_optimized", None
        )  # an optimized execution's serving of this snapshot (its owner builds it again on the next call)

    def _served_model(self, *, reference: bool):
        """The module the runtime serves: the potential itself for a base preset, else a copy with the preset's adapter folded in."""
        from nvalchemi_models.models.chi._layers.lora import fold_adapters
        from nvalchemi_models.models.chi._presets import resolve_preset

        p = (
            resolve_preset(self.potential.config, self._preset)
            if self._preset is not None
            else None
        )
        lora_variant = (
            p.variant if p is not None and p.exclusive else None
        )  # a base / head-only preset: no adapter
        if lora_variant is None and not reference:
            return (
                self.potential
            )  # the kernel path packs its own (class-rounded) weights from the module: no copy
        # a copy: the LoRA fold, and the reference run's class rounding (load_release canonical_weights='class'), never touch module state
        served = self._build_potential(
            self.device, dense_periodic=self._serving.dense_periodic if reference else None
        )
        state = {k: v.detach().cpu().clone() for k, v in self.potential.state_dict().items()}
        if lora_variant is not None:
            lora = dict(self._config.variants or {})[lora_variant]["lora"]
            # ON THE CPU, as the release loader folds (fp32 on the CPU) and the trainer's merged export: a GPU (B @ A) rounds
            # differently
            fold_adapters(
                state,
                {k: v.detach().cpu() for k, v in self.variants.adapters(lora_variant).items()},
                rank=int(lora["rank"]),
                alpha=float(lora["alpha"]),
                per_target=lora.get("per_target"),
            )
        served.load_state_dict(state, strict=True)
        served.release_variant = (
            lora_variant  # the packer's preset checks (presets.check_loaded_variant)
        )
        self.__dict__["_served_reference" if reference else "_served"] = served
        return served

    def _apply(self, fn, recurse: bool = True):
        for probe in (torch.zeros((), dtype=torch.float32), torch.zeros((), dtype=torch.float64)):
            out = fn(probe)
            if isinstance(out, torch.Tensor) and out.dtype != probe.dtype:
                raise TypeError(
                    "ChiModel does not support dtype casts (bf16 GEMM weights and fp64 energy tables are part of the model): "
                    "move it with .to(device) only"
                )
        self._drop_runtime()
        return super()._apply(fn, recurse)

    def _reference_serving(self):
        if self._reference is None:
            self._reference = ReferenceServing(
                self._served_model(reference=True),
                high_precision=self._serving.high_precision,
                preset=self._preset,
            )
        return self._reference

    # ------------------------------------------------------------------------------------------- calls
    def validate_prepared_inputs(
        self, inputs: Mapping[str, torch.Tensor], *, check_values: bool = False
    ) -> None:
        """Structural checks (keys, dtypes, shapes, devices) always; ``check_values`` adds the eager value checks."""
        if not isinstance(inputs, Mapping):
            raise TypeError("Chi inputs must be a tensor mapping")
        spec = self._spec
        missing = spec.required_inputs - inputs.keys()
        unknown = inputs.keys() - (spec.required_inputs | spec.optional_inputs)
        if missing:
            raise ValueError(f"Chi inputs are missing required keys: {sorted(missing)}")
        if unknown:
            raise ValueError(f"Chi inputs contain undeclared keys: {sorted(unknown)}")
        if any(not isinstance(v, torch.Tensor) for v in inputs.values()):
            raise TypeError("Chi model inputs must be tensors")
        z, pos, ptr = inputs["atomic_numbers"], inputs["positions"], inputs["batch_ptr"]
        n = z.shape[0] if z.ndim == 1 else -1
        if z.ndim != 1 or z.dtype != torch.int32:
            raise ValueError("atomic_numbers must be int32 [N]")
        if inputs["batch_idx"].shape != z.shape or inputs["batch_idx"].dtype != torch.int32:
            raise ValueError("batch_idx must be int32 [N]")
        if ptr.ndim != 1 or ptr.shape[0] < 2 or ptr.dtype != torch.int32:
            raise ValueError("batch_ptr must be int32 [B+1]")
        b = ptr.shape[0] - 1
        if pos.shape != (n, 3) or pos.dtype != torch.float32:
            raise ValueError("positions must be float32 [N,3]")
        if inputs["cell"].shape != (b, 3, 3) or inputs["cell"].dtype != torch.float32:
            raise ValueError(
                "cell must be float32 [B,3,3] (any cell with pbc all False for a molecule)"
            )
        if inputs["pbc"].shape != (b, 3) or inputs["pbc"].dtype != torch.bool:
            raise ValueError("pbc must be bool [B,3]")
        for k in _SYSTEM_KEYS:
            if k in inputs and (inputs[k].shape != (b,) or inputs[k].dtype != torch.int32):
                raise ValueError(f"{k} must be int32 [B]")
        dev = pos.device
        for k, v in inputs.items():
            if v.device != dev:
                raise ValueError(
                    f"{k} is on {v.device}, positions on {dev}: every input must be on one device"
                )
        if not check_values or skip_eager_validation():
            return
        if int(ptr[0]) != 0 or int(ptr[-1]) != n or bool((ptr[1:] < ptr[:-1]).any()):
            raise ValueError("batch_ptr must be monotonic from 0 through num_atoms")
        bi = inputs["batch_idx"]
        expect = torch.repeat_interleave(
            torch.arange(b, device=dev, dtype=torch.int32), (ptr[1:] - ptr[:-1]).long()
        )
        if not torch.equal(bi, expect):
            raise ValueError("batch_idx must be sorted by system and agree with batch_ptr")
        zmax = int(self._config.max_num_elements)
        if n and (bool((z < 1).any()) or bool((z > zmax).any())):
            raise ValueError(f"atomic_numbers must be in [1, {zmax}]")
        if not bool(torch.isfinite(pos).all()) or not bool(torch.isfinite(inputs["cell"]).all()):
            raise ValueError("positions and cell must be finite")
        if "spin" in inputs and bool((inputs["spin"] < 0).any()):
            raise ValueError("spin (2S) must be non-negative")
        nd = len(set(self._config.dataset_list))
        if "dataset_index" in inputs and (
            bool((inputs["dataset_index"] < 0).any()) or bool((inputs["dataset_index"] >= nd).any())
        ):
            raise ValueError(f"dataset_index must be in [0, {nd - 1}]")

    def _tensor_batch(self, inputs: Mapping[str, torch.Tensor]) -> TensorBatch:
        """The mapping in the packer's conventions the packer reads (long indices, multiplicity spin, ``[B, 1]`` system fields).
        The converted tensors are reused while the caller's source tensors are unchanged (same storage and version): a positions-only
        call then keeps the packer's host fingerprint, so it makes no device comparison (ChiModel's behaviour)."""
        src = tuple(inputs.get(k) for k in (*_INDEX_KEYS, *_SYSTEM_KEYS))
        fp = tuple(None if t is None else (t.data_ptr(), t._version, tuple(t.shape)) for t in src)
        if self._converted is None or self._converted[0] != fp:
            z, bi, ptr, charge, spin, ds = src
            fields: dict[str, Any] = {
                "atomic_numbers": z.to(torch.long),
                "batch_idx": bi.to(torch.long),
                "batch_ptr": ptr,
            }
            if charge is not None:
                fields["charge"] = charge.to(torch.float32).reshape(-1, 1)
            if spin is not None:
                fields["spin"] = (spin.to(torch.float32) + 1.0).reshape(
                    -1, 1
                )  # public 2S -> multiplicity, once
            if ds is not None:
                fields["dataset_id"] = ds.to(torch.long).reshape(-1, 1)
            self._converted = (
                fp,
                src,
                fields,
            )  # ``src`` pins the fingerprinted storage (see ServingPacker._fingerprint)
        fields = dict(self._converted[2])
        fields.update(positions=inputs["positions"], cell=inputs["cell"], pbc=inputs["pbc"])
        return TensorBatch(fields)

    @torch.no_grad()
    def forward(
        self, inputs: Mapping[str, torch.Tensor], *, halo: object | None = None
    ) -> PotentialOutputs:
        """Evaluate one prepared mapping on the canonical torch path: ``energy [B,1]`` float64 eV, ``forces [N,3]`` float32 eV/A,
        ``stress [B,3,3]`` float32 eV/A^3 (tensile positive) when the heads carry stress."""
        self._check_call(inputs, halo)
        data = self._tensor_batch(inputs)
        return dict(self._reference_serving().run(data, stress="stress" in self._spec.outputs))

    def _check_call(self, inputs: Mapping[str, torch.Tensor], halo: object | None) -> None:
        if halo is not None:
            raise ValueError(
                "Chi does not support halo exchange (canonical_transforms.halo is False)"
            )
        self._validate_execution(inputs)
        self.validate_prepared_inputs(inputs, check_values=self.validate_inputs)

    def _prepare_optimized_execution(
        self, *, example_inputs: Mapping[str, torch.Tensor] | None
    ) -> nn.Module:
        """Prepare the native-backend owner on the specialized snapshot (``prepare_execution(model, mode="optimized")``).

        Parameters
        ----------
        example_inputs : mapping of str to torch.Tensor or None
            Unused: the kernel plans are built per structure on the first call.

        Returns
        -------
        torch.nn.Module
            Private owner running the native backend of the device.

        Raises
        ------
        ValueError
            If the device is not CUDA.
        RuntimeError
            If no native backend is installed for the device's exact capability.
        """
        try:  # the ONE entry into an optional backend package, imported only when it is installed
            from nvalchemi_models.models.chi._backends.cute.activation import (
                prepare_optimized_execution,
            )
        except ModuleNotFoundError as exc:
            if not (exc.name or "").startswith(_OPTIONAL_PACKAGES):
                raise  # a broken install (a dependency missing inside the package) stays loud
            raise _no_native_backend(torch.device(self.device)) from exc
        return prepare_optimized_execution(self, example_inputs=example_inputs)


# The optional packages of the optimized execution (and their parents): a ModuleNotFoundError naming one of them is "no backend installed".
_OPTIONAL_PACKAGES = (
    "nvalchemi_models.models.chi._backends",
    "nvalchemi_models.models.chi._kernels",
    "cutlass",
    "cuda.bindings",
)


def _no_native_backend(device: torch.device) -> Exception:
    """The typed refusal of ``prepare_execution(model, mode="optimized")`` without an installed backend: ``ValueError`` off CUDA, else
    ``RuntimeError`` naming the device's exact capability (the repo's native-backend convention)."""
    if device.type != "cuda":
        return ValueError("Chi native kernels require a CUDA device")
    index = torch.cuda.current_device() if device.index is None else device.index
    major, minor = torch.cuda.get_device_capability(index)
    return RuntimeError(
        f"Chi has no native backend for sm_{major}{minor}; supported architectures: none installed"
    )


def registered_model_type() -> str:
    """The id this class registers under: ``MODEL_TYPE`` where the installed registry lists Chi among its built-ins, else the
    namespaced external id ``nvidia.<MODEL_TYPE>`` (a registry without Chi reserves bare ids for its built-ins)."""
    from nvalchemi_models import registry

    return (
        MODEL_TYPE
        if MODEL_TYPE in getattr(registry, "_BUILTIN_MODEL_MODULES", {})
        else f"nvidia.{MODEL_TYPE}"
    )


register_model_type(
    registered_model_type(),
    model_class=ChiModel,
    construction_type=ChiConstruction,
    construction_version=CONSTRUCTION_VERSION,
)
