# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA adapter for native UMA measurements and upstream reference checks."""

from __future__ import annotations

import importlib.metadata
import math
import time
from pathlib import Path
from typing import Any

import torch

from tools.conversion._uma_source import (
    freeze_source_dataset_embedding,
    source_predictor_configuration,
)
from tools.conversion._uma_source import (
    physical_source_outputs as _physical_source_outputs,
)
from tools.conversion._uma_source import (
    select_source_outputs as _select_source_outputs,
)
from tools.conversion._uma_source import (
    source_tasks_for_dataset as _source_tasks,
)

from ._common import (
    EFSResult,
    _time_cuda,
    capture_training_state,
    efs_result,
    restore_training_state,
    runtime_versions,
)
from ._loss import predictor_request, training_loss
from ._outcomes import _CompileFailed, compile_failure_result, is_cuda_oom
from ._workloads import alpha_quartz_neighbor_graph

_MODEL_ID = "uma-s-1p2p1-omat"
_MODEL_M_ID = "uma-m-1p1-omat"
_TASK = "omat"
_TRAINING_OPTIMIZER_KWARGS = {"lr": 1.0e-3, "weight_decay": 0.0}


def open_session(seed_request: dict[str, Any]) -> _UMASession:
    """Open one persistent UMA session seeded by the standard 576-atom graph."""
    _validate(seed_request)
    if not torch.cuda.is_available() or not str(seed_request["device"]).startswith("cuda"):
        raise RuntimeError("UMA capacity execution requires CUDA")
    if not Path(seed_request["checkpoint_path"]).is_file():
        raise FileNotFoundError("requested UMA checkpoint is missing")
    return _UMASession(seed_request)


class _UMASession:
    """Reuse UMA for native measurements or one upstream reference check."""

    def __init__(self, seed_request: dict[str, Any]) -> None:
        self.seed_request = dict(seed_request)
        self.device = torch.device(seed_request["device"])
        self.implementation = seed_request["implementation"]
        self.mode = seed_request["mode"]
        self.variant = seed_request.get(
            "variant", "nvalchemi_models" if self.implementation == "native" else "upstream"
        )
        self.representation = seed_request["representation"]
        self.closed = False
        self.model: Any = None
        self.unit: Any = None
        self.predictor: Any = None
        self.training_predictor: Any = None
        self.optimizer: torch.optim.AdamW | None = None
        self.model_state: dict[str, Any] | None = None
        self.optimizer_state: dict[str, Any] | None = None
        self._dataset_embedding_trainable: bool | None = None
        self._native_trainability_mask: dict[str, bool] | None = None
        self._representation_proof: dict[str, str] | None = None
        self._execution_proof: dict[str, Any] | None = None
        self.setup = {"load_convert_wall_ms": None, "compile_prepare_wall_ms": None}
        if self.device.index is not None:
            torch.cuda.set_device(self.device)

        measure = self.implementation == "native"
        started = time.perf_counter() if measure else None
        if self.implementation == "native":
            self._load_native()
        else:
            self._load_upstream()
        if started is not None:
            self.setup["load_convert_wall_ms"] = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter() if measure else None
        seed = dict(seed_request)
        seed["atom_count"] = 576
        seed_device = (
            "cpu"
            if self.implementation == "upstream" and self.representation == "merged"
            else self.device
        )
        seed_batch = self._build_batch(seed, device=seed_device)
        self._prepare_execution(seed_batch)
        if started is not None:
            self.setup["compile_prepare_wall_ms"] = (time.perf_counter() - started) * 1000.0
        if self.mode == "training":
            trainable_parameters = [
                parameter for parameter in self.model.parameters() if parameter.requires_grad
            ]
            if not trainable_parameters:
                raise ValueError("UMA capacity training requires at least one trainable parameter")
            self.optimizer = torch.optim.AdamW(trainable_parameters, **_TRAINING_OPTIMIZER_KWARGS)
            self.model_state, self.optimizer_state = capture_training_state(
                self.model, self.optimizer, state_device="cpu"
            )

    def _load_native(self) -> None:
        from nvalchemi_models.models.uma import UMAModel

        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.model = UMAModel.from_checkpoint(
            self.seed_request["checkpoint_path"], device=self.device
        )
        self._native_trainability_mask = {
            name: parameter.requires_grad for name, parameter in self.model.named_parameters()
        }
        if self.model.representation != "unmerged":
            raise ValueError("UMA capacity requires the catalogued unmerged native checkpoint")
        self._dataset_embedding_trainable = bool(
            self.model.backbone.dataset_embedding.weight.requires_grad
        )
        self._task_index = self.model.config.task_index(_TASK)
        self.cutoff = float(self.model.config.cutoff)
        if self.representation == "unmerged":
            _set_native_training_mode(
                self.model,
                training=self.mode == "training",
                trainability_mask=self._native_trainability_mask,
            )
        else:
            self.model.eval().requires_grad_(False)

    def _load_upstream(self) -> None:
        from fairchem.core.units.mlip_unit import InferenceSettings, load_predict_unit

        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
        settings = InferenceSettings(
            tf32=False,
            activation_checkpointing=False,
            merge_mole=self.representation == "merged",
            compile=False,
            external_graph_gen=True,
            execution_mode="general",
            auto_add_default_untrained_tasks=False,
            base_precision_dtype=torch.float32,
        )
        source_overrides, self._dataset_embedding_trainable, _ = source_predictor_configuration(
            self.seed_request["checkpoint_path"]
        )
        self.unit = load_predict_unit(
            self.seed_request["checkpoint_path"],
            inference_settings=settings,
            overrides=source_overrides,
            device=self.device.type,
            seed=41,
        )
        self.unit.assert_on_nans = False
        self.model = self.unit.model
        source_model = self.model.module
        self._source_tasks = _source_tasks(source_model.tasks, _TASK)
        self._task_index = None
        self.cutoff = float(source_model.backbone.cutoff)

    def _prepare_execution(self, seed_batch: Any) -> None:
        if self.implementation == "native":
            request = predictor_request(self.mode)
            torch._inductor.config.triton.cudagraphs = False
            if self.representation == "merged":
                self.model = self.model.merge_mole(
                    atomic_numbers=seed_batch["atomic_numbers"],
                    charge=torch.tensor(0, dtype=torch.int32, device=self.device),
                    spin=torch.tensor(0, dtype=torch.int32, device=self.device),
                    task_index=torch.tensor(
                        self._task_index, dtype=torch.int32, device=self.device
                    ),
                )
                if getattr(self.model, "representation", None) != "merged":
                    raise ValueError("native public merge_mole did not return a merged model")
                self._representation_proof = {"active_representation": "merged"}
                self.model.eval().requires_grad_(False)
            else:
                _set_native_training_mode(
                    self.model,
                    training=self.mode == "training",
                    trainability_mask=self._native_trainability_mask,
                )
            try:
                if self.mode == "training":
                    self.training_predictor = self.model.make_training_runner(seed_batch, request)
                elif getattr(self, "variant", "nvalchemi_models") == "fastf32":
                    from nvalchemi_models.execution import prepare_execution
                    from nvalchemi_models.runners import make_predictor

                    prepared = prepare_execution(self.model, mode="optimized", state="specialized")
                    self.predictor = make_predictor(
                        prepared, seed_batch, request, compile_derivatives=True
                    )
                    report = self.predictor.report
                    selected = tuple((item.path, item.selected) for item in report.operations)
                    if (
                        report.mode != "optimized"
                        or report.state != "specialized"
                        or selected != (("uma", "uma.fastf32"),)
                    ):
                        raise RuntimeError("FastF32 capacity did not activate optimized execution")
                    self._execution_proof = {
                        "mode": report.mode,
                        "state": report.state,
                        "operations": selected,
                        "numerical_policy": report.numerical_policy,
                        "compile_derivatives": True,
                        "cuda_graphs": False,
                    }
                else:
                    self.predictor = self.model.make_predictor(
                        seed_batch, request, compile_derivatives=True
                    )
            except Exception as error:
                raise _CompileFailed(str(error)) from error
            return

        # Force FairChem's lazy EMA/task setup before changing the frozen model
        # back into training mode.  This cold pass is outside every timed region.
        if self.unit is None:
            raise RuntimeError("upstream UMA unit has not been prepared")
        outputs = self.unit.predict(seed_batch, undo_element_references=True)
        if self.representation == "merged":
            if not self.unit.inference_settings.merge_mole:
                raise ValueError("FairChem merged route fell back to an unmerged model")
            source_model = self.unit.model.module
            if getattr(source_model.backbone, "_merged_composition", None) is None:
                raise ValueError("FairChem predictor did not retain merged composition metadata")
            if not any(
                getattr(module, "merged_on_dataset", None) == _TASK
                for module in source_model.modules()
            ):
                raise ValueError("FairChem predictor did not merge its OMAT MoLE head")
            efs_result(_select_source_outputs(outputs, self._source_tasks))
            self.model = self.unit.model
            self._representation_proof = {
                "active_representation": "merged",
                "merge_enabled": "true",
            }
            return
        _set_training_mode(
            self.model,
            training=False,
            dataset_embedding_trainable=self._dataset_embedding_trainable,
        )
        if self.mode == "training":
            _set_training_mode(
                self.model,
                training=True,
                dataset_embedding_trainable=self._dataset_embedding_trainable,
            )

    def _build_batch(
        self, request: dict[str, Any], *, device: torch.device | str | None = None
    ) -> Any:
        batch_device = self.device if device is None else torch.device(device)
        graph = alpha_quartz_neighbor_graph(
            int(request["atom_count"]),
            self.cutoff,
            device=batch_device,
            dtype=torch.float32,
        )
        geometry = graph.geometry
        atom_count = geometry.atomic_numbers.numel()
        batch_idx = torch.zeros(atom_count, dtype=torch.int32, device=batch_device)
        batch_ptr = torch.tensor((0, atom_count), dtype=torch.int32, device=batch_device)
        if self.implementation == "native":
            return {
                "atomic_numbers": geometry.atomic_numbers.to(torch.int32),
                "positions": geometry.positions,
                "edge_index": graph.edge_index.to(torch.int32),
                "edge_shifts": graph.lattice_shifts.to(torch.int32),
                "batch_idx": batch_idx,
                "batch_ptr": batch_ptr,
                "cell": geometry.cell,
                "task_index": torch.tensor(
                    self._task_index, dtype=torch.int32, device=batch_device
                ),
                "charge": torch.zeros(1, dtype=torch.int32, device=batch_device),
                "spin": torch.zeros(1, dtype=torch.int32, device=batch_device),
            }

        from fairchem.core.datasets.atomic_data import AtomicData

        positions = geometry.positions.detach().clone()
        cell = geometry.cell.detach().clone()
        if self.mode == "training":
            positions.requires_grad_(True)
            cell.requires_grad_(True)
        # FairChem's UMA path treats row zero as neighbor and row one as center,
        # the reverse of the native graph boundary's sender/receiver convention.
        edge_index = graph.edge_index.flip(0).to(torch.long)
        edge_count = edge_index.shape[1]
        numbers = geometry.atomic_numbers.to(torch.long)
        return AtomicData(
            pos=positions,
            atomic_numbers=numbers,
            cell=cell,
            pbc=torch.ones((1, 3), dtype=torch.bool, device=batch_device),
            natoms=torch.tensor((atom_count,), dtype=torch.long, device=batch_device),
            edge_index=edge_index,
            cell_offsets=graph.lattice_shifts.to(torch.float32),
            nedges=torch.tensor((edge_count,), dtype=torch.long, device=batch_device),
            charge=torch.zeros(1, dtype=torch.long, device=batch_device),
            spin=torch.ones(1, dtype=torch.long, device=batch_device),
            fixed=torch.zeros(atom_count, dtype=torch.long, device=batch_device),
            tags=torch.zeros(atom_count, dtype=torch.long, device=batch_device),
            batch=torch.zeros(atom_count, dtype=torch.long, device=batch_device),
            dataset=_TASK,
        )

    def _call(self, batch: Any) -> EFSResult:
        if self.implementation == "native":
            if self.mode == "training":
                if self.training_predictor is None:
                    raise RuntimeError("native UMA training predictor has not been prepared")
                return efs_result(self.training_predictor(batch))
            if self.predictor is None:
                raise RuntimeError("native UMA predictor has not been prepared")
            return efs_result(self.predictor(batch))
        if self.mode == "training":
            raw = self.model(batch)
            return efs_result(_physical_source_outputs(raw, batch, self._source_tasks))
        if self.unit is None:
            raise RuntimeError("upstream UMA unit has not been prepared")
        return efs_result(
            _select_source_outputs(
                self.unit.predict(batch, undo_element_references=True), self._source_tasks
            )
        )

    def _restore_training(self) -> None:
        if self.optimizer is None:
            return
        if self.model_state is None or self.optimizer_state is None:
            raise RuntimeError("UMA training state has not been captured")
        restore_training_state(
            self.model,
            self.optimizer,
            self.model_state,
            self.optimizer_state,
            copy_model_state=False,
        )

    def run_point(
        self, request: dict[str, Any], validation: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Validate one upstream reference or validate and measure one native point."""
        if self.closed:
            raise RuntimeError("UMA session is closed")
        try:
            _validate(request)
            for name in (
                "implementation",
                "execution",
                "variant",
                "mode",
                "checkpoint_path",
                "device",
                "task",
                "charge",
                "spin_multiplicity",
                "unpaired_spin",
                "representation",
            ):
                if request.get(name) != self.seed_request.get(name):
                    raise ValueError(f"UMA session point changes {name}")
            batch = self._build_batch(request)
            self._restore_training()
            torch.cuda.synchronize(self.device)
            measure = self.implementation == "native"
            started = time.perf_counter() if measure else None
            if self.mode == "training":
                validation_outputs = self._training_validation(batch, int(request["atom_count"]))
            elif validation is None or validation.get("kind") in {"reference", "candidate"}:
                validation_outputs = _serialize_efs(self._call(batch))
            else:
                self._call(batch)
                validation_outputs = None
            torch.cuda.synchronize(self.device)
            first_shape_wall_ms = (
                (time.perf_counter() - started) * 1000.0 if started is not None else None
            )
            self._restore_training()
            if self.implementation == "upstream":
                return {
                    "status": "PASS",
                    "validation_outputs": validation_outputs,
                    "samples_ms": [],
                    "median_ms": None,
                    "throughput_atoms_per_s": None,
                    "baseline_allocated_bytes": None,
                    "peak_allocated_bytes": None,
                    "incremental_allocated_bytes": None,
                    "versions": _versions(self.implementation, self.device, self.representation),
                    "representation_proof": self._representation_proof,
                    "error": None,
                    "reason": None,
                    "first_shape_wall_ms": None,
                }
            timing = self._session_timing(request, batch)
            self._restore_training()
            return {
                "status": "PASS",
                "validation_outputs": validation_outputs,
                **timing,
                "versions": _versions(self.implementation, self.device, self.representation),
                "representation_proof": self._representation_proof,
                "execution_proof": getattr(self, "_execution_proof", None),
                "error": None,
                "reason": None,
                "first_shape_wall_ms": first_shape_wall_ms,
            }
        except torch.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            return _session_failure(
                "OOM", str(error), self.implementation, self.device, self.representation
            )
        except RuntimeError as error:
            oom = _nested_cuda_oom(error)
            if oom is not None:
                torch.cuda.empty_cache()
                return _session_failure(
                    "OOM", str(oom), self.implementation, self.device, self.representation
                )
            if self.seed_request["execution"] == "compiled":
                return _session_failure(
                    "COMPILE_FAILED",
                    str(error),
                    self.implementation,
                    self.device,
                    self.representation,
                )
            return _session_failure(
                "FAIL", str(error), self.implementation, self.device, self.representation
            )
        except Exception as error:  # noqa: BLE001
            return _session_failure(
                "FAIL", str(error), self.implementation, self.device, self.representation
            )

    def _training_validation(self, batch: Any, atom_count: int) -> dict[str, Any]:
        if self.optimizer is None:
            raise RuntimeError("UMA training optimizer has not been prepared")
        parameters = tuple(
            parameter for parameter in self.model.parameters() if parameter.requires_grad
        )
        if not parameters:
            raise ValueError("UMA training validation has no trainable parameters")
        self.optimizer.zero_grad(set_to_none=True)
        result = self._call(batch)
        force_loss = (result.forces - 0.013).square().mean()
        _require_component_gradient(force_loss, parameters, "force")

        # Compiled UMA derivative runners donate saved backward buffers, so
        # each cold gradient probe must consume its own forward graph.
        result = self._call(batch)
        stress_loss = (result.stress - 0.007).square().mean()
        _require_component_gradient(stress_loss, parameters, "stress")

        result = self._call(batch)
        outputs = _serialize_efs(result)
        loss = training_loss(
            result.energy.to(dtype=torch.float32),
            result.forces.to(dtype=torch.float32) if result.forces is not None else None,
            result.stress.to(dtype=torch.float32) if result.stress is not None else None,
            atom_count=atom_count,
            mode="training",
        )
        if not bool(torch.isfinite(loss)):
            raise ValueError("UMA training validation loss is non-finite")
        loss_value = float(loss.detach().cpu())
        if not math.isfinite(loss_value):
            raise ValueError("UMA training validation loss is non-finite")
        loss_outputs = {**outputs, "training_loss": loss_value}
        loss.backward()
        selected_parameter: torch.nn.Parameter | None = None
        for parameter in parameters:
            gradient = parameter.grad
            if gradient is None:
                continue
            if not bool(torch.isfinite(gradient).all()):
                raise ValueError("UMA training validation has a non-finite parameter gradient")
            if selected_parameter is None and bool(torch.count_nonzero(gradient)):
                selected_parameter = parameter
        if selected_parameter is None:
            raise ValueError("UMA training validation parameter gradients are all zero")
        before = selected_parameter.detach().clone()
        self.optimizer.step()
        for parameter in parameters:
            if not bool(torch.isfinite(parameter.detach()).all()):
                raise ValueError("UMA training validation parameter became non-finite")
        current = selected_parameter.detach()
        if torch.equal(before, current):
            raise ValueError("UMA training validation parameter update is all zero")
        return loss_outputs

    def _session_timing(self, request: dict[str, Any], batch: Any) -> dict[str, Any]:
        def run() -> None:
            if self.mode == "training":
                if self.optimizer is None:
                    raise RuntimeError("UMA training optimizer has not been prepared")
                self.optimizer.zero_grad(set_to_none=True)
                result = self._call(batch)
                loss = training_loss(
                    result.energy.to(dtype=torch.float32),
                    result.forces.to(dtype=torch.float32) if result.forces is not None else None,
                    result.stress.to(dtype=torch.float32) if result.stress is not None else None,
                    atom_count=int(request["atom_count"]),
                    mode="training",
                )
                loss.backward()
                self.optimizer.step()
            else:
                self._call(batch)

        def reset() -> None:
            self._restore_training()

        return _time_cuda(
            self.device,
            run,
            reset,
            int(request["atom_count"]),
            request["timing"],
        )

    def close(self) -> None:
        self.closed = True
        self.predictor = None
        self.training_predictor = None
        self.optimizer = None
        self.unit = None
        self.model = None


def _validate(request: dict[str, Any]) -> None:
    """Reject UMA variants or execution routes outside this benchmark contract."""
    model = request.get("model")
    if request.get("family") != "uma" or model not in {_MODEL_ID, _MODEL_M_ID}:
        raise ValueError("UMA capacity adapter requires a catalogued OMAT UMA model")
    is_merged_model = model == _MODEL_M_ID
    if request.get("task") != _TASK:
        raise ValueError("UMA capacity supports only the OMAT task")
    if request.get("charge") != 0 or request.get("unpaired_spin") != 0:
        raise ValueError("UMA OMAT capacity requires neutral singlet conditioning")
    if request.get("spin_multiplicity") != 1:
        raise ValueError("UMA OMAT capacity requires physical spin multiplicity one")
    expected_representation = "merged" if is_merged_model else "unmerged"
    if request.get("representation") != expected_representation:
        raise ValueError(f"UMA capacity supports only the {expected_representation} representation")
    if request.get("implementation") not in {"upstream", "native"}:
        raise ValueError("UMA adapter implementation is invalid")
    if request.get("mode") not in ({"EFS"} if is_merged_model else {"EFS", "training"}):
        raise ValueError(
            "merged UMA capacity supports EFS inference only"
            if is_merged_model
            else "UMA capacity mode must be EFS or training"
        )
    expected_execution = "eager" if request["implementation"] == "upstream" else "compiled"
    if request.get("execution") != expected_execution:
        raise ValueError(f"UMA {request['implementation']} execution must be {expected_execution}")
    if request.get("variant") == "fastf32":
        if request["implementation"] != "native" or request["mode"] != "EFS":
            raise ValueError("FastF32 capacity supports native UMA EFS inference only")
    else:
        expected_variant = (
            "upstream" if request["implementation"] == "upstream" else "nvalchemi_models"
        )
        if request.get("variant") != expected_variant:
            raise ValueError("UMA adapter variant is invalid")
    if request.get("precision") != "float32":
        raise ValueError("UMA capacity requires float32 precision")
    if request.get("workload_definition") != {"kind": "alpha_quartz"}:
        raise ValueError("UMA capacity requires the standard alpha-quartz workload")


def _set_training_mode(
    model: torch.nn.Module,
    *,
    training: bool,
    dataset_embedding_trainable: bool | None,
) -> None:
    """Set source-model mode flags and restore its dataset-embedding setting."""
    model.train(training)
    model.requires_grad_(training)
    if training:
        if not isinstance(dataset_embedding_trainable, bool):
            raise ValueError("UMA training requires a resolved dataset-embedding trainability flag")
        freeze_source_dataset_embedding(model, trainable=dataset_embedding_trainable)


def _set_native_training_mode(
    model: torch.nn.Module,
    *,
    training: bool,
    trainability_mask: dict[str, bool] | None,
) -> None:
    """Restore the complete trainability state captured from a native checkpoint."""
    model.train(training)
    parameters = dict(model.named_parameters())
    if not training:
        model.requires_grad_(False)
        return
    if trainability_mask is None or parameters.keys() != trainability_mask.keys():
        raise ValueError("UMA native training requires a matching checkpoint trainability mask")
    for name, parameter in parameters.items():
        parameter.requires_grad_(trainability_mask[name])


def _serialize_efs(result: EFSResult) -> dict[str, list[float]]:
    outputs = {}
    for name, tensor in zip(("energy", "forces", "stress"), result, strict=True):
        if tensor is None:
            raise ValueError(f"UMA {name} output is missing")
        flat = tensor.detach().reshape(-1)
        if flat.numel() == 0 or not bool(torch.isfinite(flat).all()):
            raise ValueError(f"UMA {name} output is missing or non-finite")
        outputs[name] = [
            float(value) for value in flat.to(device="cpu", dtype=torch.float64).tolist()
        ]
    return outputs


def _require_component_gradient(
    loss: torch.Tensor, parameters: tuple[torch.nn.Parameter, ...], name: str
) -> None:
    """Require one finite, nonzero parameter derivative for each physical output loss."""
    gradients = torch.autograd.grad(
        loss,
        parameters,
        create_graph=False,
        retain_graph=False,
        allow_unused=True,
    )
    has_nonzero_gradient = False
    for gradient in gradients:
        if gradient is None:
            continue
        if not bool(torch.isfinite(gradient).all()):
            raise ValueError(f"UMA {name} validation parameter gradient is non-finite")
        if bool(torch.count_nonzero(gradient)):
            has_nonzero_gradient = True
    if not has_nonzero_gradient:
        raise ValueError(f"UMA {name} validation has no nonzero parameter gradient")


def _nested_cuda_oom(error: BaseException) -> BaseException | None:
    """Find a real allocator OOM hidden behind a compiler error wrapper."""
    pending = [error]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        if isinstance(current, torch.OutOfMemoryError) or is_cuda_oom(current):
            return current
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return None


def _versions(
    implementation: str, device: torch.device, representation: str = "unmerged"
) -> dict[str, str]:
    versions = runtime_versions(str(device))
    versions["device"] = str(device)
    versions["uma_representation"] = representation
    versions["matmul_precision"] = torch.get_float32_matmul_precision()
    versions["cuda_matmul_tf32"] = str(torch.backends.cuda.matmul.allow_tf32)
    versions["cudnn_tf32"] = str(torch.backends.cudnn.allow_tf32)
    if implementation == "upstream":
        try:
            versions["fairchem-core"] = importlib.metadata.version("fairchem-core")
        except importlib.metadata.PackageNotFoundError:
            versions["fairchem-core"] = "unavailable"
    return versions


def _session_failure(
    status: str,
    reason: str,
    implementation: str,
    device: torch.device,
    representation: str = "unmerged",
) -> dict[str, Any]:
    result = {
        "status": status,
        "validation_outputs": None,
        "samples_ms": [],
        "median_ms": None,
        "throughput_atoms_per_s": None,
        "baseline_allocated_bytes": None,
        "peak_allocated_bytes": None,
        "incremental_allocated_bytes": None,
        "versions": _versions(implementation, device, representation),
        "error": reason if status == "FAIL" else None,
        "reason": reason,
        "first_shape_wall_ms": None,
    }
    if status == "COMPILE_FAILED":
        result.update(compile_failure_result(_CompileFailed(reason)))
    return result
