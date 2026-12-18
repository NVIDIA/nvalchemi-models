# Choose live or specialized execution

For ordinary inference, use [load model, make predictor, predict](running_models.md).
Explicit preparation is an advanced option for controlling model-state ownership
or sharing prepared state across predictors. Reports are optional diagnostics.

`prepare_execution` creates a callable over a model's prepared input mapping.
Choose live state to observe compatible in-place updates, or specialized state
for an independent frozen snapshot. The default is `state="specialized"`.
Set module modes before preparation. The
source model remains the object used for optimizers and checkpoints.

```python
from nvalchemi_models.execution import prepare_execution

live = prepare_execution(model, mode="canonical", state="live")
specialized = prepare_execution(model, mode="canonical", state="specialized")
```

Canonical execution is the default. For a model with an optimized route, use
`prepare_execution(model.eval(), mode="optimized", state="specialized")`. See the
[family guide](model_families.md) for model and device requirements. Preparation
takes no example batch. Pass the execution to `make_predictor` to prepare inputs
and resolve the requested outputs.

## Prepare a UMA calculation

This complete example requires the [CUDA environment](installation.md), a GPU,
and an unmerged native UMA checkpoint at `uma.safetensors`. The checkpoint must
support hydrogen, oxygen and the public `omol` task. The maintained
[UMA conversion](converting_models.md) provides that workflow. Public spin is
`2S`, so `spin=0` selects a singlet when supplied explicitly.

```python
import torch

from nvalchemi_models import load_model
from nvalchemi_models.execution import prepare_execution, validate_execution
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.inputs import prepare_inputs
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor

device = torch.device("cuda")
model = load_model("uma.safetensors", device=device).eval()
# Freeze before preparing live execution: its guards include trainability.
model.requires_grad_(False)
batch = {
    "atomic_numbers": torch.tensor([8, 1, 1], dtype=torch.int32, device=device),
    "batch_idx": torch.tensor([0, 0, 0], dtype=torch.int32, device=device),
    "batch_ptr": torch.tensor([0, 3], dtype=torch.int32, device=device),
    "positions": torch.tensor(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        dtype=torch.float32,
        device=device,
    ),
    "edge_index": torch.tensor(
        [[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]],
        dtype=torch.int32,
        device=device,
    ),
    "charge": torch.tensor([0], dtype=torch.int32, device=device),
    "spin": torch.tensor([0], dtype=torch.int32, device=device),
    "task_index": torch.tensor(
        model.config.task_index("omol"), dtype=torch.int32, device=device
    ),
}
inputs, _ = coo_geometry(prepare_inputs(model, batch))
live = prepare_execution(model, state="live")
specialized = prepare_execution(model, state="specialized")
request = PotentialRequest(("energy", "forces"))
validate_execution(model, request, execution=live)
assert live.report.state == "live"
assert specialized.report.state == "specialized"
predict = make_predictor(specialized, batch, request)
outputs = predict(batch)
assert outputs["energy"].shape == (1, 1)
assert outputs["forces"].shape == (3, 3)
```

Calling `live(inputs)` or `specialized(inputs)` directly returns direct model
outputs. It does not construct geometry or resolve forces. Passing an execution
to a predictor supplies those shared operations. For AIMNet2, prepare inputs with
`matrix_geometry` instead of `coo_geometry`.

## Use optimized UMA execution

Use an eligible float32 UMA checkpoint on a CUDA GPU with compute capability
8.0 or 9.0. Set the model to evaluation mode and use float32 matmul precision
`"highest"`. To try the optimized route, use `model`, `batch` and `request`
from the example above.

```python
optimized = prepare_execution(model, mode="optimized", state="specialized")
predict_optimized = make_predictor(optimized, batch, request)
optimized_outputs = predict_optimized(batch)
```

An optimized UMA predictor binds the elemental ratios, charge, spin and task
for each system in the example batch, in batch order. With the default
`validate_inputs=False`, preserve these values when reusing the binding, even
for an unmerged checkpoint. Changes with the same system count can reuse
weights prepared for the previous values.

For an unmerged checkpoint, load or construct the model with
`validate_inputs=True` to check these values and rebind automatically for
compatible changes. Build a new predictor if you change whether charge or spin
is supplied. For a merged checkpoint, every system must match the checkpoint's
stored composition and conditioning. See [UMA model families](model_families.md#uma).

## State ownership and updates

A live execution observes compatible in-place parameter and buffer updates. It
retains the canonical model's tensor identities and module modes. Reprepare
after replacing registered tensors or changing structure, modes, shape, layout,
device, dtype or trainability. Incompatible state raises an error; input variants
do not refresh it.

A specialized execution owns an independent snapshot with frozen parameters.
Later source updates do not change it. Preparation preserves layer modes and
declared input derivatives; freezing parameters does not disable gradients with
respect to geometry. The snapshot cannot train the canonical parameters.

Creating this snapshot requires the model's `export_construction` and
`from_construction` methods. Registration is a separate checkpoint concern; it
does not replace those reconstruction methods. A runtime-only extension can use
live execution without registering a checkpoint type.

State ownership does not establish an arbitrary fixed-input requirement. A
representation can impose further restrictions, such as UMA's merged
composition and conditioning. Preserve those restrictions when reusing the
execution. Fixed composition and fixed atomic-number order are different
requirements; do not infer either merely from snapshot ownership. The live UMA
execution above can be called as `live(inputs)` without fixing input values. Neither state
choice freezes positions or neighbor lists, or creates a CUDA Graph.

Avoid concurrent source mutation during preparation. Preparation rejects a
source that changes while its snapshot is copied. Live and specialized
executions can coexist without replacing canonical state temporarily.

| Change after creating a callable | Plain-model predictor | Training runner or compiled calculation | Live prepared execution |
| --- | --- | --- | --- |
| Compatible in-place value update | Observed | Observed | Observed |
| Compatible parameter/buffer replacement | Rebuilds its compiled state | Recreate | Reprepare |
| Mode, structure, device, dtype, shape, layout or trainability change | Recreate | Recreate | Reprepare |

Compatible replacement preserves names, parameter/buffer roles and metadata.
Prepared executions keep their own state policy when passed to a runner.

## Prediction and parameter freezing

`make_predictor(..., freeze_parameters=True)` freezes a plain model's parameters
before execution setup. This changes their `requires_grad` flags in place. It
does not copy the model or change module modes. Set evaluation mode yourself
when deterministic inference requires it.

If freezing or execution setup fails, construction restores each parameter's
original flag. Successful construction leaves the model frozen. A later
training runner does not restore an earlier trainability mask; use the opt-out
below when sharing a model with training code.

Pass `freeze_parameters=False` to preserve existing flags. A training runner
also preserves flags and modes. Choose the training runner when a loss needs
parameter gradients; predictors detach their returned tensors.

A predictor never changes guarded flags on an already prepared execution.
Its default requires an execution whose parameters are already frozen. For a
live execution with trainable parameters, opt out of freezing, or freeze the
model and prepare it again before building the predictor.

Energy-derived forces and stress need autograd. Prediction enables the needed
geometry gradients inside an outer `torch.no_grad()` context. Use that context
when desired. `torch.inference_mode()` cannot support requests that need those
energy derivatives; direct-output requests do not acquire that restriction.

## Validate a requested execution

Use the public validator when adapting Models to another calculation:

```python
validate_execution(model, request, execution=live, training=False)
```

It checks the exact model association, state, outputs and derivative support.
Pass `require_direct_callable=True` before invoking a prepared execution
directly. Use `make_predictor` to bind and run an optimized preparation that
requires binding. `training=True` requests parameter-gradient capabilities
independently of module mode and `create_graph`. It does not change modes,
freeze parameters, rebuild state or expose internal builders.

Standalone Toolkit family wrappers accept the canonical model or its live
execution. The tensor-only `CombinedCalculation` also accepts a directly
callable specialized execution for inference. See the
[optimized AIMNet2 example](../examples/toolkit_wrappers/README.md#aimnet2-with-differentiable-coulomb-and-fixed-d3)
and
[compiled calculations](compiled_calculations.md#keep-capture-and-replay-contexts-distinct)
for the gradient contexts used during capture and inference replay.

## Read the execution report

The supported callable interface is `(inputs, *, halo=None)`, read-only `spec`,
and a report with `state`, `derivatives` and `transforms`. Concrete callable and
report classes, operation builders and detailed selection records are private.
Preparation describes the selected implementation. The execution can choose
fallback kernels for a particular input shape.

Preparation cannot make an unavailable device, backend or derivative route
supported. Shared runners validate their requests. For a caller-owned compiled
calculation, custom autograd and later backward operations remain the caller's
responsibility; see [compiled calculations](compiled_calculations.md).
