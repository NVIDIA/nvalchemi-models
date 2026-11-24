# Train model parameters

Use `make_training_runner` when a loss depends on energy, forces or stress.
The runner retains the graph needed to differentiate those outputs with respect
to model parameters. The optimizer operates on the original model.

Three choices are independent:

| Choice | Effect |
| --- | --- |
| `model.train()` or `model.eval()` | Controls layer behavior such as dropout |
| A parameter's `requires_grad` | Controls whether that parameter is trainable |
| A training runner or `create_graph=True` | Retains derivative graphs for the loss |

A training runner preserves the model's mode and parameter trainability. Loading
a checkpoint preserves its trainability mask and sets evaluation mode. Choose
the mode and trainable parameters before constructing the training runner.

`make_predictor` freezes a plain model's parameters in place by default. It still
enables the geometry gradients needed for forces and stress; frozen weights can
avoid unnecessary parameter-gradient work during inference. It does not copy
the model or change layer modes. If construction fails, it restores every
parameter's original `requires_grad` flag.

When sharing a model between prediction and training, preserve its configured
trainability when creating the predictor:

```python
predictor = make_predictor(model, batch, request, freeze_parameters=False)
trainer = make_training_runner(model, batch, request)
```

If a successful default predictor has already frozen the model, explicitly
restore the intended trainable parameters before creating the training runner.
The runner cannot reconstruct an earlier selective fine-tuning mask. Unfreezing
parameters also requires rebuilding any predictor that guarded their old flags.

A fully frozen model is valid when the loss differentiates through supported
caller-owned inputs, such as differentiable conditioning declared by an
extension. A training runner therefore does not require trainable parameters or
unfreeze them automatically. Training model weights does require explicitly
enabling the intended parameters.

## Take one optimizer step

This standalone example needs the [CUDA environment](installation.md), a GPU,
and a native MACE-MPA-0 checkpoint at `mace.safetensors` with trainable parameters
and support for hydrogen and oxygen. It uses synthetic zero targets to show an
update. Replace them with reference data for real training.

```python
import torch

from nvalchemi_models.models.mace import MACEModel
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_training_runner

device = torch.device("cuda")
model = MACEModel.from_checkpoint("mace.safetensors", device=device).train()
batch = {
    "atomic_numbers": torch.tensor([1, 8, 1, 8], dtype=torch.int32, device=device),
    "batch_idx": torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device),
    "batch_ptr": torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
    "positions": torch.tensor(
        [[0.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 0.0], [1.0, 0.2, 0.0]],
        dtype=torch.float32, device=device,
    ),
    "edge_index": torch.tensor(
        [[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.int32, device=device
    ),
}
runner = make_training_runner(model, batch, PotentialRequest(("energy", "forces")))
optimizer = torch.optim.AdamW(
    (parameter for parameter in model.parameters() if parameter.requires_grad),
    lr=1e-4,
)
reference_energy = torch.zeros((2, 1), dtype=torch.float64, device=device)
reference_forces = torch.zeros((4, 3), dtype=torch.float32, device=device)
optimizer.zero_grad(set_to_none=True)
outputs = runner(batch)
if outputs["energy"].shape != reference_energy.shape:
    raise ValueError("energy predictions and labels must both have shape [B,1]")
if outputs["forces"].shape != reference_forces.shape:
    raise ValueError("force predictions and labels must both have shape [N,3]")
energy_loss = (outputs["energy"] - reference_energy).square().mean()
force_loss = (outputs["forces"] - reference_forces).square().mean()
loss = energy_loss + force_loss
loss.backward()
optimizer.step()
model.save_checkpoint("mace-finetuned.safetensors")
```

The initial `batch` initializes input preparation and the runner's execution
setup. It fixes whether geometry comes from positions or independently supplied
edge vectors. Later batches must keep that representation; supported size and
optional-input changes may reuse or select another [compiled input variant](compiled_calculations.md).
See [Units and conventions](runtime_contract.md) for geometry and dtype requirements.
This input choice is separate from [live or specialized model state](prepared_execution.md).

Energy and force losses have different units. Choose their weights and
normalization for your dataset; the example's sum is only illustrative.
A stress loss additionally needs cell geometry and the model's supported stress
route. Force and stress losses require mixed parameter/geometry derivatives;
that support does not imply arbitrary Hessian support.

If a dataset stores energy labels as `[B]`, add the final axis once in its ingestion adapter. Check the original rank and system count there; do not rely on broadcasting or infer a reshape from the number of elements. Keep the training step's labels `[B,1]`.

```python
def adapt_energy_labels(labels, num_systems):
    if labels.ndim != 1 or labels.shape[0] != num_systems:
        raise ValueError("dataset energy labels must have shape [B]")
    return labels[:, None]
```

## Keep the calculation differentiable

`training=True` in `validate_execution` expresses parameter-gradient requirements independently of layer mode. Use the public validator when assembling a custom execution route; ordinary training runners perform their own checks.

The training runner captures geometry, the model and requested first derivatives
with graph retention. Do not use it inside `torch.inference_mode()`. Its capability
checks reject unsupported requests before numerical execution where possible.

Coordinates that do not affect the energy receive zero derivatives, including
isolated atoms in a neighbor-only energy. When graph retention is requested,
these zeros remain usable in a backward pass.
A zero force alone does not establish that the intended coordinate graph was
connected correctly.

Supplied distances are rejected for energy-derived force or stress training.
Compute distances from the prepared geometry inside a
[caller-owned calculation](compiled_calculations.md) when that graph must be
captured. The default detached predictor has a separate supplied-distance
contract described in [runtime conventions](runtime_contract.md#supplied-distances).

## Rebuild after structural changes

Optimizer updates and in-place buffer updates remain visible to the runner.
Recreate it after replacing parameter or buffer objects, moving devices,
changing tensor metadata or trainability, or changing module modes. This includes
switching from evaluation to training after the runner was built.

Specialized [prepared execution](prepared_execution.md) owns frozen snapshot
parameters and cannot train the original model. UMA's merged MoLE model is also
frozen; use its unmerged representation for parameter training.
