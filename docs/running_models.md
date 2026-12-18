# Run a model

The ordinary workflow is load a native checkpoint, make a predictor, then call
it with a batch. No separate preparation object or support report is required.
Use a predictor when you need detached energy, force or stress values. Supply
atomic numbers, system membership and a neighbor list that meets the model's
cutoff. Models does not construct neighbors or convert input units. Declared dtype/shape conversion is a separate opt-in setting; the examples below use native representations.

This complete example requires the [CUDA environment](installation.md), a usable
GPU and a native MACE-MPA-0 checkpoint saved as `mace.safetensors` in the working
directory. Obtain it through [conversion](converting_models.md). The example
uses hydrogen and oxygen, both of which must be supported by the checkpoint.

```python
import torch

from nvalchemi_models import load_model
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor

device = torch.device("cuda")
model = load_model("mace.safetensors", device=device).eval()
batch = {
    "atomic_numbers": torch.tensor([1, 8], dtype=torch.int32, device=device),
    "batch_idx": torch.tensor([0, 0], dtype=torch.int32, device=device),
    "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device=device),
    "positions": torch.tensor([[0.0, 0.0, 0.0], [0.9, 0.1, 0.0]], device=device),
    "edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device),
}
request = PotentialRequest(("energy", "forces"))
predict = make_predictor(model, batch, request)
with torch.no_grad():
    result = predict(batch)
assert result["energy"].shape == (1, 1)
assert result["forces"].shape == (2, 3)
assert not result["forces"].requires_grad
```

The initial `batch` initializes input preparation and the runner's execution
setup. It fixes whether geometry comes from positions or independently supplied
edge vectors. Later batches must keep that representation; supported size and
optional-input changes may reuse or select another [compiled input variant](compiled_calculations.md).
See [Units and conventions](runtime_contract.md) for geometry and dtype requirements.
The factory reuses its setup across calls. This input choice is separate from
[live or specialized model state](prepared_execution.md), an advanced option
for explicit ownership or sharing. Reports are optional diagnostics.

The factory uses canonical execution for a plain model. To use an optimized
route, pass the result of `prepare_execution(model.eval(), mode="optimized")`
to `make_predictor`. See [prepared execution](prepared_execution.md) for state
ownership and route requirements.

`edge_index` has shape `[2,E]`: row 0 is the sender and row 1 is the receiver.
The two columns above include both directed edges. Positions are in Å, energy
is in eV, and forces are in eV/Å. The request determines which keys are returned.
Pass a tuple even for one output: `PotentialRequest(("energy",))`. A bare string
raises `TypeError`.

## Check the checkpoint's inputs

The checkpoint supplies the element set, cutoff and weights. Check `model.spec`
and the [family guide](model_families.md) before adapting this batch to another
model. The root `load_model` function identifies the registered model type from a native
checkpoint; it does not adapt COO inputs to a matrix layout or supply missing
conditioning. An upstream `.pt` file first needs [conversion](converting_models.md).

Loading returns an evaluation-mode model with saved parameter trainability.
For prediction, evaluation mode avoids training-time stochastic layers. Successful predictor construction freezes a plain model's parameters in place by default, without changing layer modes or copying the model. Failed construction restores the original parameter flags. Use `freeze_parameters=False` to preserve trainability when sharing a model with training code. A later training runner does not unfreeze the model; see [switching between prediction and training](training.md). Outputs are detached in either case.

## Batch structures and request stress

Group atoms by system. Supply `batch_idx [N]` and an authoritative
`batch_ptr [B+1]`, where adjacent pointer entries delimit each system's atoms.
COO sources in row 0 must be nondecreasing; destinations within each source group may have arbitrary order. Endpoints must belong to the same system. The runner does not sort atoms, edges or aligned shift fields.

For a periodic calculation, also supply `cell [B,3,3]` with row lattice vectors,
`pbc [B,3]`, and integer `edge_shifts [E,3]`. Each shift belongs to the corresponding
edge. Derived stress requires a cell even when all PBC flags are false.

The following is a continuation of the complete example. It adds a cell to the
same two-atom system; all image shifts are zero, and the large cell puts periodic
images outside the model cutoff.

```python
periodic_batch = {
    **batch,
    "cell": 20.0 * torch.eye(3, device=device).unsqueeze(0),
    "pbc": torch.ones((1, 3), dtype=torch.bool, device=device),
    "edge_shifts": torch.zeros((2, 3), dtype=torch.int32, device=device),
}
predict_efs = make_predictor(
    model, periodic_batch, PotentialRequest(("energy", "forces", "stress"))
)
result = predict_efs(periodic_batch)
assert result["stress"].shape == (1, 3, 3)
```

Stress is tensile-positive and measured in eV/Å³. An all-false PBC row masks the
reported stress to zero. If any axis is periodic, the complete tensor is kept.
See [runtime conventions](runtime_contract.md) for volume requirements,
independent edge vectors and matrix inputs.

## Run AIMNet2 with matrix neighbors

Run this example from the directory where you
[converted the checkpoints](converting_models.md#convert-aimnet2-and-aimnet2-nse).
For AIMNet2-NSE, replace the checkpoint path below with
`checkpoints/aimnet2-nse-wB97M-member-0.safetensors`. The batch supplies
float32 `[B]` charge and, for NSE, float32 `[B]` spin, so both variants work
with `auto_convert_inputs=False`.

The native energy includes a short-range Coulomb subtraction. For these
checkpoints, add the full Coulomb energy from the predicted charges and the
checkpoint's D3(BJ) dispersion to obtain the complete energy. See the
[Toolkit composition example](../examples/toolkit_wrappers/README.md#aimnet2-with-differentiable-coulomb-and-fixed-d3).

```python
import torch

from nvalchemi_models.models.aimnet2 import AIMNet2Model
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.runners import make_predictor

model = AIMNet2Model.from_checkpoint(
    "checkpoints/aimnet2-wB97M-member-0.safetensors", device="cuda"
).eval()
device = model.device
batch = {
    "atomic_numbers": torch.tensor([1, 1], dtype=torch.int32, device=device),
    "positions": torch.tensor(
        [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], dtype=torch.float32, device=device
    ),
    "batch_idx": torch.zeros(2, dtype=torch.int32, device=device),
    "batch_ptr": torch.tensor([0, 2], dtype=torch.int32, device=device),
    "neighbor_matrix": torch.tensor([[1, -1], [0, -1]], dtype=torch.int32, device=device),
    "num_neighbors": torch.tensor([1, 1], dtype=torch.int32, device=device),
    "charge": torch.zeros(1, dtype=torch.float32, device=device),
}
if model.config.variant == "aimnet2-nse":
    batch["spin"] = torch.zeros(1, dtype=torch.float32, device=device)
request = PotentialRequest(("energy", "forces"))
predict = make_predictor(model, batch, request, auto_convert_inputs=False)
outputs = predict(batch)
assert outputs["energy"].shape == (1, 1)
assert outputs["forces"].shape == (2, 3)
```

Each row lists neighbors of its central atom. Its first `num_neighbors[i]` entries are valid; padding follows. Order inside the valid prefix is unrestricted. The runner constructs matrix vectors from the positions. AIMNet2 charge can be fractional; it is not an integer category. Public NSE spin is also a floating conditioning value, not UMA's integer spin contract.

For periodic geometry, add aligned matrix shifts and cell data. This continues the preceding example with zero image shifts in a large periodic cell:

```python
periodic_batch = {
    **batch,
    "cell": 20.0 * torch.eye(3, device=device).unsqueeze(0),
    "pbc": torch.ones((1, 3), dtype=torch.bool, device=device),
    "neighbor_matrix_shifts": torch.zeros((2, 2, 3), dtype=torch.int32, device=device),
}
periodic_predict = make_predictor(
    model, periodic_batch, PotentialRequest(("energy", "forces", "stress")),
    auto_convert_inputs=False,
)
periodic_outputs = periodic_predict(periodic_batch)
assert periodic_outputs["stress"].shape == (1, 3, 3)
```

A declared `[B,1]` conditioning alternative is accepted only with automatic conversion enabled. Conversion does not move devices or fill model defaults. Read each model's declarations before enabling it for another input field.

On a supported CUDA device and checkpoint, reuse the periodic matrix batch for
[optimized inference](model_families.md#optimized-inference).

```python
from nvalchemi_models.execution import prepare_execution

optimized = prepare_execution(model.eval(), mode="optimized")
predict_optimized = make_predictor(
    optimized, periodic_batch, PotentialRequest(("energy", "forces", "stress")),
    compile_derivatives=True,
)
with torch.no_grad():
    optimized_outputs = predict_optimized(periodic_batch)
```

## Reuse the predictor

The predictor compiles the model forward and forms requested derivatives outside
that compiled call by default. `compile_derivatives=True` captures the forward
and first derivatives together. Compilation failures propagate; the runner does
not silently switch to eager execution.

Compatible changes in atom, edge and system counts can reuse a predictor.
Optional-input presence and special empty or singleton shapes may select another
compiled variant. Family restrictions still apply: UMA, for example, requires
at least one atom per system.

In-place value updates remain visible on live execution. Rebuild after replacing state objects, changing device, tensor metadata or trainability, or changing module modes. Prepared execution also checks its exact model association and freshness. See [prepared execution](prepared_execution.md) for live and specialized ownership.

Use [a training runner](training.md) when a loss needs parameter gradients.
A predictor detaches its results. `torch.no_grad()` is supported around prediction,
but `torch.inference_mode()` is unsupported when the request needs autograd.
