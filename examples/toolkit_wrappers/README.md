# Use Models with nvalchemi Toolkit

These repository examples adapt native Models to Toolkit's `nn.Module` and
`BaseModelMixin` interface. They target Toolkit revision
`58a6ecae2f6e624a7b01489bd98e96347fa7787c`. Install that Toolkit revision and the
[Models CUDA environment](../../docs/installation.md), then run from this
checkout with Ops `0.5.0` and Models’ locked Torch/cuEquivariance dependencies. The Models wheel does not install these examples or depend on Toolkit.

| Native family | Import from `examples.toolkit_wrappers` | Neighbor layout |
| --- | --- | --- |
| MACE | `MACEWrapper` | COO |
| UMA | `UMAWrapper` | COO |
| SevenNet | `SevenNetWrapper` | COO |
| AIMNet2, including NSE | `AIMNet2Wrapper` | Matrix |

The wrapper registers the supplied model as a child. Its parameters remain the
same objects used by the native model and optimizer. It calls the connected model
and output resolver, not a detached predictor.

## Run a standalone MACE wrapper

This complete example needs a native MACE-MPA-0 checkpoint at `mace.safetensors`
with hydrogen and oxygen support. It provides the full directed neighbor list
for one water geometry explicitly. An application normally obtains neighbors
from Toolkit using `wrapper.model_config.neighbor_config`.

```python
import torch
from nvalchemi.data import AtomicData

from examples.toolkit_wrappers import MACEWrapper
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.models.mace import MACEModel

device = torch.device("cuda")
native = MACEModel.from_checkpoint("mace.safetensors", device=device).eval()
execution = prepare_execution(native, state="live")
wrapper = MACEWrapper(
    native, execution=execution, active_outputs=("energy", "forces"), create_graph=True
)
data = AtomicData(
    atomic_numbers=torch.tensor([8, 1, 1], dtype=torch.int64, device=device),
    positions=torch.tensor(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], device=device
    ),
    cell=20.0 * torch.eye(3, device=device).unsqueeze(0),
    pbc=torch.zeros((1, 3), dtype=torch.bool, device=device),
    neighbor_list=torch.tensor(
        [[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]],
        dtype=torch.int64, device=device,
    ),
    neighbor_list_shifts=torch.zeros((6, 3), dtype=torch.int32, device=device),
)
outputs = wrapper(data)
assert outputs["energy"].shape == (1, 1)
assert outputs["forces"].shape == (3, 3)
```

`create_graph=True` permits a force or stress loss on supported routes. It does
not enable training mode or unfreeze parameters. A standalone family wrapper
accepts a live execution of the same native model. Use
`prepare_execution(native, state="live")` explicitly. Set `training=True` on a
standalone wrapper to retain the parameter-derivative graph even for energy-only
training.

## Supply geometry and conditioning

Toolkit owns neighbor construction. These wrappers do not rebuild neighbors or
insert a padding atom. COO `neighbor_list [E,2]` columns are sender and receiver.
COO sources must be nondecreasing, with every edge field aligned. The wrapper
adapts the layout once to Models `edge_index [2,E]`. Matrix rows are centers,
entries are neighbors, and the first `num_neighbors` entries must be valid.

With a cell, supply integer lattice offsets. Without a cell, supply floating
Cartesian image shifts. Image shifts are translations, not complete edge
vectors. If both lattice and Cartesian shifts accompany a cell, lattice offsets
take precedence; enabled value diagnostics check their consistency. A cell or PBC
field is not invented when absent. Single-system fields acquire a leading system
axis where required.

AIMNet2 needs total charge, and NSE also needs public spin. UMA omission uses
live defaults, while explicit zero stays zero; public spin is `2S`. Bind a UMA
task once with `UMAWrapper(native, task_name="omol")`, or leave `task_name=None`
and supply a batch `task_index`. A bound wrapper needs no task metadata on
structures; a supplied selector must agree. Each batch uses one common task.
Unknown names fail during construction. Dataset names do not select tasks.
SevenNet requires batch task selection whenever `config.task_names` is nonempty,
even with one name. With empty `task_names`, it uses its implicit task and rejects
a selector.

Integer inputs are checked before narrowing when their dtype can exceed int32.
Task-selector admission is checked eagerly. UMA owns scientific charge/spin
domain checks, which follow `native.validate_inputs`. With those diagnostics
disabled, callers must satisfy the native domains; the adapter does not guarantee
a helpful range error. Declared integer conversion still rejects fractional,
nonfinite or unrepresentable values. Native device and derivative limits apply.

## Let a Toolkit pipeline differentiate

In an energy-only pipeline step, the wrapper returns connected energy and lets
Toolkit own strain and differentiation. Standalone force/stress calls instead
use Models geometry and resolution. The wrapper advertises no direct derivative
keys, allowing Toolkit to suppress standalone derivatives in the pipeline.

Standalone energy-derived forces and stress, and calls with explicit
`training=True`, enable gradients around input adaptation, geometry, execution
and resolution, even inside `torch.no_grad()`. They reject
`torch.inference_mode()` before adapting inputs. This includes energy-only
training. Other energy-only and direct-output calls preserve the caller's
gradient context. `create_graph=True` retains derivative graphs; it does not
express energy-only training intent.

A training pipeline requires gradients enabled around the complete pipeline,
since individual wrappers do not own its other operations.

This is a continuation of the MACE example above. Every system needs a valid,
positive-volume cell for pipeline stress at the targeted Toolkit revision,
including systems whose final reported stress is masked.

```python
from nvalchemi.models.pipeline import PipelineGroup, PipelineModelWrapper
from nvalchemi_models.potentials import PotentialRequest
from examples.toolkit_wrappers import make_toolkit_pipeline_runner

pipeline = PipelineModelWrapper(
    groups=[PipelineGroup(steps=[wrapper], use_autograd=True)]
)
pipeline.model_config.active_outputs = {"energy", "forces", "stress"}
run_pipeline = make_toolkit_pipeline_runner(
    pipeline, PotentialRequest(("energy", "forces", "stress"))
)
result = run_pipeline(data)
```

The runner applies the PBC mask once to the completed result. Do not mask component energies
or partial stress tensors. Any periodic axis retains the whole stress tensor.
Unlike Models' standalone masked route, this Toolkit pipeline divides directly
by volume; post-masking cannot repair division by zero.

The targeted pipeline creates fresh coordinate leaves even for energy-only
groups. It does not promise gradients back to a caller's earlier nonleaf
coordinates. A standalone wrapper preserves that incoming graph.

### Bind a UMA task for a pipeline

This continuation reuses the water `data` and `device` from the MACE example and
loads a native UMA checkpoint at `uma.safetensors` with the public `omol` task.
The maintained [UMA conversion](../../docs/converting_models.md#convert-a-local-uma-checkpoint)
retains that task. Bind it on the wrapper so structures need no task selector:

```python
from nvalchemi.data import Batch
from examples.toolkit_wrappers import UMAWrapper
from nvalchemi_models.models.uma import UMAModel

uma = UMAModel.from_checkpoint("uma.safetensors", device=device).eval()
uma_wrapper = UMAWrapper(uma, task_name="omol", active_outputs=("energy",))
uma_pipeline = PipelineModelWrapper(
    groups=[PipelineGroup(steps=[uma_wrapper], use_autograd=True)]
)
uma_pipeline.model_config.active_outputs = {"energy", "forces"}
uma_data = data.model_copy(update={
    "charge": torch.tensor([[0.0]], device=device),
    "spin": torch.tensor([[0.0]], device=device),
})
uma_batch = Batch.from_data_list([uma_data])
uma_result = make_toolkit_pipeline_runner(
    uma_pipeline, PotentialRequest(("energy", "forces"))
)(uma_batch)
```

For an unbound wrapper (`task_name=None`), preserve per-system selectors with
`Batch.from_data_list(structures, field_levels={"task_index": "system"})`. They
must all select the same task. At the targeted Toolkit revision, automatic
`AtomicData` conversion in a pipeline can drop extra fields. If requesting stress,
use the checked pipeline runner to apply the completed-result mask described above.

## Output and integration limits

`model_config.active_outputs` is read on every call, including pipeline overrides.
The result is a plain dictionary containing exactly those names. Shapes and units
are Models' conventions: energy `[B,1]` in eV, atomic energies `[N]` in eV,
forces `[N,3]` in eV/Å and stress `[B,3,3]` in eV/Å³. Selected charge outputs are
retained even where Toolkit's output type annotation is narrower.

Default energy-derived Models recipes can enter Toolkit autograd groups.
Direct forces/stress, alternate energy sources, and additive derivative contributions
use `CombinedCalculation` and `ToolkitCombinedWrapper` in a direct group. The
complete adapter rejects pipeline overrides that change its final request.

For ordinary pipelines, `make_toolkit_pipeline_runner(pipeline, request,
training=True)` validates final requirements at setup and before dispatch, even
when child steps request only energy. Its final request must equal the pipeline's
active outputs. Configure them before making the runner; changed requirements
require rebuilding it. The runner does not change configuration or modes.

Toolkit retains final graphs only when `pipeline.training` is true and global
gradients are enabled. The runner requires both for `training=True`. Evaluation
mode native layers can remain inside a training pipeline. Configure all modes
before preparing live executions; later recursive `.train()` or `.eval()` calls
require repreparation. Evaluation pipelines return detached results. Use
standalone `CombinedCalculation` when graph retention must be independent of
Toolkit pipeline mode.

These Toolkit wrappers do not yet support distributed numerical execution.
A non-`None` halo is rejected for current families. `distribution_spec()` returns
`None`, `distributed_setup()` raises `NotImplementedError`, and
`distributed_teardown()` is safe to call more than once. Embeddings are not
exposed. The examples do not promise universal backend or compiler compatibility.

## Compile a complete model and D3 calculation

`CombinedCalculation` registers the native model and every physics module,
prepares geometry once, assembles energies, and resolves the final request once.
It enables gradients for energy-derived outputs and training, which require
autograd and reject `torch.inference_mode()`. Fixed D3 derivatives are added
to model-dependent derivatives once.

Continue the water example above. The damping values in this MACE example are
illustrative. Toolkit downloads the D3 reference data by default. To use a
local file, pass `param_file` and `auto_download=False` to `DFTD3ModelWrapper`.

```python
from nvalchemi.models.dftd3 import DFTD3ModelWrapper
from nvalchemi_models.compilation import compile_calculation
from examples.toolkit_wrappers import (
    CombinedCalculation, D3Contribution, ToolkitCombinedWrapper,
    prepare_physics_inputs,
)

d3 = DFTD3ModelWrapper(a1=0.4, a2=4.5, s8=1.0, cutoff=15.0).to(device)
request = PotentialRequest(("energy", "forces", "stress"))
calculation = CombinedCalculation(
    native, request, execution=execution, terms=(D3Contribution(d3),), training=True
)
batch = {
    "atomic_numbers": data.atomic_numbers.to(torch.int32),
    "positions": data.positions,
    "batch_idx": torch.zeros(3, dtype=torch.int32, device=device),
    "batch_ptr": torch.tensor([0, 3], dtype=torch.int32, device=device),
    "edge_index": data.neighbor_list.T.to(torch.int32),
    "edge_shifts": data.neighbor_list_shifts,
    "cell": data.cell,
    "pbc": data.pbc,
}
batch = prepare_physics_inputs(batch)
compiled = compile_calculation(calculation, batch, fullgraph=True)
outputs = compiled(batch)

# Illustrative reference tensor shapes; replace values with dataset labels.
targets = {
    "energy": torch.zeros((1, 1), dtype=outputs["energy"].dtype, device=device),
    "forces": torch.zeros((3, 3), device=device),
    "stress": torch.zeros((1, 3, 3), device=device),
}
optimizer = torch.optim.Adam(calculation.parameters(), lr=1e-4)
optimizer.zero_grad(set_to_none=True)
for name in request.outputs:
    if outputs[name].shape != targets[name].shape:
        raise ValueError(f"{name} prediction and target shapes must match")
loss = sum(torch.nn.functional.mse_loss(outputs[name], targets[name]) for name in request.outputs)
loss.backward()
optimizer.step()
```

`prepare_physics_inputs` runs outside compilation. Its full directed matrix and
aligned integer shifts must cover the physics cutoff. Supply separate
`physics_neighbor_matrix` and `physics_neighbor_matrix_shifts` when native
neighbors have a shorter cutoff; the helper does not discover missing neighbors.
The complete Toolkit adapter retains the full source for physics and filters
the native neighbor relation to its declared cutoff before tensor execution.
For the nonperiodic water above, the explicit all-pair list covers D3. Matrix
models use their counted valid prefixes; COO adaptation preserves shift alignment.

For eager Toolkit execution of the same complete calculation, register it once
as a direct step:

```python
complete_wrapper = ToolkitCombinedWrapper(calculation)
complete_pipeline = PipelineModelWrapper(
    groups=[PipelineGroup(steps=[complete_wrapper], use_autograd=False)]
)
complete_runner = make_toolkit_pipeline_runner(complete_pipeline, request, training=True)
complete_outputs = complete_runner(data)
```

Put every energy term inside the complete calculation. Adding another
energy-producing pipeline step or placing the complete adapter in an autograd
group is rejected. The direct adapter already reports resolved derivatives and
masked stress.

## AIMNet2 with differentiable Coulomb and fixed D3

AIMNet2's native energy already subtracts short-range Coulomb energy. This
periodic example adds the full Coulomb energy once with `EwaldContribution`,
which differentiates through the predicted charges for forces and stress.
`D3Contribution` adds the D3(BJ) energy and its derivatives separately.

Use a [converted wB97M member 0 checkpoint](../../docs/converting_models.md#convert-aimnet2-and-aimnet2-nse).
The AIMNet2 and AIMNet2-NSE checkpoints in that guide share the wB97M D3(BJ)
parameters used below. For NSE, change the path to
`checkpoints/aimnet2-nse-wB97M-member-0.safetensors`.

Use different D3(BJ) settings for a separately converted B97-3c checkpoint,
such as AIMNet2-B97-3c or AIMNet2-2025. Set `a1=0.37`, `a2=4.10`,
`s8=1.50`, and `s6=1.0`. These checkpoints are available
[upstream](https://github.com/isayevlab/aimnetcentral/blob/v0.2.0/aimnet/calculators/model_registry.yaml).
Toolkit expects `a2` in bohr and the interaction cutoff in ångströms.

```python
import torch
from nvalchemi.models.dftd3 import DFTD3ModelWrapper
from nvalchemiops.torch.interactions.electrostatics.k_vectors import generate_ewald_miller_indices
from nvalchemiops.torch.interactions.electrostatics.parameters import estimate_ewald_parameters

from examples.toolkit_wrappers import (
    CombinedCalculation,
    D3Contribution,
    EwaldContribution,
    prepare_physics_inputs,
)
from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.models.aimnet2 import AIMNet2Model
from nvalchemi_models.potentials import PotentialRequest

device = torch.device("cuda")
aim = AIMNet2Model.from_checkpoint(
    "checkpoints/aimnet2-wB97M-member-0.safetensors", device=device
).eval()
aimnet2_d3 = DFTD3ModelWrapper(
    a1=0.566, a2=3.128, s8=0.3908, s6=1.0, cutoff=15.0
).to(device)
request = PotentialRequest(("energy", "forces", "stress"))
aim_batch = {
    "atomic_numbers": torch.tensor([8, 1, 1], dtype=torch.int32, device=device),
    "positions": torch.tensor(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], device=device
    ),
    "batch_idx": torch.zeros(3, dtype=torch.int32, device=device),
    "batch_ptr": torch.tensor([0, 3], dtype=torch.int32, device=device),
    "neighbor_matrix": torch.tensor([[1, 2], [0, 2], [0, 1]], dtype=torch.int32, device=device),
    "num_neighbors": torch.full((3,), 2, dtype=torch.int32, device=device),
    "neighbor_matrix_shifts": torch.zeros((3, 2, 3), dtype=torch.int32, device=device),
    "charge": torch.zeros(1, device=device),
    "cell": 20.0 * torch.eye(3, device=device).unsqueeze(0),
    "pbc": torch.ones((1, 3), dtype=torch.bool, device=device),
}
if "spin" in aim.spec.required_inputs:
    aim_batch["spin"] = torch.zeros(1, device=device)
params = estimate_ewald_parameters(aim_batch["positions"], aim_batch["cell"])
miller = generate_ewald_miller_indices(aim_batch["cell"], params.reciprocal_space_cutoff)
coulomb = EwaldContribution(
    params.alpha, miller, cutoff=15.0, max_atoms_per_system=3
)
aim_calculation = CombinedCalculation(
    aim, request, terms=(coulomb, D3Contribution(aimnet2_d3)), training=True
)
aim_batch = prepare_physics_inputs(aim_batch)
aim_compiled = compile_calculation(aim_calculation, aim_batch, fullgraph=True)
aim_outputs = aim_compiled(aim_batch)
```

To opt into optimized inference, pass a directly callable specialized execution
and the same native model to `CombinedCalculation` with `training=False`.
Training uses live model state. Capture enables gradients for forces and stress.
Replay under `torch.no_grad()` evaluates those captured first derivatives.

```python
aimnet2 = CombinedCalculation(
    aim,
    request,
    execution=prepare_execution(aim, mode="optimized"),
    terms=(coulomb, D3Contribution(aimnet2_d3)),
    training=False,
).eval()
aimnet2_compiled = compile_calculation(aimnet2, aim_batch, fullgraph=True)
with torch.no_grad():
    aimnet2_outputs = aimnet2_compiled(aim_batch)
```

The calculation derives reciprocal vectors from the current cell so stress
includes the cell response. When reusing the calculation, keep the cell within
the range covered by the chosen Miller indices and each system within
`max_atoms_per_system`. Rebuild the setup if either bound changes.

For local optimized Ewald and D3 qualification, follow the
[release guide](../../docs/release_operations.md#qualify-composition-with-toolkit-physics).
