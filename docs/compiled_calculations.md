# Compile a complete calculation

Use `compile_calculation` when your calculation includes a native model and
additional energy terms. Put the numerical work in an ordinary `torch.nn.Module`.
Register every trainable parameter and mutable numerical buffer on that module
or its children. The returned callable reads their current values and owns no
optimizer or separate trainable model.

## Compile MACE with a restraint

This standalone example requires a GPU and a native MACE-MPA-0 checkpoint at
`mace.safetensors` with trainable parameters and support for hydrogen and oxygen.
It compiles two-system geometry, MACE, coordinate and cell restraints, and first derivatives together.
The force loss demonstrates graph retention, not a training objective for a
physical dataset.

```python
import torch

from nvalchemi_models.compilation import compile_calculation
from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.mace import MACEModel
from nvalchemi_models.potentials import PotentialRequest


class RestrainedMACE(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.spring_constant = torch.nn.Parameter(
            torch.tensor(0.1, device=next(model.parameters()).device)
        )
        self.cell_coefficient = torch.nn.Parameter(
            torch.tensor(0.001, device=next(model.parameters()).device)
        )
        self.request = PotentialRequest(("energy", "forces", "stress"))

    def forward(self, batch):
        inputs, geometry = coo_geometry(batch, forces=True, stress=True)
        raw = self.model(inputs)
        atom_terms = 0.5 * self.spring_constant * geometry.positions.square().sum(dim=-1)
        num_systems = geometry.batch_ptr.shape[0] - 1
        restraint = atom_terms.new_zeros((num_systems,)).index_add(
            0, geometry.batch_idx, atom_terms
        )[:, None]
        cell_energy = (
            0.5 * self.cell_coefficient * geometry.cell.square().sum(dim=(1, 2))[:, None]
        )
        if raw["energy"].shape != restraint.shape or raw["energy"].shape != cell_energy.shape:
            raise ValueError("each energy term must have shape [B,1]")
        combined = {**raw, "energy": raw["energy"] + restraint + cell_energy}
        return resolve_outputs(
            combined, geometry, self.request, spec=self.model.spec,
            create_graph=True, inputs=inputs,
        )


device = torch.device("cuda")
model = MACEModel.from_checkpoint("mace.safetensors", device=device).eval()
calculation = RestrainedMACE(model)
batch = {
    "atomic_numbers": torch.tensor([1, 8, 1, 8], dtype=torch.int32, device=device),
    "batch_idx": torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device),
    "batch_ptr": torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
    "positions": torch.tensor(
        [[0., 0., 0.], [0.9, 0.1, 0.], [0., 0., 0.], [1., 0.2, 0.]],
        dtype=torch.float32, device=device,
    ),
    "edge_index": torch.tensor(
        [[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.int32, device=device
    ),
    "cell": 20.0 * torch.eye(3, device=device).repeat(2, 1, 1),
    "pbc": torch.ones((2, 3), dtype=torch.bool, device=device),
    "edge_shifts": torch.zeros((4, 3), dtype=torch.int32, device=device),
}
compiled = compile_calculation(calculation, batch, fullgraph=True)
result = compiled(batch)
reference_forces = torch.zeros((4, 3), dtype=torch.float32, device=device)
reference_stress = torch.zeros((2, 3, 3), dtype=torch.float32, device=device)
if result["forces"].shape != reference_forces.shape:
    raise ValueError("force predictions and labels must both have shape [N,3]")
if result["stress"].shape != reference_stress.shape:
    raise ValueError("stress predictions and labels must both have shape [B,3,3]")
force_loss = (result["forces"] - reference_forces).square().mean()
stress_loss = (result["stress"] - reference_stress).square().mean()
(force_loss + stress_loss).backward()
assert calculation.spring_constant.grad is not None
assert calculation.cell_coefficient.grad is not None
assert any(parameter.grad is not None for parameter in model.parameters())
```

The model stays in evaluation mode, but its trainable parameters still receive
gradients. Both restraint coefficients are registered too. The zero reference tensors are explicit synthetic targets, not a physical training dataset. Energy, force and stress losses need application-specific weights because their units differ. For a positive fitted spring
constant, an application can parameterize it through a positive transformation.

Neighbor construction and eager value diagnostics stay outside this calculation.
If distances are needed, compute them from the prepared vectors inside `forward`.
A distance graph built before the call is not captured merely by passing vectors
and distances as independent inputs.

## Keep capture and replay contexts distinct

An eager call to `calculation(batch)` runs the low-level geometry and derivative
helpers. Enable gradients around that complete call, including every energy
term. Those helpers reject disabled gradients and inference mode when derivatives
are requested; enabling gradients only after evaluating energy cannot recover
its graph.

`compile_calculation` enables gradients during Python FX capture, including
capture of later input variants. The resulting graph contains the derivative
formulas. Cached replay evaluates those formulas without rerunning the Python
context checks, so `no_grad()` can still produce nonzero forces and stress.
Inference mode is rejected when a derivative calculation needs capture, even
inside a nested `enable_grad()`. A successful cached replay does not establish
that a new variant can be captured in that context.

Keep gradients enabled for a loss that needs parameter or input gradients.
Already-captured force formulas do not make a training graph available under
`no_grad()` or `inference_mode()`.

## Understand state and variants

In-place optimizer or buffer updates remain visible. Recreate the callable after
replacing parameter or buffer objects, changing device, tensor metadata or
trainability, or changing a module's train/eval mode. Do not hide trainable state
in closures or detached cached views. Forward-time state mutation is unsupported
unless an implemented functional route handles it; rejected tracing preserves
the caller's state.

Inputs must be a tensor mapping. If ingestion uses a Python `num_systems` sizing
field, resolve it into the tensor `batch_ptr` before compilation and remove
`num_systems` from the compiled batch. The example already supplies `batch_ptr`;
it determines the number of systems as `batch_ptr.shape[0] - 1`. Ordinary
supported dimensions are symbolic.
Optional-key presence, empty or singleton cases and trace-relevant metadata such
as `requires_grad` can select separate variants. Whether named inputs refer to
the same tensor also selects a variant. Fresh tensors with the same relationship
can reuse it; independent tensors with equal values are still independent.
Input graphs remain connected. Compiler failures propagate without an eager fallback.

Distinct named inputs sharing storage are rejected, including disjoint views of
one allocation. Inputs sharing storage with registered model state are also
rejected. Repeated references to one input are supported, as is a single view
that shares no storage with another input or registered state. These restrictions
apply before both tracing and replay: object-identity matching alone does not
qualify shared-storage views.

The private trace copy preserves registered tensor layouts and supported aliases.
Replay reads the original live state without cloning parameters on each call.
A sliced parameter therefore retains the reshape or copy its actual layout needs.

## CPython performance

For `torch.compile` workloads, prefer CPython 3.13.13 or newer in the 3.13
series, or CPython 3.14.4 or newer. These releases fix a slowdown in repeated
calls at certain stack depths. See
[CPython issue #142183](https://github.com/python/cpython/issues/142183).

## Match the requested derivative route

The compiler checks every registered native participant, including a child that
a particular forward does not call. A participant that disallows forward,
symbolic tracing or compilation is rejected. A declared fullgraph requirement
cannot be relaxed by setting `fullgraph=False`.

Shared `derive` and `resolve_outputs` calls mark input differentiation for
capability checks. This marker applies to the entire calculation; it is not a
per-term dependency analysis. The compiler does not detect arbitrary custom
`torch.autograd.grad` calls or predict later loss backward and higher derivatives.
The caller must match those operations to the model's declared support. Shared
training runners check the derivative capabilities of their explicit requests.

Prepared execution can also be used when the registered state and retained callable refer to the same evaluated model. Keep live and specialized state ownership distinct. See
[Prepared execution](prepared_execution.md). Compilation does not add device,
precision, distributed or higher-derivative support.

For a custom numerical kernel, see the complete [operator registration example](custom_ops.md), including a force-loss backward check to a trainable parameter.
