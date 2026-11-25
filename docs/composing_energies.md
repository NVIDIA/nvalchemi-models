# Compose energies before differentiation

Evaluate each energy term on the same prepared geometry, reduce it to `[B,1]`, and differentiate the total once. This includes learned energies, external restraints and differentiable physics terms. Shape checks prevent broadcasting from mixing systems.

Geometry preparation and energy-derived outputs require gradient recording.
Keep geometry, every differentiable energy contribution, assembly and resolution
inside one `torch.enable_grad()` scope. The low-level helpers raise under
`torch.no_grad()`, disabled grad mode or `torch.inference_mode()` when derivatives
are requested, even with input diagnostics disabled. Direct-output and
energy-only requests do not impose this requirement.

Enabling gradients only at resolution cannot recover an energy graph discarded
earlier. A contribution deliberately computed without a graph is indistinguishable
from an intentional constant, so callers remain responsible for connecting every
term that should affect forces or stress. Genuine constants still have valid zero
derivatives. Predictors and standalone Toolkit wrappers own the complete
calculation and enable the gradients they need internally.

## Add coordinate and cell terms to two systems

This complete example requires a CUDA environment, a usable GPU and a native MACE-MPA-0 checkpoint at `mace.safetensors` supporting hydrogen and oxygen. The external terms are artificial restraints used to demonstrate batching and strain differentiation. Their coefficients have units eV/Angstrom².

```python
import torch

from nvalchemi_models.derivatives import resolve_outputs
from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.mace import MACEModel
from nvalchemi_models.potentials import PotentialRequest


device = torch.device("cuda")
model = MACEModel.from_checkpoint("mace.safetensors", device=device).eval()
batch = {
    "atomic_numbers": torch.tensor([1, 8, 1, 8], dtype=torch.int32, device=device),
    "batch_idx": torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device),
    "batch_ptr": torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
    "positions": torch.tensor(
        [[0., 0., 0.], [0.9, 0.1, 0.], [0., 0., 0.], [1.0, 0.2, 0.]],
        dtype=torch.float32, device=device,
    ),
    "edge_index": torch.tensor(
        [[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.int32, device=device
    ),
    "cell": 20.0 * torch.eye(3, device=device).repeat(2, 1, 1),
    "pbc": torch.ones((2, 3), dtype=torch.bool, device=device),
    "edge_shifts": torch.zeros((4, 3), dtype=torch.int32, device=device),
}
with torch.enable_grad():
    inputs, geometry = coo_geometry(batch, forces=True, stress=True)
    raw = model(inputs)
    num_systems = geometry.batch_ptr.shape[0] - 1
    spring = torch.tensor(0.1, device=device)
    cell_coefficient = torch.tensor(0.001, device=device)

    # Reduce atom terms separately for each system, preserving the coordinate graph.
    atom_terms = 0.5 * spring * geometry.positions.square().sum(dim=-1)
    coordinate_energy = atom_terms.new_zeros((num_systems,)).index_add(
        0, geometry.batch_idx, atom_terms
    )[:, None]
    # geometry.cell carries the strain used for stress differentiation.
    cell_energy = 0.5 * cell_coefficient * geometry.cell.square().sum(dim=(1, 2))[:, None]
    if raw["energy"].shape != coordinate_energy.shape or raw["energy"].shape != cell_energy.shape:
        raise ValueError("each energy term must have shape [B,1]")
    combined = {**raw, "energy": raw["energy"] + coordinate_energy + cell_energy}
    result = resolve_outputs(
        combined,
        geometry,
        PotentialRequest(("energy", "forces", "stress")),
        spec=model.spec,
        create_graph=False,
        inputs=inputs,
    )
assert result["energy"].shape == (2, 1)
assert result["forces"].shape == (4, 3)
assert result["stress"].shape == (2, 3, 3)
```

Use `geometry.positions` and `geometry.cell` for external terms so they share the model's differentiation targets. Evaluating a term on original tensors that bypass those targets can omit its force or strain response. Independent edge vectors describe terms depending on those vectors; they cannot represent the coordinate and cell restraints above.

The large cells put periodic images outside this example's cutoff. Edges include both directions, their source row is sorted, and each edge stays within its system. The model's raw `atomic_energies` still describes its own contribution. Replacing total energy does not create an atomic decomposition of external terms.

## Resolve direct and derived terms

`derive` differentiates a supplied total `[B,1]` energy and returns derivatives before PBC reporting. `resolve_outputs` follows the declared output recipes and applies the reporting mask once. An all-false PBC row reports zero stress; any periodic axis keeps that system's full tensor. Omitted PBC applies no mask.

A recipe may select an alternate differentiable source and a direct `contribution`. Assemble that source and contribution explicitly, and differentiate each physical term once. Derived forces, stress and additive contributions use float32 in final units on the geometry device. Cast a higher-precision contribution explicitly in the assembling calculation; the resolver checks rather than casts it. A differentiable cast preserves its upstream graph.

Direct stress does not require a cell merely because another route derives stress. Derived stress does require cell geometry with a finite positive active volume. Keep those admission rules distinct when combining direct physics terms.

## Train or compile the complete calculation

Set `create_graph=True` when a loss needs parameter gradients through forces or stress, provided every participating implementation supports that route. `retain_graph` controls whether saved intermediates remain after the final differentiation group; it does not make a derivative differentiable. Its default follows `create_graph`.

Existing differentiable coordinates retain their caller graph. Disconnected or constant terms contribute zero derivatives, which remain usable for backward when graph creation is requested. A zero force does not establish that the intended input graph was connected.

For repeated compiled evaluation, register all numerical state in one ordinary module and place geometry preparation, energy assembly and resolution inside its forward. See [Compile a complete calculation](compiled_calculations.md), [custom operators](custom_ops.md), and the repository-only [Toolkit examples](../examples/toolkit_wrappers/README.md) for the appropriate integration route. Toolkit-specific admission and pipeline graph retention are separate from Models' resolver contract.
