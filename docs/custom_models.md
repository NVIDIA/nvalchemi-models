# Implement a model with PyTorch

A model describes its prepared tensors through `ModelSpec`, evaluates direct
outputs, and declares the execution routes it supports. In this example, shared
runners prepare geometry and obtain forces from the energy recipe. Other models
can declare direct outputs or derivative recipes with contributions.
No common public model base
class is required.

The example below defines a learnable quadratic pair energy for a batch of two
systems. It uses only public Models imports and ordinary PyTorch operations.
The directed graph contains both directions of each pair, so the factor of
`0.25` gives `0.5 * stiffness * distance**2` per undirected pair. This example
defines an artificial energy for demonstrating the API; its cutoff and graph
are supplied by the application.

## Define the model

```python
from collections.abc import Mapping

import torch
from pydantic import BaseModel, ConfigDict
from torch import nn

from nvalchemi_models import load_model, save_model
from nvalchemi_models.execution import DerivativeSupport, TransformSupport
from nvalchemi_models.potentials import PotentialRequest
from nvalchemi_models.registry import register_model_type
from nvalchemi_models.runners import make_predictor, make_training_runner
from nvalchemi_models.specs import (
    DirectOutput,
    ForcesFromEnergy,
    ModelSpec,
    NeighborSpec,
    RepresentationSpec,
    TensorSpec,
)


class PairConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    stiffness: float = 1.0  # Initial coefficient in eV/Angstrom**2.
    cutoff: float = 3.0  # Neighbor radius in Angstrom.


def pair_spec(config: PairConfig) -> ModelSpec:
    tensors = {
        "atomic_numbers": TensorSpec(
            shape="[N]", native_dtype=torch.int32, quantity="atomic_number", unit=None
        ),
        "batch_idx": TensorSpec(
            shape="[N]", native_dtype=torch.int32, quantity="system_index", unit=None
        ),
        "batch_ptr": TensorSpec(
            shape="[B+1]", native_dtype=torch.int32, quantity="system_pointer", unit=None
        ),
        "edge_index": TensorSpec(
            shape="[2,E]", native_dtype=torch.int32, quantity="edge_index", unit=None
        ),
        "edge_vectors": TensorSpec(
            shape="[E,3]", native_dtype=torch.float32, quantity="edge_vector", unit="Angstrom"
        ),
    }
    return ModelSpec(
        representation=RepresentationSpec(name="ordinary", assumptions=()),
        neighbors=(NeighborSpec(
            name="pairs", layout="coo", cutoff=config.cutoff,
            direction="receiver_minus_sender", shifts="lattice_or_cartesian", padding="none",
        ),),
        required_inputs=frozenset(tensors),
        optional_inputs=frozenset(),
        tensors=tensors,
        conditioning={},
        outputs={
            "energy": DirectOutput(tensor=TensorSpec(
                shape="[B,1]", native_dtype=torch.float32, quantity="energy", unit="eV"
            )),
            "forces": ForcesFromEnergy(),
        },
    )


class PairModel(nn.Module):
    canonical_derivatives = DerivativeSupport(
        forward=True, input_adjoints=True, parameter_gradients=True,
        force_stress_parameter_gradients=True,
    )
    canonical_transforms = TransformSupport(
        dynamic_fx=True, compilation=True, halo=False,
        fullgraph_forward_required=True, fullgraph_derivatives_required=True,
    )

    def __init__(self, config: PairConfig, *, device=None, validate_inputs=False):
        super().__init__()
        self.config = config
        self.spec = pair_spec(config)
        self.validate_inputs = validate_inputs
        self.stiffness = nn.Parameter(torch.tensor(
            config.stiffness, dtype=torch.float32, device=device
        ))

    @property
    def device(self):
        return self.stiffness.device

    def validate_prepared_inputs(self, inputs, *, check_values=False):
        if not isinstance(inputs, Mapping) or set(inputs) != self.spec.required_inputs:
            raise ValueError("PairModel requires exactly its declared prepared fields")
        for name, declaration in self.spec.tensors.items():
            value = inputs[name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{name} must be a tensor")
            if value.dtype != declaration.native_dtype or value.device != self.device:
                raise ValueError(f"{name} has the wrong dtype or device")
        n = inputs["atomic_numbers"].shape[0]
        edges = inputs["edge_index"]
        if inputs["atomic_numbers"].shape != (n,) or inputs["batch_idx"].shape != (n,):
            raise ValueError("atom fields must have shape [N]")
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError("edge_index must have shape [2,E]")
        if inputs["edge_vectors"].shape != (edges.shape[1], 3):
            raise ValueError("edge_vectors must have shape [E,3]")
        if inputs["batch_ptr"].ndim != 1 or inputs["batch_ptr"].shape[0] < 2:
            raise ValueError("batch_ptr must have shape [B+1], B >= 1")
        if check_values:
            if not bool(torch.isfinite(inputs["edge_vectors"]).all()):
                raise ValueError("edge vectors must be finite")
            if not bool((inputs["atomic_numbers"] > 0).all()):
                raise ValueError("atomic numbers must be positive")

    def forward(self, inputs, *, halo=None):
        if halo is not None:
            raise ValueError("PairModel does not support halo execution")
        self.validate_prepared_inputs(inputs)
        vectors = inputs["edge_vectors"]
        edge_energy = 0.25 * self.stiffness * vectors.square().sum(dim=1)
        sources = inputs["edge_index"][0]
        systems = inputs["batch_idx"].index_select(0, sources)
        b = inputs["batch_ptr"].shape[0] - 1
        energy = vectors.new_zeros((b,)).index_add(0, systems, edge_energy)
        return {"energy": energy[:, None]}

    def export_construction(self):
        return self.config

    @classmethod
    def from_construction(cls, construction, *, device=None, validate_inputs=False):
        return cls(construction, device=device, validate_inputs=validate_inputs)
```

Structural validation runs before numerical evaluation. A production model must
also check its supported species, conditioning and representation restrictions.
The shared geometry layer checks the geometry it prepares; it cannot establish
that a caller supplied a complete neighbor list for the model's scientific use.

Here, `validate_inputs=True` asks the shared runners to enable the model's value
checks before captured numerical execution. A raw `model(inputs)` call performs
structural checks only. To check values on that route, first call
`model.validate_prepared_inputs(inputs, check_values=True)` eagerly. This keeps
data-dependent diagnostics outside the example's captured forward.

## Train on two systems

The first system has a unit-length pair. The second has a pair of length two.
COO sources are sorted, and each edge's endpoints belong to the same system.
Energy targets have shape `[B,1]` to prevent accidental broadcasting.

```python
batch = {
    "atomic_numbers": torch.tensor([1, 1, 1, 1], dtype=torch.int32),
    "batch_idx": torch.tensor([0, 0, 1, 1], dtype=torch.int32),
    "batch_ptr": torch.tensor([0, 2, 4], dtype=torch.int32),
    "positions": torch.tensor(
        [[0., 0., 0.], [1., 0., 0.], [0., 0., 0.], [2., 0., 0.]],
        dtype=torch.float32,
    ),
    "edge_index": torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.int32),
}
model = PairModel(PairConfig())
request = PotentialRequest(("energy", "forces"))
train = make_training_runner(model, batch, request)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
targets = torch.tensor([[0.75], [3.0]], dtype=torch.float32)
optimizer.zero_grad(set_to_none=True)
outputs = train(batch)
assert outputs["energy"].shape == targets.shape == (2, 1)
loss = (outputs["energy"] - targets).square().mean()
loss.backward()
assert model.stiffness.grad is not None
optimizer.step()

# A force loss exercises parameter gradients through the geometry derivative.
optimizer.zero_grad(set_to_none=True)
force_outputs = train(batch)
force_loss = force_outputs["forces"].square().mean()
force_loss.backward()
assert model.stiffness.grad is not None
assert bool(torch.isfinite(model.stiffness.grad))

# Preserve trainability when creating a predictor from this training model.
predict = make_predictor(model, batch, request, freeze_parameters=False)
predictions = predict(batch)
assert predictions["forces"].shape == (4, 3)
```

Support declarations describe capabilities established for an implementation.
Setting a flag does not provide an autograd rule or a compilable backend. Test
the same training and geometry routes for any replacement numerical operation.

## Register checkpoint reconstruction

Execution does not require registry membership. Add registration when the model
needs generic native save/load. Keep the model and its registration in an
importable application module, and import that module before loading a file.

```python
register_model_type(
    "example.quadratic_pair",
    model_class=PairModel,
    construction_type=PairConfig,
    construction_version=1,
)
save_model(model, "pair.safetensors")
restored = load_model("pair.safetensors", device="cpu")
torch.testing.assert_close(restored.stiffness, model.stiffness)
```

`PairConfig` serves as this example's construction record. It records how to
rebuild the parameter inventory; the checkpoint stores the current learned
stiffness separately. Loading restores those tensors and their trainability,
then returns the model in evaluation mode. The implementation does not need
`save_checkpoint`, `from_checkpoint` or runner forwarding methods.
