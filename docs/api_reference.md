# API entry points

This page lists the public modules and their entry points, and links each one to
the guide that teaches it. Import APIs from their owning public modules. The root
package exports `load_model` and `save_model` lazily. Underscore-prefixed modules
and returned concrete runner/report classes are implementation details.

## Models and calculations

| Module | Public entry points | Guide |
| --- | --- | --- |
| `nvalchemi_models` | `load_model`, `save_model` | [Native checkpoints](native_checkpoints.md) |
| `nvalchemi_models.registry` | `register_model_type` | [Register an extension](native_checkpoints.md#register-an-extension) |
| `nvalchemi_models.models.<architecture>` | Model class, configuration class, `make_spec` | [Model architectures](model_families.md) |
| `nvalchemi_models.models.<architecture>.config` | Configuration class | [Model architectures](model_families.md) |
| `nvalchemi_models.models.<architecture>.model` | Model class, `make_spec` | [Model architectures](model_families.md) |
| `nvalchemi_models.models.<architecture>.checkpoint` | Typed construction record | [Native checkpoints](native_checkpoints.md) |
| `nvalchemi_models.potentials` | `PotentialRequest`, `PotentialOutputs` | [Prediction](running_models.md) |
| `nvalchemi_models.inputs` | `prepare_inputs` | [Units and conventions](runtime_contract.md#declared-inputs-and-conversion) |
| `nvalchemi_models.runners` | `make_predictor`, `make_training_runner` | [Prediction](running_models.md) and [training](training.md) |
| `nvalchemi_models.geometry` | `coo_geometry`, `matrix_geometry`, `GeometryContext` | [Units and conventions](runtime_contract.md) |
| `nvalchemi_models.derivatives` | `derive`, `resolve_outputs` | [Energy composition](composing_energies.md) |
| `nvalchemi_models.compilation` | `compile_calculation` | [Compiled calculations](compiled_calculations.md) |
| `nvalchemi_models.execution` | `prepare_execution`, `validate_execution`, `DerivativeSupport`, `TransformSupport` | [Prepared execution](prepared_execution.md) |

The architecture names are `aimnet2`, `mace`, `pet`, `sevennet` and `uma`. Their
construction records are `AIMNet2Construction`, `MACEConstruction`,
`PETConstruction`, `SevenNetConstruction` and `UMAConstruction`. A construction
record describes how to rebuild a model. The native checkpoint stores its
tensors separately. UMA also exports `UMAMergeConditioning` from its architecture
package and public configuration module. This record supplies the fixed
conditions for the factory's optional `merge_conditioning` argument.

A request takes an iterable of output names, such as `("energy", "forces")`.
Empty requests and invalid names raise `ValueError`; a bare string raises
`TypeError`. A runner rejects an output absent from the model's specification.
[Units and conventions](runtime_contract.md) defines shapes, units and derivative
rules. [Prepared execution](prepared_execution.md) defines state lifetime.

## Scientific declarations

`nvalchemi_models.specs` provides `ModelSpec`, `TensorSpec`, `NeighborSpec`,
`ConditioningSpec`, `RepresentationSpec`, `DirectOutput`, `ForcesFromEnergy` and
`StressFromEnergy`. These immutable records describe prepared inputs and output
recipes. They do not build tensors, select scientific defaults or identify a
checkpoint implementation. `ConditioningSpec` contains `meaning`, `domain` and
`omission`; obtain its tensor declaration from `spec.tensors[name]` and required
input membership from `spec.required_inputs`. `ModelSpec` checks that forbidden
omission agrees with required membership.

Each architecture's `make_spec(config)` builds the same declaration used by its
constructor without allocating a model. UMA additionally accepts
`merge_conditioning=None` to describe an ordinary or merged representation.
The registered `model_type` identifies implementation and reconstruction schema;
it is stored in checkpoint and conversion records, outside `ModelSpec`.

## Implement a model

`models.protocols.NativeModel` is a structural protocol. An implementation can
use an ordinary `torch.nn.Module`; no shared public base class is required.
Shared execution uses these members:

- `spec`, `canonical_derivatives` and `canonical_transforms` describe inputs,
  outputs and supported execution routes.
- `validate_prepared_inputs(inputs, *, check_values=False)` checks the prepared
  mapping. Structural checks remain active when optional value checks are off.
- `model(inputs, *, halo=None)` evaluates prepared tensors and returns direct
  outputs.
- `config`, `device`, `validate_inputs` and the usual module state and parameter
  operations expose the state needed by the shared runners.

Checkpoint reconstruction additionally uses `export_construction()` and the
class method `from_construction(...)`. Register their concrete class and frozen,
extra-forbid Pydantic construction schema through `register_model_type`.
Registration checks this method pair, schema and positive non-boolean
construction version without constructing a model. It does not establish that
an implementation satisfies every execution or scientific requirement.

The module functions `make_predictor`, `make_training_runner`, `load_model` and
`save_model` are the common entry points. The model methods `make_predictor`,
`make_training_runner`, `from_checkpoint` and `save_checkpoint` are optional
conveniences; extensions do not need to implement them. Built-in
class loaders also reject a checkpoint for another concrete model class.

See the [multi-system model example](custom_models.md) for execution, training
and optional checkpoint registration. Third-party registration requires an
explicit application import. A checkpoint never imports arbitrary third-party
code by name.

## Conversion and private components

Conversion is not part of the wheel. The converter (`tools.converter`) and the
maintained recipes (`tools.conversion`) are repository tools. The
[conversion guide](converting_models.md) explains how to run them from a
checkout and gives a complete custom recipe.

`nvalchemi_models.nn` exports `FastF32Linear`. Use
`FastF32Linear.from_linear(layer)` to prepare a frozen, FP32 CUDA
`torch.nn.Linear` in evaluation mode. Its preparation and kernel helpers live
in private modules. A prepared layer cannot be deep-copied directly or as part
of a parent module. Deep-copy the source layer or model before converting its
layers with `FastF32Linear.from_linear()`. `compile_calculation` deep-copies its
calculation for tracing, so use original `torch.nn.Linear` layers with that API;
a calculation containing a prepared `FastF32Linear` raises this copy error.

Distributed numerical execution is not yet supported. Built-in models and shared
runners reject unsupported halo use. A `halo` argument alone does not establish
a distributed communication contract.
