# Save and load a native model

A native checkpoint stores construction data, weights, buffers and parameter
trainability in a safetensors file. `load_model` selects the registered
`model_type` automatically. A built-in class's `from_checkpoint` convenience
also checks that the file belongs to that concrete class.

Loading returns an evaluation-mode model. It preserves saved trainability and
does not build a predictor. The input layout and conditioning still follow the
loaded model's specification.

## Save a trained model

This example requires the [CUDA environment](installation.md) and an existing
native MACE checkpoint at `mace.safetensors`. It writes a separate file containing
the current model state. Use the same operation after training to persist updates.

```python
from nvalchemi_models import load_model, save_model
from nvalchemi_models.models.mace import MACEModel

model = MACEModel.from_checkpoint("mace.safetensors", device="cuda")
save_model(model, "mace-saved.safetensors")
restored = load_model("mace-saved.safetensors", device="cuda")
assert type(restored) is MACEModel
assert not restored.training
assert restored.export_construction() == model.export_construction()
assert {
    name: parameter.requires_grad for name, parameter in restored.named_parameters()
} == {
    name: parameter.requires_grad for name, parameter in model.named_parameters()
}
```

`model.save_checkpoint(path)` delegates to the same save operation. Device
support remains architecture-specific; transporting a checkpoint does not
establish numerical support on an arbitrary device.

## Understand what is preserved

The native envelope contains `model_type`, envelope and construction versions,
typed construction data, canonical tensor inventory and descriptive provenance.
`model_type` selects the implementation and reconstruction schema. `ModelSpec`
contains the scientific tensor contract and has no duplicate identity field.

An ordinary checkpoint need not have conversion provenance. Supplying
`provenance=` to `save_model` replaces the descriptive record. Omit it to retain
attached provenance, including any conversion record.

Loading validates versions, registration, names, shapes, dtypes, finite values
and tied or overlapping state. Conflicting values are rejected. Construction
defines the supported parameter inventory, trainability and alias relationships;
loading restores ties and storage views without merging distinct parameters.
Additional freezing of a trainable parameter is preserved when supported by the
construction contract.

UMA saves its live charge and spin-multiplicity defaults. A merged UMA model
also saves its merged representation and fixed conditioning, including required
frozen parameters. Loading does not reconstruct discarded experts.

PET saves the model's rotational averaging order, adaptive sizing mode
(`adaptive_sizing`, `"exact"` by default), and adaptive neighbor limits in its
construction record. `PETModel.from_checkpoint` restores the saved
`adaptive_sizing`. With capped sizing and no saved limits,
`PETModel.make_predictor` sizes the limits from its example batch for that
predictor only; they are not written to the model or its checkpoint.

Before writing, `save_model` constructs a temporary model from the exported
construction and checks that its parameter inventory and aliasing match the live
model. The temporary model uses a live canonical tensor's device, or the model's
default for stateless implementations. Allow memory for that temporary model.
CPU and applicable initialized accelerator Torch random-generator states are
preserved. Extension constructors own their other external side effects.

An invalid construction or failed write leaves a previous valid destination
intact. Coordinate application writes to the same explicit destination.

## Reconstruct an architecture

The built-in construction records live in public checkpoint modules:

| Module | Record |
| --- | --- |
| `nvalchemi_models.models.aimnet2.checkpoint` | `AIMNet2Construction` |
| `nvalchemi_models.models.mace.checkpoint` | `MACEConstruction` |
| `nvalchemi_models.models.pet.checkpoint` | `PETConstruction` |
| `nvalchemi_models.models.sevennet.checkpoint` | `SevenNetConstruction` |
| `nvalchemi_models.models.uma.checkpoint` | `UMAConstruction` |

`model.export_construction()` describes the current semantic construction.
`ModelClass.from_construction(record, ...)` creates that architecture without
restoring learned weights. Use checkpoint loading when those weights are needed.

## Register an extension

Use a namespaced identifier for an explicitly imported extension. The model and
construction classes below are defined in the
[complete two-system example](custom_models.md).

```python
from nvalchemi_models.registry import register_model_type

register_model_type(
    "example.quadratic_pair",
    model_class=PairModel,
    construction_type=PairConfig,
    construction_version=1,
)
```

Registration can also be a class decorator:

```python
@register_model_type(
    "my_lab.custom_model",
    construction_type=CustomConstruction,
    construction_version=1,
)
class CustomModel(torch.nn.Module):
    # Supply the execution and construction methods described in the API guide.
    ...
```

This decorator excerpt omits the model implementation; the
[complete example](custom_models.md) provides one. Both forms apply identical
validation, and the decorator returns the class unchanged. The construction
schema must inherit from Pydantic `BaseModel` and use
`ConfigDict(frozen=True, extra="forbid")`. The version must be a positive integer;
booleans are rejected. Registration checks that the model class provides
`export_construction` and `from_construction` without allocating a model.

A concrete model class has one `model_type`. Repeating an identical registration
is allowed. A conflicting registration or reuse of the class under another ID
is rejected before the registry changes. Checkpoint-only implementations can
register without a runtime `spec`; registration does not establish runner support.

Import an installed extension explicitly before loading its checkpoint.
Checkpoint metadata never imports or installs arbitrary Python code. Built-in
reconstruction imports only the architecture selected by the native envelope.
See [API entry points](api_reference.md) for the execution and reconstruction
requirements.

## Diagnose a load failure

A missing file raises `FileNotFoundError`. An invalid envelope or state raises
`ValueError`. An unsupported construction device can raise `RuntimeError`.
Filesystem failures raise `OSError`.

A safetensors file without the native header produces:

```text
Missing 'nvalchemi_models.native' metadata.
Expected a native nvalchemi_models checkpoint.
For upstream checkpoints, see the conversion guide.
```

For an upstream artifact, follow [conversion](converting_models.md) before native
loading. The native loader does not migrate older checkpoint formats.

Next: [run a model](running_models.md) or [train it](training.md).
