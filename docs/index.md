# ALCHEMI Models documentation

These pages describe how to run, train and extend atomistic models in ALCHEMI
Models. Install the package, obtain or convert a checkpoint, then run a
calculation. Check the architecture guide for each model's chemistry,
conditioning and neighbor layout.

## Get started

- [Install Models](installation.md): select a CUDA environment.
- [Obtain or convert a checkpoint](converting_models.md): maintained and custom conversion routes.
- [Run a model](running_models.md): prepare a batch and request predictions.
- [Choose an architecture](model_families.md): supported inputs and restrictions.
- [Save and load](native_checkpoints.md): native checkpoint reconstruction.

## Build a calculation

- [Train parameters](training.md): energy and derivative losses.
- [Compose energies](composing_energies.md): reduce terms per system and differentiate once.
- [Compile a complete calculation](compiled_calculations.md): capture a caller-owned module.
- [Prepare execution](prepared_execution.md): live state and specialized snapshots.
- [Implement a model](custom_models.md): a complete PyTorch extension.
- [Add a custom operator](custom_ops.md): fake kernels, autograd and force-loss training.
- [Use Toolkit](../examples/toolkit_wrappers/README.md): repository integration examples.

## Reference

- [Release notes](release_notes.md): predictor ownership and gradient-context changes.
- [Units and conventions](runtime_contract.md): tensors, conditioning, geometry and derivative rules.
- [API entry points](api_reference.md): public modules and extension boundaries.

## Contributor operations

- [Test an architecture](testing.md): shared adapters and numerical references.
- [Qualify a release](release_operations.md): source, wheel and upstream checks.
- [Interpret capacity measurements](benchmarks.md): measurement setup and limitations.
- [Prepare upstream environments](../tools/upstream_envs/README.md): isolated interpreters.
