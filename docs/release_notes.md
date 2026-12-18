# Release notes

## 0.1.0

### Predictor trainability

`make_predictor` freezes a plain model's parameters in place by default. It
preserves layer modes and returns detached outputs. Freezing weights can avoid
unnecessary parameter-gradient work while prediction still enables the geometry
gradients required for forces and stress.

Failed construction now restores every parameter's original trainability.
Successful construction leaves the model frozen. Use `freeze_parameters=False`
when sharing it with training code. `make_training_runner` preserves the current
flags; it does not restore an earlier fine-tuning mask or reject fully frozen
models that differentiate supported inputs. See [training](training.md).

### Gradient contexts for composed energies

Low-level geometry preparation and derivative resolution now raise when
energy-derived outputs are requested with gradient recording disabled or in
inference mode. Keep geometry, all differentiable energy contributions and
resolution in one enabled-gradient scope. Genuine constant energies retain zero
derivatives; energy-only and direct-output requests remain exempt. See
[composition](composing_energies.md) and [compiled capture and replay](compiled_calculations.md#keep-capture-and-replay-contexts-distinct).

Standalone Toolkit wrappers also enable gradients for explicit energy-only
training. They and `CombinedCalculation` reject inference mode when derivatives
or explicit training require autograd. The pipeline runner still requires
globally enabled gradients for training.

### Wheel installation

The [pip instructions](installation.md#install-a-supplied-release-wheel-with-pip)
provide complete CUDA 12 and CUDA 13 routes in separate fresh environments. They
pass the exact Torch build directly with the Models wheel, replacing the
temporary constraint file. Dependency declarations and checkout locks are
unchanged.

### SevenNet optimized execution on CuTe kernels

`prepare_execution(model, mode="optimized")` now supports SevenNet on Ampere and
Hopper GPUs: a frozen snapshot of the model runs on CuTe DSL kernels for
supported configurations, including SevenNet-Omni, SevenNet-0 and
SevenNet-l3i5. Pass the prepared execution to `make_predictor`; inputs, outputs
and derivative recipes are the same. The model's `forward`, training, CPU
execution and unsupported configurations keep the cuEquivariance route.
`NVALCHEMI_SEVENNET_CUTE_PRECISION=accurate` selects the float64-assisted
variant. Compiled kernels are cached on disk (`NVALCHEMI_MODELS_CACHE_DIR`), so
only the first process on a machine compiles them. See
[SevenNet](model_families.md#optimized-execution-on-cute-kernels).
