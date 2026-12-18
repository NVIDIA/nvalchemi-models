# Install from a checkout

Install from this repository using its `pyproject.toml` and `uv.lock`. The
instructions below assume that you have a local checkout and `uv` available.
Run the commands from the repository root.

The package requires Python 3.12 or newer. Numerical model execution uses CUDA
operators; select a dependency set that is supported by your GPU and driver.
The `cu12` and `cu13` extras are mutually exclusive.

For `torch.compile` workloads, prefer CPython 3.13.13 or newer in the 3.13
series, or CPython 3.14.4 or newer. These releases fix a slowdown in repeated
calls at certain stack depths. See
[CPython issue #142183](https://github.com/python/cpython/issues/142183).

## Choose a CUDA environment

For CUDA 13 dependencies:

```bash
uv sync --locked --extra cu13
```

For CUDA 12 dependencies, use this command instead:

```bash
uv sync --locked --extra cu12
```

The extras select CUDA-specific PyTorch and cuEquivariance packages. The CUDA 12
extra also constrains Warp to a compatible version. The exact resolutions are
in [uv.lock](../uv.lock); package requirements and indexes are in
[pyproject.toml](../pyproject.toml).

Run Python in the selected environment without changing that resolution:

```bash
uv run --no-sync python -c "from nvalchemi_models import load_model, save_model"
```

A successful import checks installation, not GPU execution. Next,
[obtain or convert a checkpoint](converting_models.md), then follow the
[prediction example](running_models.md). See [Units and conventions](runtime_contract.md#precision-and-validation)
for precision and cast rules.

## Add development tools

Add `--extra dev` to the environment command when running tests, lint or builds:

```bash
uv sync --locked --extra dev --extra cu13
```

Use `cu12` instead for the CUDA 12 environment. See [Testing](testing.md) for
focused selections and hardware-dependent checks.

## Keep upstream packages separate

Native checkpoint loading does not need AIMNet, MACE, SevenNet or FairChem
installed. Conversion runs the upstream package in a separate interpreter that
you provide explicitly. Prepare that interpreter using the tracked
[upstream environment](../tools/upstream_envs/README.md), then follow
[checkpoint conversion](converting_models.md).

The Toolkit wrappers are repository examples and require Toolkit separately.
They are not part of the Models wheel. See their
[installation and usage requirements](../examples/toolkit_wrappers/README.md).

## Install a supplied release wheel with pip

The `uv` index settings in this checkout do not configure pip. Create a separate
fresh virtual environment for each route. First install its exact CUDA build of
PyTorch from the PyTorch index. Repeat that requirement when installing the
Models wheel so a conflicting dependency fails resolution instead of replacing
Torch. Replace the wheel path with the supplied artifact.

For CUDA 12:

```bash
python3 -m venv .venv-cu12
. .venv-cu12/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu126 \
  'torch==2.14.0+cu126'
python -m pip install \
  'torch==2.14.0+cu126' \
  './nvalchemi_models-0.1.0-py3-none-any.whl[cu12]'
python -m pip check
python -c "from nvalchemi_models import load_model, save_model"
deactivate
```

For CUDA 13, use another fresh environment:

```bash
python3 -m venv .venv-cu13
. .venv-cu13/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu132 \
  'torch==2.15.0+cu132'
python -m pip install \
  'torch==2.15.0+cu132' \
  './nvalchemi_models-0.1.0-py3-none-any.whl[cu13]'
python -m pip check
python -c "from nvalchemi_models import load_model, save_model"
deactivate
```

These commands resolve dependencies independently of the locked checkout
environment. Release qualification must exercise both routes in fresh
environments.

A successful dependency check or import does not establish GPU correctness. The release's qualification record identifies the GPU, driver, Python, Torch and CUDA route actually tested. That record is evidence for those configurations, not a universal minimum-GPU claim. Use the checkpoint and inference checks for your selected route before relying on it in an application.
