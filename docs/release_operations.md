# Qualify a release candidate

This guide is for maintainers checking one coherent source revision and its
converted artifacts. Runtime users should start with [prediction](running_models.md).
Successful unit tests, conversion and numerical source parity answer different
questions; retain the evidence for each route being qualified.

## Prepare the candidate

Use the locked native development environment and the required GPU architectures.
Prepare each selected [upstream interpreter](../tools/upstream_envs/README.md)
explicitly. Conversion tools do not create or update those environments.

Convert each catalogued model needed for the candidate and verify native loading.
The catalog fixes source policy, filename and digest. Follow
[conversion](converting_models.md) for MACE and local-only UMA setup. A compatible
cache hit reuses its recorded qualification; force a fresh conversion with
`--reconvert` when that is the intended check.

## Check the wheel contents

Inspect the sdist and wheel contents, including licenses and attribution. The wheel contains the native runtime only. It excludes the converter, the maintained recipes, their upstream workers and qualification resources, which live in the checkout's `tools/`, as well as tests and Toolkit examples. No wheel code references the conversion tooling or imports an upstream model package. The sdist uses an explicit source allowlist and excludes upstream environment lockfiles. Test the installed payload without letting checkout paths satisfy imports.

Separately follow the [fresh pip installation route](installation.md#install-a-supplied-release-wheel-with-pip) for both advertised CUDA extras. Preserve the selected Torch CUDA build, run `pip check`, import the installed package and run a GPU inference smoke outside the checkout. Reusing development dependencies does not establish that fresh resolution works.

## Check the candidate source

Run lint and the candidate test selection on the required hardware. A test skipped for architecture does not qualify that architecture's behavior. Keep one numerical thread per test process and choose the process count for the available CPUs. For example:

```bash
uv run --no-sync ruff check .
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1
uv run --no-sync pytest --require-cuda -v --junitxml=report.xml
```

Retain the selected tests and JUnit results. The [testing guide](testing.md) explains marker meaning, independent derivative checks and saved-reference handling. Run the actual numerical-reference `--check` on each qualified architecture/runtime route; the mocked no-write test checks different behavior.

## Compare converted models with upstream

The E2E tool selects network-backed entries from the checkpoint catalog. It
performs fresh native conversion while reusing digest-verified source artifacts.
For a focused MACE comparison:

```bash
mkdir -p outputs
uv run --no-sync python -m tools.e2e --models mace-mpa-0 \
  --upstream-python "mace=$PWD/.venvs/upstream/mace/bin/python" \
  > outputs/mace-e2e.jsonl
```

This command qualifies only the selected MACE entry. Select the remaining
network-backed catalog entries and provide their family interpreters for broader
candidate coverage. UMA local artifacts use the dedicated checks below.

To check optimized MACE against native eager MACE, run the
[trained MACE qualifier](testing.md#qualify-trained-mace-on-a100-or-h100)
on A100 and H100.

## Qualify UMA outputs and training gradients

These commands assume a trusted source at `checkpoints/uma-s-1p2p1.pt`, its native
conversion at `uma.safetensors`, and the locked FairChem interpreter. The source
hash must match the native checkpoint's conversion provenance.

```bash
mkdir -p outputs
uv run --no-sync python -m tools.qualify_uma \
  --source checkpoints/uma-s-1p2p1.pt --checkpoint uma.safetensors \
  --upstream-python "$PWD/.venvs/upstream/uma/bin/python" \
  --device cuda --output outputs/uma-qualification.json
uv run --no-sync python -m tools.qualify_uma_gradients \
  --checkpoint uma.safetensors --device cuda \
  --output outputs/uma-gradient-qualification.json
```

The output qualifier requires public `omol` and `omat` tasks and source metadata
that declares `omat` stress supervision. Before numerical comparison, the qualifier refuses to run if those prerequisites
are missing; task names do not imply supervision. It compares energy and forces
for all public tasks and stress for supervised tasks. A fixed set of positive
and negative strains supplies an independent finite-difference stress check.
These strain comparisons are numerical checks, separate from prerequisite
validation.

The gradient qualifier compares eager and compiled outputs and parameter gradients
from separate force and stress losses with nonzero targets. Output parity alone
does not establish these mixed derivatives. Reports retain artifact/code identity,
environment, errors and tolerances; failures produce a failing exit status.
Use the reported tolerances for that specific check instead of substituting a
single generic tolerance for energy, force, stress and gradients.

## Record the scope of qualification

Retain source identity, checkpoint digests, interpreter and dependency versions,
hardware, exact commands, output reports and failures. Distinguish eager,
forward-only compiled and fully compiled derivative routes. Include supported
inference and training modes in [capacity qualification](benchmarks.md) when
claiming those measurements.

Investigate a repeatable mismatch using the same model, task, graph, precision
and execution route. Separate conversion errors, numerical-model differences,
compiler behavior and measurement setup before changing acceptance criteria.
A passing focused selection does not imply full candidate or catalog qualification.
