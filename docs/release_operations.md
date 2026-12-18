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

Run lint and the candidate test selection on the required hardware. A test
skipped for architecture does not qualify that architecture's behavior.
If Toolkit is installed, export
`NVALCHEMI_TOOLKIT_D3_PARAMETERS` as described in
[Toolkit qualification](#qualify-composition-with-toolkit-physics) before running
the full suite with `--require-cuda`. Keep one numerical thread per test process
and choose the process count for the available CPUs.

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

## Qualify AIMNet2 optimized inference

GPU CI exercises standalone predictors with seeded models. The
[tensor-only composition test](../tests/contracts/test_combined_calculation.py)
compares compiled NSE energy, forces and stress against an eager reference
that adds the predicted-charge pair energy directly before differentiation.
Run trained-checkpoint qualification locally on the target CUDA device after
[converting both pinned wB97M member 0 checkpoints](converting_models.md#convert-aimnet2-and-aimnet2-nse).
The qualifier checks the upstream digests, the passed conversion qualification,
and the fingerprint of each native payload.

```bash
mkdir -p outputs
uv run --no-sync python -m tools.qualify_aimnet2 \
  --base checkpoints/aimnet2-wB97M-member-0.safetensors \
  --nse checkpoints/aimnet2-nse-wB97M-member-0.safetensors \
  --device cuda:0 --output outputs/aimnet2-qualification.json
```

For each input, the qualifier compares the first call and warmed replay of
both compiled predictors against eager canonical energy, forces, stress,
charges and spin charges. Cases include neutral and charged inputs, a single
system, widened padding, and empty and oversized fallback shapes.

The JSON report records checkpoint and source identity, compiler provenance
and the backend observed during replay. Each case reports `first_call_metrics`
for the initial call and `metrics` for replay. In both sets of metrics,
`upstream` is the eager canonical value and `native` is the compiled value
at the largest absolute difference. A failed check returns a nonzero exit status.
The [capacity runner](benchmarks.md#compare-aimnet2-canonical-and-cute-efs) checks
the benchmark workloads and measures runtime separately.

### Diagnose AIMNet2-NSE compilation

The optimized interaction layout places the 24 squared vector norms first,
followed by 32 scalar moments and the remaining features. On Hopper,
`ptxas` 12.9.86 can omit the subtraction of the starting column (738) when
indexing vectors in a fused kernel. This silently reads the wrong components.
Placing the norms first makes the starting column zero.
In the optimized NSE wB97M member 0 snapshot, the corresponding column
permutation adds two 512 × 762 FP32 weight copies, for
`2 × 512 × 762 × 4 = 3,121,152` bytes per snapshot. The saved weights use the
canonical column order.

Compiled canonical inference and training use an assembly operation that keeps
the affected operations out of Inductor fusion. Compiled shape fallback uses
the same assembly and reorders its output to match the optimized weights.
Use the locked compiler environment directly.

Run the seeded regressions on a supported CUDA GPU. The predictor test checks
energy, forces, stress and charges on the 15 × 112 neighbor matrix. It sets a
test shared-memory limit so that one extra slot triggers canonical fallback,
then checks that the original shape uses CuTe again. The assembly test checks all
762 output columns and their adjoints in both layouts, including the 56 columns
grouped at the front. The CUDA Graph test explicitly captures both compiled
NSE predictors and replays them after changing positions, cell, charge and spin
at fixed shape.

```bash
uv run --no-sync pytest --require-cuda -q \
  tests/integration/test_aimnet2_optimized_inference.py::test_optimized_aimnet2_predictor_reuses_route_across_matrix_batches \
  tests/contracts/test_aimnet2_interaction_input.py::test_compiled_nse_interaction_preserves_762_columns_and_adjoints \
  tests/integration/test_aimnet2_cuda_graphs.py::test_nse_compiled_predictor_replays_cuda_graph_with_changed_inputs
```

The qualifier and capacity reports record the compiler and cache environment
from the process that ran the model. For NSE, `configured_nse_interaction_input`
reports `norms_first` for the grouped optimized layout and `protected` for the
canonical snapshot. Operator evidence identifies the backend used for each
measured batch.
Use fresh caches when checking code generation and retain both numerical results
and operator evidence for the target environment.

### Qualify composition with Toolkit physics

Run these checks locally in the development CUDA environment with Toolkit
revision `58a6ecae2f6e624a7b01489bd98e96347fa7787c` and Ops `0.5.0`.
They use seeded AIMNet2-NSE weights with actual Ewald and D3 contributions.
The Ewald-only case checks compiled replay and charge response. The other
two cases compare eager and fullgraph composition against the pinned Toolkit
wrappers. Supply the local Toolkit D3 parameter file for those cases. See the
[Toolkit example setup](../examples/toolkit_wrappers/README.md).

```bash
mkdir -p outputs
NVALCHEMI_TOOLKIT_D3_PARAMETERS="$HOME/.cache/nvalchemiops/dftd3_parameters.pt" \
  uv run --no-sync pytest --require-cuda -q --junitxml=outputs/aimnet2-toolkit.xml \
  tests/integration/test_toolkit_composition.py::test_actual_aimnet2_optimized_specialized_ewald_composition \
  tests/integration/test_toolkit_composition.py::test_actual_aimnet2_optimized_specialized_composition
```

Replace the default parameter path if Toolkit uses a different location.
With `--require-cuda`, the CUDA D3 tests fail if the variable is unset. An explicit
path must name an existing file. Verify that all three cases passed and
retain the JUnit report.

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
