# Test a change

Choose checks that exercise the behavior you changed. Shared analytical tests
check geometry and derivatives independently of a family implementation. Family
contracts check public inputs, checkpoints and conditioning. Integration tests
exercise the actual operators and compiler routes. One type of evidence does
not replace the others.

## Run focused checks

Prepare the [development environment](installation.md#add-development-tools).
This command runs CPU boundary and checkpoint checks in two selected modules:

```bash
CUDA_VISIBLE_DEVICES='' uv run --no-sync pytest -q \
  -m 'not cuda and not compile and not slow' \
  tests/contracts/test_family_boundary.py \
  tests/contracts/test_family_checkpoint.py
```

Select the relevant module or test for other changes. `cuda` marks GPU work,
`compile` marks compiler work, and `slow` identifies scheduled configurations.
The `slow` marker does not exclude tests by itself. A CPU boundary check may
stub compilation; it does not establish real compiler or CUDA correctness.

For runner/compiler changes, the analytical runtime tests provide independent
energies, forces, stress and parameter-loss gradients. For family changes, also
use the affected real-model integration cases. The relevant directories are
[tests/contracts](../tests/contracts), [tests/runtime](../tests/runtime) and
[tests/integration](../tests/integration).

A GPU selection requires a usable supported device:

```bash
uv run --no-sync pytest --require-cuda -q \
  -m 'cuda and compile and not slow' tests/integration/test_family_optional_features.py
```

`--require-cuda` fails if CUDA is unavailable. Architecture markers can still skip
tests requiring another GPU. A skip is not evidence for that route. CPU construction
is distinct from numerical execution support, particularly for MACE and AIMNet2.

### Qualify trained MACE on A100 or H100

Use a native `.safetensors` converted from the catalogued `mace-mpa-0` source.
To create it locally, set up the MACE interpreter using the
[maintained conversion recipe](converting_models.md#use-a-maintained-recipe),
then run this command from the repository root. It prints the native file path.

```bash
uv run --no-sync python -m tools.convert --model mace-mpa-0 \
  --upstream-python "$PWD/.venvs/upstream/mace/bin/python"
```

Supply the trusted lowercase SHA-256 of the native file. The qualifier checks
the file's bytes against that digest and checks the recorded upstream source
digest against the [checkpoint catalog](../tools/checkpoints.v1.json) before
loading the model.

Run from the repository root in the CUDA development environment. Select `sm80`
on A100 or `sm90` on H100.

```bash
NVALCHEMI_MACE_GPU_CHECKPOINT=/path/to/mace-mpa-0.safetensors \
NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256=replace-with-trusted-native-file-sha256 \
uv run --no-sync bash tools/ci/qualify_mace_gpu.sh \
  --architecture sm80 --junitxml reports/mace-sm80.xml
```

The four cases compare optimized MACE with native eager MACE on periodic
graphs. They cover energy and forces, with and without stress, using both
`compile_derivatives=False` and `compile_derivatives=True`. The qualifier runs
the cases in serial with `--require-cuda` and checks the JUnit report for four
passes with zero skips.

Ordinary pytest skips the trained cases if CUDA is unavailable, the device
does not match the case's architecture, or the checkpoint path is unset. If
selected cases reach checkpoint validation with a path set, a missing digest
or invalid checkpoint fails them. Regular pull-request GPU jobs select
`cuda and not slow`. The scheduled job selects all CUDA tests, so its trained
MACE cases need a configured checkpoint to qualify that route.

For manual GitHub CI runs, enable `qualify_trained_mace`. The A100 and H100
qualification jobs download the native artifact from the HTTPS URL in the
repository variable `NVALCHEMI_MACE_GPU_CHECKPOINT_URL` and verify it against
`NVALCHEMI_MACE_GPU_CHECKPOINT_SHA256`.

## Family test design

Adapters in [tests/_support/families](../tests/_support/families) construct a named
small profile, encode public inputs and call the actual family model. They do
not implement normalization, compiler policy or numerical references. Shared
scenarios vary atoms, edges and systems, include empty and singleton geometry,
and return to the original shape with the same runner.

Keep family exceptions local: matrix padding and NSE conditioning for AIMNet2,
modal selection for SevenNet, task routing and stochastic behavior for UMA, and
MACE topology and pair repulsion. Add a literal input-encoding check when changing
an adapter. Test force and stress values against independent energy differences,
not only another path through the same derivative helper.

### Add an architecture adapter

Create `tests/_support/families/<name>.py` with one `FamilyCase` named `CASE`. Supply a fresh `model_factory(device, validate_inputs)`, an `encoder(scenario, device, geometry_mode)`, an `energy_evaluator(model, batch)` and `FamilyCapabilities`. The definitions live in `tests/_support/family.py`; they are repository test support, not installed runtime API.

The model factory must construct the actual implementation. The encoder translates literal scenarios into its public batch format. Keep scientific defaults and validation in the model rather than reimplementing them in the adapter. The energy evaluator prepares geometry through the public helper and evaluates the real model; its energy callback returns `[B]`, while the model's direct energy output remains `[B,1]`.

Provide `output_evaluator(model, batch)` for additional saved outputs, and list those names in `capabilities.extra_outputs`. It returns `energy` and every declared extra output. For example, an atomic-energy output needs the model's actual per-atom values; do not invent a decomposition by dividing total energy.

Here is a complete pattern based on the MACE adapter, using a small model profile. Shared tests control random seeding; the factory returns a fresh model each time.

```python
import torch

from nvalchemi_models.geometry import coo_geometry
from nvalchemi_models.models.mace import MACEConfig, MACEModel

from ..family import FamilyCapabilities, FamilyCase, encode_coo_batch


def make_model(device, validate_inputs):
    config = MACEConfig(
        atomic_numbers=(1, 8),
        hidden_irreps="4x0e + 4x1o",
        num_interactions=1,
        correlation=2,
        radial_mlp_hidden_channels=(8,),
    )
    return MACEModel(config, device=device, validate_inputs=validate_inputs)


def encode(scenario, device, geometry_mode):
    batch = encode_coo_batch(scenario, device, geometry_mode)
    if geometry_mode == "edge_vectors":
        batch.pop("positions")
        batch.pop("edge_distances")
    return batch


def evaluate_outputs(model, batch):
    mode = "independent_edges" if "edge_vectors" in batch else "positions"
    inputs, _ = coo_geometry(batch, mode=mode)
    return model(inputs)


def evaluate_energy(model, batch):
    return evaluate_outputs(model, batch)["energy"].squeeze(-1)


CASE = FamilyCase(
    name="mace",
    model_factory=make_model,
    encoder=encode,
    energy_evaluator=evaluate_energy,
    output_evaluator=evaluate_outputs,
    capabilities=FamilyCapabilities(
        layout="coo",
        supports_cpu_construction=False,
        geometry_modes=("lattice_shifts", "cartesian_shifts", "edge_vectors"),
        extra_outputs=("atomic_energies",),
    ),
)
```

For a new architecture, adapt that construction and encoding in `tests/_support/families/my_arch.py`. Use `matrix_geometry` and the matrix encoder for a matrix model, and encode its actual conditioning. Give the new case its own name, then extend the existing enrollment:

```python
from .my_arch import CASE as MY_ARCH

FAMILY_CASES = (AIMNET2, MACE, SEVENNET, UMA, MY_ARCH)
```

The encoder and scenarios must preserve source-sorted COO edges and aligned shifts or vectors. Add reviewed numerical-reference entries as described below; enrollment alone does not qualify the architecture.

Import the adapter's `CASE` in `tests/_support/families/__init__.py` and add it to `FAMILY_CASES`. That explicit tuple enrolls the implementation in shared lifecycle checks. Set CPU-construction and geometry capabilities to supported routes, and add a literal encoding test before relying on generated scenarios. Family-specific conditioning and backend restrictions remain local to its adapter and focused tests.

## Check saved numerical references

[tests/fixtures/numerical_references.json](../tests/fixtures/numerical_references.json)
stores seed-zero tiny-model outputs for shared lifecycle tests, including the declared named outputs from each adapter. These profiles
are regression fixtures, not trained scientific models. The document stores
family/configuration metadata, input cases, expected tensors and per-output
tolerances. Equivalent geometry cases can share an expectation through
`expectation_id`.

Ordinary tests read this file. Check mode recalculates outputs without writing:

```bash
uv run --no-sync python -m tools.generate_numerical_references --check
```

Report mismatches by family, scenario and output, with RMS and maximum absolute
error calculated in float64. Preserve per-element acceptance checks and existing
tolerances. Do not pool errors for quantities with different units or replace a
failing reference automatically. Saved values complement independent finite
differences and fresh parameter-gradient references.

### Generate and record provenance

A complete write requires an H100 with CUDA 12 and the locked CUDA 12 environment:

```bash
uv run --no-sync python -m tools.generate_numerical_references --write
```

Review the resulting fixture diff. Validate portability on the other supported
hardware/runtime routes with `--check`. A write records the source revision,
working-source digest, command, software versions, GPU and driver. The source
digest includes tracked changes and untracked source, excluding the generated
JSON to avoid self-reference. For an archive without Git metadata, supply both
`--source-revision` and `--source-diff-sha256` from its verified snapshot record.

An expectation inherits the document's provenance unless it contains its own
complete provenance record. An override applies to every output and input alias
of that expectation; partial records are invalid. The document-level baseline
is H100/CUDA 12. Every expectation in the current fixture inherits that record.
Overrides do not change the full-write hardware gate or the provenance of
other expectations.

A narrowly justified numerical correction must preserve unrelated values,
tolerances, input cases and provenance. Record the actual source and execution
environment for the corrected expectation; do not relabel it as another
hardware run. A saved native reference is regression evidence, not an independent
upstream oracle.

## Qualify a candidate

Full candidate validation and artifact parity are separate from focused development
checks. Follow [release qualification](release_operations.md) for those operations.
Keep generated results with their exact source and environment identities when
making a qualification claim.
