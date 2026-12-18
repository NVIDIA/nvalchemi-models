# Convert an upstream checkpoint

Conversion runs a trusted upstream extractor in a selected Python interpreter, maps its exported tensors to a native construction, checks coverage and trainability, and qualifies a staged checkpoint. The destination is published only after those checks pass. Native loading then needs no upstream package.

## Use a maintained recipe

The converter (`tools/converter`) and the maintained recipes for `mace`, `sevennet`, `uma` and `aimnet2` (`tools/conversion`) live in the repository, beside their upstream workers and qualification code. They are not part of the Models wheel. No wheel code references them or imports an upstream model package. Run every conversion, including a [custom recipe](#write-a-complete-custom-recipe), from a repository checkout.

Use the [NVIDIA/nvalchemi-models](https://github.com/NVIDIA/nvalchemi-models)
checkout that matches the Models version you use. For a released package, check
out the matching release tag when available.

```bash
git clone https://github.com/NVIDIA/nvalchemi-models.git
cd nvalchemi-models
```

From the repository root, create the upstream interpreter from its [environment files](../tools/upstream_envs/README.md):

```bash
UV_PROJECT_ENVIRONMENT="$PWD/.venvs/upstream/mace" \
  uv sync --locked --project tools/upstream_envs/mace --python 3.12
```

Select the interpreter explicitly; conversion does not create or repair environments. Run the following from the repository root, with Models installed in the current interpreter:

```python
from nvalchemi_models import load_model
from tools.converter import convert_checkpoint
from tools.conversion import get_recipe

path = convert_checkpoint(
    "mace-mpa-0-medium.model",
    recipe=get_recipe("mace"),
    upstream_python=".venvs/upstream/mace/bin/python",
)
model = load_model(path, device="cuda")
```

`python -m tools.convert --model <catalog-id>` runs the same recipes for catalogued sources. Upstream packages remain separate from native runtime dependencies. Follow the release's source-artifact instructions and applicable upstream terms; the conversion API accepts an existing source file.

Only extract upstream artifacts you trust. A separate interpreter isolates package dependencies; it is not a security boundary for code executed while loading an upstream checkpoint.

## Convert AIMNet2 and AIMNet2-NSE

From the Models checkout, install the native CUDA environment and create the
locked AIMNet2 upstream interpreter. Convert each pinned wB97M member 0
checkpoint by its catalog ID.

```bash
UV_PROJECT_ENVIRONMENT="$PWD/.venvs/upstream/aimnet2" \
  uv sync --locked --project tools/upstream_envs/aimnet2 --python 3.12
uv run --no-sync python -m tools.convert --model aimnet2-wB97M-member-0 \
  --upstream-python "$PWD/.venvs/upstream/aimnet2/bin/python" --cache-dir checkpoints
uv run --no-sync python -m tools.convert --model aimnet2-nse-wB97M-member-0 \
  --upstream-python "$PWD/.venvs/upstream/aimnet2/bin/python" --cache-dir checkpoints
```

The converter verifies the cached source digest or downloads and verifies the
pinned source before conversion.

| Variant | Upstream file in `checkpoints/` | Native file in `checkpoints/` |
| --- | --- | --- |
| AIMNet2 | `aimnet2_wb97m_d3_0.pt` | `aimnet2-wB97M-member-0.safetensors` |
| AIMNet2-NSE | `aimnet2nse_wb97m_0.pt` | `aimnet2-nse-wB97M-member-0.safetensors` |

Conversion checks source parity and records it with the native checkpoint. Run
[optimized inference qualification](release_operations.md#qualify-aimnet2-optimized-inference)
with these native files to check the compiled execution routes.

## Convert a local UMA checkpoint

Obtain the trusted UMA source under its upstream terms. From a checkout, pass its existing path with `recipe=get_recipe("uma")` and the release-matched UMA interpreter. The catalog's UMA sources are local-only: repository catalog commands require the named file and digest in the selected artifact cache and do not download or replace it. Follow the catalog entry for the exact source; a native checkpoint and an upstream pickle are different artifacts.

## Cache and publication

Omitting `output` selects `conversions/v1/<content-key>/model.safetensors` under the chosen cache root. Root precedence is the explicit `cache_dir`, `NVALCHEMI_MODELS_CACHE_DIR`, then the platform cache directory for `nvalchemi_models`. Supply `output="model.safetensors"` to choose a destination.

Identity includes source contents, canonical options, target schemas, semantic conversion files and verification policy. A compatible result is structurally restored before reuse. A valid hit needs no upstream interpreter; a miss requires an explicit available one. `reconvert=True` bypasses reuse and runs the same checks. Changing verification policy can invalidate a previous result.

A versioned payload fingerprint binds the recorded qualification to the saved
construction, trainability, tensor inventory, weights and persistent buffers.
Cache admission checks that fingerprint as well as conversion identity and
policy. Saving changed weights with `save_model()` preserves the historical
fingerprint, so the changed artifact causes a cache miss. Descriptive provenance
is outside the fingerprint. Missing or invalid fingerprints also cause a miss.

Conversion verifies the payload after qualification and after the final save,
before replacing the destination. Hashing runs during conversion and cache
validation, using exact tensor bytes without numerical rounding. It adds no
inference work.

Concurrent callers coordinate through sibling lock files managed by FileLock. A caller waits for the owner and checks for a completed result after acquiring the lock. Process death releases the operating-system lock; an existing lock filename is not evidence of an active owner. Staging and final replacement use the destination filesystem. Failed conversion preserves a previous destination.

These guarantees cover a single host and a local filesystem supporting advisory locks and atomic replacement. The converter provides no eviction policy or distributed-filesystem guarantee. A cache hit reuses its recorded numerical qualification rather than repeating it.

## Write a complete custom recipe

The following three files form a small runnable CPU conversion. The source format contains affine weights and a diagnostic tensor. The target has one trainable parameter, a mapped bias buffer and a deterministically reconstructed unit buffer. This keeps all four coverage fields visible. Run it from the repository root, as for a maintained recipe.

This target demonstrates checkpoint reconstruction and conversion. It does not declare the execution interface required by Models runners. See [Implement a model with PyTorch](custom_models.md) for a complete runtime model and its tensor, geometry and derivative declarations.

Save this extractor as `affine_worker.py`. Its interpreter needs PyTorch and safetensors, but the worker imports no Models code.

```python
import json
from pathlib import Path

from safetensors.torch import load_file, save_file


def extract(job):
    output = Path(job["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    state = load_file(job["source"], device="cpu")
    save_file(state, output / "state.safetensors")
    metadata = {
        "schema_version": job["export_schema_version"],
        "source_model_class": "AffineSource",
    }
    (output / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
```

`schema_version` is required and must echo the job's export version. Generic conversion accepts an omitted `source_model_class`; when supplied it must be nonempty. A maintained recipe may impose additional source metadata requirements.

Save the target, mapper and qualifier as `affine_conversion.py`:

```python
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict
from torch import nn

from nvalchemi_models import load_model
from tools.converter import (
    ConversionRecipe,
    ConversionResult,
    Coverage,
    ImplementationIdentity,
    QualificationPolicy,
    QualificationResult,
)
from nvalchemi_models.registry import register_model_type


class AffineConstruction(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    initial_weight: float = 1.0


@register_model_type(
    "example.affine",
    construction_type=AffineConstruction,
    construction_version=1,
)
class AffineModel(nn.Module):
    def __init__(self, construction, *, device=None):
        super().__init__()
        self.construction = construction
        self.weight = nn.Parameter(torch.tensor(
            construction.initial_weight, dtype=torch.float32, device=device
        ))
        self.register_buffer("bias", torch.tensor(0.0, device=device))
        self.register_buffer("unit", torch.tensor(1.0, device=device))

    def forward(self, x):
        return self.unit * self.weight * x + self.bias

    def export_construction(self):
        return self.construction

    @classmethod
    def from_construction(cls, construction, *, device=None, validate_inputs=False):
        return cls(construction, device=device)


def map_export(bundle, options):
    if options:
        raise ValueError("the affine example accepts no conversion options")
    return ConversionResult(
        model_type="example.affine",
        construction_version=1,
        construction=AffineConstruction(),
        state_dict={
            "weight": bundle.tensors["coefficient"],
            "bias": bundle.tensors["intercept"],
            "unit": torch.tensor(1.0),
        },
        parameter_trainability={"weight": True},
        coverage=Coverage(
            consumed_source=frozenset({"coefficient", "intercept"}),
            dropped_source={"diagnostic": "training diagnostic; unused by affine evaluation"},
            mapped_target=frozenset({"weight", "bias"}),
            reconstructed_target={"unit": "fixed dimensionless multiplicative identity, 1.0"},
        ),
    )


def policy():
    return QualificationPolicy(
        routes=("forward", "parameter_gradient"),
        comparator_revision="affine-v1",
        tolerances={"forward_max_abs": 1e-6, "weight_gradient_abs": 1e-6},
        devices={"reference": "cpu", "native": "cpu"},
    )


def qualify(bundle, context, options):
    model = load_model(context.candidate_checkpoint, device="cpu")
    x = torch.tensor([-2.0, 0.5, 3.0])
    expected = bundle.tensors["coefficient"] * x + bundle.tensors["intercept"]
    actual = model(x)
    gradient = torch.autograd.grad(actual.sum(), model.weight)[0]
    metrics = {
        "forward_max_abs": float((actual.detach() - expected).abs().max()),
        "weight_gradient_abs": float((gradient - x.sum()).abs()),
    }
    contract = policy()
    passed = all(metrics[key] <= limit for key, limit in contract.tolerances.items())
    return QualificationResult(
        status="passed" if passed else "failed",
        routes=contract.routes,
        metrics=metrics,
        tolerances=contract.tolerances,
        devices=contract.devices,
        reason=None if passed else "affine forward or parameter-gradient comparison failed",
    )


def recipe():
    root = Path(__file__).resolve().parent
    return ConversionRecipe(
        name="example.affine",
        revision="v1",
        model_type="example.affine",
        construction_version=1,
        construction_device="cpu",
        qualification=policy(),
        extractor=f"{root / 'affine_worker.py'}:extract",
        identities=(ImplementationIdentity(
            name="example.affine",
            revision="v1",
            root=root,
            files=("affine_conversion.py", "affine_worker.py"),
        ),),
        map_export=map_export,
        qualify=qualify,
    )
```

Save and run `run_conversion.py` from that directory with Models, PyTorch and safetensors installed:

```python
import sys

import torch
from safetensors.torch import save_file

from affine_conversion import recipe
from nvalchemi_models import load_model
from tools.converter import convert_checkpoint

save_file({
    "coefficient": torch.tensor(1.5),
    "intercept": torch.tensor(-0.25),
    "diagnostic": torch.tensor(42.0),
}, "affine-source.safetensors")
path = convert_checkpoint(
    "affine-source.safetensors",
    "affine-native.safetensors",
    recipe=recipe(),
    upstream_python=sys.executable,
)
model = load_model(path, device="cpu")
torch.testing.assert_close(model(torch.tensor(2.0)), torch.tensor(2.75))
assert model.weight.requires_grad
print(path)
```

The example selects its current interpreter for the worker. A real integration selects a separate upstream environment containing that architecture's loader. Import the target's registration module before native loading; a checkpoint never authorizes arbitrary application imports.

## Account for state and qualification

Every source tensor must appear in exactly one of `consumed_source` and `dropped_source`. Every canonical target tensor must appear in exactly one of `mapped_target` and `reconstructed_target`. Give specific reasons for intentional omissions and deterministic reconstruction. Initial random values are not a reconstruction rule.

`parameter_trainability` covers every canonical parameter, including aliases and frozen parameters, and excludes buffers. Tensor `requires_grad` flags do not replace it. The driver independently validates restoration, tensor metadata, finite values and permitted trainability.

Declare every semantic mapper, extractor, helper and native construction file in the implementation identities. Relative filenames and their contents contribute to identity; moving an otherwise identical root does not change that content identity. Update the declared revision when changing the intended contract.

A qualifier returns routes actually evaluated, measured metrics, applied tolerances and comparison devices. The affine qualifier checks only its stated CPU routes. Real atomistic recipes must qualify their declared energy, force, stress and training routes against suitable upstream references. A recipe without a qualifier requires explicit `skip_numerical_validation=True`, and its result records that limitation. Structural conversion alone is not numerical qualification.

## Precision policies

MACE accepts finite float32 or float64 source state and normalizes the loaded upstream model to float32 before deriving transforms and exporting tensors. Qualification therefore compares against upstream float32 evaluation, including for a float64 source. It does not establish float64 upstream parity. Original source bytes and their hash are unchanged. Unsupported precision, nonfinite values and float32 overflow are rejected.

The MACE recipe transfers source radial and distance-transform buffers. Unknown tensors fail coverage checks. SevenNet calibration tensors widened upstream to float64 are accepted only when exactly representable in native float32; neural-weight checks remain separate.

UMA requires supported float32 source neural weights. Its converter separately accepts float64 Wigner auxiliary tensors and requires float64 element-reference metadata. Conversion preserves public task mappings, calibration, element references and conditioning defaults. Source metadata with absent or null `charge_balanced_channels` preserves `()`; new native configurations default to `(0,1,2)`. A catalog task suffix does not remove the other public tasks from the converted checkpoint. The generic driver does not choose an architecture's precision or scientific policy.
