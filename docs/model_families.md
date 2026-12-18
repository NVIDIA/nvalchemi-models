# Choose a model architecture

Choose an architecture that supports the intended chemistry and checkpoint. A shared
energy/force/stress interface does not make checkpoints scientifically
interchangeable. Inspect `model.spec` for the actual cutoff, input and output
contracts. All families follow the [runtime conventions](runtime_contract.md).

These model reimplementations were developed using upstream source as references.
When publishing results, cite the architecture and pretrained-model publications
listed below. [Source attributions and license notices](../.licenses/README.md)
are recorded separately. This package does not distribute weights; converted
weights retain the terms supplied with their upstream checkpoint.

| Architecture module | Model and configuration | Neighbor layout | Additional inputs |
| --- | --- | --- | --- |
| `models.mace` | `MACEModel`, `MACEConfig` | COO `[2,E]` | None |
| `models.uma` | `UMAModel`, `UMAConfig` | COO `[2,E]` | Task; optional charge and spin |
| `models.sevennet` | `SevenNetModel`, `SevenNetConfig` | COO `[2,E]` | Task for multimodal checkpoints |
| `models.aimnet2` | `AIMNet2Model`, `AIMNet2Config` | Matrix `[N,K]` | Charge; spin for NSE |

The module paths above are relative to `nvalchemi_models`. Raw calls return
float64 `atomic_energies [N]` and `energy [B,1]`. Shared runners add conservative
forces and stress. CPU construction or checkpoint loading does not imply CPU
execution support. MACE and AIMNet2 numerical routes use CUDA; SevenNet and UMA
have selected CPU coverage, while real compiled family integration is qualified
on CUDA. Consult the selected execution's support declarations for the route used.

## MACE

The implementation supports the MACE-MPA-0 topology. `MACEConfig` describes its
element set, irreducible representations, interaction depth, radial functions,
cutoff, normalization, calibration and optional pair repulsion. It does not
represent every architecture distributed under the MACE name.

MACE uses float32 neural weights and geometry, with float64 calibrated energies.
The maintained converter transfers the source's numerical tables and normalizes
accepted source weights to float32. See the
[conversion precision policy](converting_models.md#precision-policies).

### MACE citations

Reference implementation: [ACEsuit/mace](https://github.com/ACEsuit/mace).

- Architecture: Ilyes Batatia, Dávid Péter Kovács, Gregor N. C. Simm,
  Christoph Ortner, and Gábor Csányi,
  [MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields](https://arxiv.org/abs/2206.07697), NeurIPS 2022.
- MACE-MPA-0 checkpoint: cite Batatia et al.,
  [A foundation model for atomistic materials chemistry](https://arxiv.org/abs/2401.00096),
  as requested by the upstream
  [foundation-model repository](https://github.com/ACEsuit/mace-foundations).
  The catalog's `mace-mpa-0` selects the medium MACE-MPA-0 release; this is distinct
  from other MACE-MP, MACE-OMAT, and MACE-MATPES checkpoints.

Use the [upstream model listing](https://github.com/ACEsuit/mace-foundations#models)
to obtain the checkpoint and its applicable terms.

## UMA

The implementation supports conservative spectral/gated UMA with
`0 <= mmax <= lmax <= 4`. Grid feed-forward networks and direct-force heads are
unsupported. Every system must contain at least one atom; zero neighbor edges
are allowed.

### Tasks, charge and spin

Supply one int32 scalar `task_index` for the entire batch. Resolve a name with
`model.config.task_index(name)`; an unknown name raises `ValueError`. Public task
names, conditioning slots and readout slots are separate checkpoint mappings.
Do not infer one from another.

Native charge and spin use int32 `[B]`, one value per system. With
`auto_convert_inputs=True`, shared preparation also accepts declared `[B,1]`
and integer or real source dtypes. It rejects nonfinite, fractional or
unrepresentable values before integer conversion. Configured scientific domains
remain model-owned.
Public `spin` means `2S`; the core converts it to multiplicity `2S + 1` once.
`spin=-1` is the unset sentinel and maps to multiplicity zero.

Omission uses the model's live task-selected defaults. With conversion enabled,
`None` is treated as omission for these optional fields; strict native input
preparation rejects `None`. Explicit zero is a value, not omission. Changing optional-field presence can
select another compiled input variant; it does not fill defaults in shared
preparation. Converted checkpoints preserve
source defaults. A new `UMAConfig` has one task named `"default"` and identity
mappings and calibration; its charge default is zero, with multiplicity one for
`omol` and zero for other tasks.

`charge_balanced_channels` is `()` or `(0,1,2)`. A new configuration defaults to
`(0,1,2)`; absent or null source metadata selects no correction. Converted dataset
embeddings preserve `dataset_emb_grad`, which defaults to false when absent.
Frozen embeddings still affect predictions.

### Energy and training behavior

Neural computation uses float32; references and energy accumulation use float64.
A task's normalizer offset is added once per system. The atomic decomposition
shares that offset among the atoms, so its sum agrees with total energy within
floating-point rounding.

In evaluation mode, composition embeddings depend on element fractions.
Replicating a composition preserves those fractions. Charge, spin and task are
separate inputs. Training can apply composition dropout, MoLE dropout and random
rotations about the edge axis. Replicated structures need not receive identical
stochastic embeddings. Choose the mode before building a runner.

### Merge MoLE for a fixed composition

`merge_mole` replaces the mixture of experts with an independent dense model for
one composition and conditioning choice. The result is frozen and in evaluation
mode; the source model is unchanged.

This continuation uses `model` and `batch` from the complete UMA example in
[Prepared execution](prepared_execution.md). The source must be unmerged.

```python
merged = model.merge_mole(
    atomic_numbers=batch["atomic_numbers"],
    charge=batch["charge"][0],
    spin=batch["spin"][0],
    task_index=batch["task_index"],
)
assert not merged.training
assert all(not parameter.requires_grad for parameter in merged.parameters())
```

Every later system must have the same normalized element fractions, charge,
normalized spin multiplicity and task. Atom count, positions, topology and batch
size may vary. Equal element sets alone are insufficient. The caller enforces
this condition; the model does not check a chemistry fingerprint on every call.
Native checkpoints preserve the merged representation without recovering expert
weights. Use an unmerged model for training.

### UMA citations

Reference implementation: [FAIR Chemistry/fairchem](https://github.com/facebookresearch/fairchem).
Cite Brandon M. Wood et al.,
[UMA: A Family of Universal Models for Atoms](https://arxiv.org/abs/2506.23971),
for the UMA architecture and pretrained models.

The catalog entries `uma-s-1p2p1-omat` and `uma-m-1p1-omat` select the small
1.2.1 and medium 1.1 checkpoints for the OMAT task. Obtain these separately
from the [official UMA model card](https://huggingface.co/facebook/UMA), retaining
the checkpoint version and the terms provided with it, including the
[FAIR Chemistry License](https://huggingface.co/facebook/UMA/blob/main/LICENSE).
The MIT license of incorporated fairchem source does not set the license of
UMA weights.

## SevenNet

SevenNet consumes the same canonical sender-to-receiver COO layout as MACE and
UMA. Its internal angular convention is handled by the implementation; callers
must not reverse endpoints or negate geometry to match upstream internals.

A nonempty `config.task_names` tuple requires an int32 scalar `task_index` in
`[0, num_tasks)` on the model device, including when that tuple contains only
one name. Empty `task_names` selects the implicit-task route, which rejects a
task selector. `lmax_node` and `lmax_edge` may be `-1` to inherit the model angular
limit, or a supported nonnegative value. The cutoff configuration is stored as part of `SevenNetConfig`; its default is
a polynomial of order six. The helper type used internally is private.

### SevenNet citations

Reference implementation: [MDIL-SNU/SevenNet](https://github.com/MDIL-SNU/SevenNet).
Cite Yutack Park, Jaesun Kim, Seungwoo Hwang, and Seungwu Han,
[Scalable Parallel Algorithm for Graph Neural Network Interatomic Potentials in Molecular Dynamics Simulations](https://doi.org/10.1021/acs.jctc.4c00190),
for SevenNet and the SevenNet-0 and SevenNet-l3i5 models.

Also cite the publication for the checkpoint used, following the
[upstream citation guide](https://github.com/MDIL-SNU/SevenNet/blob/main/docs/source/cite.md):

| Catalog checkpoint family | Additional publication |
| --- | --- |
| SevenNet-MF-OMPA | Jaesun Kim et al., [Data-Efficient Multifidelity Training for High-Fidelity Machine Learning Interatomic Potentials](https://doi.org/10.1021/jacs.4c14455) |
| SevenNet-Omni, Omni-i8, Omni-i12 | Jaesun Kim et al., [Optimizing Cross-Domain Transfer for Universal Machine Learning Interatomic Potentials](https://doi.org/10.1038/s41467-026-70195-8) |
| SevenNet-Nano (4.5, 5, 5.5, 6) | Sangmin Oh et al., [A Lightweight Universal Machine-Learning Interatomic Potential via Knowledge Distillation for Scalable Atomistic Simulations](https://doi.org/10.1021/acs.jcim.6c01103) |
| SevenNet-OMAT | The SevenNet architecture paper above; consult the checkpoint documentation for its OMat24 training-data references. The upstream citation guide does not list a separate SevenNet-OMAT model paper. |

Checkpoint sources and terms are provided in the upstream
[pretrained-model guide](https://github.com/MDIL-SNU/SevenNet/blob/main/docs/source/user_guide/pretrained.md).

## AIMNet2 and AIMNet2-NSE

AIMNet2 uses matrix neighbors and neighbor-minus-center vectors. Each matrix row
contains its valid neighbors first, followed by padding. It does not accept an
interior invalid entry within `num_neighbors`.

Total `charge` is required as native float32 `[B]`; fractional charge is supported.
NSE additionally requires float32 `[B]` public `spin = 2S = alpha - beta`; its
charge channels are `(charge + spin)/2` and `(charge - spin)/2`. Declared `[B,1]`
and integer or real source dtypes require `auto_convert_inputs=True`. Base AIMNet2
ignores optional spin conditioning.

Both variants expose float32 `charges [N]` and `spin_charges [N]` as selectable
outputs. Base AIMNet2 returns zeros for `spin_charges`. AIMNet2-NSE predicts
them. The charge correction is regularized, so predicted charge totals and NSE
spin totals can differ from their conditioning values.

### Optimized inference

Both variants support [optimized execution](running_models.md#run-aimnet2-with-matrix-neighbors)
with 16 feature channels, 16 shifted-Gaussian radial functions, 12 vector
combinations, a cosine cutoff, and three interactions. Use contiguous FP32
state and FP32 floating-point inputs with CUDA autocast disabled. Use a
[CUDA environment](installation.md) with NVIDIA CUTLASS DSL.

Dispatch accepts compute capabilities 8.0, 8.6, 8.9, 9.0, 10.0, 10.3 and 12.0.
It uses a device-specific profile where available and a compute-capability
default for unlisted devices. The H100 80 GB HBM3 profile requires 132 SMs.
To check numerical accuracy and performance on your GPU and compiler stack,
follow the
[qualification guide](release_operations.md#qualify-aimnet2-optimized-inference).

The optimized execution is a frozen snapshot for inference with first input
derivatives, including forces and stress. Pass `compile_derivatives=True` to
`make_predictor` to compile the derivatives with the forward. Use canonical
execution for parameter training or when optimized preparation is unavailable.

The CuTe kernels use 32-bit offsets for ordinary batches and switch to
64-bit offsets when a large tensor needs them. Atom IDs remain 32-bit
integers. Available GPU memory usually determines how many atoms fit,
especially when computing forces and stress.

In the forward pass, each CUDA thread block stages one padded row of the
neighbor matrix in shared memory. The predictor uses canonical execution
for a batch if the matrix is empty, a row is too wide for shared memory, or
the number of blocks exceeds the CUDA grid limit. Execution reports describe
the backend selected at setup. The
[capacity runner](benchmarks.md#compare-aimnet2-canonical-and-cute-efs) records
the backend observed for each measured batch.

The kernels accept the atom count at runtime. Batches can reuse compiled
kernels as the number of atoms changes. The first batch that needs 64-bit
offsets can trigger compilation, as can a new neighbor matrix width. The
width includes padding and determines how much shared memory a row needs.
Compiled kernels stay cached for the life of the process. For variable
batches, choose a few widths that cover the observed neighbor counts and use
the smallest one that fits each batch. Keep `num_neighbors` equal to the
actual counts.
PyTorch can still select a new [compiled variant](compiled_calculations.md#understand-state-and-variants).

The optimized snapshot owns model state. For NSE wB97M member 0,
it also holds about 3 MiB of additional weights on the GPU. See the
[release guide](release_operations.md#diagnose-aimnet2-nse-compilation) for the
allocation details.

### AIMNet2 citations

Reference implementation: [Isayev Lab/AIMNetCentral](https://github.com/isayevlab/aimnetcentral).

- AIMNet2: Dylan M. Anstine, Roman Zubatyuk, and Olexandr Isayev,
  [AIMNet2: A Neural Network Potential to Meet your Neutral, Charged, Organic, and Elemental-Organic Needs](https://doi.org/10.1039/D4SC08572H),
  Chemical Science 2025.
- AIMNet2-NSE: Bhupalee Kalita et al.,
  [AIMNet2-NSE: A Transferable Reactive Neural Network Potential for Open-Shell Chemistry](https://doi.org/10.1002/anie.202516763).
  Cite this additional reference when using the NSE architecture or checkpoints.

The checkpoint catalog includes wB97M member 0 for both variants. Select NSE
explicitly when running catalog tools. See
[checkpoint conversion](converting_models.md#convert-aimnet2-and-aimnet2-nse)
for both identifiers. Consult the
[base model card](https://huggingface.co/isayevlab/aimnet2-wb97m-d3) and the
[upstream model guide](https://isayevlab.github.io/aimnetcentral/models/guide/)
for model-specific sources, ensemble members, citations, and weight terms.

## Shared numerical references

The element-aware Agnesi radial transform follows the MACE convention, whose
reference is [ACEpotentials.jl: A Julia implementation of the atomic cluster expansion](https://doi.org/10.1063/5.0158783).
The covalent-radius table matches ASE's tabulation of Cordero et al.,
[Covalent radii revisited](https://doi.org/10.1039/B801115J), including ASE's dummy
and missing-value placeholders. These references credit the mapping and numerical
data separately from model architectures and incorporated-source notices.
