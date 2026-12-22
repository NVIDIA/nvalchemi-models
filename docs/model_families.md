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

### Optimized inference

[Optimized MACE execution](prepared_execution.md#use-optimized-mace-execution)
requires an eligible float32 MACE-MPA-0 model in evaluation mode on a CUDA GPU
with compute capability 8.0 or 9.0. It uses a frozen snapshot, supports energy
and first-order geometry derivatives for forces and stress, and requires CUDA
autocast to be disabled. An unsupported model or GPU causes preparation to fail.

Supply positions and a source-sorted, full reciprocal COO neighbor list with
at least one edge pair on every call. For each edge `(i, j, shift)`, include
`(j, i, -shift)` with the same multiplicity. Graph indices and both signs of
integer image shifts must fit in int32. Use a canonical predictor for zero-edge
graphs. Predictor binding checks reciprocity on the example batch. By default,
later calls rely on the neighbor-list producer to preserve this contract.
An invalid list can be interpreted as a different graph. Load the model with
`validate_inputs=True` to check reciprocity on every call.

Reuse the example batch's species and system-partition tensors unchanged to
use the fixed-system path. Positions and valid neighbor lists may change. To
change the atom count, species, atom order or system partition, supply new
metadata tensors. The predictor uses a live per-batch schedule for those inputs.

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

### Optimized execution on CuTe kernels

On CUDA devices of compute capability 8.x (Ampere) and 9.x (Hopper),
`prepare_execution(model, mode="optimized")` evaluates a frozen snapshot of the
model with CuTe DSL kernels instead of cuEquivariance. Pass the prepared execution
to `make_predictor` in place of the model. The model's own `forward`, and
predictors built from the model, are unchanged and keep the cuEquivariance route.

```python
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.runners import make_predictor

execution = prepare_execution(model, mode="optimized")
predict = make_predictor(execution, batch, PotentialRequest(("energy", "forces", "stress")))
```

The optimized route uses the same weights, inputs and outputs: it returns `energy`
and `atomic_energies`, and the shared runners derive forces and stress from the
energy gradient with respect to `edge_vectors`, which the kernels compute in the
same call. Preparation raises `ValueError` with the reason when the route is
unavailable:

- the configuration must be supported: `lmax_edge` 2 or 3, eight radial basis
  functions, an XPLOR or polynomial cutoff, irrep multiplicities divisible by 32,
  a task-independent energy scale and a fixed message denominator. SevenNet-Omni,
  SevenNet-0 and SevenNet-l3i5 qualify;
- the model must be on a CUDA device of compute capability 8.x or 9.x.

The route returns first derivatives with respect to `edge_vectors` only, and it
has no parameter gradients. It differentiates atomic energies through their
system totals, so a backward pass whose atomic-energy cotangent varies within a
system raises `NotImplementedError`, as does a second derivative. It does not read
`edge_distances`. Use canonical execution for those cases, for training and on CPU.

`NVALCHEMI_SEVENNET_CUTE_PRECISION=accurate` (default `fast`), read when the
execution is prepared, forms edge geometry from float64 vectors, gives pairs
shorter than 2 Å float64 radial weights and accumulates per-edge gradients in
float64. It costs a few percent more time and removes the largest force errors at
near-collision bonds. Both settings stay within the float32 reference's error on
typical structures.

Deviation of the optimized route from canonical execution with the same weights
and inputs, on an H100: a batch of rattled Si (216 atoms), Cu/Ni (108), Si/O (64)
and a water molecule, energy, forces and stress from one predictor call each.
Canonical execution is itself float32, so these are differences between two
float32 evaluations (the largest force component in the batch is 3.4 to 3.8 eV/Å).

| Checkpoint | Precision | Energy, max per atom | Forces, max | Forces, RMS | Stress, max |
| --- | --- | ---: | ---: | ---: | ---: |
| SevenNet-Omni | `fast` | 0.55 µeV | 2.4 µeV/Å | 0.6 µeV/Å | 0.11 µeV/Å³ |
| SevenNet-Omni | `accurate` | 0.55 µeV | 4.3 µeV/Å | 1.0 µeV/Å | 0.10 µeV/Å³ |
| SevenNet-0 | `fast` | 0.20 µeV | 2.9 µeV/Å | 0.7 µeV/Å | 0.06 µeV/Å³ |
| SevenNet-0 | `accurate` | 0.21 µeV | 4.5 µeV/Å | 1.0 µeV/Å | 0.06 µeV/Å³ |
| SevenNet-l3i5 | `fast` | 0.14 µeV | 6.7 µeV/Å | 1.6 µeV/Å | 0.06 µeV/Å³ |
| SevenNet-l3i5 | `accurate` | 0.11 µeV | 7.4 µeV/Å | 1.6 µeV/Å | 0.05 µeV/Å³ |

`accurate` is not closer to the float32 canonical route on such structures: it
moves toward the float64 result, which canonical float32 execution does not
reproduce either. `NVALCHEMI_SEVENNET_CUTE_CUDA_GRAPH=0`, read at preparation,
keeps a repeated neighbor list on eager kernel launches instead of a CUDA Graph
replay.

The route plans its kernels once per neighbor list and reuses the plan while the
list is unchanged. A predictor recognizes an unchanged list by the tensors it is
given: pass the same `edge_index`, `edge_shifts`, `atomic_numbers`, `batch_idx`,
`batch_ptr` and `task_index` tensors between neighbor-list rebuilds, and replace
them (or update them in place) when the list changes. The plan is then reused
without comparing the lists and, with `fast` precision, without reading anything
back from the GPU. New tensors with equal values are compared once with the
cached plan. `accurate` precision reads back one flag per call, which confirms
that the pairs shorter than 2 Å still fit the float64 set of the plan; otherwise
the plan is rebuilt before the call is evaluated. `validate_inputs=True` compares
the list on every call.

The kernels that process an edge together with its reverse need the exact
periodic image of every edge, which a predictor has when it forms the edge
vectors from positions and `edge_shifts`. With caller-supplied `edge_vectors`,
and when the execution is called directly, the route uses its per-edge kernels.

The first call compiles the kernels for the model architecture, which takes about
2 minutes for SevenNet-Omni on an H100. Compiled kernels are cached on disk, so
only the first process on a machine compiles them; a later process loads them in
under a second. The cache is `compiled/sevennet` under
`NVALCHEMI_MODELS_CACHE_DIR` (default: the platform cache directory of
`nvalchemi_models`). Its entries are machine code that the process runs, so the
directory must belong to you and must not be writable by group or others;
otherwise the cache is off for the process and a `RuntimeWarning` says why.
`NVALCHEMI_MODELS_COMPILE_CACHE=0` turns it off, and
`NVALCHEMI_MODELS_COMPILE_CACHE_MAX_GB` (default 2) bounds its size. A new source
tree, DSL or torch version, or GPU model gets new entries.

A prepared execution owns its snapshot: later updates of the source model do not
reach it, and a new preparation folds the new weights (a few seconds). A repeated
neighbor list is replayed from a CUDA Graph when a second copy of the call's
working memory fits on the device. Large systems use more GPU memory than the
cuEquivariance route, and very large systems are processed in node chunks to bound
it. Neighbor lists need not be symmetric, but the fastest kernels pair each edge
with its reverse. Edges at or beyond the cutoff contribute nothing. The order of
the atoms and edges in the input does not affect the speed: from 100,000 edges on,
the engine processes edges along a space-filling curve through the receiving
atoms, which it derives from the edge vectors.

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
and integer or real source dtypes require `auto_convert_inputs=True`. Base AIMNet2 ignores optional spin and rejects a request
for `spin_charges`.

Raw outputs include float32 `charges [N]` and `spin_charges [N]`. The base model's
raw spin-charge tensor is zero, but only NSE declares it as a selectable output.
NSE's regularized charge redistribution need not match conditioning totals exactly.

### AIMNet2 citations

Reference implementation: [Isayev Lab/AIMNetCentral](https://github.com/isayevlab/aimnetcentral).

- AIMNet2: Dylan M. Anstine, Roman Zubatyuk, and Olexandr Isayev,
  [AIMNet2: A Neural Network Potential to Meet your Neutral, Charged, Organic, and Elemental-Organic Needs](https://doi.org/10.1039/D4SC08572H),
  Chemical Science 2025.
- AIMNet2-NSE: Bhupalee Kalita et al.,
  [AIMNet2-NSE: A Transferable Reactive Neural Network Potential for Open-Shell Chemistry](https://doi.org/10.1002/anie.202516763).
  Cite this additional reference when using the NSE architecture or checkpoints.

The catalog contains the base wB97M-D3 member 0 checkpoint; it does not contain
an NSE checkpoint entry. Consult the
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
