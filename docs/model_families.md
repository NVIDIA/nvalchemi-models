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
| `models.pet` | `PETModel`, `PETConfig` | Full directed matrix `[N,K]` | None |

The module paths above are relative to `nvalchemi_models`. Raw calls return
float64 `atomic_energies [N]` and `energy [B,1]`. Shared runners add conservative
forces and stress. CPU construction or checkpoint loading does not imply CPU
execution support. MACE and AIMNet2 numerical routes use CUDA. PET, SevenNet and
UMA have selected CPU coverage. Compiled family integration is qualified on CUDA.
Consult the selected execution's support declarations for the route used.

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

## PET

The Point Edge Transformer (PET) applies attention to each atom and its neighbor
edges, then exchanges information between opposite edges. `PETConfig` defines the
supported elements, transformer layers, cutoff and energy calibration. The native
implementation supports the feed-forward featurizer. PET-MOLS S v1.1.0 requires
the residual featurizer, which is currently unsupported.

Supply a [matrix neighbor list](runtime_contract.md#matrix-geometry) with valid
entries packed at the start of each row. Every valid edge needs a reverse edge
with the opposite displacement, including the opposite image shift for periodic
neighbors. Use `model.spec` to obtain the list cutoff.

PET uses float32 neural computation and float64 calibrated atomic and total
energies. Shared runners derive conservative forces and stress from the energy.
Predictions can depend on orientation by default. Set `rotational_average_order`
to average over a fixed set of rotations and reflections. Higher orders cost
more, and orders above zero require SciPy to build the quadrature.

### Adaptive cutoffs

When `num_neighbors_adaptive` is set, PET chooses a cutoff for each atom within
the configured maximum. `adaptive_sizing` controls how the kept neighbors are
sized.

The default, `"exact"`, keeps every edge inside the adaptive cutoffs and sizes
its tensors to the kept counts on every call. One compiled graph serves changing
neighbor counts, but reading the counts costs one device-to-host copy per call,
which rules out CUDA graphs. Exact sizing does not support
`rotational_average_order` yet.

`"capped"` sizing reserves space for edges up front, based on two limits.
`max_adaptive_neighbors` limits how many neighbors each atom can retain, and
`adaptive_edge_budget` is a per-atom allowance pooled across the batch.
For `N` atoms and input matrix width `K`, PET reserves
`N * min(adaptive_edge_budget, max_adaptive_neighbors, K)` edge rows using the
resolved limits. Unused rows serve as padding. If an atom exceeds its neighbor
limit or the batch runs out of edge rows, PET drops the excess edges and flags
the affected systems.

When both limits are unset, PET's `model.make_predictor` sizes them from its
example batch by default. This call also raises on overflow.

```python
predictor = model.make_predictor(example_batch, request, raise_on_overflow=True)
```

Include `neighbor_overflow` in the prediction request to get one boolean flag
per system. A true flag means the prediction used a truncated edge list.
Rerun that system with larger limits or exact sizing where supported.

Training runners require `adaptive_sizing="exact"` when adaptive cutoffs are
enabled. Capped predictors can still compute forces and stress. Without
adaptive cutoffs, `adaptive_sizing` has no effect.

### Reduce memory use for inference

Optimized PET saves the projected queries, keys and values (QKV) so it can
reuse them during backward. If peak GPU memory limits your system size,
set `save_qkv` to `False` when preparing the execution. This keeps fused
attention enabled and repeats the QKV projection during backward, which
reduces memory use at the cost of extra computation.

```python
from nvalchemi_models.execution import prepare_execution
from nvalchemi_models.runners import make_predictor

execution = prepare_execution(model, mode="optimized", overrides={"save_qkv": False})
predictor = make_predictor(execution, batch, request, compile_derivatives=True)
```

Omit `overrides` or use `{"save_qkv": True}` for the default behavior.
The setting applies to the prepared execution and leaves the source model
unchanged. Only optimized PET accepts `save_qkv`. Unsupported overrides
raise an error.

### PET citations

The upstream reference implementation is [PET in metatrain](https://github.com/metatensor/metatrain/tree/main/src/metatrain/pet).
Cite Sergey Pozdnyakov and Michele Ceriotti's NeurIPS 2023 paper for the original
architecture, [Smooth, Exact Rotational Symmetrization for Deep Learning on Point Clouds](https://arxiv.org/abs/2305.19302).

- For PET-MAD 1.5 or 1.6, also cite Cesare Malosso et al.
  [High-quality, high-information datasets for universal atomistic machine learning](https://arxiv.org/abs/2603.02089).
- For the current UPET architecture, PET-OMat or PET-SPICE, also cite Filippo Bigi et al.
  [Pushing the limits of unconstrained machine-learned interatomic potentials](https://arxiv.org/abs/2601.16195).

For checkpoint-specific citations and pretrained weights, see the
[UPET citation guide](https://github.com/lab-cosmo/upet#citing-upet-models) and
[UPET checkpoint repository](https://huggingface.co/lab-cosmo/upet). Load native
PET safetensors with `load_model` or `PETModel.from_checkpoint`. Upstream PET
weights require a [custom conversion recipe](converting_models.md#write-a-complete-custom-recipe).

## Shared numerical references

The element-aware Agnesi radial transform follows the MACE convention, whose
reference is [ACEpotentials.jl: A Julia implementation of the atomic cluster expansion](https://doi.org/10.1063/5.0158783).
The covalent-radius table matches ASE's tabulation of Cordero et al.,
[Covalent radii revisited](https://doi.org/10.1039/B801115J), including ASE's dummy
and missing-value placeholders. These references credit the mapping and numerical
data separately from model architectures and incorporated-source notices.
