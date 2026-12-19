# Units and conventions

This reference defines the shapes, units, geometry and derivative rules used by
native models and shared runners. Use it when preparing a batch or composing an
energy. [Model architectures](model_families.md) adds architecture-specific
conditioning and representation requirements. [Prepared execution](prepared_execution.md)
describes state ownership and callable lifetime.

The caller supplies structures, neighbors and consistent units. A raw
`model(inputs, halo=None)` call consumes prepared tensors and returns direct
outputs. It does not construct neighbors or differentiate energy. Shared runners
prepare geometry and resolve a `PotentialRequest` through `model.spec`.

Use Å for positions and cells, eV for energy, and elementary charge for charge.
Models does not detect or convert another unit system. These conventions do not
establish the physical accuracy of an untrained model.

## Shapes and devices

`N` is the atom count, `B` the system count, `E` the directed edge count, and `K`
the matrix neighbor width. Tensors used together must be on the model device.
The maintained built-ins use int32 prepared connectivity and grouping indices.
Shared geometry helpers consume numerical geometry as float32. A custom model's
declarations and chosen helpers determine its supported representations.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `atomic_numbers` | `[N]` | Supported atomic numbers; zero is not an atom |
| `batch_idx` | `[N]` | Nondecreasing system labels |
| `batch_ptr` | `[B+1]` | Atom boundaries, from zero to `N` |
| `positions` | `[N,3]` | Cartesian positions in Å |
| `cell` | `[B,3,3]` | Row lattice vectors in Å |
| `pbc` | `[B,3]` | Boolean periodic-axis flags |
| `edge_index` | `[2,E]` | COO source and destination indices |
| `edge_shifts` | `[E,3]` | Image offsets aligned with COO columns |
| `edge_vectors` | `[E,3]` | Complete destination-minus-source vectors |
| `edge_distances` | `[E]` | Optional distances aligned with COO columns |
| `neighbor_matrix` | `[N,K]` | Neighbor indices for each central atom |
| `num_neighbors` | `[N]` | Valid prefix length in each matrix row |
| `neighbor_matrix_shifts` | `[N,K,3]` | Image offsets aligned with matrix entries |
| `matrix_vectors` | `[N,K,3]` | Complete neighbor-minus-center vectors |
| `matrix_distances` | `[N,K]` | Optional distances aligned with matrix entries |

The maintained raw cores require `batch_ptr`. Runners can derive it from an explicit
`num_systems` or sorted labels. Supply a pointer or count to retain trailing empty
systems. Empty systems are supported where the architecture permits them; UMA
requires at least one atom per system. Zero-system execution is not established.

## Declared inputs and conversion

Each `TensorSpec` declares its shape, concrete `native_dtype`, quantity and unit.
Shared `prepare_inputs(model, batch, *, auto_convert_inputs=False)` returns a new
shallow mapping and reuses tensors that need no change. It prepares declared
model fields and leaves raw geometry to geometry helpers. It never moves a tensor
to another device or supplies a scientific default.

Runner factories and built-in runner conveniences also accept
`auto_convert_inputs=False`. The default requires native declared representations.
Opting in permits only alternatives in `convertible_shapes` and
`convertible_dtypes`. Both declarations default to empty tuples. Output tensors
cannot declare input conversions.

| Conversion category | Dtypes |
| --- | --- |
| `"int"` | `int8`, `int16`, `int32`, `int64`, `uint8` |
| `"real"` | `float16`, `bfloat16`, `float32`, `float64` |

Boolean, complex and other dtypes require explicit concrete declarations. A
declared conditioning conversion from `[B,1]` to `[B]` does not permit arbitrary
reshaping: the initial converter supports only that conditioning reshape, and
rejects `[1,B]`. Floating casts preserve
autograd connections. Before integer conversion, preparation checks the original
values for finiteness, integrality and representability, even when optional value
diagnostics are disabled.

Omitted fields remain omitted. With conversion enabled, `None` can become absence
only when the declaration permits omission. The model selects defaults and
validates their scientific meaning. UMA uses int32 `[B]` charge and public spin
`2S`; it selects live task defaults before converting spin to multiplicity once.
AIMNet2 charge uses float32 `[B]` and can be fractional. Its NSE spin input also
uses float32 `[B]`.

Preparation applies to the example batch and every subsequent batch before
compiled-variant selection. A successful conversion does not establish that a
value is physically meaningful or supported by a particular checkpoint.

## COO geometry

Row 0 of `edge_index` contains sources and must be nondecreasing. Row 1 contains
destinations; destination order within a source group is unrestricted. For edge
`e`,

```text
v[e] = positions[destination[e]] - positions[source[e]] + image_shift[e]
```

Both endpoints belong to the same system. Keep endpoints, vectors, distances and
image offsets aligned, including distinct images of the same pair. Enabled value
diagnostics reject unsorted sources. Helpers never sort runtime inputs, and
disabling diagnostics does not change the ordering contract.

With a cell, `edge_shifts` contains integer lattice offsets and
`image_shift = edge_shifts @ cell` for the edge's system. Without a cell, shifts
contain floating Cartesian translations in Å. Omitted shifts mean zero.

`coo_geometry` uses positions with shifts by default. Select
`mode="independent_edges"` to supply complete `edge_vectors` instead. Do not
combine independent vectors with positions or shifts. Independent-vector
derivatives redistribute edge gradients to atoms and form edge virials. Use
position-based geometry for an external term that also depends on positions or
the cell directly.

Toolkit's `neighbor_list [E,2]` is adapted at the wrapper boundary. Filtering and
layout adaptation must preserve alignment. Models keeps its own COO convention.

## Matrix geometry

Each matrix row identifies a central atom, and each valid entry identifies a
neighbor. Its vector is
`positions[neighbor] + image_shift - positions[center]`.

In row `i`, the first `num_neighbors[i]` entries must all be valid atom indices.
Their order is unrestricted. Padding follows that counted prefix; a padding or
invalid entry inside it violates the contract. This remains true when optional
diagnostics are disabled. The geometry helper's ability to mask individual
entries does not extend the model's supported inputs.

Matrix shifts use the same lattice or Cartesian translation rule as COO shifts.
Padding contributes nothing. Repeated neighbors with distinct image shifts
remain distinct entries.

## Prepared geometry fields

Use the geometry helpers to obtain a `GeometryContext`. Its supported fields are
`mode`, `positions`, `cell`, `edge_index`, `edge_vectors`, `matrix_vectors`,
`batch_idx`, `batch_ptr` and `pbc`. Differentiation targets and reporting helpers
are private. Direct dataclass construction is unsupported.

Compute external coordinate terms from `geometry.positions` and cell terms from
`geometry.cell`. Preparation may create a differentiation target owned by the
calculation. Using the original unprepared coordinates could leave a term
disconnected from that target.

Geometry preparation preserves existing differentiable coordinate graphs,
including nonleaf and float64 inputs. When it needs a target and the supplied
input does not require gradients, it creates an independent float32 target
without mutating the caller. Consumed geometry is float32; gradients back to a
float64 caller retain that caller's dtype.

Shared runners support zero or one neighbor relation. A model may describe
several relations, but a caller-owned calculation must prepare those relations.

## Outputs and derivatives

| Output | Shape | Unit | Dtype |
| --- | --- | --- | --- |
| `energy` | `[B,1]` | eV | Declared by the architecture |
| `atomic_energies` | `[N]` | eV | Declared by the architecture |
| Derived `forces` | `[N,3]` | eV/Å | float32 |
| Derived `stress` | `[B,3,3]` | eV/Å³ | float32 |
| AIMNet2 `charges`, NSE `spin_charges` | `[N]` | elementary charge | float32 |
| PET `neighbor_overflow` with adaptive cutoffs | `[B]` | — | bool |

Conservative forces are `-dE/dpositions`. Stress is tensile-positive: the energy
derivative under symmetric affine deformation of positions and cell, divided by
the original absolute cell volume. Derived stress requires a cell and finite
positive volume for active systems. When PBC flags are omitted, all supplied
cells must meet that volume requirement. A direct stress output acquires no new
cell requirement.

`derive` differentiates one supplied total `[B,1]` energy before reporting masks.
`resolve_outputs` applies declared recipes and returns exactly the requested
names in sorted order. It differentiates each shared source once and adds each
declared contribution once. Contribution declarations and tensors must use
float32. Their tensors must already have their final units and geometry device.
A calculation assembling a higher-precision
term must cast it explicitly before resolution; the resolver does not cast it.
That explicit cast can preserve the term's parameter gradients.

`resolve_outputs` applies the stress mask once. A system with no periodic axes
reports zero stress. Any periodic axis keeps the complete tensor. Omitted PBC
applies no mask. Fully nonperiodic systems can use singular cells on this masked
route.

`create_graph` controls whether derivatives remain differentiable.
`retain_graph` controls whether saved energy intermediates survive the final
autograd source group. `None` follows `create_graph`; `False` releases saved
intermediates after the final source group. Keeping returned tensors connected does not by itself
guarantee that an arbitrary later backward is supported.

An energy independent of a coordinate or strain target produces a zero
derivative for that target. This includes an isolated atom in an edge-only
energy. External coordinate terms can still produce forces with no neighbors.
With `create_graph=True`, zero derivatives retain the connections needed for
supported backward operations. A zero result does not verify the application's
intended geometry graph.

## Supplied distances

A predictor with `compile_derivatives=False` uses supplied independent-COO
`edge_distances` and preserves their caller graph. That graph must express the
intended relation to `edge_vectors` for energy-derived forces or stress. Repeated
calls retain it without accumulating caller `.grad` fields.

Training runners and predictors with `compile_derivatives=True` reject supplied
distances for derived outputs. Compute distances inside the forward passed to
`compile_calculation`. Requests needing no energy derivatives may use supplied
distances. Enabled diagnostics probe values and graph behavior; they cannot
prove an arbitrary distance Jacobian correct.

## Precision and validation

The maintained built-ins use float32 neural weights and consumed geometry.
Energy references, calibration and reduction retain architecture-defined
precision. Their constructors do not follow a float64 default dtype for neural
weights.

Calls such as `.double()` or `.half()` on a maintained native model are rejected before the
model changes. If the model is inside a larger module, a failing cast can leave
earlier sibling modules changed. The enclosing operation is not transactional.

Structural checks remain active. `validate_inputs=True` adds eager value
diagnostics. Required safety checks before integer narrowing are independent of
that option. Compiled numerical execution avoids data-dependent host checks;
callers must preserve the contract when diagnostics are disabled. Validation
does not construct neighbors or repair a graph.

The current architectures reject non-`None` halo contexts. Distributed numerical
execution is not yet supported.
