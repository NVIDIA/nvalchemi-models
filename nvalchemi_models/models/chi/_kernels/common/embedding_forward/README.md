# Embedding forward

Entry module `_kernels/common/embedding_forward/entry.py`, function `run(*args, long_range_from_list=False)` (47 positional arguments, the names in `FUSED_EMBEDDING_FWD_ARGS` of `_backends/cute/embedding/fused.py`).

## What it computes
Everything of layer 0 after the image list, in one call: the two-group displacement moments (see [`../displacement_moments_forward/README.md`](../displacement_moments_forward/README.md)), the readout of occupancies and moments, the atomic, charge, spin and dataset embeddings, `x0 = ((node + w_ds[dataset_id[sid]]) + cs) * amask`, and the first layer's input RMSNorm `xn0 = rms(x0) * g_in0`; it also writes the state the backward reads (`occ`, `h_pre`, `p2_pre`, `node_pre`). Called through `fwd_run` in `_backends/cute/embedding/fused.py`, which replaces the `moments` and `readout` stages of the embedding.

## Inputs and outputs
P = packs, N = atoms per pack, M = P*N rows, C = list capacity, S = samples, D = model width, G = 2, NB = 128, HD = 512. Shapes not listed are "as built by the caller" in `fwd_run`.

| name | shape | dtype | meaning |
|---|---|---|---|
| `nbr_disp`, `nbr_dist`, `pos`, `group_mask`, `tile_rowptr`, `tile_cols` | as in the moments forward | | geometry from `geom_prep` |
| `amask`, `sid` | (P,N) | int32 | atom mask; sample id |
| `Z` | (P,N) | int64 | atomic number times the mask (padding 0) |
| `charge`, `spin` | (S,) | fp32 | per-sample charge, spin |
| `dataset_id` | (S,) | int32 | dataset per sample |
| `w_*`, `b_*`, `g_*`, `rbf_centers`, `rbf_widths`, `env_params` | weights | fp32, contiguous | embedding weights from the weight pack |
| `w_ds` | (ND,D) | fp32 | dataset embedding rows already gathered by the group map |
| `eps`, `list_cutoff`, `hp` | scalars | float, float, int | norm epsilon; list cutoff; kernel class |
| `x0`, `xn0_default`, `xn0_hp` | (M,D) | `xn0_default` bf16, `xn0_hp` fp32 | outputs |
| `occ`, `h_pre`, `p2_pre`, `node_pre` | (P,N,G,NB), (M,2*HD), (M,D), (M,D) | fp32 | saved state, outputs |

## Precision
Weights are fp32. `hp` is the kernel class (`_kernel_class`): 1 = high-precision class (`xn0` fp32 plus saved state), 0 = default class without a backward (`xn0` bf16, no saved state), 2 = default class with saved state. `fwd_run` passes a bf16 buffer as `xn0_default` and an fp32 buffer as `xn0_hp`; in the default class the other, unused buffer is arena scratch.

## Supported GPUs
`entry.py` picks by compute-capability major: 9 loads `sm90/embedding_forward/kernel.py` (`run`), 8 loads `sm80/embedding_forward/kernel.py` (`run`), anything else loads `sm100/embedding_forward/kernel.py` (`_run_eager`). The three folders are registered as Blackwell (10.3, 10.0), Hopper (9.0) and Ampere (8.0) through `_ARCH_DIR_CAPS` in `_kernels/_operations.py`. `test_the_fused_embedding_bundles_cache_device_memory_only_in_shared_or_weight_entries` runs per architecture.

## Limits and refusals
Route gates in `fused.py` (`_reason`); outside them the plan takes the unfused route and records `out_of_gated_range`: G = 2, NB = 128, HD = 512; D a multiple of 128 in [256, 4096]; M a multiple of 16 in [16, 131072] with N a multiple of 16; C a multiple of 32 in [32, 1024]; S <= 2**24; at least 110 elements in the table; dense cutoff <= 30 A.
- `long_range_from_list=True`: `ValueError` if a wide group's cutoff exceeds `list_cutoff`; `RuntimeError` if the first check falls inside a graph capture.
- sm90: `RuntimeError` if the weights changed, or were never prepared, inside a graph capture (`sm90/embedding_forward/kernel.py`).
- `fwd_run`: `ValueError` for a non-contiguous argument or a weight that is not contiguous fp32.

## Determinism
None of the three forward kernel files (`sm100`, `sm90`, `sm80` `embedding_forward/kernel.py`) calls an atomic add. No test in the tree asserts run-to-run equality of this kernel.

## Notes for maintainers
- Weight-only preparation (envelope table, readout planes, folded weights) is cached per weight set, keyed on the weights' identity (weak references) and their `_version` counters. Weights must change only through version-bumping operations (`copy_` under `no_grad`, `load_state_dict`, a new tensor); a write through `w.data` is not seen and serves the previous preparation. `invalidate_weight_caches()` drops every such cache (`tests/models/chi/kernels/embedding/test_fused_embedding.py::test_invalidate_drops_the_weight_caches_of_every_loaded_fused_embedding_module`).
- The 47-argument order is checked against the kernel sources by `test_fwd_bundle_signature_is_the_problem_contract`.
