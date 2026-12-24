# Periodic pair-tile build backward

Entry module `periodic_tiles_build_bwd.py` (`common/periodic_pair_tiles_build_backward/`), function `run(...)` (26 positional arguments). Companion: `arch_gate.py`.

## What it computes
The reverse of `periodic_pair_tiles_build` (definitions there): the cotangents of the tables, `dlb`, `dent_t`, `dent_b` (from `periodic_dense_attention_backward` or `..._backward_high_precision`), are propagated through the table definition (image distances, envelope, taper) to the atom positions and the cell: `dpos (1, N, 3)` and `dcell (1, 3, 3)`. The torch oracle is `tables_bwd` in `tests/models/chi/kernels/_oracles/periodic_tiles.py`. Called from `PeriodicTileAttn.bwd` in `_backends/cute/periodic_dense/route.py` through `tiles.tables_bwd`, once per layer.

## Inputs and outputs
Inputs `pos` ... `counts` and the table tensors are the build's (same names, shapes, dtypes), plus:

| name | shape | dtype | meaning |
|---|---|---|---|
| `dlb` | (1, CAPT, 128, 32) | fp32 | cotangent of `lb` |
| `dent_t`, `dent_b` | (1, CAPE) | fp32 | cotangents of the band entries |
| `dpos` | (1, N, 3) | fp32 | output, accumulated into (`dpos += ...`) |
| `dcell` | (1, 3, 3) | fp32 | output, overwritten |

`n_rows`, `shift_nb`, `cap_t`, `cap_e`, `band_hint` are accepted and not read (sizes come from the tensor shapes). `tiles.tables_bwd` passes the caller's `dpos` rows and a per-layer `dcell` slot, or makes zero / empty tensors; it raises `ValueError` if a supplied `dpos` or `dcell` is not fp32 contiguous of the right shape.

## Precision
fp32 tensors; partial sums in fp32 scratch (`pI`, `pJ`, `pC`) reduced by a second kernel.

## Supported GPUs
One source for every architecture (`FLAT_BUNDLE_CAPS`: sm100 10.0 and 10.3, sm90, sm80). Programmatic dependent launch is off below compute capability 9 (`arch_gate.py`).

## Limits and refusals
- Allocates its scratch (`torch.empty`, size from N, CAPE) inside `run`; there is no error path of its own in the source.
- One sample per call, with the cell and periodic flags of atom 0 as in the build.
- The route runs it only for the taper width 0.5 (`_check_pd_delta`).

## Determinism
No atomic instructions in `periodic_tiles_build_bwd.py`: per-tile partials go to the scratch `pI`, `pJ`, `pC` and a second kernel (`_reduce_kernel`) sums them into `dpos` (plain read and add) and `dcell` (plain store). No test in `tests/models/chi` asserts bitwise repeatability for this kernel.

## Notes for maintainers
The oracle recomputes the table math from the positions and the cell block by block; any change of the table definition in `periodic_pair_tiles_build` (core / band split, taper, entry order) must be mirrored here and in the oracle.
