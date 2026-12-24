# Cell geometry

Entry module `_kernels/common/cell_geometry/cell_geometry.py`, function `run(...)` (destination passing, used by the release pipeline); `cell_geometry(cell, pbc, sample_id)` is the allocating wrapper.

## What it computes
For every sample the cell, its inverse and the periodicity flags, then the same three broadcast to every atom through the sample id. A cell whose `|det| / (product of row norms)` is below `1e-6` (norms product floored at `1e-6`) is singular: its regularised cell and inverse become the identity and its periodicity flags become false. Atoms with a sample id outside `[0, S)` get the identity cell, identity inverse and no periodicity. Called from the `geom.cell` node of `_backends/cute/geometry/prep.py` (`geom_prep`) and from `_backends/cute/domain_decomposition/geometry.py`. Torch reference: `cell_geometry_reference`.

## Inputs and outputs
S = samples, A = atoms (packed rows).

| name | shape | dtype | meaning |
|---|---|---|---|
| `cell` | (S,9) | fp32 | cell, row-major (the wrapper takes (S,3,3)) |
| `pbc` | (S,3) | uint8 | periodicity (the wrapper takes bool) |
| `sid` | (A,) | int64 (both callers pass int64) | sample id per atom |
| `reg_cell`, `reg_pbc` | (S,9), (S,3) | fp32, uint8 | outputs: regularised cell, flags |
| `cell_pa`, `inv_pa`, `pbc_pa` | (A,9), (A,9), (A,3) | fp32 | outputs: per-atom cell, inverse, periodicity as 0 / 1 |
| `tab` | S * 22 floats | fp32 | scratch, only for S above 512 |
| `src_cell`, `src_mode` | (B,9) fp32, int | | optional cell source, B <= S. Mode 1: copy rows < B into `cell` and use them. Mode 2: the same, with a non-periodic axis replaced by a 300 on the diagonal. Mode 0 or no `src_cell`: use `cell` as given |

## Precision
The determinant, adjugate and inverse are computed in fp64 with round-to-nearest-even operations and stored as fp32.

## Supported GPUs
Blackwell (10.3, 10.0), Hopper (9.0), Ampere (8.0): `"cell_geometry": _BW + _HOPPER_AMPERE` in `_kernels/_operations.py`. One source, no architecture switch.

## Limits and refusals
- `ValueError` for `src_mode` outside {0, 1, 2}, or a `src_cell` that is not contiguous fp32 (B,9) with B <= S.
- `ValueError` for S above 512 without a `tab` of at least `S * 22` floats (S up to 512 uses a shared-memory table).
- The wrapper `cell_geometry` raises `ValueError` unless `supports(...)` holds: CUDA fp32 `(S,3,3)` cell, bool `(S,3)` pbc, int64 sample id, `S > 0`, `sample_id.numel() * 9 < 2**31`.

## Determinism
The kernel source contains no atomic add. For S up to 512 each block rebuilds the sample table in shared memory and block 0 writes `reg_cell`, `reg_pbc` and the `cell` write-back; larger S builds a global table first and gathers per atom in a second launch. No test asserts run-to-run equality.

## Notes for maintainers
- Every output element is written, including for out-of-range sample ids; callers pass uninitialised buffers.
- `ROW = 22` (9 cell, 9 inverse, 3 flags, 22 floats per sample) must match the `S * _ROW` scratch size in `prep.py`.
