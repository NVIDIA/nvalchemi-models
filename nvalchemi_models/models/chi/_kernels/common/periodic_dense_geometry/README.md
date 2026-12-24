# Periodic dense geometry glue

Entry module `periodic_tables_glue.py` (`common/periodic_dense_geometry/`), functions `prep`, `grad_finish`, `stress_finish`, `post`.

## What it computes
Small CUDA-core launches around the tiles route of the periodic dense attention.
- `prep` writes the per-atom layout the table build reads: positions (optionally wrapped into the cell by the lattice shift `floor(fractional)` on periodic axes), the cell copied per atom, its inverse (adjugate and determinant in fp64, converted once to fp32), periodic flags as 0 / 1, `amask = (sid >= 0)`, `sid`; it can also zero an int32 and an fp32 buffer (the step's overflow flag and virial).
- `grad_finish` writes `forces = -dpos` and, when an embedding virial is given, `stress = (Voigt(vir_emb) + Voigt(0.5 (virial + virial^T))) / |det cell|` (Voigt order xx, yy, zz, yz, xz, xy; volume floored at 1e-12).
- `stress_finish`: `out = stress + Voigt(0.5 (virial + virial^T)) / |det cell|`.
- `post`: `dpos_acc[:n] += dpos_t`, and with `virial` given, `virial += cell^T @ dcell_t.sum(0)` in one CTA.

Called from `_backends/cute/periodic_dense/route.py`: `glue_layout` (eager) and `CapturedTableStep._body_native` call `prep`; `grad_finish` ends the native captured step. The loader is `_backends/cute/periodic_dense/geometry.py` (`load_glue_backend`).

## Inputs and outputs
`prep(pos, cell, pbc_u8, sid, pos_out, cell_pa, inv_pa, pbc_pa, amask, sid_out, *, wrap=False, zero_i32=None, zero_f32=None)`, A = `sid.numel()`.

| name | shape | dtype | meaning |
|---|---|---|---|
| `pos`, `pos_out` | (A, 3) | fp32 | input and (wrapped) output positions |
| `cell` | (3, 3) | fp32 | one cell, read as 9 values |
| `pbc_u8` | (3,) | uint8 | periodic axes |
| `sid`, `sid_out`, `amask` | (A,) | int32 | sample id in / out, atom mask |
| `cell_pa`, `inv_pa` | (A, 3, 3) | fp32 | cell and inverse per atom |
| `pbc_pa` | (A, 3) | fp32 | 0 / 1 flags |

`grad_finish(dpos, n, forces_out, vir_emb, virial, cell, stress_out)`: fp32 tensors; `stress_out` has 6 values; `vir_emb`, `virial`, `cell` are 3 x 3. `post(dpos_t, dcell_t, dpos_acc, cell, virial=None)`: `dcell_t` holds 9 values per atom.

## Precision
fp32 in and out; the cell inverse uses fp64 with nearest-even operations (`prep`), the virial reduction in `post` is fp64 inside the kernel and added to the fp32 `virial`.

## Supported GPUs
One source for every architecture, compiled for the device it runs on: sm100 (10.0, 10.3), sm90, sm80 (`FLAT_BUNDLE_CAPS` in `_kernels/_operations.py`). The loader maps Hopper to the sm80 declaration (`_TABLE_ARCH` in `geometry.py`); the file is the same.

## Limits and refusals
The functions check nothing themselves. If the module does not load for a kernel-mode CUDA call, the route raises `BundleUnsupported` with code `periodic_dense_kernel_unavailable` (`note_missing_kernel`). The native captured body is used only when `n % 4 == 0` and `grad_finish` exists (`CapturedTableStep._native_prep`).

## Determinism
Each output element of `prep`, `grad_finish` and `stress_finish` is written by one thread; the source has no atomic operations. `post` reduces in a fixed tree in one CTA of 256 threads. Tests: `test_glue_layout_is_bitwise_the_torch_tiles_layout` (`test_pd_eager_geometry_gpu.py`) compares `prep` output bit for bit with the torch layout; `test_glue_wrap_is_the_lattice_shift` (`test_periodic_tables_glue_wrap.py`) checks the wrap.

## Notes for maintainers
`stress_finish` and `post` have no caller in `_backends` of this tree; keep them in step with `grad_finish` if the stress path changes.
