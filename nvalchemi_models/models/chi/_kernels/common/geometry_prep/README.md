# Geometry preparation glue

Entry module `_kernels/common/geometry_prep/geom_glue.py`, functions `atoms`, `overflow`, `finish`, `owned`, `stress_3x3` (each one launch).

## What it computes
Per-step glue of the release pipeline around the list builders, as single launches instead of torch ops.
- `atoms`: from the raw sample id of each atom: the 0 / 1 atom mask (uint8 and int32), the sample id as int32 and int64, positions copied to `pos_out` (optionally gathered from caller positions through `src_pos` / `src_map`), the per-atom head mask and embedding-group mask looked up through the sample's dataset id (the group mask zeroed on padding), a dense-live flag, and optionally dataset id, charge and spin as per-atom values, `Z * mask`, and an int32 dataset table.
- `overflow`: sets bit `s` of an int32 word array for every sample `s` with a row whose image count exceeds `cap`.
- `finish`, `owned`: gather each step's forces, energy and stress into the caller's layout; the energy, forces and stress of an overflowed sample become NaN.
- `stress_3x3`: Voigt `(S,6)` to a symmetric `(S,3,3)`.
Called from `_backends/cute/geometry/prep.py` (`geom.atoms`, the overflow node, `geom_prep_outputs`, `owned_outputs`, `stress_3x3`) and `_backends/cute/runtime.py`.

## Inputs and outputs
A = packed rows, S = samples, H = heads, G = embedding groups. Main arguments of `atoms`:

| name | shape | dtype | meaning |
|---|---|---|---|
| `sid`, `dataset_id` | (A,), (S,) | int32 or int64 | sample id (-1 = padding); dataset id per sample |
| `pos`, `pos_out` | (A,3) | fp32 | positions in / out |
| `head_tab`, `group_tab` | (ND,H), (ND,G) | fp32 | per-dataset head and group masks |
| `amask`, `am32`, `sid32`, `sid64` | (A,) | bool, int32, int32, int64 | outputs |
| `hm`, `hm_masked`, `gm` | (A,H), (A,H), (A,G) | fp32 | outputs: head mask, head mask zeroed on padding, group mask |
| `dl32`, `flag` | (A,), int32 | int32 | dense-live flag; zeroed scratch (`overflow` words) |
| `dense_from` | int | | first dense head index |
| `charge`, `spin`, `dsid`, `atomf`, `z`, `zmask`, `ds32`, `src_pos`, `src_map` | as built by the caller | | optional; `src_pos` and `src_map` go together |

`finish` (forces (P,N,3) or per-slot (P,N,K,3) fp32, `f2p`, energy (S,K) fp64) and `owned` take the packed results and slot indices; `overflow` takes the per-row image counts `cnt`, `sid`, the int32 `words` and `cap`.

## Precision
Forces, positions, masks and stress fp32; energy fp64 (`finish` and `owned` raise `ValueError` otherwise).

## Supported GPUs
Blackwell (10.3, 10.0), Hopper (9.0), Ampere (8.0): `"geometry_prep": _BW + _HOPPER_AMPERE` in `_kernels/_operations.py`. One source.

## Limits and refusals
All `ValueError`:
- `atoms`: index range `max(A * max(H, G, 3), S)` at or above 2**31; `src_pos` without `src_map` or the reverse; `src_pos` not contiguous fp32, or `src_map` not int32 with one entry per row.
- `overflow`: `acc` not int32 or shorter than `words`.
- `finish`, `owned`: wrong dtypes, shapes or contiguity; `overflow` without `sid`; `overflow` not int32 or `sid` not int32 / int64; `owned` per-slot forces not (P,N,K,3).
- `stress_3x3`: input not contiguous fp32 (S,6).

## Determinism
`atoms`, `finish`, `owned` and `stress_3x3` are gathers and copies; each output element is written by one thread. `overflow` uses `atomic_or`, which does not depend on order. `tests/models/chi/kernels/geometry/test_geom_glue_fold.py::test_kernel_glue_outputs_are_bitwise_the_torch_ops` compares `atoms` outputs with the torch ops, bitwise.

## Notes for maintainers
- `flag` (zeroed by `atoms`) is the words array `overflow` or-s into, so `atoms` runs first.
- A padding row takes sample 0's charge and spin times the mask, so a negative value comes out as `-0.0`, as in the torch chain (comment in the test above).
