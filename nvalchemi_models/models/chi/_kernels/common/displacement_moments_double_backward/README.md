# Displacement moments double backward

Entry module `_kernels/common/displacement_moments_double_backward/dispatch.py`, function `run(...)` (25 positional arguments). The operation and the shared inputs are in [`../displacement_moments_forward/README.md`](../displacement_moments_forward/README.md); the first-order backward is [`../displacement_moments_backward/README.md`](../displacement_moments_backward/README.md).

## What it computes
The vector-Jacobian product of `displacement_moments_backward` with both of its flags on, so that a force loss (forces from the backward's geometry gradients) can be differentiated once more: given second cotangents `dd_eparams`, `dd_nbr_disp`, `dd_pos` of the backward's outputs, it returns the cotangents of the backward's inputs `nbr_disp`, `pos`, `eparams`, `gocc`, `gmom`. Called from `_dm_launch` in `_backends/cute/training/double_backward.py` (after `enable()` registers it); without it the torch reference `_dm_dbl_bwd_reference` in `_backends/cute/embedding/displacement_moments.py` runs.

## Inputs and outputs
The first 17 arguments are the backward's up to `gmom` (same names, shapes, dtypes). Then:

| name | shape | dtype | meaning |
|---|---|---|---|
| `dd_eparams` | (P,G,3) | fp32 | second cotangent of `deparams` |
| `dd_nbr_disp` | (P,N,C,3) | fp32 | second cotangent of `d_nbr_disp` |
| `dd_pos` | (P,N,3) | fp32 | second cotangent of `dpos` |
| `g2_nbr_disp` | (P,N,C,3) | fp32 | output |
| `g2_pos` | (P,N,3) | fp32 | output |
| `g2_eparams` | (P,G,3) | fp32 | output, per pack |
| `g2_gocc`, `g2_gmom` | (P,N,G,M), (P,N,G,M,3) | fp32 | outputs |

`want_geom` and `want_params` are range-checked only; every output is computed regardless (comment in `dispatch.py`). Of the tile CSR only the last entry of each `tile_rowptr` row is read (index `b * R + R - 1`, where `R` is the row length of `tile_rowptr`; a placement choice for zero-fill stores); `tile_cols` is not read by the kernel.

## Precision
All fp32.

## Supported GPUs
Blackwell, Hopper (9.0) and Ampere (8.0): registered with `_BW + _HOPPER_AMPERE` in `_kernels/_training_operations.py`. One source; `run` sets `NO_PK` below capability major 10 and `NO_PDL` / `NO_BULK` below 9; on Ampere the warp count is capped at `WARPS_SM80` and the 16-byte zero-store variant is not built.

## Limits and refusals
- `ContractError` (a `ValueError`) from `chi_contract.check_dm_dbl_bwd`: the forward's checks plus dtype, contiguity, alignment and shape of every added tensor.
- `ValueError` if M > 512.
- The compiled kernel is keyed on `(G, M, P, N, C, R, warps)` (`R` as above): a new pack shape compiles once.

## Determinism
`g2_pos` and `g2_eparams` are accumulated with atomic adds (`cute.arch.atomic_add` into zero-initialised outputs), so the summation order is not fixed by the code. The work queue is an atomic counter. No test asserts run-to-run equality of this kernel.

## Notes for maintainers
- The first-order backward is asserted bitwise against a recorded kernel call in `tests/models/chi/backends/cute/embedding/test_dm_dbl_bwd.py::test_first_order_backward_is_the_bwd_full_call_bitwise`; that test does not cover this kernel.
