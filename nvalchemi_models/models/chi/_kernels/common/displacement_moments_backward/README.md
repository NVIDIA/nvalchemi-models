# Displacement moments backward

Entry module `_kernels/common/displacement_moments_backward/dispatch.py`, function `run(...)` (20 positional arguments). The operation, its formulas and the shared inputs are in [`../displacement_moments_forward/README.md`](../displacement_moments_forward/README.md).

## What it computes
The vector-Jacobian product of the forward moments: given the cotangents `gocc` of `occ` and `gmom` of `moment`, it returns the gradient with respect to the envelope parameters (`deparams`), the list displacements (`d_nbr_disp`) and the positions (`dpos`). Called from `_dm_bwd_launch` in `_backends/cute/embedding/displacement_moments.py` and from the `moments_bwd` stage in `_backends/cute/embedding/stage.py`. Its own derivative is the double backward, `../displacement_moments_double_backward/README.md`.

## Inputs and outputs
The first 15 arguments are those of the forward (same names, shapes and dtypes), through `tile_cols`. Then:

| name | shape | dtype | meaning |
|---|---|---|---|
| `gocc`, `gmom` | (P,N,G,M), (P,N,G,M,3) | fp32 | cotangents of `occ`, `moment` |
| `deparams` | (P,G,3) | fp32 | output: envelope-parameter gradient per pack (the caller sums over packs) |
| `d_nbr_disp` | (P,N,C,3) | fp32 | output: gradient with respect to `nbr_disp` |
| `dpos` | (P,N,3) | fp32 | output: gradient with respect to `pos` |

`want_geom` and `want_params` (0 or 1) select compiled variants of the kernel (`dm_bwd_rect._get` keys on them).

## Precision
Inputs and outputs fp32. The `dpos` and `deparams` sums are formed in an fp64 accumulator and rounded once to fp32 (`fin_kernel` in `dm_bwd_rect.py`).

## Supported GPUs
Blackwell (10.3, 10.0), Hopper (9.0) and Ampere (8.0): `displacement_moments_backward` is registered with `_BW + _HOPPER_AMPERE` in `_kernels/_operations.py`. One source; `NO_PK` is set for capability major below 10, `NO_PDL` and `NO_BULK` below 9 (`dm_bwd_rect._compile`).

## Limits and refusals
- `ContractError` (a `ValueError`) from `chi_contract.check_dm_bwd_full`: the same checks as the forward (dtype, device, contiguity, 16-byte alignment, shapes, G = 2, `P <= 65535`, `P*N <= 699050`), applied also to `gocc`, `gmom`, `deparams`, `d_nbr_disp`, `dpos`.
- `AssertionError` in `dm_bwd_rect.run` unless G = 2, M = 128 and `C % 32 == 0`.

## Determinism
Column and row contributions to `dpos` and `deparams` are added with fp64 atomic adds (`cute.arch.atomic_add` on the accumulator), so the code does not fix the summation order. No test in the tree asserts run-to-run equality of this kernel.

## Notes for maintainers
- `run` allocates its accumulator and box scratch on every call with `torch.empty`; `fin_kernel` writes every element of `dpos` and `deparams`.
- The 20-argument signature must stay in step with `chi_contract.check_dm_bwd_full` and with the double backward's first 17 arguments.
