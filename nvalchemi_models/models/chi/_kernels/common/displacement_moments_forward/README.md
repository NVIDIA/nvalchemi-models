# Displacement moments forward

Entry module `_kernels/common/displacement_moments_forward/chi_dispatch.py`, function `run(...)` (17 positional arguments, plus an optional `gbox`).

## What it computes
The layer-0 occupancy and first moment of every atom i, for each of G = 2 embedding cutoff groups and M = 128 Gaussian centres:
`occ[i,g,m] = gm[i,g] * sum_j w(d_ij)` and `moment[i,g,m,:] = gm[i,g] * sum_j w(d_ij) r_ij`, with
`w(d) = exp(-((d - centers[g,m]) / width[g,m])^2 / 2) * (1 - (d / c_g)^alpha_g)^beta_g` for `d < c_g` (else 0) and `(c_g, alpha_g, beta_g) = eparams[g]`; Gaussian terms more than 8 widths from the centre are dropped.
Group 0 sums over the image list (slots with `nbr_dist` below twice `list_cutoff`, `r = nbr_disp`); group 1 sums over every atom of the same sample, `r = pos_i - pos_j`, `d = |r|`. `gm` is `group_mask`. Torch reference: `dm_list_moments_rows_reference` in `_geometry/moments.py`. Called from `_moments_native` in `_backends/cute/embedding/stage.py` and `_dm_fwd_launch` in `_backends/cute/embedding/displacement_moments.py`.

## Inputs and outputs
P = packs, N = atoms per pack, C = image-list capacity, G = 2, M = 128. All tensors are contiguous and 16-byte aligned (`chi_contract._t`).

| name | shape | dtype | meaning |
|---|---|---|---|
| `nbr_disp`, `nbr_dist`, `nbr_col` | (P,N,C,3), (P,N,C), (P,N,C) | fp32, fp32, int32 | image list |
| `pos` | (P,N,3) | fp32 | positions |
| `amask`, `sid` | (P,N) | int32 | atom mask; sample id (-1 on padding) |
| `centers`, `width` | (G,M) | fp32 | Gaussian centres and widths |
| `eparams` | (G,3) | fp32 | envelope parameters per group |
| `group_mask` | (P,N,G) | fp32 | per-atom group mask |
| `list_cutoff`, `want_geom`, `want_params` | scalars | Python float / int (0 or 1) | list cutoff; flags (the caller passes 0, 0) |
| `tile_rowptr`, `tile_cols` | (P,T+1), (P,W) | int32 | tile CSR of the pack |
| `occ`, `moment` | (P,N,G,M), (P,N,G,M,3) | fp32 | outputs, every element written |
| `gbox` | `workspace_floats(P,N)` floats | fp32 | box pre-pass workspace, needed on the box route (N >= 1024, `tile_cols` wider than 4, not the small-row route) |

## Precision
All inputs and outputs are fp32; there is one kernel for both precision classes.

## Supported GPUs
Blackwell (10.3, 10.0), Hopper (9.0) and Ampere (8.0): registered with `_BW + _HOPPER_AMPERE` in `_kernels/_operations.py`. One source serves all of them; the arch switch `NO_PDL` is set from the device capability major (below 9 disables programmatic dependent launch).

## Limits and refusals
- `ContractError` (a `ValueError`) from `chi_contract.check_dm_fwd`: wrong dtype, device, contiguity, 16-byte alignment or shape; G other than 2; `P > 65535`; `P*N > 699050`; `P*N*C*3` above int32; `list_cutoff < 1e-6`; `want_*` outside {0, 1}. Value checks (mask values, `sid` range, `|pos| < 16384`, `width > 0`) run only after `set_value_checks(True)`.
- `ValueError` if the box pre-pass is used and `gbox` is missing, not fp32 or smaller than `workspace_floats(P, N)`.
- The kernel module fixes M = 128 (`dm_fwd_kernel.M`); the host check does not test M.

## Determinism
Each output element is written by the kernel itself (`check_dm_outputs` marks `occ` and `moment` as written); the kernel source contains no atomic add. No test in the tree asserts run-to-run equality of this kernel.

## Notes for maintainers
- The row-chunked caller (`dm_row_chunks`) splits past the int32 extent and passes an empty tile CSR per slice; keep rows independent in that case (`tests/models/chi/backends/cute/embedding/test_dm_row_chunks.py`).
- `workspace_floats` is mirrored by `dm_fwd_workspace_floats` in `stage.py`; `test_dm_fwd_workspace.py` checks they agree.
