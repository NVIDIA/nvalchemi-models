# Embedding backward

Entry: `_kernels/sm100/embedding_backward/kernel.py`, `_kernels/sm90/embedding_backward/kernel.py` and `_kernels/sm80/embedding_backward/kernel.py`, each with `run(...)` (38 positional arguments, the names in `FUSED_EMBEDDING_BWD_ARGS` of `_backends/cute/embedding/fused.py`, plus keywords `long_range_from_list` and `dpos_col`). There is no source file in this directory; the arch folder is chosen by the device.

## What it computes
The backward of the layer-0 embedding in one call: layer 0's input-norm backward, the readout gradients, the moments backward (see [`../displacement_moments_backward/README.md`](../displacement_moments_backward/README.md)), the column scatter of the image list and the per-sample strain chain. It returns `dpos`, the per-sample `virial`, `forces = -dpos` and `stress`: the Voigt components (xx, yy, zz, yz, xz, xy) of the virial times `1 / |det cell|`, zero for a singular cell (`|det| / (product of row norms) < 1e-6`, `stress_common.py`). Called through `bwd_run` in `_backends/cute/embedding/fused.py`, which replaces the `readout_bwd`, `moments_bwd` and `col_segsum` stages.

## Inputs and outputs
P = packs, N = atoms per pack, M = P*N, S = samples, D = model width. Shapes not listed are "as built by the caller" in `bwd_run`.

| name | shape | dtype | meaning |
|---|---|---|---|
| `dx0`, `dxn0` | (M,D) | fp32 | residual cotangent; layer-0 norm cotangent |
| `d_nbr_disp`, `dpos_acc` | (P,N,C,3), (P,N,3) | fp32 | cotangents accumulated by the layers |
| `x0`, `occ`, `h_pre`, `p2_pre`, `node_pre` | as the forward | fp32 | forward result and saved state |
| `pos`, `cell` | (P,N,3), 9 values per sample | fp32 | positions, cells |
| `amask`, `sid`, `nbr_col` | | int32 | as in the moments forward |
| `group_mask`, `nbr_disp`, `nbr_dist` | as in the moments forward | fp32 | geometry |
| `tile_rowptr`, `tile_cols` | as in the moments forward | int32 | tile CSR |
| weights (`w_*`, `g_*`, `rbf_*`, `env_params`), `eps`, `list_cutoff` | | fp32 | as in the forward |
| `dpos` | (P, rows per pack, 3) | fp32 | output |
| `virial`, `forces`, `stress` | (S,3,3), (P,N,3), (S,6) | fp32 | outputs |
| `dpos_col` | (NC,3) | fp32 | owned-row mode only: minus the column sum |

## Precision
`bwd_run` raises `ValueError` for any listed fp32 argument that is not contiguous fp32. The sm100 kernel accumulates `dpos` and the virial in fp64 buffers (`acc_pos`, `acc_vir` in `sm100/embedding_backward/kernel.py`).

## Supported GPUs
Folders `sm100` (10.3, 10.0), `sm90` (9.0), `sm80` (8.0), through `_ARCH_DIR_CAPS` in `_kernels/_operations.py`; entries in `ENTRIES` of `_kernels/_layout.py`. The sm90 and sm80 forms take the same 38-argument call (`test_bwd_bundle_signature_is_the_problem_contract`).

## Limits and refusals
Route gates in `fused.py` (`_reason`), as for the forward, plus: wide-group-from-list needs P = 1 and M > 16; owned-row mode needs P = 1, M <= NC and 3*NC < 2**31. Outside them the plan reports a typed refusal.
- `run`, all three archs: `ValueError` for `long_range_from_list` with P != 1 or M <= 16, or a wide cutoff above `list_cutoff`; `RuntimeError` if that check first runs inside a graph capture; `ValueError` for `dpos_col` unless P = 1, M <= NC, 3*NC < 2**31 and no `long_range_from_list`.
- `bwd_run`: `ValueError` if `x0` or `cell` is missing, or `dxn0` / `dpos_acc` is missing without the plan options `fused_embedding_zero_dxn0` / `fused_embedding_zero_dpos_acc`.

## Determinism
Atomic adds (`cute.arch.atomic_add`) appear in `sm100/embedding_backward/direct.py`, `sm80/embedding_backward/kernel.py` and, on sm90, in `moments_rows.py`, `moments_finish_parallel.py` and `owned_queue.py`, so the code does not fix the summation order of those sums. No test in the tree asserts run-to-run equality.

## Notes for maintainers
- `embedding_bwd_outputs` in `_backends/cute/embedding/stage.py` allocates `dpos` and `virial` with `torch.zeros`; keep the callers that read `virial` for samples absent from a batch on zeroed buffers.
- The sm100 row workspaces (`_WSFast`) are views of grow-only buffers made with `torch.empty` (`_grow`); the weight-preparation buffers (`_WPrep`) are `torch.zeros`. Weight caches follow the rules in [`../embedding_forward/README.md`](../embedding_forward/README.md).
