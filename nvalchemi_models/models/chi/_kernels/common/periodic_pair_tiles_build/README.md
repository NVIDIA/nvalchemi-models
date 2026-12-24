# Periodic pair-tile build

Entry module `periodic_tiles_build.py` (`common/periodic_pair_tiles_build/`), function `run(...)` (22 positional arguments; table below). Companion: `arch_gate.py`.

## What it computes
The tile-sparse tables the periodic dense attention reads, built for one dense envelope `prm = [c1, alpha, beta, m]` of one periodic structure. Atoms are tiled into 128-row by 32-column tiles; a tile is kept when its atoms can have an image pair inside `c1` (conservative box test). For a pair (i, j) every lattice image `L` with `d = |pos_i - pos_j - L cell|` inside `c1` has weight `b = m (1 - env(d))`, `env(d) = (1 - (d / c1)^alpha)^beta`. Images with `d <= c1 - delta` (core) are summed into one entry per pair, `lb`, the log of the summed core weights in log2 units (`-1e30` without a core image); images in the shell `c1 - delta < d < c1` become band entries `(pair, t, b)` with the taper `t = 1 - u^2 (3 - 2u)`, `u = (d - (c1 - delta)) / delta`. The attention over these tables is `periodic_dense_attention_forward`. Called from `_backends/cute/periodic_dense/route.py` (`PeriodicDenseStep._tiles_prepare`, `CapturedTableStep._tiles_stage`) through `tiles.build`. Reverse mode: `periodic_pair_tiles_build_backward`.

## Inputs and outputs
N = rows (a multiple of 128 at the call sites), TR = ceil(N / 128), CAPT / CAPE = kept-tile and band-entry capacities.

| name | shape | dtype | meaning |
|---|---|---|---|
| `pos` | (1, N, 3) | fp32 | positions |
| `cell`, `inv` | (1, N, 3, 3) | fp32 | cell and inverse per atom (only atom 0 is read) |
| `pbc` | (1, N, 3) | fp32 | 0 / 1 flags (atom 0) |
| `amask`, `sid` | (1, N) | int32 | live atoms, sample id |
| `prm` | (4,) | fp32 | `[c1, alpha, beta, m]` |
| `delta` | scalar | | taper width |
| `n_rows`, `shift_nb`, `cap_t`, `cap_e`, `band_hint` | | | accepted, not read: sizes come from the tensors |
| `tile_rowptr` | (1, TR + 1) | int32 | tile CSR row pointers |
| `tile_cols` | (1, CAPT) | int32 | kept column-tile ids |
| `lb` | (1, CAPT, 128, 32) | fp32 | core log-weight per pair of a kept tile |
| `ent_off` | (1, CAPT + 1) | int64 | band-entry offsets per kept tile |
| `ent_pair`, `ent_t`, `ent_b` | (1, CAPE) | int32, fp32, fp32 | band entries (`pair = row * 32 + col`) |
| `counts` | (1, 3) | int32 | `[nnz, n_ent, overflow]` |
| `flag` | (1,) | int32, optional | deferred overflow word |

## Precision
Single class: fp32 tables; the envelope uses fast `log2` / `exp2` approximations in the fill passes (`approx=True` in the source).

## Supported GPUs
One source for every architecture (`FLAT_BUNDLE_CAPS` in `_kernels/_operations.py`: sm100 10.0 and 10.3, sm90, sm80). Programmatic dependent launch is switched off below compute capability 9 (`arch_gate.py`).

## Limits and refusals
- The kernel only sees the first live atom's cell: one sample per call.
- Capacity: on overflow `counts[2] = 1` and writes past CAPT / CAPE are skipped. Without `flag` the true counts remain in `counts`; with `flag` the build writes empty tables (`rowptr`, `counts[0:2]` zero) and adds 1 to `flag` (`test_tiles_build_overflow_clear.py`).
- `tiles.alloc_tables` refuses CAPT above 524,287 (`BundleUnsupported`, code `periodic_tiles_capacity`).
- The route builds for taper width 0.5 only (`_check_pd_delta`, `periodic_dense_delta`).

## Determinism
The source of `periodic_tiles_build.py` contains no atomic instructions. `test_tiles_build_overflow_clear.py` compares tables of builds of the same input with `torch.equal` (flagged against unflagged, a fitting capacity against a larger one), on the fused and the non-fused fill; it is not a repeatability test.

## Notes for maintainers
Band entries of a tile are contiguous (`ent_off`); the attention kernels and `tables_bwd` rely on the entry order inside a tile, documented in the torch oracle `tests/models/chi/kernels/_oracles/periodic_tiles.py` as pair row-major, then shift order. `tile_config` and the launch plan depend on N and CAPE only.
