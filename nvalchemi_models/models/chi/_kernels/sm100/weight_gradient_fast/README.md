# Fast weight gradient (three bf16 products)

Entry: `entry.py`, function `run` (Blackwell); the Ampere and Hopper directories (`../../sm80/weight_gradient_fast/`, `../../sm90/weight_gradient_fast/`) expose the same `run` signature.

## What it computes
`y = A^T B`, the weight gradient `g^T x` of a linear layer, from fp32 operands. Each operand is split on chip into two bf16 pieces,
`a = ah + al`, `b = bh + bl`, and the result is `ah.bh + ah.bl + al.bh` accumulated in fp32 (the `al.bl` term is dropped).
The training route `FastWeightGradient` (`_backends/cute/training/weight_gradient.py`) calls it for the weight gradients of the bf16w decoder linears, as an opt-in replacement of the fp32 matmul.

## Inputs and outputs
`run(a, b, trans, r, m, n, a_ld, a_off, b_ld, b_off, y)`. `A[i, j] = a[a_off + i*a_ld + j]` (R x M), `B[i, j] = b[b_off + i*b_ld + j]` (R x N); both are read in place, so a row-strided view needs no copy. `y` is written in place.

| name | shape | dtype | meaning |
|---|---|---|---|
| `a`, `b` | flat 1-D, unit stride | fp32 | operand buffers (CUDA) |
| `trans` | scalar | | must be 3 |
| `r`, `m`, `n` | scalars | | reduction length R, output rows M, output columns N |
| `a_ld`, `b_ld` | scalars | | row strides of A and B in elements (>= M and >= N, multiples of 4) |
| `a_off`, `b_off` | scalars | | element offsets of the first row, 0 to 32768 |
| `y` | (M, N) | fp32 | output, row-major, 16-byte rows and base |

## Precision
fp32 inputs and output; bf16 operands of the three products, fp32 accumulation. The route's test bounds the relative error against an fp64 product by 1e-5 (`_BAR` in `tests/models/chi/training/test_weight_gradient_route.py`).

## Supported GPUs
Compute capability 10.0 and 10.3 (`_ACCEPTED_CAPABILITIES` in `_kernels/_operations.py`). Hopper (9.0) and Ampere (8.0) are served by the other two directories through the same registration (`_weight_gradient_operations.py`).

## Limits and refusals
`run` raises `ValueError` for: `trans != 3`; non-fp32 or non-flat `a`, `b`, `y`; a `y` that is not row-major (M, N) with 16-byte rows;
R outside [1, 32768]; M not a multiple of 4 or outside [4, 524288]; N not a multiple of 128 or outside [256, 32768];
R*M, R*N or M*N at 2^31 or more; strides or offsets outside the table above; buffers shorter than the views; bases not 16-byte aligned.
The route handles a mirrored shape (N not a multiple of 128, M a multiple of 128) by swapping `a` and `b` and transposing `y`, and returns `None` (caller keeps the fp32 matmul) for a GEMM outside the admission (`_admits`).

## Determinism
No atomic operations in the sources of the three directories. On Blackwell, K-split partial tiles go to an fp32 workspace and are summed in a fixed order by a second launch (`three_term_persistent.py`). `test_result_is_deterministic` asserts two calls on the same inputs give equal results (on a supported GPU).

## Notes for maintainers
`entry.py` selects `three_term_short_m.py` for M <= 768 and `three_term_persistent.py` otherwise. Compiled kernels are the only state kept between calls. Keep the admission checks of `entry.py`, `_admits` and the sm80/sm90 `run` contracts in step.
Tests: `tests/models/chi/training/test_weight_gradient_route.py`.
