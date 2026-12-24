# Fused SwiGLU activation, bf16, Blackwell

Entry: `entry.py`, functions `run_fwd`, `run_bwd`, `run_dbl_bwd` and the generic `run(gu, dh, ddgu, gen_code, entry, layout, y, ygu)` (entry 0 forward, 1 backward, 2 double backward).

## What it computes
The same operation as the fp32 directory `common/mlp_swiglu_high_precision` (`h = silu(a) * u`, its backward and double backward; formulas there), on bf16 operands. It is the MLP activation of gradient-force training: the backward serves the force leg under `create_graph=True` and the outer loss backward, and the double backward is the derivative of the first. Called through `_backends/cute/training/fused_swiglu.py`.

## Inputs and outputs
Same arguments as the fp32 directory, all `(M, I)` views, with dtype bf16: `run_fwd(a, u, h, *, pdl=False)`, `run_bwd(dh, a, u, da, du, *, pdl=False)`, `run_dbl_bwd(dda, ddu, dh, a, u, g_dh, g_a, g_u, *, pdl=False)`.
Layouts for `run` (`layout` argument): 0 `halves` (`a = X[:, :I]`, `u = X[:, I:]` of one `(M, 2I)` buffer) and 1 `planes` (`X.view(2, M, I)[0]` and `[1]`). Inputs and outputs may have different row strides.

## Precision
bf16 operands, fp32 math, one round-to-nearest-even rounding per output. Sigmoid via a fast approximate exponential and reciprocal, `1 - sigma` by subtraction, so a finite `a` never gives NaN or Inf.

## Supported GPUs
Blackwell, compute capability 10.0 and 10.3. `sm90/mlp_swiglu` and `sm80/mlp_swiglu` hold one kernel file each behind the same entry names; other capabilities are not loaded (the route then uses the torch chain).

## Limits and refusals
- 2-D bf16 views, `stride(1) == 1`, row stride a multiple of 8 elements and `>= I`, base 16-byte aligned; `I` a multiple of 128 in [128, 16384] (route range); `1 <= M <= 262140`. Violations in the entry raise `AssertionError`; the route chunks longer inputs by rows.
- `run` with `entry` outside 0..2 raises `ValueError`.
- `pdl` is accepted on every architecture.

## Determinism
Elementwise: each output element is written once, and the source contains no atomic adds.

## Notes for maintainers
Variants (packet width, rows per thread, stride class) compile on an entry's first call, never per `M`; warm up once before CUDA-graph capture.
