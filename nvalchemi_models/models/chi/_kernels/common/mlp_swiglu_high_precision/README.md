# Fused SwiGLU activation, fp32 (high precision)

Entry: `swiglu_elementwise.py`, functions `run_fwd`, `run_bwd`, `run_dbl_bwd` (and the generic `run`); the double backward lives in `swiglu_double_backward.py`.

## What it computes
The gated-MLP activation `h = silu(a) * u`, its backward, and the backward of that backward (the double backward), each as one kernel launch. With `sigma = 1/(1+exp(-a))`, `s = a sigma`, `s' = sigma (1 + a (1 - sigma))`, `s'' = sigma (1 - sigma)(2 + a (1 - 2 sigma))`:

    forward         h    = s u
    backward        da   = dh u s',   du = dh s
    double backward g_dh = dda u s' + ddu s,   g_a = dh (dda u s'' + ddu s'),   g_u = dh dda s'

The double backward is the vector-Jacobian product of the backward with respect to `(dh, a, u)`. The training route `_backends/cute/training/fused_swiglu.py` (`FusedSwiglu`) calls these kernels for the MLPs whose `[gate | up]` buffer is fp32. The bf16 variant is in `sm100/`, `sm90/`, `sm80/` `mlp_swiglu`; those READMEs only list what differs.

## Inputs and outputs
All operands are 2-D `(M, I)` views; `a = X[:, :I]` and `u = X[:, I:]` of one `(M, 2I)` buffer (`halves`).

| name | shape | dtype | meaning |
|---|---|---|---|
| `a`, `u` | (M, I) | fp32 | gate and up pre-activations |
| `h` | (M, I) | fp32 | forward output |
| `dh` | (M, I) | fp32 | cotangent of `h` |
| `da`, `du` | (M, I) | fp32 | backward outputs |
| `dda`, `ddu` | (M, I) | fp32 | cotangents of `da`, `du` (double backward) |
| `g_dh`, `g_a`, `g_u` | (M, I) | fp32 | double-backward outputs |
| `pdl` | keyword | bool | programmatic dependent launch; switched off when compute capability < 9 |

Signatures: `run_fwd(a, u, h, *, pdl=False)`, `run_bwd(dh, a, u, da, du, *, pdl=False)`, `run_dbl_bwd(dda, ddu, dh, a, u, g_dh, g_a, g_u, *, pdl=False)`.

## Precision
fp32 in, fp32 math, fp32 out; each output is stored once and nothing is rounded below fp32. The sigmoid is a fast approximate exponential plus reciprocal, and `1 - sigma` is computed by subtraction, so a finite `a` gives a finite result (exp overflow gives `sigma = 0`, underflow gives `sigma = 1`).

## Supported GPUs
The same source serves Hopper, Ampere (compute capability 8.0 and 9.0) and Blackwell (10.0 and 10.3); there is no per-architecture copy. On compute capability < 9 the thread-block-cluster launch attribute and PDL are turned off at import (`NO_CLUSTER`, `NO_PDL`); the kernels use no cluster feature, so the result does not change. On a device where the kernel does not load, the training route keeps the torch chain.

## Limits and refusals
- Every operand: 2-D, fp32, `stride(1) == 1`, row stride a multiple of 8 elements and `>= I`, base 16-byte aligned; `I` a multiple of 128 in [128, 16384] (the route's range); `1 <= M <= 131070` in the kernel. The entry checks use `assert`, so a violation raises `AssertionError`.
- The route cuts rows into chunks of at most 65536 per launch and, for the double backward, so that element offsets stay below 2^31.
- Double backward: the `(a, u)`, `(dda, ddu)` and `(g_a, g_u)` pairs need one shared row stride and half offset, and `dh` and `g_dh` must be row-contiguous; element offsets must stay below 2^31. Otherwise `ValueError`.
- Generic `run`: a layout other than `halves` (0), or `gu128` (2) for entry 2, raises `ValueError`; an entry outside 0..2 raises `ValueError`.

## Determinism
Elementwise: each output element is written once by one thread, and the kernels use no atomic adds.

## Notes for maintainers
Compiled functions are cached per variant on first use; run one eager call before capturing a CUDA graph. The module keeps no other state.
