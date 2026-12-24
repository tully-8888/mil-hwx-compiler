# H17 transformer ops: rms_norm, silu, gelu and elementwise

`rms_norm`, `silu`, `gelu` and elementwise `add`, `sub`, `mul`, `maximum` and
`minimum` on runtime fp16 `[1, C, H, W]` tensors compile to one H17 program of
one to three whole-tensor tasks. The op must be the only one of its program.
Every register follows from the shape.

| Op | Task 0 | Task 1 | Task 2 |
| --- | --- | --- | --- |
| `rms_norm` | PE `s = 1 / sqrt(mean(x * x) + epsilon)` over W | PE `x * s` | with a gamma: PE `* gamma` |
| `silu` | NE `t = exp(-x)` | NE `g = 1 / (t + 1)` | PE `x * g` |
| `gelu`, `SIGMOID_APPROXIMATION` | NE `t = exp(-1.702 * x)` | NE `g = 1 / (t + 1)` | PE `x * g` |
| `gelu`, `EXACT` | NE `t = erf(x / sqrt(2)) / 2` | PE `g = t + 1/2` | PE `x * g` |
| `gelu`, `TANH_APPROXIMATION` | NE `t = tanh(sqrt(2/pi) * (x + 0.044715 * x^3)) / 2` | PE `g = t + 1/2` | PE `x * g` |
| elementwise | PE `x op y` | | |

PE is the Planar Engine, NE the Neural Engine. The surfaces between tasks hold
fp16 in DRAM scratch (BAR 3). gamma and the activation tables sit in the kernel
section (BAR 8). The tables are computed: 33 samples of `2^u` on [0, 1], of
`1/u` at `32/i`, or of the odd function `t` on [0, 4], with straight lines
between them. The task of `1 / (t + 1)` adds the 1 to its input.

## Operands

- `rms_norm` is an op of this compiler, not of Core ML. It takes the arguments
  of Core ML's `layer_norm` without `beta`: `axes` (-1 or 3), a constant
  `epsilon` and an optional constant fp16 `gamma` of W values:

  ```
  tensor<fp16, [1, 1, 512, 768]> y = rms_norm(axes = ax, epsilon = ep, gamma = g, x = x)[name = string("y")];
  ```

  An fp32 `epsilon` rounds to fp32 first and then to fp16. It must be positive;
  one that becomes zero on the way is refused.
- `gelu` takes the three Core ML modes, `silu` only `x`.
- The elementwise ops take two runtime tensors. C, H and W are each equal or 1
  in one of them, so a `[1, C, H, 1]` or `[1, 1, 1, W]` operand repeats.
  Decoded templates and same-shape pairs up to W 256 keep their encoders.

## Limits

- C, H and W up to 65535.
- One row of every channel of all sources and the result ring fit in the 2 MiB
  L2. A task steps W in strips of 32 to 512 columns (256 with two sources, 128
  in the NE table task), so `silu` and `gelu` take up to 8190 channels at W 128
  and above. A source that repeats over H is fetched once, so the L2 holds all
  of its columns when the rows of the result take more than one tile.
- A PE reduction holds 384 channels. The rows of a tensor are contiguous, so
  `rms_norm` counts all `C * H` rows as at most 384 channels times a batch and
  covers any C. `C * H` must split into at most 65535 batches.
- The Linux driver loads at most 256 MiB per segment and 512 MiB per program.
  Both are checked: a surface or the scratch, and the sum of task text, kernel
  section, scratch and surfaces.
- A reduced or repeated row holds one value, but its task keeps width W. The
  driver bounds the last row of a surface at `2 * W` bytes, so the surface
  reserves that much.

## Numerics

Largest error against float64 in the M5 Pro runs below. Relative errors count
results of 2^-10 and more:

| Op | Largest error |
| --- | --- |
| `rms_norm`, with and without gamma | 2.5e-3 relative |
| `silu` | 6.9e-3 absolute, 6.4e-3 relative |
| `gelu`, `EXACT` and `TANH_APPROXIMATION` | 2.0e-3 absolute |
| `gelu`, `SIGMOID_APPROXIMATION` | 4.2e-3 absolute, 5.0e-3 relative |
| `add`, `sub`, `mul` | 4.9e-4 relative, one rounding to fp16 (ties away from zero) |
| `maximum`, `minimum` | exact |

The activation rows cover every finite fp16 x.

- Square, mean and reciprocal root are one task, so `mean(x * x)` never rounds
  to fp16 and a row of 65504 does not overflow. The reciprocal root does round
  to fp16. It is subnormal above an RMS of 16384; the error was 1.5e-3 at 2e4.
- `silu` is 0 for x at or below -10.4, where the true value is above -3.2e-4.
  `gelu` with `SIGMOID_APPROXIMATION` is 0 for x at or below -6.1, where it is
  above -1.9e-4.
- The PE reads infinity and NaN as finite values of 65536 and more, so they do
  not propagate as in IEEE 754. A result of 65520 or more becomes infinite. The
  decoded elementwise templates behave the same.
- A shape with a decoded `silu` template, such as 128x16x16, keeps it. That is
  one table task, off by up to 1.5e-2 and by -1.7e-3 at x = 0.

## Evidence

On an M5 Pro (`Mac17,9`), 525 programs of this encoder ran on
`/dev/accel/accel0`, 2 to 95 times each. Every output was bit-identical across
its runs and inside the errors above. The set has every finite fp16 input of the
activations, rows of zeros, of subnormals and of 65504, the smallest epsilon and
an epsilon of 1, zero, negative, large and tiny gammas, broadcasts of either
operand, 381 random and limit shapes, and loads of exactly 512 MiB. The outputs
of 253 of the programs also equal vane's H17 machine model bit for bit.

`make test-h17-parity` checks tasks, DMA bounds, tables and refusals without a
device.

The PE staging, repeat, reduction, bias and post-operation fields, the NE table
task and the table layout follow aurora-silicon/vane `3176eeb` (MIT).
