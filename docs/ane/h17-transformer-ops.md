# H17 transformer ops: rms_norm, silu, gelu, elementwise and matmul

`rms_norm`, `silu`, `gelu`, `matmul` and elementwise `add`, `sub`, `mul`,
`maximum` and `minimum` on fp16 tensors compile to one H17 program. A function
of one op needs no option. A function of several of these ops, such as the
feed-forward block of a language model, compiles with `--schedule linked` to one
program too: one LOAD, one EXEC, and no result passes through the host.

```
mil-hwxc --target H17 --schedule linked --format hwx --mil block.mil --model-root . --output block
```

Every register follows from the shapes. A step is one task, or one task per
chunk of rows:

| Op | Step 0 | Step 1 | Step 2 |
| --- | --- | --- | --- |
| `rms_norm` | PE `s = 1 / sqrt(mean(x * x) + epsilon)` over W | PE `x * s` | with a gamma: PE `* gamma` |
| `silu` | NE `t = exp(-x)` | NE `g = 1 / (t + 1)` | PE `x * g` |
| `gelu`, `SIGMOID_APPROXIMATION` | NE `t = exp(-1.702 * x)` | NE `g = 1 / (t + 1)` | PE `x * g` |
| `gelu`, `EXACT` | NE `t = erf(x / sqrt(2)) / 2` | PE `g = t + 1/2` | PE `x * g` |
| `gelu`, `TANH_APPROXIMATION` | NE `t = tanh(sqrt(2/pi) * (x + 0.044715 * x^3)) / 2` | PE `g = t + 1/2` | PE `x * g` |
| elementwise | PE `x op y` | | |
| `matmul` | with a runtime `transpose_y`: NE turns y, 128 rows per task | for more than 32 rows: PE packs the rows of x by 8 | NE `x @ y`, 128 rows of x per task |

PE is the Planar Engine, NE the Neural Engine. The tables are computed: 33
samples of `2^u` on [0, 1], of `1/u` at `32/i`, or of the odd function `t` on
[0, 4], with straight lines between them. The task of `1 / (t + 1)` adds the 1
to its input.

## Operands

- Tensors have one to four dimensions, `[C, H, W]` from the right; the first of
  four is 1.
- `rms_norm` is an op of this compiler, not of Core ML. It takes the arguments
  of Core ML's `layer_norm` without `beta`: `axes` (the last axis), a constant
  `epsilon` and an optional constant fp16 `gamma` of W values:

  ```
  tensor<fp16, [1, 512, 768]> y = rms_norm(axes = ax, epsilon = ep, gamma = g, x = x)[name = string("y")];
  ```

  An fp32 `epsilon` rounds to fp32 first and then to fp16. It must be positive;
  one that becomes zero on the way is refused.
- `gelu` takes the three Core ML modes, `silu` only `x`.
- The elementwise ops take two runtime tensors, or one and a constant tensor or
  fp16 scalar; for `sub` the constant comes second. C, H and W are each equal or
  1 in one of them, so a `[C, H, 1]` or `[W]` operand repeats.
- `matmul` multiplies the last two axes. x is a runtime tensor, y one or a
  constant. y has the C of x, or 1 and serves every C. `transpose_x` must be
  false.
- A program has one to three inputs and one result, the result of its last op.
  Every other result feeds a later op.
- Decoded templates, same-shape pairs up to W 256 and the decoded constant
  weight `matmul` shapes keep their encoders when they are the only op.

## Where the values live

- Consecutive ops that share their rows run on chunks of rows. The values
  between them stay in the 2 MiB L2 and never reach DRAM.
- A right operand that more than one task of a `matmul` reads is copied to the
  L2 first, in slices of columns if it is too large.
- The rows of x are the run-time kernels of the 16 NE cores. A core takes 8 rows
  whose values alternate. Projections of the same value with the same head
  grouping and pack width share one interleaved copy. The PE can write this
  order directly when the pack is its only reader and covers all rows. For
  example, the scale by gamma in a SwiGLU block can supply both projections.
  A partial pack leaves the original rows available for the tail. Rows above
  4096 values pack by 4, above 8192 by 2 and above 16384 stay in order because
  the kernel of a core ends at 64 KiB.
- The other values between ops hold fp16 in DRAM scratch (BAR 3), which later
  values use again. The left operand of a `matmul` is always in DRAM, where the
  kernel DMA reads it.
- gamma, constant operands and tables sit in the kernel section, whose BAR slot
  follows the surfaces.
- A table task runs on up to 16 NE cores: as many channels at once as the tensor
  has, then strips of columns.
- The engines visit all rows and channels of a tile before the next strip of
  columns, so a tall tile of a large tensor needs a new address translation for
  almost every visit. Ops on whole rows therefore see a tensor as few long
  channels, and a tile or a chunk of rows spans at most 8 MiB of it.
- A graph that needs more tasks this way than a program can hold keeps its
  values in DRAM instead.

## Limits

- C, H and W up to 65535; a row of the left operand of `matmul` up to 32768
  values.
- At most 255 tasks per program. A `matmul` takes one task per 128 rows, 64, 32
  or 16 for the longer rows above, and one per 512 rows that it packs.
- A task steps W in strips of 32 to 512 columns (256 with two sources, 128 in
  the NE tasks) and holds one row of every channel in the L2. A source that
  repeats over H is fetched once, so the L2 holds all of its columns when the
  rows of the result take more than one tile. Only an elementwise op that
  repeats C or H on many channels can miss that.
- A PE reduction holds 384 channels. The rows of a tensor are contiguous, so
  `rms_norm` counts all `C * H` rows as at most 384 channels times a batch and
  covers any C. `C * H` must split into at most 65535 batches.
- The Linux driver loads at most 256 MiB per segment and 512 MiB per program.
  Both are checked: a surface or the scratch, and the sum of task text, kernel
  section, scratch and surfaces.
- A reduced or repeated row holds one value, but its task keeps width W. The
  driver bounds the last row of a source or result at `2 * W` bytes, so a
  surface or a constant reserves that much.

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
| `matmul` | follows the sum below bit for bit |

The activation rows cover every finite fp16 x.

- Square, mean and reciprocal root are one task, so `mean(x * x)` never rounds
  to fp16 and a row of 65504 does not overflow. The reciprocal root does round
  to fp16. It is subnormal above an RMS of 16384; the error was 1.5e-3 at 2e4.
- `silu` is 0 for x at or below -10.4, where the true value is above -3.2e-4.
  `gelu` with `SIGMOID_APPROXIMATION` is 0 for x at or below -6.1, where it is
  above -1.9e-4.
- `matmul` adds in 32-bit fixed point with 16 fraction bits. A product rounds to
  the nearest 2^-16; it counts as 0 when the exponents of its factors add up to
  less than -16. The sum over K is exact, but a partial sum outside +-32768
  stays infinite. The result rounds to fp16 once. So results far below K * 2^-16
  have few correct digits, and operands that large sums need a scale before.
- The PE reads infinity and NaN as finite values of 65536 and more, so they do
  not propagate as in IEEE 754. A result of 65520 or more becomes infinite. The
  decoded elementwise templates behave the same.
- A shape with a decoded `silu` template, such as 128x16x16, keeps it when
  `silu` is the only op. That is one table task, off by up to 1.5e-2 and by
  -1.7e-3 at x = 0.

## Evidence

On an M5 Pro (`Mac17,9`), more than 700 programs of this encoder ran on
`/dev/accel/accel0`, at least twice each. Every output was bit-identical across
its runs and inside the errors above. The set has every finite fp16 input of the
activations, rows of zeros, of subnormals and of 65504, the smallest epsilon and
an epsilon of 1, zero, negative, large and tiny gammas, broadcasts of either
operand, 381 random and limit shapes, and loads of exactly 512 MiB.

- 40 `matmul` programs with 1 to 1100 rows, 1 to 32768 values per row and 1 to
  12 heads.
- 137 graphs: 13 blocks, among them SwiGLU and GELU feed-forward blocks from 1
  to 512 rows and attention scores, and 124 random graphs of 2 to 17 ops. Each
  gave the same bits as its ops compiled and run one by one.
- More than 300 outputs equal vane's H17 machine model or the fixed-point sum
  above bit for bit.

`make test-h17-parity` checks tasks, DMA bounds, tables and refusals without a
device.

The PE staging, repeat, reduction, bias and post-operation fields, the NE table
and matmul tasks, the exchange of C and W, the L2 ports, the dependency words,
the table layout and the fixed-point sum follow aurora-silicon/vane `3176eeb`
(MIT). The packs of rows were found by M5 Pro runs: the output channel group
(`0x40`) of a run-time kernel task counts the rows per core, and a PE result
with the channels interleaved by P needs P in bits 11:8 of its port (`0x4148`).
