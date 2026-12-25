# Formula-built H16G and H17 convolutions

**MobileNetV1 224 runs on the H17 ANE as one linked program.** On the J700
(Neo, A18 Pro, T8140) the 28-task program compiled by
`tools/h16-mobilenet/mobilenet.py --target H17` with real weights gave top-1
16/16 against the float64 reference, at a host p50 of 1.744 ms per inference
(200 runs, one submit, research harness). See "Device evidence" below. H16G
emits the same network; it has not executed on a J616s yet.

What the backend covers:

- every MobileNetV1 224 convolution: 1x1 at 32..1024 channels, 3x3 depthwise
  at stride 1 and 2, the 3->32 stride-2 stem, all with bias and fused ReLU;
- stride 2 in Apple's zero-skipping sparse kernel form
  ([stride-2 facts](h16-h17-stride2-sparse-kernel-facts.md)); dense stride-2
  kernels hang the H17 engine and are never emitted;
- `--schedule linked`: all layers in one program, intermediates in DRAM
  scratch (slot 3, two ping-pong regions) with the DependencyMode edge;
- on H17, every dense 1x1 and 3x3 stride-1 layer with fp16 weights that fits
  the [limits below](#dense-layers-without-a-recorded-row-h17), built from rules.

Descriptor parity holds for all 38 single-task and two-chain oracles per
target and every kernel section, dense and sparse, matches Apple's SHA-256.

The source facts are the sanitized `research/oracles/{h13,h16,h17}/conv_desc_*.json`
from `research/h16g-h17-conv-oracles`. They contain decoded fields, source MIL,
metadata and hashes, never Apple-produced binary payloads. Implementation uses
our existing MIT-licensed stride-1 packer. Public register names and packed
record grammar are documented by
[coreml_to_ane_hwx](https://github.com/freedomtan/coreml_to_ane_hwx/blob/ce54664e787976b646c450ceabed1731b506a4cd/hwx_dump/h16_register_map.md)
(BSD-3-Clause). No code from unlicensed sources was copied.

## Reproduce

```
make test-h16g test-h17
make test-h13 test-h13-parity test-h17-parity
python3 tools/h16-mobilenet/emit_measured.py build/measured-h16-h17
python3 tools/h16-mobilenet/mobilenet.py build/mn-h17 --target H17 --weights mobilenet_v1_1_224_quant.tflite
build/mil-hwxc --target H16G --format hwx --mil model.mil --model-root model --output out
build/mil-hwxc --target H17 --format hwx --mil model.mil --model-root model --output out
```

H16G's existing default staged path remains available; `--format hwx`
selects the new measured conv backend. H17 routes conv graphs to this backend
and preserves its existing elementwise parity path. The new manifest states
`deviceValidated: false`. Output contains a `program-0.hwx` and its surface
layout in `manifest.json`; weights reside in `__KERN_0`, and the relocation
points there as a 64-bit operand. `__TEXT/__const` contains zeros. The H17
convolution path uses H16-style resource metadata with the H17 architecture
and ISA tags, rather than routing its weight section to elementwise constants.
Legacy corpus-based size caps have been replaced with checks against the
32-bit HWX file-offset representation; no macOS software size cap is imposed.

## Shape formulas and measured schedule

External fp16 NCHW rows are `align64(2*W)`, planes are `row*H`, and allocations
are rounded to 16 KiB. Internal L2 rows are distinct: pointwise uses
`2*min(W,64)`; regular/depthwise 3x3 uses `2*W`. Source stride is
`Cin*internalRow + schedule.sourceSkew`. Result base is input rows times this
stride for standalone forms; resident chains use the measured ping-pong
allocation and cumulative kernel bases. Result stride uses the measured
result-row mode plus skew. In particular a resident depthwise result has a
measured `0x80` skew, not the standalone width-56 skew of `0x40`.

| Geometry (Cin→Cout, square input) | TileHeight | Source skew | Common 0x3c | Executable |
| --- | ---: | ---: | ---: | --- |
| 1x1 64→64 @64 | 64 | 0 | 0x210000 | yes |
| 1x1 32→64 @112 | 112 | 0x50 | 0x231100 | yes |
| 1x1 64→128 @112 | 80 | 0x50 | 0x231100 | yes |
| 1x1 64→128 @56 | 56 | 0x50 | 0x240000 | yes |
| dense 3x3 64→64 @112 | 112 | 0 | 0x200000 | yes |
| depthwise 3x3 C32 @112 | 112 | 0x50 | 0x230000 | yes |
| dense 3x3/s2 3→32 @224 | 112 | 0 | 0x230000 | yes (sparse) |
| depthwise 3x3/s2 C64 @112 | 56 | 0 | 0x210000 | yes (sparse) |
| depthwise 3x3/s2 C128 @56 | 28 | 0x30 | 0x220000 | yes (sparse) |

The round-2 and round-3 rows (MobileNetV1 widths 128..1024 at 56/28/14/7,
stride-2 depthwise C256/C512, bias) are in the table in
`plugins/H16G/Encoding/H16ConvProgram.cpp`. A biased layer without its own
measured row takes the plain row's schedule; the measured bias rows show the
same Common value except 512->1024 @7. On H17 a bias that takes a kernel chunk
past 64 KiB ends that: 512->1024 @14 and @28 never finish with the plain row,
so they are built from the rules below.

The recorded rows cover only square batch-one SAME, unit dilation, dense or
depthwise groups. Bias sets NE `0x4904` bit `0x10` and adds one bias row per lane. ReLU sets NE MAC bit 16.
Bits 8:13 hold the accumulator's binary point minus 20, signed. fp16 kernels have
16 there by default, and on H17 `ANEBinaryPoint` sets another value from 4 to 31
([numerics](numerics.md#fp16)). Dense stride-1 chunks are
`align64(2*Cin*k*k*Cout/16)`; depthwise substitutes one for Cin. Sixteen local
chunk offsets follow the cumulative sizes. Reset-default size 64 is omitted.

H17 applies the explicit generation delta: Common `0x4c=0x200000`, mandatory
NE `0x4900=0x10000082` plus sparse bit `0x100`, destination low byte `0x21`,
bit 27 of Common `0x3c` on measured dense 3x3, and the measured middle-task
header flag. H16G uses `0x100000`, omits the dense NE baseline, and writes
destination `0x31`. Packed-record selection recomputes task sizes after the
H17 NE write.

Two resident schedules are descriptor-tested: depthwise C64/s2→pointwise
C128, and pointwise C64→depthwise C64/s2→pointwise C128. External DMA appears
at the endpoints only; task IDs, local chunk offsets, cumulative kernel bases,
L2 bases and chain flags are rebuilt. These L2 forms stay a descriptor API;
executable chains use the DRAM edges described below.

## Wide surfaces: the denoise grid (H16G)

A 2x2 space-to-depth grid of a 1080p luma frame is 960x540. Five standalone
biased layers at that size have measured rows: 1x1 4->32, depthwise 3x3 C32,
1x1 32->32, dense 3x3 32->32 and 1x1 32->16. The rows are H16G's. On an M5 Pro
the dense 3x3 row never finishes, so H17 builds the four dense layers from the
rules below and refuses the depthwise one. Wide surfaces add four named
schedule facts:

- Source tile width (`tileWidth`): the source row holds this many pixels
  (128, 104, 256, 104 and 64 for the five rows) instead of the full width.
  Source stride, plane and result base follow from it with the existing
  formulas.
- Outputs per kernel chunk (`chunkOutputs`): the 32-output dense layers put
  4 outputs in each chunk and the 16-output layer 8, so each group of outputs
  repeats over 16*G/Cout consecutive chunks. Inside a chunk the bias row comes
  first, then one row per input channel and tap holding the group's outputs.
  The 4->32 layer keeps Cout/16 = 2.
- Result rows (`resultRows`): the depthwise row places its result base after
  TileHeight+1 input rows (273), not TileHeight+k-1.
- Header window (`headerWindow`): only the dense 3x3 row sets the 0xfff800
  bits of header word 4.

Output channel count 16 is the reset value of `0x1c` and is not written.
`tests/test_h16g_denoise_grid_parity.py` checks every register, the header
(except ExeCycles), the tensors and the kernel section hash of all six layers
against `research/oracles/h16/denoise_grid_*.json`, decoded from the macOS
compiler's output for the same MIL and weights. On a J616s with Linux, each
layer matches a CPU fp16 reference (relL2 8e-5 to 2e-4) and the six-layer
DRAM chain runs a 960x540 frame in 3.8 ms of firmware time (relL2 6e-4).

## Dense layers without a recorded row (H17)

The recorded rows cover 1 of 150 common dense 3x3 shapes (15 channel pairs from
3->64 to 512->512, sides 7 to 224) and 11 of 95 common 1x1 shapes (19 pairs from
64->128 to 1024->4096, sides 7 to 112). On H17
`plugins/H16G/Encoding/H17DenseConv.cpp` builds the others from rules: dense 1x1
and 3x3 layers with fp16 weights, stride 1 and SAME padding, with or without
bias, ReLU and clip, at any channel counts and surface within the limits below.
The rules follow [aurora-silicon/vane](https://github.com/aurora-silicon/vane)
3176eeb (MIT), except for the outputs per task.

- **Groups and rounds.** A task spreads its outputs over 16 groups, or over the
  next power of two for fewer than 16 outputs. In one round a group computes a
  block of up to 16 outputs for 1x1 and 8 for 3x3. Its kernel chunk holds, for
  each round, a bias row and one row per input channel and tap.
- **Strips and tiles.** The engine works on strips of 128 output pixels. L2 keeps
  128 input pixels of a row for 1x1, and 32 more for 3x3 (40 from 288 pixels
  on). A tile has as many rows as fit the 2 MiB L2 together with the result ring
  of `512 << (4 + log2(block))` bytes.
- **Tasks.** A group has 64 KiB of kernel memory per task, including the bias and
  a clip table, and 1x1 tasks have at most 512 outputs. A larger layer is
  split by output channel. Every task reads the whole input and writes its
  channels straight into the result.
- **Outputs per task.** Wide tasks read the input less often, full rounds waste
  no multiplications. The encoder takes the width with the least estimated
  time: a task needs the time of its rounds or of its input, whichever is
  longer, and one input value arrives in the time of 400 multiplications (22.9
  TFLOPS against 57 to 60 GB/s, both measured on an M5 Pro). For example, 512
  outputs of a 3x3 layer are 8 tasks of 64, and 1024 biased outputs of a 1x1
  layer with 1024 inputs are 496, 496 and 32.
- **Order.** Tasks have L2 bytes of their own when all of them fit. Otherwise
  they share the bytes, and each task waits for the one before: `0x4d00 =
  0x10000021 | index<<16` holds its input DMA until that result is written, and
  bit 5 of `0x4104` holds its L2 reads.
- **One output** takes one group with strips of 256 pixels. Its bias is register
  `0x490c` instead of a kernel row and has to be finite.

Refused by name: one output with more than 64 KiB of kernel, one input row
above 2 MiB in L2, more than 255 tasks, a surface, scratch or kernel section
above 256 MiB and all of them above 512 MiB (the Linux loader's limits). Stride
2, depthwise layers and int8, int4 and palette weights still need a recorded
row.

`tests/test_h17_dense_conv_cli.py` checks the limits, the task order and every
coefficient of 15 layers and three linked chains, and pins their bytes.

## Parity and report corrections

Every register (including omitted/default fields), packed record, task size,
ID and known header word is checked against all 38 single-task and two-chain
oracles for each target. **Only header[1] ExeCycles is excluded**; the encoder
writes zero and makes no runtime claim about that unknown hint. All 36
single-task kernel sections, dense and sparse, plain and biased, must match
Apple's SHA-256, and nonuniform input weights must change the kernel section.

The campaign uses the legacy `mint_oracles.blob` header layout. As already
explained by `research/mint_conv_probes.py:blob_view`, its resolved constant
starts at file offset zero and includes the synthetic file header before the
0.5 payload. Hash tests reconstruct that source-owned input view, rather than
assuming a flat array of 0.5 values or changing production packing to fit an
incorrect test input. Ordinary correctly formed BLOBFILE inputs are supported;
the nonuniform-weight package test checks that their real payload is used.

The field report counts seventeen tasks; the twelve decoded programs actually
contain fifteen (ten singles, one pair and one triple).

The field report says no CacheDMA words are written. The decoded JSON instead
contains `0x5900`, `0x5904`, `0x5918`, `0x5928`, `0x592c` on final tasks and
stage-tagged `0x5908` on final resident-chain tasks. The encoder preserves
these decoded facts and tests them. The resident depthwise result skew above
is another schedule-specific fact which must not be extrapolated from the
standalone result-skew formula.

## Unknowns and refusals

- Sparse H16/H17 byte grammar. The stride-2 section hashes differ from H13;
  neither H13 sparse bytes nor a zero placeholder can substitute for weights.
  Descriptor-only chunk sizes describe the campaign BLOBFILE view.
- Output-channel splitting and general tiling/skew/result-mode selection for
  H16G, and for H17 outside the dense rules above. VALID, custom padding,
  dilation, rectangular kernels and non-depthwise groups.
- DRAM dependency synchronization. The H13 linker retains its tested producer
  TSE+TSR and consumer TileDMASrc DependencyMode behavior. H16/H17 have a
  different header: header[6] is not H13's control word. The public map places
  source DependencyMode at bits 28–29 and exposes CacheDMA TaskSync, but the
  focused conv corpus has no DRAM producer/consumer edge. Copying H13 control
  bits or enabling a guessed H16 handshake would not be a validated port.
- General L2 capacity and allocator policy, and the meanings of generation
  bits, destination modes, and cost hints beyond the recorded forms.
- Harness/kernel ABI execution. A readable HWX package and field parity do not
  establish ABI compatibility or numerical correctness on a device.

The existing lane-a graph has 28 bias-enabled convolutions, starts with the
space-to-depth 16→32 stem at 112, and uses later 256/512/1024 widths plus
stride-2 pointwise layers. Those are outside the supplied H16/H17 facts.
Reproduce the exact attempt and a layer-by-layer descriptor coverage report:

```
python3 tools/h16-mobilenet/coverage.py build/mobilenet-h16-h17
```

The tool saves the same random-weight graph and parameters as
`tools/h13-mobilenet`, attempts `--schedule linked` on both targets, writes
`coverage.json`, and exits 2 on refusal. It never labels a refusal or an
H13-relabelled object as an H16/H17 package. Wider decoded schedule/bias/sparse
and DRAM-edge evidence is needed before full-model loadable packages can be
emitted.

## Linked programs (DRAM edges)

`--schedule linked` keeps every layer's measured standalone task and links the
tasks through DRAM scratch. Measured fields (round-2 DRAM chain):

- producer (every non-final task): TileDMADst `0x5100` low byte `0xe1` (H17)
  or `0xf1` (H16G), task index in bits 16..23, destination relocated on BAR
  slot 3; no CacheDMA block;
- consumer (every non-first task): TileDMASrc `0x4d00 = 0x20000021 | index<<16`
  (DependencyMode bit 29), source relocated on BAR slot 3. A chain with a
  rule-built H17 layer has `0x10000021 | index<<16` in every convolution task
  after the first, because such a layer can be several tasks that write one
  surface;
- headers: first `0x68`/`0x00fff868`, middle `0x00fff800` (H17) or
  `0x00fff820` (H16G), last `0x04000000`/`0x00fff860`; word 7 `0x1fffffff`
  on every non-final task;
- kernel bases are the running sum of the per-layer sections, which are
  packed back to back; scratch holds two regions, each the largest
  intermediate allocation; the program descriptor is the scratch-backed
  `0x8c0` form.

On the J700 the round-2 consumer form (low byte `0x41`, `0x4d08 = 0x4e`) and
this DependencyMode-only form gave identical, deterministic results; without
the dependency fields the chain races. L2-resident chains remain descriptor
parity only.

## Device evidence (J700, 2026-11-01)

All runs used a research harness that loads the HWX sections directly; the
clean kernel driver path is separate work. Mismatch counts are against the
float64 per-layer fp16 chain; the engine's accumulator is narrower than fp32,
so 1-ulp differences of a few percent per layer are expected.

| Run | Result |
| --- | --- |
| 23 stride-1 layers, real weights, standalone | all outputs written; 2.5-11 % of values 1 ulp off (estimated rel-L2 ~1e-4) |
| 5 stride-2 layers, sparse kernels, standalone | stem 1.8 %, depthwise 1.7-5.3 % 1-ulp mismatches, deterministic |
| 5 linked stride-1 segments (2-12 tasks) | dependency forms identical and deterministic; 11 layers linked take 54 % of their standalone engine time |
| full network, one 28-task program, 16 images | top-1 16/16 vs float64; host p50 1.744 ms, p90 1.747 ms, p99 2.204 ms; engine p50 38251 ticks at 24 MHz |

The scratch regions in the device run were 2 MiB each; the compiler sizes them
to the largest intermediate (1.75 MiB). The emitted object is otherwise
identical: same descriptors, same kernel bytes.

## H16G MobileNetV1 linked-L2 policies

H16G exposes three deliberately workload-specific schedules for the exact
biased 28-convolution MobileNetV1 1.0/224 graph:

- `linked-l2`: 26 internal edges in the 2 MiB circular L2 and edge 1 in one
  channel-3 `0xc4000` spill region;
- `linked-l2-schedule`: the same placement plus the measured 28 Common
  schedule words;
- `linked-l2-header`: the same placement and Common words plus the measured
  cost hints, dispatch limits and task masks.

All three omit TileDMA blocks for resident edges.  The only TileDMA endpoints
are external input, spill write, spill read and external output.  The graph
gate checks every shape, bias and ReLU position; the policies refuse H17 and
every non-prefix H16G graph instead of extrapolating the measured tables.
For diagnosis it also accepts exact 2..28-task leading prefixes, preserving
the original ReLU choice and making the last included task write the external
output.

For device diagnosis, `linked-l2-prefix-{1,2,4,8,26}` keeps only the first
named number of eligible edges resident (edge 0, then edges 2 through 26) and
leaves every other edge in DRAM.  A return from a resident run to DRAM is not
the ordinary standalone `ResultCfg=0x500172` form: that hybrid left the
source TileDMA/BAR state live and prefix-1's second execution used the raw
source selector `0x21` as a DVA high word.  Each such boundary now uses the
decoded spill pair (`ResultCfg=0x84a`, `SourceCfg=0x842`, destination/source
formats `0x08302031`/`0x08002031`) with complete task-local staging fields.
Edge 1 is byte-field identical to the measured Apple transition; a prefix
ending before edge 26 may add one shape-derived bridge at the end of its
resident run.

The offline bisection proof resolves every slot-3/6/7/8 BAR record twice from
the immutable descriptor addends, treats each low/high pair as one
little-endian u64, checks that addend against its mapping and
rejects the resident-source/standalone-result hybrid.  This proves that a
second execution does not depend on a ring or BAR cursor consumed by the
first.  Device qualification still runs prefix-1 twice before any larger
prefix because a firmware quarantine costs a reboot.

A truncated graph also keeps the terminal task's own result class.  The full
28-task graph ends in a direct 1x1 classifier (`ResultCfg=0x14a`), but the
two- and three-task prefixes end in staged schedules (`ResultCfg=0x142`).
Forcing the classifier's direct bit onto those prefix terminals can return a
plausible first result while leaving result state armed for the next EXECUTE.
The `linked-l2-hybrid-{legacy-terminal,linear-kernel,sentinel-geometry}`
two-task schedules isolate that bit, the linear KernelDMA group, and the
passing sentinel's first-edge base/row geometry respectively; they are qualification
artifacts, not general placement policies.

The DRAM ping-pong base is a 64-bit relocation operand.  A nonzero
`0x1c0000` region therefore encodes as low/high `(0x1c0000, 0)`.  Copying the
offset into both words produces `0x001c0000001c0000`; zero-offset two-task
sentinels cannot detect that error.  In prefix-1, task 3's edge-3 destination
is the first nonzero record and task 4 is its first consumer.
`linked-l2-baseline-spill` keeps all 26 resident edges while retaining the old
DRAM encoding for edge 1.  These are bisection-only schedules; they do not
generalize placement beyond this exact graph.

The implementation contains decoded field values and allocation rules, not a
captured object or payload.  Register names and record grammar come from the
BSD-3-Clause `coreml_to_ane_hwx` H16 map at revision `ce54664e`; model weights
remain caller-supplied.  `tests/test_h16g_mobilenet_l2.py` proves the task
count, complete source/result tuples, ring wrap, spill formats, four DMA
endpoints, schedule words and headers from decoded compiler output.
