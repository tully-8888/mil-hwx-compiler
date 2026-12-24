# mil-hwx-compiler

`mil-hwxc` compiles textual MIL into programs for the Apple Neural Engine.
MIL is Core ML's intermediate language.
The compiler writes H13 (M1) and H14 (M2) ANEC packages, and it writes H16G (M4) HWX objects.
It never calls Apple's compiler or any Apple tool.

## What it does and who it is for

macOS compiles models onto the ANE with private tools.
Those tools do not exist on Linux.
This compiler is the Linux side of that pipeline.
It reads the MIL that Core ML tools emit.
It writes packages for [omarchy-ane](https://github.com/joshuaswarren/omarchy-ane), the open ANE driver stack, to load and run.
On an M1 running Omarchy, H13 packages from this compiler run on the ANE.

People who study ANE program formats are the other audience.
Each backend matches decoded Apple-compiler output byte for byte.
[docs/ane/README.md](docs/ane/README.md) records what that decoding work found.

Inputs, outputs, and weights are fp16 with static shapes.
The supported operations are add, mul, sub, real_div, relu, clip, conv, matmul, and linear.
Softmax and layer_norm are supported, and so are the three reduce ops.
reshape, squeeze, and expand_dims round out the set.
A shape outside a backend's verified envelope is refused with a named error, such as `h13.conv-outside-envelope`.
The compiler does not guess.

The Aurora fork's [change inventory](docs/aurora-compiler-status.md) separates
the existing H16G backend and branch work from the added SPEC-r3 validation
and spatial CPU references. H16 bundles also emit [execute resource metadata](docs/h16-execute-resources.md), checked independently with
`python3 tools/h16g_validate.py program-0.hwx --manifest manifest.json`.

## Supported targets

| Target | Chip | Output | Device runs |
| --- | --- | --- | --- |
| H13 | M1 | ANEC package, or HWX with `--format hwx` | Runs on Linux M1 hardware through omarchy-ane. Eight elementwise programs built by this compiler ran on a 13-inch M1 and an M1 Max through omarchy-ane. Each was bit-exact on 64 of 64 lanes ([receipt](receipts/2026-10-11-h13-elementwise-m1/)). The compiler pins H13 matvec packages for K=N=256, 512 and 1024 (1, 1 and 5 programs); device runs for 256 and 512 through `ane-run --check matvec` failed before numerical comparison ([run record](receipts/2026-10-12-h13-matvec-m1/README.md)). The 512 program then passed on an M1 Max with a gate that reads its channel layout, every lane inside a 2 ulp or 4 condition-unit band ([receipt](receipts/2026-10-13-h13-matvec-k512-m1max/README.md)). The 256 program is refused at load and the 1024 package has five programs; neither has run. |
| H14 | M2 | ANEC package, or HWX with `--format hwx` | Matches decoded Apple output byte for byte. Eight elementwise programs built by this compiler ran on an M2 Max through omarchy-ane. Each was bit-exact on 512 of 512 lanes ([receipt](receipts/2026-10-10-h14-elementwise-m2/README.md)). Matvec programs at K = N of 256, 512 and 1024 also ran on an M2 Max, every lane inside a 2 ulp or 4 condition-unit band ([receipt](receipts/2026-10-11-h14-matvec-m2/README.md)). So did the six non-square matvec shapes of 256, 512 and 1024 ([receipt](receipts/2026-10-13-h14-matvec-nonsquare-m2/README.md)). Matvec programs with 2, 8 and 64 rows ran too: 21 of 27 passed `ane-run`'s check and the six non-square 64-row shapes, which it refused, were compared off the device ([receipt](receipts/2026-10-13-h14-matvec-rows-m2/README.md)). Of 23 unary programs (abs, exp, gelu, leaky_relu, rsqrt, sigmoid, silu, sqrt, tanh), 21 met their preregistered accuracy bound and exp did not ([receipt](receipts/2026-10-13-h14-unary-m2/README.md)). Formula-built conv and linked MobileNetV1 packages are now available ([field map and limits](docs/ane/h14-conv.md)); their M2 execution is pending. Other larger H14 programs have not run from this backend |
| H16G | M4 | HWX object | Research compiler. Exercised by the macOS hardware tests in `tests/` |
| H17 | A18, A18 Pro and M5 | HWX object, oracle-parity targets | Matches Apple's task words, descriptors, and constant and kernel section hashes (not the whole-file hash) for 165 decoded elementwise, unary and scalar-constant points and 24 rank-2 constant-weight matmul shapes (`k` in 512, 1024; `transpose_y = true`, built by a rule-based encoder); the 12 `k=256` matmul shapes additionally write task 0's staging input/output width registers (`0x0004`, `0x0014`) explicitly for Linux ANE `LOAD` compatibility. A separate formula-built backend emits convolutions in its decoded envelope ([H16G and H17 convolutions](docs/ane/h16-h17-conv.md)). `rms_norm`, `silu`, `gelu`, `matmul` with a runtime left operand and elementwise ops also compile from their shape, one op or a whole graph per program ([H17 transformer ops](docs/ane/h17-transformer-ops.md)). Other shapes and off-envelope convolutions are refused by name. On an M5 Pro, all 36 rank-2 matmul shapes ran on `/dev/accel/accel0` with aurora-silicon/linux#3947 (all 12 `k=256` shapes at relative L2 2.86e-4 to 3.08e-4 and all 24 `k=512`/`1024` shapes at relative L2 3.58e-4 to 5.01e-4 against float64, bit-identical across runs), and an fp16 add ran bit-exact. More than 700 programs of the transformer ops and their graphs ran there too, bit-identical across runs |
| H18 | A19 and A19 Pro | HWX object, oracle-parity targets | Same as H17 for H18: 165 decoded points, named refusals, byte parity only; not run on a device |

## Install

### Omarchy package

```sh
omarchy pkg add mil-hwx-compiler
```

The package builds from the release tag.
It installs the compiler as `/usr/bin/mil-hwxc`.

### From source on Linux

Install clang, clang++, lld, cmake, ninja, make, pkg-config, git, and python3.
Add the dev headers for libffi, libxml2, ICU, OpenSSL, and zlib.
Then run:

```sh
git clone https://github.com/joshuaswarren/mil-hwx-compiler.git
cd mil-hwx-compiler
scripts/verify-linux-compiler.sh all
```

The first run builds pinned libobjc2 and GNUstep Base into `~/.local/mil-hwx-gnustep`.
That run takes longer.
Nothing needs root.
Set `GNUSTEP_PREFIX` to put the toolchain somewhere else.
The script builds the compiler and runs the software tests.
It also emits sample HWX files for inspection.

### From source on macOS

Install the Xcode Command Line Tools with `xcode-select --install`.
Then run:

```sh
make build/mil-hwxc    # build the compiler
make test              # run the full macOS suite
```

## Quick start

Write a small MIL program, and compile it for the M1:

```sh
cat > /tmp/add.mil <<'MIL'
program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [1,64,1,1]> a, tensor<fp16, [1,64,1,1]> b) {
    tensor<fp16, [1,64,1,1]> y = add(x = a, y = b)[name = string("sum")];
  } -> (y);
}
MIL
mkdir -p build/add
./build/mil-hwxc --target H13 --mil /tmp/add.mil --model-root /tmp --output build/add
```

`build/add` now holds `manifest.json` and one ANEC program, `program-0.anec`.
You can compile the checked-in conv and ReLU fixture the same way.
That path gives you an H16G HWX object:

```sh
./build/mil-hwxc --mil tests/fixtures/conv_relu.mil \
  --model-root tests/models/conv_relu --output build/conv-hwx
```

That writes `build/conv-hwx/program-0.hwx`.
H16G is the default target, so the flag is optional there.

## Usage

```text
usage: mil-hwxc --mil FILE --model-root DIR --output DIR
                [--target H16G|H13|H14|H17|H18] [--format anec|hwx]
                [--schedule per-op|chain|spatial|linked|linked-l2|linked-l2-schedule|linked-l2-header|linked-l2-prefix-{1,2,4,8,26}|linked-l2-baseline-spill]
```

`--target` picks the backend.
The default is H16G.
H13 and H14 write ANEC packages unless `--format hwx` says otherwise.
`--schedule` applies to H13, H14, H16G and H17. H16G's three
`linked-l2*` values are restricted to the exact MobileNetV1 graph documented
in [the H16 convolution field map](docs/ane/h16-h17-conv.md).
The default, `per-op`, emits one program per operation.
`linked` on H17 emits one program for a convolution graph or for a graph of the
[transformer ops](docs/ane/h17-transformer-ops.md).
`chain` fuses a supported producer into a following `relu`.
The pair then becomes one program with no intermediate buffer.
`--model-root` is the directory where `BLOBFILE` constants resolve.
For the fixtures, that is their `tests/models` directory.
The output directory must be absent or empty.

Each run writes `manifest.json` plus one `program-N.anec` or `program-N.hwx` per program.
The manifest lists each tensor's shape, byte count, and role.
Roles are input, output, intermediate, or constant.
It also lists the dispatch plan and each program's bindings.
A runner can drive the package without parsing programs.

For H13/H14 full-frame convolution, nearest/bilinear resize, concat and the
MobileNetV1 head, select `--schedule spatial`. This emits the separate
[spatial dispatch contract](docs/spatial-dispatch.md), with reusable ANEC
kernels and bounded loops. `tools/spatial_package.py` validates and simulates
these packages without a device; original per-op/chain readers retain their
existing contracts. Spatial arithmetic uses fp16 dispatch boundaries and is
checked against CPU references with explicit tolerances.

| Operation | Accepted shapes |
| --- | --- |
| add, mul | Two matching fp16 tensors, or a tensor plus a fp16 constant. Rank-4 NCHW pairs also broadcast per channel, by space, by scalar, or by batch |
| sub, real_div | One runtime input and one same-shape constant. The host folds the constant |
| relu, clip | Any positive static shape. Clip takes fp16-exact finite `alpha` and `beta` |
| conv | Rank-4 NCHW. Kernels 1 and 3, and stride 1 or 2. Groups 1, 4, or depthwise. Decoded templates cover channels 64 to 1024 and space 1 to 64. On H13 and H14 a formula-built encoder takes dense and depthwise 1x1/3x3 convolutions at any spatial size, channels in multiples of 16, and stride-2 1x1 with at most 128 outputs per task, as one program ([fused-conv.md](docs/ane/fused-conv.md)). A following ReLU or finite fp16 `clip(alpha,beta)` folds into the same program; clip uses the per-lane LUT descriptor, including ReLU6. H14 details: [h14-conv.md](docs/ane/h14-conv.md) |
| matmul, linear | Constant weight `[K,N]` or `[N,K]`, or two runtime inputs in attention's shape, on the decoded grids |
| softmax | Constant axis over covered flat, sequence, spatial, and attention-score shapes. H16G standalone transformer softmax is restricted to the device-qualified `[1,8,1500,1500]` form |
| layer_norm | Constant axes and `epsilon` of 1e-5. H16G standalone BERT/Whisper last-axis programs are refused by name after failing device qualification |
| reduce_sum, reduce_max, reduce_mean | Constant axes, `keep_dims` either way, never over the batch axis |
| reshape, squeeze, expand_dims | Constant shapes with equal element counts. Emits no program |
| rms_norm, silu, gelu, matmul, add, sub, mul, maximum, minimum on H17 | fp16 tensors of one to four dimensions, one op or a graph of them in one program (`--schedule linked`). `rms_norm` normalizes the last axis, with or without `gamma`; `matmul` takes a runtime or constant right operand; the elementwise ops broadcast C, H and W and take one constant operand. Limits: [h17-transformer-ops.md](docs/ane/h17-transformer-ops.md) |

Anything else fails with a named `*-outside-envelope` error.
The decoded grids that define each envelope live in `plugins/H13/` and `plugins/H14/`.
The parity suites in `tests/` pin them.

### Running on an M1 under Linux

omarchy-ane provides the ANE kernel module and the libane library.
`tools/h13_run_linux.py` checks a package against the MIL and dense fp16 inputs.
Then it runs the package:

```sh
python3 tools/h13_run_linux.py build/add --mil /tmp/add.mil --model-root /tmp \
  --input a=a.fp16 --input b=b.fp16 --output y=sum.fp16 --dry-run
```

`--dry-run` runs every check and prints the dispatch plan.
It does not touch the device.
Native runs drop that flag and add `--deadline-seconds`, which bounds the wait per dispatch.
`--benchmark-json PATH` adds a timing report gated on correct outputs.
`tools/h13_reference.py` evaluates the accepted MIL subset on the host.
You can use it to make reference outputs without a device.

### Tests

| Command | What it checks |
| --- | --- |
| `make test-h13` | H13 encoding, serialization, and the CLI, host-only |
| `make test-h13-parity` | H13 output byte-equal to decoded Apple oracles. 891 cases at v0.1.0 |
| `make test-h14-parity` | H14 output byte-equal to 722 parity fixtures, plus formula/linked convolution checks, a table-free 224/192 native ring, float64 reference, and bind-safe M2 kit |
| `make test-h14-conv-portable` | C++ encoder audit without Foundation/GNUstep: 284 strict convolution parity cases and all 610 old/new convolution records |
| `make test-h14-exp-model` | A model of the H14 `exp` program against saved M2 Max output. Needs NumPy, so it is not part of `make test` |
| `make test-h17-parity`, `make test-h18-parity` | H17/H18 elementwise, unary and scalar-constant HWX byte-equal to decoded Apple oracles, plus named refusals. 165 cases each. Not device-run. The H17 target also checks the shape-built transformer ops |
| `scripts/verify-linux-compiler.sh all` | Build, software tests, emission, and hygiene on Linux |
| `make test` | The full macOS suite |

## How it works

The compiler parses MIL into a graph.
It then simplifies the graph in a few passes.
A per-target backend packs each op into the ANE's task descriptors and constant sections.
It writes the programs into an ANEC container or an HWX object.

Apple does not document these formats.
The layouts come from decoding programs that Apple's own compiler produced.
The parity suites recompile every decoded oracle in the corpus.
They require task words, tensor descriptors, and constant sections to match byte for byte.
That is the only correctness bar for formats with no spec.
Geometry the corpus does not cover stays unimplemented.

## Troubleshooting

The Linux bootstrap prints a missing build tool or dev package by name.
Install it, then rerun `scripts/verify-linux-compiler.sh`.

On Linux, run the suites through the verify script.
Parts of the default `make` target need Apple frameworks such as CommonCrypto.
Those exist only on macOS.

A refusal like `h13.matmul-outside-envelope` is a scope statement, not a bug.
The shape falls outside the verified envelope for that operation.

## Contributing

Issues and pull requests are welcome.
Before you submit, run `scripts/verify-linux-compiler.sh all` on Linux.
On macOS, run `make test`.
Cover any new envelope with a parity case.
[docs/ane/README.md](docs/ane/README.md) is the project's ANE knowledge base.
[DISCLAIMER.md](DISCLAIMER.md) states the project's scope.

## License

MIT.
See [LICENSE](LICENSE).
