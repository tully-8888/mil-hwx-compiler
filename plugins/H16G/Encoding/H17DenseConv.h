#pragma once

#include "H16ConvProgram.h"

// Dense fp16 convolutions for H17 from rules instead of recorded schedules:
// 1x1 and 3x3 kernels, stride 1, SAME, any channel counts and surface within
// the limits below. The grouping, tiling, kernel layout and split into tasks
// follow aurora-silicon/vane 3176eeb (Vane/Conv.lean, Vane/Tiling.lean,
// Vane/TaskStream.lean, Vane/Backend/ChannelSplit.lean):
//   MIT License, Copyright (c) 2026 Bartosz Nitka
// The outputs per task differ: vane takes the fewest tasks and makes them equal.
namespace ane::h16 {
/// One NE task of a layer. It reads the whole input and writes a range of the
/// output channels straight into the output surface.
struct DenseConvSlice {
    std::uint32_t firstOutput = 0, outputs = 0;
    std::uint32_t groupsLog2 = 0;  // engine groups that share the outputs, up to 16
    std::uint32_t blockLog2 = 0;   // outputs of one group per pass
    std::uint32_t tileHeight = 0;  // output rows per tile
    std::uint32_t source = 0;      // L2 offset of the staged input rows
    std::uint32_t result = 0;      // L2 offset of the result ring
    bool sharesL2 = false;         // the tasks of the layer use the same L2 bytes
    std::array<std::uint32_t,16> groupBytes{};  // kernel bytes of each group
};
/// Empty when the rules cover the layer. `tableBytes` is the size of a fused
/// activation table in front of each group's kernel.
std::string denseConvRefusal(ConvShape shape, std::uint32_t tableBytes = 0);
/// The tasks of a covered layer, in output order.
std::vector<DenseConvSlice> denseConvSlices(ConvShape shape, std::uint32_t tableBytes = 0);
/// Output pixels one engine strip covers: 128, or 256 for a single output.
std::uint32_t denseConvStripPixels(ConvShape shape);
/// Input pixels of one row that a tile holds in L2.
std::uint32_t denseConvRowPixels(ConvShape shape);
/// False when the kernel section holds no bias: the layer has none, or it has
/// one output, whose bias is a task register.
bool denseConvKernelBias(ConvShape shape);
/// The kernel section of all tasks, from MIL `[Cout, Cin, k, k]` weights.
std::vector<std::uint8_t> packDenseConv(ConvShape shape, const std::uint8_t *weights,
                                        const std::uint8_t *bias,
                                        const std::vector<std::uint8_t> &table = {});
/// The section `packDenseConv` built without a table, packed again with one.
std::vector<std::uint8_t> addDenseConvTable(ConvShape shape,
                                            const std::vector<std::uint8_t> &constants,
                                            const std::vector<std::uint8_t> &table);
}
