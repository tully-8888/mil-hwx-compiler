#include "H17DenseConv.h"

#include <algorithm>
#include <stdexcept>

namespace ane::h16 {
namespace {
using U32 = std::uint32_t;
using U64 = std::uint64_t;
constexpr U32 kEngines = 16;
constexpr U32 kGroupKernelBytes = 0x10000;  // kernel memory of one group for one task
constexpr U32 kL2Bytes = 0x200000;
constexpr U32 kMaxTasks = 255;              // task ids go into 8-bit fields
constexpr U32 kMaxDimension = 0xffff;
// Multiplications of the whole engine in the time one source value takes to
// arrive, from 22.9 TFLOPS and 57 to 60 GB/s measured on an M5 Pro.
constexpr U32 kSourceCost = 400;
constexpr U64 kPageBytes = 0x4000;          // HWX segment and loader allocation granularity
constexpr U64 kMinTextBytes = 0x8000;       // smallest __TEXT segment the writer emits
constexpr U64 kSegmentBytes = 0x10000000;   // the loader maps 256 MiB per segment
constexpr U64 kProgramBytes = 0x20000000;   // and 512 MiB per program

U64 up(U64 value, U64 unit) { return (value+unit-1)/unit*unit; }
U32 ceilDiv(U32 a, U32 b) { return a/b + (a%b != 0); }
U32 ceilLog2(U32 value) {
    U32 log = 0;
    while ((U64(1)<<log) < value) ++log;
    return log;
}
U64 surfaceBytes(h13::ElementwiseShape s) { return up(2*U64(s.width),64)*s.height*s.channels; }
U32 weightsPerOutput(ConvShape s) { return s.input.channels*s.kernel*s.kernel; }
// Kernel bytes of one output: its weights and the bias.
U32 bytesPerOutput(ConvShape s) { return 2*(weightsPerOutput(s)+(denseConvKernelBias(s) ? 1 : 0)); }
U32 groupsLog2(U32 outputs) { return std::min(4u,ceilLog2(outputs)); }
U32 blockLog2(ConvShape s, U32 outputs) {
    return std::min(ceilLog2(ceilDiv(outputs,1u<<groupsLog2(outputs))),s.kernel == 1 ? 4u : 3u);
}
U32 ringBytes(const DenseConvSlice &slice) { return 512u<<(4+slice.blockLog2); }

// The outputs of one group: a block in every full round of 16 blocks, then its
// share of the outputs that are left.
struct Run { U32 first, count; };
std::vector<Run> groupRuns(const DenseConvSlice &slice, U32 group) {
    const U32 groups = 1u<<slice.groupsLog2, block = 1u<<slice.blockLog2, round = groups*block;
    const U32 full = slice.outputs/round, rest = slice.outputs%round;
    const U32 share = rest/groups, extra = rest%groups;
    std::vector<Run> out;
    for (U32 r = 0; r < full; ++r) out.push_back({r*round+group*block,block});
    if (const U32 count = share+(group < extra ? 1 : 0))
        out.push_back({full*round+group*share+std::min(group,extra),count});
    return out;
}

// The time of a task per source value, in multiplications of the whole engine.
// A round costs the same with a part of its outputs as with all of them, and
// no task is faster than its source arrives.
U32 taskCost(ConvShape s, U32 outputs) {
    const U32 round = 1u<<(groupsLog2(outputs)+blockLog2(s,outputs));
    return std::max(s.kernel*s.kernel*U32(up(outputs,round)),kSourceCost);
}

// Outputs per task. A layer whose groups hold their whole kernel is one task.
// Otherwise every task reads the whole source again: few wide tasks save reads,
// full rounds save multiplications. All tasks but the last get the width that
// takes the least time. Empty when the layer needs too many tasks.
std::vector<U32> sliceWidths(ConvShape s, U32 tableBytes) {
    const U32 cout = s.output.channels;
    U32 most = (kGroupKernelBytes-tableBytes)/bytesPerOutput(s);
    if (s.kernel == 1) most = std::min(most,32u);
    if (ceilDiv(cout,kEngines) <= most) return {cout};
    U32 width = 0;
    U64 least = ~U64(0);
    for (U32 n = kEngines*most; n && ceilDiv(cout,n) <= kMaxTasks; n -= kEngines) {
        const U32 rest = cout%n;
        const U64 cost = U64(cout/n)*taskCost(s,n)+(rest ? taskCost(s,rest) : 0);
        if (cost < least) { least = cost; width = n; }
    }
    if (!width) return {};
    std::vector<U32> widths(cout/width,width);
    if (const U32 rest = cout%width) widths.push_back(rest);
    // A single output takes other registers. Keep that form out of a split.
    if (widths.back() == 1) { widths.back() = 2; --widths[widths.size()-2]; }
    return widths;
}

// Input rows the largest tile reads: a 3x3 tile also takes the row above and
// the row below it where the surface has them.
U32 rowsRead(ConvShape s, U32 tileHeight) {
    if (s.kernel == 1) return tileHeight;
    const U32 height = s.input.height, tiles = ceilDiv(height,tileHeight);
    U32 most = 0;
    for (U32 tile : {0u,std::min(1u,tiles-1),tiles-1}) {
        const U32 top = tile*tileHeight, bottom = std::min(height,top+tileHeight);
        most = std::max(most,std::min(height,bottom+1)-(top ? top-1 : 0));
    }
    return most;
}

// The highest tile whose staged input rows and result ring fit L2. False when
// one output row does not fit.
bool placeTile(ConvShape s, DenseConvSlice &slice) {
    const U64 row = U64(s.input.channels)*2*denseConvRowPixels(s);
    const U32 height = s.input.height, room = kL2Bytes-ringBytes(slice);
    const auto staged = [&](U32 tileHeight) { return up(rowsRead(s,tileHeight)*row,64); };
    U32 tileHeight = U32(std::min<U64>(height,room/row));
    while (tileHeight && staged(tileHeight) > room) --tileHeight;
    if (!tileHeight) return false;
    // A 1x1 kernel reads no row twice, so its tiles can have about one height.
    if (s.kernel == 1) tileHeight = ceilDiv(height,ceilDiv(height,tileHeight));
    slice.tileHeight = tileHeight;
    slice.source = 0; slice.result = U32(staged(tileHeight));
    return true;
}

std::string plan(ConvShape s, U32 tableBytes, std::vector<DenseConvSlice> &slices) {
    if ((s.kernel != 1 && s.kernel != 3) || s.kernelWidth != s.kernel || s.stride != 1 || s.groups != 1)
        return "the H17 rules cover dense 1x1 and 3x3 kernels at stride 1";
    if (s.output.height != s.input.height || s.output.width != s.input.width)
        return "only SAME surfaces are supported";
    for (U32 n : {s.input.channels,s.input.height,s.input.width,s.output.channels})
        if (!n || n > kMaxDimension) return "a dimension is outside 1...65535";
    if (tableBytes >= kGroupKernelBytes || bytesPerOutput(s) > kGroupKernelBytes-tableBytes)
        return "the kernel of one output channel exceeds the 64 KiB kernel memory";
    const auto widths = sliceWidths(s,tableBytes);
    if (widths.empty()) return "the layer needs more than 255 tasks";
    U64 kernelBytes = 0, l2Bytes = 0;
    U32 firstOutput = 0;
    for (U32 outputs : widths) {
        DenseConvSlice slice;
        slice.firstOutput = firstOutput; slice.outputs = outputs;
        slice.groupsLog2 = groupsLog2(outputs); slice.blockLog2 = blockLog2(s,outputs);
        if (!placeTile(s,slice)) return "one row of the input surface exceeds the 2 MiB L2";
        for (U32 g = 0; g < 1u<<slice.groupsLog2; ++g) {
            U32 count = 0;
            for (const Run run : groupRuns(slice,g)) count += run.count;
            if (count) slice.groupBytes[g] = U32(up(U64(count)*bytesPerOutput(s)+tableBytes,64));
            kernelBytes += slice.groupBytes[g];
        }
        firstOutput += outputs;
        l2Bytes += up(slice.result+ringBytes(slice),64);
        slices.push_back(slice);
    }
    // Tasks with L2 bytes of their own can overlap. Tasks that share them wait
    // for the task before.
    U32 window = 0;
    for (auto &slice : slices) {
        slice.sharesL2 = l2Bytes > kL2Bytes;
        if (slice.sharesL2) continue;
        const U32 bytes = U32(up(slice.result+ringBytes(slice),64));
        slice.source += window; slice.result += window;
        window += bytes;
    }
    const U64 input = up(surfaceBytes(s.input),kPageBytes);
    const U64 output = up(surfaceBytes(s.output),kPageBytes);
    const U64 kernel = up(kernelBytes,kPageBytes);
    if (std::max({input,output,kernel}) > kSegmentBytes)
        return "a surface or the kernel section exceeds the 256 MiB loader limit";
    if (input+output+kernel+kMinTextBytes > kProgramBytes)
        return "the surfaces and the kernel section exceed the 512 MiB loader limit";
    return {};
}

// Calls visit(byte offset, output, index) for every coefficient in section
// order; the index after the last weight is the bias. Returns the section size.
template <class Visit>
std::size_t walkKernel(ConvShape s, const std::vector<DenseConvSlice> &slices,
                       std::size_t tableBytes, Visit visit) {
    const U32 weights = weightsPerOutput(s);
    std::size_t chunk = 0;
    for (const auto &slice : slices)
        for (U32 g = 0; g < 1u<<slice.groupsLog2; ++g) {
            std::size_t at = chunk+tableBytes;
            for (const Run run : groupRuns(slice,g)) {
                const U32 first = slice.firstOutput+run.first;
                if (denseConvKernelBias(s))
                    for (U32 n = 0; n < run.count; ++n, at += 2) visit(at,first+n,weights);
                for (U32 index = 0; index < weights; ++index)
                    for (U32 n = 0; n < run.count; ++n, at += 2) visit(at,first+n,index);
            }
            chunk += slice.groupBytes[g];
        }
    return chunk;
}
}

std::uint32_t denseConvStripPixels(ConvShape s) { return s.output.channels == 1 ? 256 : 128; }
std::uint32_t denseConvRowPixels(ConvShape s) {
    // A 3x3 strip also takes its halo and what the engine reads ahead.
    const U32 row = U32(up(s.input.width,8)), strip = denseConvStripPixels(s);
    return std::min(row,s.kernel == 1 ? strip : strip+(row >= 2*strip+32 ? 40u : 32u));
}
bool denseConvKernelBias(ConvShape s) { return s.bias && s.output.channels > 1; }
std::string denseConvRefusal(ConvShape s, std::uint32_t tableBytes) {
    std::vector<DenseConvSlice> slices;
    return plan(s,tableBytes,slices);
}
std::vector<DenseConvSlice> denseConvSlices(ConvShape s, std::uint32_t tableBytes) {
    std::vector<DenseConvSlice> slices;
    if (const auto why = plan(s,tableBytes,slices); !why.empty()) throw std::invalid_argument(why);
    return slices;
}
std::vector<std::uint8_t> packDenseConv(ConvShape s, const std::uint8_t *weights,
                                        const std::uint8_t *bias,
                                        const std::vector<std::uint8_t> &table) {
    if (!weights || (s.bias && !bias)) throw std::invalid_argument("missing convolution weights or bias");
    if (table.size() >= kGroupKernelBytes)
        throw std::invalid_argument("the kernel of one output channel exceeds the 64 KiB kernel memory");
    const auto slices = denseConvSlices(s,U32(table.size()));
    std::vector<std::uint8_t> out;
    for (const auto &slice : slices)
        for (U32 bytes : slice.groupBytes) {
            const std::size_t chunk = out.size();
            out.resize(chunk+bytes,0);
            if (bytes) std::copy(table.begin(),table.end(),out.begin()+std::ptrdiff_t(chunk));
        }
    const std::size_t count = weightsPerOutput(s);
    walkKernel(s,slices,table.size(),[&](std::size_t at, std::size_t output, std::size_t index) {
        const std::uint8_t *from = index == count ? bias+2*output : weights+2*(output*count+index);
        out[at] = from[0]; out[at+1] = from[1];
    });
    return out;
}
std::vector<std::uint8_t> addDenseConvTable(ConvShape s, const std::vector<std::uint8_t> &constants,
                                            const std::vector<std::uint8_t> &table) {
    const std::size_t count = weightsPerOutput(s);
    std::vector<std::uint8_t> weights(2*count*s.output.channels), bias(2*s.output.channels);
    const auto slices = denseConvSlices(s);
    std::size_t bytes = 0;
    for (const auto &slice : slices) for (U32 n : slice.groupBytes) bytes += n;
    if (bytes != constants.size()) throw std::invalid_argument("the kernel section does not match the convolution");
    walkKernel(s,slices,0,[&](std::size_t at, std::size_t output, std::size_t index) {
        std::uint8_t *to = index == count ? &bias[2*output] : &weights[2*(output*count+index)];
        to[0] = constants[at]; to[1] = constants[at+1];
    });
    return packDenseConv(s,weights.data(),bias.data(),table);
}
}
