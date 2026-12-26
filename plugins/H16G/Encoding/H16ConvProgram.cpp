#include "H16ConvProgram.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace ane::h16 {
namespace {
using U32 = std::uint32_t;
// Extended-header word 4 is the dispatch-limit field.  Serialized H16G
// programs retain the 0xfff800 window and select first/middle/final task
// state with the low byte; H17 uses zero rather than bit 5 for its middle
// state.  Keep the field names here so task constructors do not carry bare
// 0x00fff8xx words.
constexpr U32 kDispatchLimitFirst = 0x00fff868u;
constexpr U32 kDispatchLimitMiddleH16G = 0x00fff820u;
constexpr U32 kDispatchLimitMiddleH17 = 0x00fff800u;
constexpr U32 kDispatchLimitFinal = 0x00fff860u;
// Standalone H16G objects place input, output and __KERN_0 at BAR slots
// 6, 7 and 8. Formula tasks must use this object-writer BAR law rather than
// the one-slot-earlier numbering retained by sanitized captures.
struct Schedule {
    U32 cin, cout, width, kernel, stride, groups;
    bool bias;
    U32 tileHeight, sourceSkew, common;
    bool direct;
    // Output-channel group count; -1 derives log2(Cout/16) (depthwise: 0).
    int ocg;
    // Input height of a non-square surface; 0 means height == width.
    U32 height = 0;
    // Source tile width in pixels for wide surfaces; 0 keeps the measured
    // square rule (the full width, 1x1 kernels capped at 64).
    U32 tileWidth = 0;
    // Outputs per kernel chunk; 0 means Cout/16. A narrow layer spreads
    // groups of this many outputs over the 16 chunks, each group repeated
    // across 16*chunkOutputs/Cout consecutive chunks.
    U32 chunkOutputs = 0;
    // Input rows ahead of the result base; 0 keeps TileHeight*stride+k-1.
    U32 resultRows = 0;
    // Standalone header word 4 carries the 0xfff800 window bits.
    bool headerWindow = true;
};
// Scheduler outputs, not extrapolated shape formulas. See h16-h17-conv.md.
// Rows below the first block come from the round-2 corpus
// (H16-H17-CONV-FIELDS-r2.md): MobileNetV1 widths 256..1024 and bias.
constexpr Schedule schedules[] = {
    {64,64,64,1,1,1,false,64,0,0x210000,true,-1},
    {32,64,112,1,1,1,false,112,0x50,0x231100,false,-1},
    {64,128,112,1,1,1,false,80,0x50,0x231100,false,-1},
    {64,128,56,1,1,1,false,56,0x50,0x240000,false,-1},
    {3,32,224,3,2,1,false,112,0,0x230000,false,-1},
    {64,64,112,3,1,1,false,112,0,0x200000,true,-1},
    {32,32,112,3,1,32,false,112,0x50,0x230000,false,-1},
    {64,64,112,3,2,64,false,56,0,0x210000,true,-1},
    {128,128,56,3,2,128,false,28,0x30,0x220000,true,-1},
    // round 2
    {256,256,28,3,1,256,false,28,0x50,0x220000,true,-1},
    {512,512,14,3,1,512,false,14,0x30,0x230000,true,-1},
    {1024,1024,7,3,1,1024,false,7,0x30,0x244404,true,-1},
    {256,256,28,3,2,256,false,14,0x20,0x230000,true,-1},
    {512,512,14,3,2,512,false,7,0x20,0x244404,true,-1},
    {128,256,28,1,1,1,false,28,0x50,0x220000,true,4},
    {256,256,28,1,1,1,false,28,0x50,0x220000,true,4},
    {256,512,14,1,1,1,false,14,0x30,0x230000,true,4},
    {512,512,14,1,1,1,false,14,0x30,0x233300,true,4},
    {512,1024,14,1,1,1,false,14,0x30,0x233300,true,4},
    {512,1024,28,1,1,1,false,28,0x50,0x222200,true,4},
    {512,1024,7,1,1,1,false,7,0x30,0x233304,true,5},
    {512,1024,7,1,1,1,true,7,0x30,0x244404,true,5},
    {1024,1024,7,1,1,1,false,7,0x30,0x244404,true,5},
    // Round 3 (t-4235): the two MobileNetV1 layers at 56x56.
    {128,128,56,3,1,128,false,56,0,0x210000,true,-1},
    // Provisional: depthwise 64 at 112 (stride-1 form of the s2 layer), from
    // the measured depthwise 32 at 112.
    {64,64,112,3,1,64,false,112,0x50,0x230000,false,-1},
    {128,128,56,1,1,1,false,56,0x50,0x240000,false,-1},
    // Denoise CNN on the 2x2 space-to-depth grid of a 1080p luma frame
    // (960x540), standalone biased layers, from our own models compiled on
    // the M4 Pro (traces/ane/20261111-denoise-h16g-macos/grid).
    {4,32,960,1,1,1,true,540,0,0x210000,true,1,540,128,0,0,false},
    {32,32,960,3,1,32,true,272,0,0x211100,true,0,540,104,0,273,false},
    {32,32,960,1,1,1,true,4,0x50,0x1a0000,true,10,540,256,4,0,false},
    {32,32,960,3,1,1,true,256,0,0x1a2200,true,10,540,104,4,0},
    {32,16,960,1,1,1,true,16,0x50,0xa2200,true,43,540,64,8,0,false},
};
const Schedule *schedule(ConvShape s) {
    const Schedule *plain = nullptr;
    for (const auto &p : schedules)
        if (s.input.channels == p.cin && s.output.channels == p.cout &&
            s.input.width == p.width && s.input.height == (p.height ? p.height : p.width) &&
            s.kernel == p.kernel &&
            s.stride == p.stride && s.groups == p.groups) {
            if (s.bias == p.bias) return &p;
            if (!p.bias) plain = &p;
        }
    // A biased layer without its own measured row takes the plain row's
    // schedule; only NE bit 0x10 and the kernel bytes change (provisional).
    return s.bias ? plain : nullptr;
}
U32 align64(U32 n) { return (n + 63) & ~U32(63); }
constexpr U32 taskBar(U32 slot) { return 0x20000000u | (slot<<23); }
void word(std::vector<std::uint8_t> &out, U32 value) {
    for (unsigned b = 0; b < 4; ++b) out.push_back(value >> (8*b));
}
void store(std::vector<std::uint8_t> &out, std::size_t at, U32 value) {
    if (at > out.size() || out.size()-at < 4)
        throw std::logic_error("H16/H17 word is outside task stream");
    for (unsigned b = 0; b < 4; ++b) out[at+b] = value >> (8*b);
}
// Rebuild packed dense/scatter headers from register addresses. The high
// relocation flags are part of the record grammar, not register values.
void record(Task &t, const std::vector<U32> &addresses, U32 flags = 0) {
    if (addresses.empty()) return;
    const U32 base = addresses.front();
    bool dense = true;
    for (std::size_t i = 0; i < addresses.size(); ++i)
        dense &= addresses[i] == base + 4*i;
    U32 header = base/4 | flags;
    if (dense) {
        if (addresses.size() > 64) throw std::logic_error("record too long");
        header |= (addresses.size()-1) << 15;
    } else {
        header |= 0x80000000u;
        for (std::size_t i = 1; i < addresses.size(); ++i) {
            U32 delta = (addresses[i]-base)/4;
            if (!delta || delta > 16) throw std::logic_error("scatter too wide");
            header |= 1u << (delta+14);
        }
    }
    word(t.bytes, header);
    for (U32 address : addresses) {
        if (address == 0x5510) t.kernelRelocation = t.bytes.size();
        word(t.bytes, t.registers.at(address));
    }
}
void range(Task &t, U32 lo, U32 hi, U32 flags = 0) {
    std::vector<U32> addresses;
    for (const auto &[a,v] : t.registers) {
        (void)v;
        if (a >= lo && a <= hi) addresses.push_back(a);
    }
    record(t, addresses, flags);
}
void pack(Task &t) {
    t.bytes.clear();
    for (U32 h : t.header) word(t.bytes, h);
    if (t.registers.count(0x5500)) {
        if (t.registers.count(0x5520)) {
            std::vector<U32> coefficients{0x5500};
            for (U32 a=0x5520;a<=0x5540;a+=4) coefficients.push_back(a);
            record(t,coefficients); range(t,0x5544,0x555c);
        } else record(t,{0x5500});
    }
    // Reset chunk size 64 is omitted, including mixed sparse tables.
    // Split across a default hole; contiguous offsets/sizes share a record.
    std::vector<U32> chunk;
    for (const auto &[a,v] : t.registers) {
        (void)v;
        if (a < 0x5564 || a > 0x55dc) continue;
        if (!chunk.empty() && a != chunk.back()+4) {
            record(t,chunk); chunk.clear();
        }
        chunk.push_back(a);
    }
    record(t,chunk);
    range(t,0x0004,0x000c); range(t,0x0014,0x004c);
    if (t.registers.count(0x4d08)) {
        std::vector<U32> sourceGeometry;
        for (U32 address : {0x4d08u,0x4d18u,0x4d1cu})
            if (t.registers.count(address)) sourceGeometry.push_back(address);
        record(t,sourceGeometry);
    }
    range(t,0x4d68,0x4d68);
    if (t.transformerStagingRecords) {
        range(t,0x4104,0x4108); range(t,0x4110,0x415c);
    } else if (t.transformerContinuationRecords) {
        range(t,0x4114,0x415c);
    } else if (t.registers.at(0x4148) == 0x50017a) {
        range(t,0x4104,0x4108); range(t,0x4114,0x414c);
    } else {
        range(t,0x4104,0x4120); range(t,0x4148,0x415c);
    }
    range(t,0x4900,0x4910); range(t,0x5110,0x5150);
    range(t,0x5900,0x592c);
    range(t,0x5510,0x5514,t.kernelSlotFlags);
    range(t,0x4d10,0x4d14,t.sourceSlotFlags);
    range(t,0x5108,0x510c,t.resultSlotFlags);
    range(t,0x4d00,0x4d00,0x22000000);
    range(t,0x5100,0x5100,0x22000000);
    // DMA address records are relocation operands, emitted separately from
    // the ordinary register records. They must not also appear in 4d08 range.
    if (t.bytes.size()/4 > 0x7ff) throw std::invalid_argument("task exceeds TaskSize");
    t.header[0] = U32(t.bytes.size()/4)<<16 | (t.header[0]&0xffff);
    store(t.bytes,0,t.header[0]);
}
// Kernel bytes per output lane. Dense sections (every stride-1 form, and
// the dense stride-2 form an executable package uses) follow the packers:
// depthwise lanes hold Cout/16 channels of taps (+1 bias row), regular
// lanes hold Cout/16 columns of Cin*taps rows (+1 bias row), padded to 64.
// The sparse stride-2 vectors reproduce Apple's zero-skipping sections for
// the campaign's BLOBFILE view only (descriptor parity, never packaging).
std::array<U32,16> chunks(ConvShape s, bool sparse) {
    std::array<U32,16> out{};
    const bool dw = s.groups == s.input.channels;
    const U32 taps = s.kernel*s.kernelWidth;
    const U32 rows = (dw ? 1 : s.input.channels)*taps + (s.bias ? 1 : 0);
    const Schedule *p = schedule(s);
    if (s.stride == 1 && p && p->chunkOutputs) {
        out.fill(align64(2*rows*p->chunkOutputs));
    } else if (s.stride == 1 || !sparse) {
        out.fill(align64(2*rows*(s.output.channels/16)));
    } else if (dw && s.input.channels == 64) out.fill(128);
    else if (dw && s.input.channels == 128) {
        for (unsigned i = 0; i < 16; ++i) out[i] = i < 7 ? 192 : 256;
    } else if (dw && s.input.channels == 256) {
        out.fill(0x1c0);
        for (unsigned i : {1u,2u,4u,5u,6u}) out[i] = 0x180;
    } else if (dw && s.input.channels == 512) out.fill(0x3c0);
    else {
        out.fill(128); out[0] = 64;
    }
    return out;
}
Task task(Generation gen, Layer layer, bool sparse, unsigned stage, unsigned count,
          U32 srcBase, U32 resultBase, U32 kernelBase, U32 residentRow,
          U32 residentStride) {
    const auto s = layer.shape;
    const auto &p = *schedule(s);
    const bool first = stage == 0, last = stage+1 == count;
    const bool linked = count != 1;
    const bool dw = s.groups == s.input.channels;
    const bool h17 = gen == Generation::H17;
    Task t;
    // ExeCycles (header[1]) is unknown; zero is an explicit unmodelled hint.
    t.header = {stage,0, first ? (last ? 0x04000068u : 0x68u)
                               : (last ? 0x04000000u : 0u),
                0, first ? ((!linked && !p.headerWindow) ? 0x68u : kDispatchLimitFirst) : (last ? kDispatchLimitFinal
                                    : (h17 ? kDispatchLimitMiddleH17 : kDispatchLimitMiddleH16G)),
                0,0, last ? 0u : (count == 2 ? 0x7fu
                                  : (first ? 0x01ffffffu : 0x7fffffffu)),
                last ? 0x00050009u : 0x00050001u};
    auto &r = t.registers;
    r[4]=s.input.width; r[8]=s.input.height; r[12]=s.input.channels;
    r[0x14]=s.output.width; r[0x18]=s.output.height;
    // 16 output channels is the reset value and is not written.
    if (s.output.channels != 16) r[0x1c]=s.output.channels;
    if (s.kernel != 1) {
        U32 pad = s.stride == 1 ? 1 : 0;
        r[0x28]=s.kernel | s.kernel<<6 | s.stride<<13 | s.stride<<15 |
                   pad<<17 | pad<<22 | 1u<<28 | 1u<<30;
    }
    if (dw) r[0x30]=0x14000;
    r[0x34]=p.tileHeight; r[0x3c]=p.common;
    // Measured generation delta (r2): standalone depthwise C256 28->14.
    if (!h17 && dw && s.stride==2 && s.input.channels==256) r[0x3c]=0x233300;
    if (linked && !first && !last) r[0x3c] |= 0x1100;
    // wide3x3 (bit 27): the measured dense 3x3 C64 layer. Quantized weights
    // keep it only for signed codes and palettes without zero points.
    const bool unsignedCodes=layer.quant.enabled &&
        (layer.quant.kind==U32(QuantFormat::UInt8) || layer.quant.kind==U32(QuantFormat::UInt4));
    if (h17 && s.kernel==3 && s.groups==1 && s.input.channels==64 &&
        !(layer.quant.enabled && (layer.quant.zeroPoints || unsignedCodes)))
        r[0x3c] |= 1u<<27;
    U32 ocg=0;
    if (p.ocg >= 0) ocg=U32(p.ocg);
    else if (!dw) for (U32 n=s.output.channels/16; n>1; n>>=1) ++ocg;
    if (ocg != 3) r[0x40]=ocg;
    r[0x4c]=h17 ? 0x200000 : 0x100000;
    // The L2 source row is the row's bytes rounded up to 16 (7 -> 16,
    // 14 -> 32, 28 -> 64); 1x1 kernels cap the row at 64 pixels.
    const U32 srcPixels=p.tileWidth ? p.tileWidth
                                    : (s.kernel==1 ? std::min(s.input.width,64u) : s.input.width);
    const U32 srcRow=first ? ((2*srcPixels+15)&~15u) : residentRow;
    const U32 srcStride=first ? s.input.channels*srcRow+p.sourceSkew : residentStride;
    r[0x4104]=first ? 0x500172 : 0x120;
    if (first) r[0x4108]=0x500130;
    if (srcBase) r[0x4110]=srcBase;
    r[0x4114]=srcRow; r[0x4118]=srcStride;
    if (first) r[0x411c]=r[0x4120]=s.input.channels*srcRow;
    r[0x4148]=!linked ? (p.direct ? 0x50017a : 0x500172)
                                    : (last ? 0x142 : (first ? 0x500170 : 0x140));
    if (!linked) resultBase=std::min(s.input.height,
        p.resultRows ? p.resultRows : p.tileHeight*s.stride+s.kernel-1)*srcStride;
    if (resultBase) r[0x414c]=resultBase;
    if (!p.direct || linked) {
        const U32 row=linked ? 2*s.output.width : 2*std::min(s.output.width,64u);
        // The stem and depthwise use the full internal width.
        const U32 dstRow=s.kernel==3 ? 2*s.output.width : row;
        U32 skew=4*(align64(2*s.output.width)-2*s.output.width);
        if (linked && !last && dw) skew=0x80;
        if (linked && first && count==3) skew=0x20;
        r[0x4150]=dstRow; r[0x4154]=s.output.channels*dstRow+skew;
        if (last) r[0x4158]=r[0x415c]=s.output.channels*dstRow;
    }
    const bool sparseKernel = s.stride==2 && sparse;
    if (layer.quant.enabled) {
        // Quantized weights (vane neCfgQuant/neOpQuant): wKind, wWidth, hasZP,
        // and the H17 flag only without zero points; integer formats clear
        // the unscaled nibble, palettes keep 0xf; 0x490c is always written.
        const auto &q=layer.quant;
        r[0x4900]=(q.zeroPoints ? 0x01000000u : 0x10000000u) | U32(q.width)<<4 | q.kind;
        r[0x4904]=0x100000 | (q.palette ? 0x3c00 : 0) | (q.perLaneScale ? 0x4000 : 0) |
                  (layer.relu ? 0x10000 : 0) | (s.bias ? 0x10 : 0);
        r[0x490c]=U32(q.biasShift)<<16;
        r[0x4910]=q.tensorScale | U32(q.scaleExponent)<<16;
    } else {
        if (h17 || sparseKernel) r[0x4900]=(h17 ? 0x10000082 : 0x82) | (sparseKernel ? 0x100 : 0);
        r[0x4904]=0x103c00 | (layer.relu ? 0x10000 : 0) | (s.bias ? 0x10 : 0);
        r[0x4910]=0x3c00;
    }
    // Fused activation table (vane neOp lut bit 17; neScale keeps the 1.0
    // pre-scale already in 0x4910).
    if (layer.lut) r[0x4904]=(r[0x4904]&~0x10000u) | 0x20000u;
    if (first) {
        r[0x4d00]=0x21; r[0x4d08]=0xce;
        r[0x4d10]=r[0x4d14]=0;
        r[0x4d18]=align64(2*s.input.width);
        r[0x4d1c]=r[0x4d18]*s.input.height; r[0x4d68]=0x1002031;
    }
    if (last) {
        r[0x5100]=(h17 ? 0x21 : 0x31) | (linked ? stage<<16 : (p.direct ? 1u<<24 : 0));
        r[0x5108]=r[0x510c]=0;
        r[0x5110]=align64(2*s.output.width);
        r[0x5114]=r[0x5110]*s.output.height; r[0x5138]=0x1302031;
        // These decoded CacheDMA writes ARE present in all final conv tasks,
        // despite the field report's sentence saying the block is unwritten.
        r[0x5900]=0x12; r[0x5904]=0xa000a0;
        if (linked) r[0x5908]=stage<<16 | 0xe0;
        r[0x5918]=0; r[0x5928]=0x7f0000; r[0x592c]=0x20010701;
    }
    r[0x5500]=(stage+1)<<16 | (last ? 0x2c0 : 0x240) | (sparseKernel ? 0x20 : 0);
    r[0x5510]=kernelBase; r[0x5514]=0;
    const auto sizes=layer.kernelChunks[0] ? layer.kernelChunks : chunks(s,sparse);
    U32 offset=0;
    for (unsigned i=0; i<16; ++i) {
        r[0x5520+4*i]=stage<<16 | 0x21;
        if (i) r[0x5560+4*i]=offset;
        if (sizes[i]!=64) r[0x55a0+4*i]=sizes[i];
        offset+=sizes[i];
    }
    return t;
}

U32 linearInternalRow(U32 tokens) {
    return align64(2*tokens)+16;
}

std::vector<U32> linearOutputSlices(U32 tokens, U32 cin, U32 cout,
                                    bool bias, bool gelu) {
    if (tokens != 1500) return {cout};
    const std::uint64_t budget = 1024*1024;
    std::vector<U32> slices;
    U32 remaining = cout;
    while (remaining) {
        const auto fits=[&](U32 candidate) {
            const std::uint64_t lanes = candidate/16;
            const std::uint64_t group = align64(2*(cin+(bias ? 1u : 0u))*lanes)
                                      + (gelu ? 128u : 0u);
            return 16*group <= budget;
        };
        U32 candidate=remaining;
        if (!fits(candidate)) {
            candidate=remaining/16*16;
            while (candidate && !fits(candidate)) candidate-=16;
            candidate=candidate/(candidate>=256 ? 256 : 32)
                     *(candidate>=256 ? 256 : 32);
        }
        if (!candidate) throw std::invalid_argument(
            "one transformer-linear output slice exceeds the 1 MiB kernel envelope");
        slices.push_back(candidate);
        remaining -= candidate;
    }
    return slices;
}

std::vector<U32> linearLaneWidths(U32 outputs) {
    // The scratch-backed narrow contraction treats a sub-256 slice as one
    // (possibly non-power-of-two) interleave. Wider slices use 256-channel
    // chunks and a power-of-two tail.
    if (outputs<256) return {outputs/16};
    std::vector<U32> widths;
    U32 remaining = outputs;
    while (remaining) {
        U32 lanes = 1;
        while (lanes < 16 && 32*lanes <= remaining) lanes *= 2;
        widths.push_back(lanes);
        remaining -= 16*lanes;
    }
    return widths;
}

std::vector<std::uint8_t> packLinearSlice(
    U32 cin, U32 firstOutput, U32 outputs, const std::uint8_t *weights,
    const std::uint8_t *bias, const std::uint8_t *table, std::size_t tableBytes) {
    const auto widths = linearLaneWidths(outputs);
    const std::size_t rows = cin+(bias ? 1 : 0);
    std::size_t groupBytes = 0;
    for (U32 width : widths) groupBytes += 2*rows*width;
    groupBytes = align64(U32(groupBytes));
    std::vector<std::uint8_t> packed(16*(groupBytes+tableBytes));
    U32 chunkFirst = 0;
    for (U32 group=0; group<16; ++group) {
        const std::size_t groupStart=group*(groupBytes+tableBytes);
        if (tableBytes)
            std::copy(table,table+tableBytes,packed.begin()+groupStart);
        std::size_t cursor=groupStart+tableBytes;
        chunkFirst=0;
        for (U32 width : widths) {
            if (bias) for (U32 lane=0; lane<width; ++lane) {
                const U32 output=firstOutput+chunkFirst+group*width+lane;
                packed[cursor++]=bias[2*output];
                packed[cursor++]=bias[2*output+1];
            }
            for (U32 input=0; input<cin; ++input)
                for (U32 lane=0; lane<width; ++lane) {
                    const U32 output=firstOutput+chunkFirst+group*width+lane;
                    const std::size_t source=2*(std::size_t(output)*cin+input);
                    packed[cursor++]=weights[source];
                    packed[cursor++]=weights[source+1];
                }
            chunkFirst += 16*width;
        }
    }
    return packed;
}

Task linearStagingTask(U32 tokens, U32 cin, bool wide) {
    Task t;
    t.transformerStagingRecords=true;
    // A standalone object binds its first external surface at BAR 6.  Wide
    // contractions stage through the fixed scratch aperture at BAR 3.
    t.sourceSlotFlags=taskBar(6);
    if (wide) t.resultSlotFlags=taskBar(3);
    const U32 row=linearInternalRow(tokens);
    U32 dependency=0;
    if (!wide) {
        const U32 dispatches=(cin*row+0xffff)/0x10000;
        if (dispatches>=32) throw std::invalid_argument(
            "transformer-linear staging exceeds the decoded dependency mask");
        dependency=(U32(1)<<dispatches)-1;
    }
    t.header={0,0,0x68,0,0x68,0,0,dependency,0x50001};
    auto &r=t.registers;
    r[4]=r[0x14]=cin; r[8]=r[0x18]=1; r[0xc]=r[0x1c]=tokens;
    r[0x30]=0x84000; r[0x34]=1; r[0x3c]=0x30210100; r[0x4c]=0x100000;
    r[0x4104]=0x500172; r[0x4108]=0x500130; r[0x4114]=0x100;
    r[0x4118]=r[0x411c]=r[0x4120]=tokens*0x100;
    if (wide) {
        r[0x4148]=0x50087a; r[0x414c]=tokens*0x100;
    } else {
        r[0x4110]=cin*row; r[0x4148]=0x500170; r[0x4150]=row;
    }
    r[0x4904]=0x103c0c; r[0x4910]=0x3c00;
    r[0x4d00]=0x21; r[0x4d08]=0xce; r[0x4d10]=r[0x4d14]=0;
    r[0x4d1c]=2*cin; r[0x4d68]=0x1002031;
    if (wide) {
        r[0x5100]=0x10000f1; r[0x5108]=r[0x510c]=0;
        r[0x5114]=tokens*16; r[0x5138]=0x8302031;
    }
    pack(t);
    return t;
}

Task linearComputeTask(U32 tokens, U32 cin, U32 cout, U32 slice,
                       U32 firstOutput, U32 taskIndex, U32 taskCount,
                       U32 kernelBase, bool wide, bool bias, bool gelu,
                       U32 outputScale) {
    Task t;
    // The object writer places input/output/__KERN_0 at BAR 6/7/8.  Bias and
    // post-op tables are packed into __KERN_0 alongside the weights, so every
    // coefficient slice uses BAR 8.  Wide contractions read staged data from
    // the fixed scratch aperture at BAR 3.
    t.kernelSlotFlags=taskBar(8);
    t.resultSlotFlags=taskBar(7);
    if (wide) t.sourceSlotFlags=taskBar(3);
    if (!wide && taskIndex>1) t.transformerContinuationRecords=true;
    const bool last=taskIndex+1==taskCount;
    U32 dependency=0;
    if (!last && !wide) {
        const U32 dispatches=(cin*linearInternalRow(tokens)+0xffff)/0x10000;
        dependency=(U32(1)<<dispatches)-1;
    }
    bool serialized = false;
    if (wide) serialized=!bias;
    else if (tokens==128 && cin>cout) serialized=true;
    else if (gelu && (tokens==128 || cin>=512)) serialized=true;
    else if (outputScale!=0x3c00 && cin!=512) serialized=true;
    else if (bias && ((tokens==128 && cout>cin) ||
                      (tokens==1500 && cin==384 && cout==384))) serialized=true;
    t.header={taskIndex,0,last ? 0x04000000u : 0u,0,
              serialized ? (last ? kDispatchLimitFinal : kDispatchLimitMiddleH16G) : 0x28u,
              0,0,dependency,last ? 0x50009u : 0x50001u};
    auto &r=t.registers;
    r[4]=r[0x14]=tokens; r[8]=r[0x18]=1; r[0xc]=cin; r[0x1c]=slice;
    r[0x34]=1;
    r[0x3c]=wide && slice<=64 ? 0x10220200
            : wide && slice<256 ? 0x10210100 : 0x10200000;
    if (!wide) r[0x40]=4;
    else {
        U32 ocg=0;
        for (U32 lanes=slice/16; lanes>1; lanes=(lanes+1)/2) ++ocg;
        if (ocg!=3) r[0x40]=ocg;
    }
    r[0x4c]=0x100000;
    if (wide) {
        r[0x4104]=taskIndex==1 ? 0x862 : 0x842;
        r[0x4114]=0x100;
        r[0x4118]=r[0x411c]=r[0x4120]=cin*0x100;
        r[0x4148]=0x14a; r[0x414c]=cin*0x100;
        r[0x4d00]=0x0f000000+taskIndex*0x01010000+(last ? 0x41 : 0xe1);
        r[0x4d08]=last ? 0x4e : 0xee;
        r[0x4d10]=r[0x4d14]=0; r[0x4d1c]=tokens*16;
        r[0x4d68]=0x8002031;
    } else {
        if (taskIndex==1) r[0x4104]=0x120;
        r[0x4114]=linearInternalRow(tokens); r[0x4148]=0x14a;
        r[0x414c]=cin*linearInternalRow(tokens);
    }
    r[0x4904]=0x103c00 | (bias ? 0x10 : 0) | (gelu ? 0x20000 : 0);
    r[0x4910]=outputScale;
    r[0x5100]=0x1000031 | taskIndex<<16; r[0x5108]=r[0x510c]=0;
    r[0x5114]=2*cout; r[0x5138]=0x1302031;
    if (firstOutput) r[0x5150]=firstOutput<<16;
    r[0x5500]=(taskIndex+1)<<16 | (last ? 0x2c0 : 0x240);
    r[0x5510]=kernelBase; r[0x5514]=0;
    const U32 lanes=slice/16;
    const U32 laneBytes=align64(2*(cin+(bias ? 1u : 0u))*lanes)
                      +(gelu ? 128u : 0u);
    U32 offset=0;
    for (U32 lane=0; lane<16; ++lane) {
        r[0x5520+4*lane]=taskIndex<<16 | 0x21;
        if (lane) r[0x5560+4*lane]=offset;
        if (laneBytes!=64) r[0x55a0+4*lane]=laneBytes;
        offset+=laneBytes;
    }
    if (last) {
        r[0x5900]=0x12; r[0x5904]=0xa000a0; r[0x5908]=taskIndex<<16|0xe0;
        r[0x5918]=0; r[0x5928]=0x7f0000; r[0x592c]=0x20010701;
    }
    pack(t);
    return t;
}

Task whisperStem1Task(U32 tokens, U32 cout, U32 kernelBytes, bool gelu) {
    Task t;
    t.kernelSlotFlags=taskBar(8);
    t.sourceSlotFlags=taskBar(6);
    t.resultSlotFlags=taskBar(7);
    const U32 externalRow=align64(2*tokens);
    t.header={0,0,0x04000068,0,
              (gelu || cout>=512) ? kDispatchLimitFirst : 0x68u,
              0,0,0,0x50009};
    auto &r=t.registers;
    r[4]=r[0x14]=tokens; r[8]=r[0x18]=1; r[0xc]=80; r[0x1c]=cout;
    r[0x28]=0x5002a043; r[0x34]=1; r[0x3c]=0x200000;
    r[0x40]=4; r[0x4c]=0x100000;
    r[0x4104]=0x500172; r[0x4108]=0x500130;
    r[0x4114]=0x150; r[0x4118]=r[0x411c]=r[0x4120]=80*0x150;
    r[0x4148]=0x50017a; r[0x414c]=80*0x150;
    r[0x4904]=0x103c10 | (gelu ? 0x20000 : 0); r[0x4910]=0x3c00;
    r[0x4d00]=0x21; r[0x4d08]=0xce; r[0x4d10]=r[0x4d14]=0;
    r[0x4d1c]=externalRow; r[0x4d68]=0x1002031;
    r[0x5100]=0x1000031; r[0x5108]=r[0x510c]=0;
    r[0x5114]=externalRow; r[0x5138]=0x1302031;
    r[0x5500]=0x102c0; r[0x5510]=0; r[0x5514]=0;
    const U32 laneBytes=kernelBytes/16;
    U32 offset=0;
    for (U32 lane=0;lane<16;++lane) {
        r[0x5520+4*lane]=0x21;
        if (lane) r[0x5560+4*lane]=offset;
        if (laneBytes!=64) r[0x55a0+4*lane]=laneBytes;
        offset+=laneBytes;
    }
    r[0x5900]=0x12; r[0x5904]=0xa000a0; r[0x5918]=0;
    r[0x5928]=0x7f0000; r[0x592c]=0x20010701;
    pack(t);
    return t;
}

std::vector<U32> whisperStem2Slices(U32 channels, bool gelu) {
    if (channels==384) return gelu ? std::vector<U32>{128,256}
                                   : std::vector<U32>{384};
    return gelu ? std::vector<U32>{64,224,224}
                : std::vector<U32>{208,288,16};
}

std::vector<U32> whisperStem2FirstOutputs(U32 channels, bool gelu) {
    if (channels==384) return gelu ? std::vector<U32>{256,0}
                                   : std::vector<U32>{0};
    return gelu ? std::vector<U32>{448,224,0}
                : std::vector<U32>{304,0,288};
}

bool whisperStemNonzeroHalf(const std::uint8_t *value) {
    return value[0] || (value[1]&0x7f);
}
void whisperStemHalf(std::vector<std::uint8_t> &out,
                     const std::uint8_t *value) {
    out.push_back(value[0]); out.push_back(value[1]);
}

// One output-lane group of the phase-sparse 1x3 writer. Each input channel
// occupies four even-width phase rows: taps 0,2,1, then an all-zero row.
// Sixteen logical halfword slots share one little-endian nonzero mask.
// Signed zero is structural zero; every other fp16 bit pattern is retained.
std::vector<std::uint8_t> packWhisperStem2Group(
    U32 cin, U32 firstOutput, U32 outputs, U32 group,
    const std::uint8_t *weights, const std::uint8_t *bias,
    const std::uint8_t *table, std::size_t tableBytes) {
    std::vector<std::uint8_t> out;
    if (tableBytes) out.insert(out.end(),table,table+tableBytes);
    U32 chunkFirst=0;
    for (U32 width : linearLaneWidths(outputs)) {
        std::vector<U32> indices;
        for (U32 lane=0;lane<width;++lane)
            indices.push_back(firstOutput+chunkFirst+group*width+lane);
        for (U32 output : indices) whisperStemHalf(out,bias+2*output);
        U32 encoded=(13*width*cin+511)/512;
        encoded=(encoded+1)&~U32(1);
        out.push_back(0); out.push_back(std::uint8_t(encoded));
        out.push_back(std::uint8_t(encoded>>8));

        const U32 evenWidth=(width+1)&~U32(1);
        std::vector<const std::uint8_t *> slots;
        slots.reserve(std::size_t(cin)*4*evenWidth);
        for (U32 input=0;input<cin;++input) {
            for (U32 tap : {0u,2u,1u}) {
                for (U32 output : indices)
                    slots.push_back(weights+2*((std::size_t(output)*cin+input)*3+tap));
                for (U32 lane=width;lane<evenWidth;++lane) slots.push_back(nullptr);
            }
            for (U32 lane=0;lane<evenWidth;++lane) slots.push_back(nullptr);
        }
        if (slots.size()%16) throw std::logic_error(
            "Whisper sparse plane is not a whole mask vector");
        for (std::size_t at=0;at<slots.size();at+=16) {
            U32 mask=0;
            for (U32 lane=0;lane<16;++lane)
                if (slots[at+lane] && whisperStemNonzeroHalf(slots[at+lane]))
                    mask|=1u<<lane;
            out.push_back(std::uint8_t(mask)); out.push_back(std::uint8_t(mask>>8));
            for (U32 lane=0;lane<16;++lane)
                if (mask&(1u<<lane)) whisperStemHalf(out,slots[at+lane]);
        }
        chunkFirst+=16*width;
    }
    while (out.size()%64) out.push_back(0);
    return out;
}

Task whisperStem2Task(U32 cin, U32 slice, U32 firstOutput,
                      U32 taskIndex, U32 taskCount, U32 kernelBase,
                      const std::array<U32,16> &chunkBytes, bool gelu) {
    Task t;
    t.kernelSlotFlags=taskBar(8);
    t.sourceSlotFlags=taskBar(6);
    t.resultSlotFlags=taskBar(7);
    const bool first=taskIndex==0,last=taskIndex+1==taskCount;
    t.header={taskIndex,0,first ? (last ? 0x04000068u : 0x68u)
                               : (last ? 0x04000000u : 0u),
              0,first ? kDispatchLimitFirst : (last ? kDispatchLimitFinal : kDispatchLimitMiddleH16G),
              0,0,0,last ? 0x50009u : 0x50001u};
    auto &r=t.registers;
    r[4]=3000; r[8]=1; r[0xc]=cin;
    r[0x14]=1500; r[0x18]=1;
    // The one-lane tail uses the measured zero code for sixteen outputs.
    if (slice!=16) r[0x1c]=slice;
    r[0x28]=0x5000c043; r[0x34]=1; r[0x3c]=0x200000;
    if (slice==64) r[0x40]=2;
    else if (slice!=128) r[0x40]=4;
    r[0x4c]=0x100000;
    r[0x4104]=first ? 0x500172 : 0x142;
    if (first) r[0x4108]=0x500130;
    r[0x4114]=0x240;
    r[0x4118]=r[0x411c]=r[0x4120]=cin*0x240;
    r[0x4148]=first ? 0x50017a : 0x14a;
    r[0x414c]=cin*0x240;
    r[0x4900]=0x182; r[0x4904]=0x103c10|(gelu ? 0x20000 : 0);
    r[0x4910]=0x3c00;
    r[0x4d00]=taskIndex<<16|(last ? (first ? 0x21 : 0xc1) : 0xe1);
    r[0x4d08]=last ? 0xce : 0xee;
    r[0x4d10]=r[0x4d14]=0; r[0x4d1c]=align64(6000);
    r[0x4d68]=0x1002031;
    r[0x5100]=0x1000031|taskIndex<<16;
    r[0x5108]=firstOutput*align64(3000); r[0x510c]=0;
    r[0x5114]=align64(3000); r[0x5138]=0x1302031;
    r[0x5500]=(taskIndex+1)<<16|(last ? 0x2e0 : 0x260);
    r[0x5510]=kernelBase; r[0x5514]=0;
    U32 offset=0;
    for (U32 lane=0;lane<16;++lane) {
        r[0x5520+4*lane]=taskIndex<<16|0x21;
        if (lane) r[0x5560+4*lane]=offset;
        if (chunkBytes[lane]!=64) r[0x55a0+4*lane]=chunkBytes[lane];
        offset+=chunkBytes[lane];
    }
    if (last) {
        r[0x5900]=0x12; r[0x5904]=0xa000a0;
        if (!first) r[0x5908]=taskIndex<<16|0xe0;
        r[0x5918]=0; r[0x5928]=0x7f0000; r[0x592c]=0x20010701;
    }
    pack(t);
    return t;
}

Task whisperTransposeTask(U32 channels) {
    Task t;
    t.sourceSlotFlags=taskBar(6);
    t.resultSlotFlags=taskBar(7);
    t.header={0,0,0x04000068,0,0x68,0,0,0,0x50009};
    auto &r=t.registers;
    r[0x5500]=0x80;
    r[4]=r[0x14]=1500; r[8]=r[0x18]=1;
    r[0xc]=r[0x1c]=channels;
    r[0x30]=0x84000; r[0x34]=1; r[0x3c]=0x30210100; r[0x4c]=0x100000;
    r[0x4104]=0x500172; r[0x4108]=0x500130; r[0x4114]=0x100;
    r[0x4118]=r[0x411c]=r[0x4120]=channels*0x100;
    r[0x4148]=0x50017a; r[0x414c]=channels*0x100;
    r[0x4904]=0x103c0c; r[0x4910]=0x3c00;
    r[0x4d00]=0x21; r[0x4d08]=0xce; r[0x4d10]=r[0x4d14]=0;
    r[0x4d1c]=align64(3000); r[0x4d68]=0x1002031;
    r[0x5100]=0x1000031; r[0x5108]=r[0x510c]=0;
    r[0x5114]=2*channels; r[0x5138]=0x1302031;
    r[0x5900]=0x12; r[0x5904]=0xa000a0; r[0x5918]=0;
    r[0x5928]=0x7f0000; r[0x592c]=0x20010701;
    pack(t);
    return t;
}

U32 fp32Bits(float value) {
    U32 bits=0;
    static_assert(sizeof(bits)==sizeof(value));
    std::memcpy(&bits,&value,sizeof(bits));
    return bits;
}

void layerNormHeader(Task &task,U32 index,U32 dependency,U32 mode=1) {
    task.header={index,0,0,0,0x28,0,0,dependency,mode};
}

void packLayerNormLongLoad(Task &task,U32 index,bool noResultBase) {
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x34,0x3c,0x44,0x4c});
    record(task,{0x4d08,0x4d1c});record(task,{0x4d68});
    if(index==0) {
        record(task,{0x4104,0x4108});
        record(task,{0x4110,0x4114,0x4118,0x411c,0x4120,0x4148,0x414c,0x4150});
    } else {
        record(task,{0x4104,0x4110,0x4114,0x4118,0x411c,0x4120});
        if(noResultBase) record(task,{0x4150}); else record(task,{0x414c,0x4150});
    }
    record(task,{0x4514});record(task,{0x4d10,0x4d14},taskBar(6));
    record(task,{0x4d00},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|index;store(task.bytes,0,task.header[0]);
}

void packLayerNormLongVariance(Task &task,U32 index,bool noSourceBase,
                               bool edge) {
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x34,0x3c,0x44,0x48,0x4c});
    record(task,{0x4d0c,0x4d34});record(task,{0x4d6c});
    if(index==4) {
        record(task,{0x4104,0x4108});
        record(task,{0x4110,0x4114,0x4124,0x4128,0x412c,0x4130,0x4134,0x414c,0x4150});
    } else if(noSourceBase) {
        record(task,{0x4104,0x4108});
        record(task,{0x4114,0x4124,0x4128,0x412c,0x4130,0x4134,0x414c,0x4150});
    } else if(edge) {
        record(task,{0x4108,0x4110,0x4114,0x4124,0x4128,0x412c,0x4130,0x4134});
        record(task,{0x414c,0x4150});
    } else {
        record(task,{0x4104,0x4108});
        record(task,{0x4110,0x4114,0x4124,0x4128,0x412c,0x4130,0x4134,0x414c,0x4150});
    }
    record(task,{0x4500,0x450c,0x4514});
    record(task,{0x4d28,0x4d2c},taskBar(6));record(task,{0x4d04},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|index;store(task.bytes,0,task.header[0]);
}

Task layerNormLongLoadTask(U32 channels,U32 index) {
    const U32 tile=384,edge=1500-3*tile,row=2*channels;
    const bool edgeTile=index==0;Task task;
    task.header={index,0,index==0?0x68u:0u,0,
        index==0?kDispatchLimitFirst:kDispatchLimitMiddleH16G,0,0,1,1};
    auto &r=task.registers;r[4]=r[0x14]=channels;r[8]=r[0x18]=1;
    r[12]=r[0x1c]=edgeTile?edge:tile;r[0x34]=1;r[0x3c]=0x50;r[0x44]=9;r[0x4c]=0;
    r[0x4104]=index?0x142:0x500172;if(!index)r[0x4108]=0x500130;
    r[0x4110]=1500*32;r[0x4114]=row;
    const U32 bytes=(edgeTile?edge:tile)*row;
    r[0x4118]=r[0x411c]=r[0x4120]=bytes;
    if(!index)r[0x4148]=0x500130;
    const U32 position=3-index;if(position)r[0x414c]=position*tile*16;
    r[0x4150]=16;r[0x4514]=fp32Bits(1.0f/float(channels));
    r[0x4d00]=index<<16|0xe1;r[0x4d08]=0xee;
    r[0x4d10]=position*tile*row;r[0x4d14]=0;r[0x4d1c]=row;r[0x4d68]=0x1002031;
    packLayerNormLongLoad(task,index,index==3);return task;
}

Task layerNormLongVarianceTask(U32 channels,U32 index) {
    const U32 tile=384,edge=1500-3*tile,row=2*channels;
    const U32 position=index==7?3:6-index;const bool last=index==7;
    Task task;task.header={index,0,0,0,kDispatchLimitMiddleH16G,0,0,1,1};auto &r=task.registers;
    r[4]=r[0x14]=channels;r[8]=r[0x18]=1;r[12]=r[0x1c]=last?edge:tile;
    r[0x34]=1;r[0x3c]=0x60;r[0x44]=9;r[0x48]=1;r[0x4c]=0;
    if(index!=7)r[0x4104]=0x400100;r[0x4108]=0x142;
    if(position)r[0x4110]=position*tile*16;r[0x4114]=16;r[0x4124]=1500*32;
    r[0x4128]=row;const U32 bytes=(last?edge:tile)*row;
    r[0x412c]=r[0x4130]=r[0x4134]=bytes;
    r[0x414c]=1500*16+position*tile*16;r[0x4150]=16;
    r[0x4500]=0x92010;r[0x450c]=0x37280000;r[0x4514]=fp32Bits(1.0f/float(channels));
    r[0x4d04]=index<<16|0xe1;r[0x4d0c]=0xee;
    r[0x4d28]=position*tile*row;r[0x4d2c]=0;r[0x4d34]=row;r[0x4d6c]=0x1002031;
    packLayerNormLongVariance(task,index,index==6,last);return task;
}

Task layerNormLongReduceTask(U32 channels) {
    Task task;layerNormHeader(task,8,channels==512?0x1ffffff:0,
                             channels==512?1:0);auto &r=task.registers;
    task.header[4]=kDispatchLimitMiddleH16G;
    r[4]=r[0x14]=channels;r[8]=r[0x18]=1;r[12]=r[0x1c]=1500;
    r[0x34]=1;r[0x3c]=0x40;r[0x44]=7;r[0x4c]=0;
    r[0x4104]=0x142;r[0x4108]=0x400100;
    r[0x4110]=channels==384?0x184f80:0x182b80;r[0x4114]=0x100;
    r[0x4118]=r[0x411c]=r[0x4120]=1500*0x100;r[0x4128]=16;r[0x412c]=1500*16;
    if(channels==384){r[0x4148]=0x103;r[0x414c]=0x127380;r[0x4150]=0x100;
        r[0x4154]=r[0x4158]=r[0x415c]=1500*0x100;}
    else {r[0x414c]=1500*32;r[0x4150]=2*channels;}
    r[0x4500]=0xc0000;r[0x4d00]=0x800c1;r[0x4d08]=0xce;
    r[0x4d10]=r[0x4d14]=0;r[0x4d1c]=2*channels;r[0x4d68]=0x1002031;
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x34,0x3c,0x44,0x4c});
    record(task,{0x4d08,0x4d1c});record(task,{0x4d68});
    if(channels==384){record(task,{0x4104,0x4108,0x4110,0x4114,0x4118,0x411c,0x4120,0x4128,0x412c});
        record(task,{0x4148,0x414c,0x4150,0x4154,0x4158,0x415c});}
    else {record(task,{0x4104,0x4108});record(task,{0x4110,0x4114,0x4118,0x411c,0x4120,0x4128,0x412c,0x414c,0x4150});}
    record(task,{0x4500});record(task,{0x4d10,0x4d14},taskBar(6));
    record(task,{0x4d00},0x22000000);task.header[0]=U32(task.bytes.size()/4)<<16|8;
    store(task.bytes,0,task.header[0]);return task;
}

Task layerNormShortLoadTask() {
    Task task;task.header={0,0,0x68,0,kDispatchLimitFirst,0,0,0x3c0,1};auto &r=task.registers;
    r[4]=r[0x14]=768;r[8]=r[0x18]=1;r[12]=r[0x1c]=128;
    r[0x34]=1;r[0x3c]=0x50;r[0x44]=9;r[0x48]=0x400;r[0x4c]=0;
    r[0x4104]=0x500171;r[0x4108]=0x500130;r[0x4110]=0x63200;
    r[0x4114]=1536;r[0x4118]=r[0x411c]=r[0x4120]=128*1536;
    r[0x4148]=0x500130;r[0x414c]=0x63000;r[0x4514]=fp32Bits(1.0f/768.0f);
    r[0x4d00]=0x21;r[0x4d08]=0xce;r[0x4d10]=r[0x4d14]=0;
    r[0x4d1c]=1536;r[0x4d68]=0x1002031;
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x34,0x3c,0x44,0x48,0x4c});
    record(task,{0x4d08,0x4d1c});record(task,{0x4d68});record(task,{0x4104,0x4108});
    record(task,{0x4110,0x4114,0x4118,0x411c,0x4120,0x4148,0x414c});
    record(task,{0x4514});record(task,{0x4d10,0x4d14},taskBar(6));
    record(task,{0x4d00},0x22000000);task.header[0]=U32(task.bytes.size()/4)<<16;
    store(task.bytes,0,task.header[0]);return task;
}

Task layerNormShortMiddleTask(U32 index) {
    Task task;task.header={index,index==1?3u:1u,0,0,kDispatchLimitMiddleH16G,0,0,
        index==1?0x3c0u:0x3ffu,1};
    task.header[1]=0;auto &r=task.registers;r[4]=r[0x14]=768;r[8]=r[0x18]=1;
    r[12]=r[0x1c]=128;r[0x34]=1;r[0x3c]=index==1?0x60:0x40;
    r[0x44]=index==1?9:7;r[0x48]=index==1?0x501:0x200;r[0x4c]=0;
    if(index==1){r[0x4104]=0x400100;r[0x4110]=0x63000;r[0x4124]=0x63200;
        r[0x4128]=1536;r[0x414c]=0x63100;r[0x4500]=0x92010;r[0x450c]=0x37280000;
        r[0x4514]=fp32Bits(1.0f/768.0f);}
    else {r[0x4108]=0x400100;r[0x4110]=0x63200;r[0x4114]=1536;
        r[0x4124]=0x63000;r[0x412c]=0x100;r[0x414c]=0x33000;r[0x4150]=1536;
        r[0x4500]=0xc0000;}
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x34,0x3c,0x44,0x48,0x4c});
    if(index==1){record(task,{0x4104,0x4110,0x4124,0x4128});record(task,{0x414c});
        record(task,{0x4500,0x450c,0x4514});}
    else {record(task,{0x4108,0x4110,0x4114,0x4124,0x412c});record(task,{0x414c,0x4150});
        record(task,{0x4500});}
    task.header[0]=U32(task.bytes.size()/4)<<16|index;store(task.bytes,0,task.header[0]);return task;
}

// The fourth BERT task (tenth for Whisper) is the normalization operation,
// not an identity-gamma affine boundary.  It is byte-for-byte the task that
// feeds the following projection in the measured full encoder program: NE
// consumes the centered value and reciprocal standard deviation resident at
// normalizationBase and writes the normalized tensor back to that L2 view.
Task layerNormNormalizeTask(U32 tokens,U32 channels,U32 index,
                            U32 normalizationBase) {
    Task task;layerNormHeader(task,index,0x3ffff,1);auto &r=task.registers;
    task.header[4]=kDispatchLimitMiddleH16G;
    const U32 row=2*channels;r[4]=r[0x14]=channels;r[8]=r[0x18]=1;
    r[12]=r[0x1c]=tokens;r[0x34]=1;r[0x3c]=0x30;r[0x44]=9;r[0x48]=0x80;r[0x4c]=0;
    r[0x4104]=0x400100;r[0x4108]=0x142;r[0x4114]=row;
    r[0x4124]=normalizationBase;
    r[0x4128]=r[0x412c]=r[0x4130]=r[0x4134]=row;r[0x4150]=row;r[0x4500]=0x80004;
    r[0x4d04]=index<<16|0x21;r[0x4d0c]=0xce;r[0x4d28]=0;r[0x4d2c]=0;
    r[0x4d6c]=0x1002031;
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x34,0x3c,0x44,0x48,0x4c});
    record(task,{0x4d0c});record(task,{0x4d6c});record(task,{0x4104,0x4108});
    record(task,{0x4114,0x4124,0x4128,0x412c,0x4130,0x4134,0x4150});
    record(task,{0x4500});record(task,{0x4d28,0x4d2c},taskBar(8));
    record(task,{0x4d04},0x22000000);task.header[0]=U32(task.bytes.size()/4)<<16|index;
    store(task.bytes,0,task.header[0]);return task;
}

Task layerNormOutputTask(U32 tokens,U32 channels,U32 index,
                         U32 normalizationBase) {
    Task task;task.header={index,0,0x04000000,0,kDispatchLimitFinal,0,0,0,9};auto &r=task.registers;
    const U32 row=2*channels;r[0x5500]=0x80;r[4]=r[0x14]=channels;
    r[8]=r[0x18]=tokens;r[12]=r[0x1c]=1;r[0x34]=tokens;r[0x3c]=0x30;
    r[0x44]=9;r[0x48]=0x20;r[0x4c]=0;r[0x4104]=0x400100;r[0x4108]=0x142;
    // Identity gamma is a no-op.  Add only the packaged zero beta while the
    // full-program output writer materializes the normalized L2 view.
    r[0x4118]=row;r[0x4124]=normalizationBase;
    r[0x4128]=r[0x412c]=r[0x4130]=r[0x4134]=row;
    r[0x4148]=0x14a;r[0x414c]=normalizationBase+row+0x40;r[0x4500]=0x80000;
    r[0x4d04]=index<<16|0x21;r[0x4d0c]=0xce;
    r[0x4d28]=2*channels;r[0x4d2c]=0;
    r[0x4d6c]=0x1002031;r[0x5100]=0x01000031|index<<16;
    r[0x5108]=r[0x510c]=0;r[0x5110]=row;r[0x5138]=0x1302031;
    r[0x5900]=0x12;r[0x5904]=0xa000a0;r[0x5908]=index<<16|0xe0;
    r[0x5918]=0;r[0x5928]=0x7f0000;r[0x592c]=0x20010701;
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);
    record(task,{0x5500});record(task,{4,8,12});
    record(task,{0x14,0x18,0x1c,0x34,0x3c,0x44,0x48,0x4c});record(task,{0x4d0c});
    record(task,{0x4d6c});record(task,{0x4104,0x4108});
    record(task,{0x4118,0x4124,0x4128,0x412c,0x4130,0x4134,0x4148,0x414c});
    record(task,{0x4500});record(task,{0x5110,0x5138});
    record(task,{0x5900,0x5904,0x5908,0x5918,0x5928,0x592c});
    record(task,{0x4d28,0x4d2c},taskBar(8));record(task,{0x5108,0x510c},taskBar(7));
    record(task,{0x4d04},0x22000000);record(task,{0x5100},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|index;store(task.bytes,0,task.header[0]);return task;
}
}

std::string transformerLayerNormRefusal(U32 tokens,U32 channels) {
    if((tokens==128&&channels==768)||(tokens==1500&&(channels==384||channels==512)))
        return {};
    return "transformer layer_norm requires BERT [1,128,768] or Whisper [1,1500,384/512]";
}

TransformerLayerNormProgram encodeTransformerLayerNorm(U32 tokens,U32 channels) {
    if(auto why=transformerLayerNormRefusal(tokens,channels);!why.empty())
        throw std::invalid_argument(why);
    TransformerLayerNormProgram out;auto &program=out.program;
    program.task.assign(16,0);program.task[0]=1;
    std::vector<Task> tasks;
    if(tokens==1500) {
        for(U32 index=0;index<4;++index)tasks.push_back(layerNormLongLoadTask(channels,index));
        for(U32 index=4;index<8;++index)tasks.push_back(layerNormLongVarianceTask(channels,index));
        tasks.push_back(layerNormLongReduceTask(channels));
    } else {
        tasks.push_back(layerNormShortLoadTask());
        tasks.push_back(layerNormShortMiddleTask(1));
        tasks.push_back(layerNormShortMiddleTask(2));
    }
    // The reduction prefix, normalization task and output writer share the
    // measured producer base from the corresponding normalization-to-
    // projection program.
    const U32 normalizationBase=tokens==128 ? 0x33000u
        : channels==384 ? 0x127380u : 1500u*32u;
    tasks.push_back(layerNormNormalizeTask(
        tokens,channels,U32(tasks.size()),normalizationBase));
    tasks.push_back(layerNormOutputTask(
        tokens,channels,U32(tasks.size()),normalizationBase));
    for(Task &task:tasks) {
        program.task.resize((program.task.size()+15)&~std::size_t(15),0);
        program.task.insert(program.task.end(),task.bytes.begin(),task.bytes.end());
    }
    program.taskCount=U32(tasks.size());program.firstTaskBytes=tasks.front().bytes.size();
    program.constantOffsetBytes=(program.task.size()+63)&~std::size_t(63);
    // Identity gamma is omitted.  The final boundary consumes only zero beta,
    // stored after the retained identity vector so its decoded BAR addend is
    // unchanged from the full-program boundary.
    program.constants.assign(std::size_t(channels)*4,0);
    for(U32 channel=0;channel<channels;++channel)
        program.constants[2*channel+1]=0x3c; // fp16 1.0, little endian
    program.scratchAllocationBytes=0;program.formulaBuilt=true;
    const std::uint64_t row=2*channels,plane=row*tokens;
    program.inputs={{5,{1,1,tokens,channels,plane,row},(plane+0x3fff)&~std::uint64_t(0x3fff)}};
    program.output={4,{1,1,tokens,channels,plane,row},(plane+0x3fff)&~std::uint64_t(0x3fff)};
    // Standalone object-writer metadata uses the admitted mixed-program code;
    // the captured whole-graph descriptor counters include neighboring ops
    // and are not portable to this isolated object.
    out.programRecordCount=0x10;
    out.programFormatCode=20;
    out.scratchBytes=0;
    out.revealedInputPrefix=true;
    out.revealedOutputBoundary=tokens==1500&&channels==384;
    return out;
}

std::string transformerLinearRefusal(U32 tokens, U32 cin, U32 cout,
                                     TransformerLinearOptions options) {
    if (!tokens || !cin || !cout || cin%16 || cout%16)
        return "transformer linear requires nonzero S and channel multiples of 16";
    if (options.gelu && (!options.bias || !options.geluTable ||
                         options.geluTableBytes!=128))
        return "fused GELU requires a bias and the decoded 128-byte H16G table";
    if (tokens==1500 && cin>1024 && !(
                      ((cin==1536 && cout==384) ||
                       (cin==2048 && cout==512))))
        return "scratch-backed contraction is measured only for the two Whisper projections";
    if (tokens==1500) return {};
    if (tokens==64 || tokens==128 || tokens==256 || tokens==512) return {};
    return "transformer linear token count is outside the measured/predicted envelope";
}

TransformerLinearProgram encodeTransformerLinear(
    U32 tokens, U32 cin, U32 cout, const std::uint8_t *weights,
    std::size_t weightBytes, const std::uint8_t *bias,
    std::size_t biasBytes, TransformerLinearOptions options) {
    if (auto why=transformerLinearRefusal(tokens,cin,cout,options); !why.empty())
        throw std::invalid_argument(why);
    if (!weights || weightBytes!=std::size_t(cin)*cout*2)
        throw std::invalid_argument("transformer linear needs Cout*Cin fp16 weights");
    if (options.bias!=(bias!=nullptr) ||
        (bias && biasBytes!=std::size_t(cout)*2))
        throw std::invalid_argument("transformer linear bias must contain Cout fp16 values");
    const bool wide=tokens==1500 && cin>1024;
    const auto slices=linearOutputSlices(tokens,cin,cout,options.bias,options.gelu);
    TransformerLinearProgram result;
    auto &program=result.program;
    program.task.assign(16,0);
    program.task[0]=1;
    Task staging=linearStagingTask(tokens,cin,wide);
    program.task.insert(program.task.end(),staging.bytes.begin(),staging.bytes.end());
    U32 firstOutput=0,kernelBase=0;
    const U32 taskCount=U32(slices.size()+1);
    for (U32 index=0; index<slices.size(); ++index) {
        const U32 slice=slices[index];
        auto packed=packLinearSlice(cin,firstOutput,slice,weights,
            options.bias ? bias : nullptr,options.gelu ? options.geluTable : nullptr,
            options.gelu ? options.geluTableBytes : 0);
        program.constants.insert(program.constants.end(),packed.begin(),packed.end());
        program.task.resize((program.task.size()+15)&~std::size_t(15),0);
        Task compute=linearComputeTask(tokens,cin,cout,slice,firstOutput,
            index+1,taskCount,kernelBase,wide,options.bias,options.gelu,
            options.outputScale);
        program.kernelRelocations.push_back(program.task.size()+compute.kernelRelocation);
        program.task.insert(program.task.end(),compute.bytes.begin(),compute.bytes.end());
        kernelBase+=U32(packed.size()); firstOutput+=slice;
    }
    program.taskCount=taskCount;
    program.firstTaskBytes=staging.bytes.size();
    program.constantOffsetBytes=(program.task.size()+63)&~std::size_t(63);
    program.scratchAllocationBytes=wide ? std::size_t(tokens)*cin*2 : 0;
    const auto tensor=[](U32 tokens_,U32 channels,U32 index) {
        const std::uint64_t row=2*channels,plane=row*tokens_;
        return h13::TensorLayout{index,{1,1,tokens_,channels,plane,row},
                                 (plane+0x3fff)&~std::uint64_t(0x3fff)};
    };
    program.inputs={tensor(tokens,cin,5)}; program.output=tensor(tokens,cout,4);
    program.formulaBuilt=true;
    result.programRecordCount=wide ? 0x20 : 0x10;
    result.programFormatCode=0;
    result.scratchBacked=wide;
    result.scratchBytes=program.scratchAllocationBytes;
    return result;
}

TransformerLinearProgram encodeWhisperStem1(
    U32 tokens, U32 cout, const std::uint8_t *weights,
    std::size_t weightBytes, const std::uint8_t *bias,
    std::size_t biasBytes, TransformerLinearOptions options) {
    if (!tokens || (cout!=384 && cout!=512))
        throw std::invalid_argument(
            "Whisper stem1 requires T>0 and the measured C384/C512 width");
    if (!options.bias || !bias || biasBytes!=std::size_t(cout)*2 ||
        !weights || weightBytes!=std::size_t(cout)*80*3*2)
        throw std::invalid_argument(
            "Whisper stem1 requires fp16 [C,80,3] weights and [C] bias");
    if (options.gelu && (!options.geluTable || options.geluTableBytes!=128))
        throw std::invalid_argument(
            "Whisper stem1 GELU requires the decoded 128-byte table");
    auto packed=packLinearSlice(80*3,0,cout,weights,bias,
        options.gelu ? options.geluTable : nullptr,
        options.gelu ? options.geluTableBytes : 0);
    Task task=whisperStem1Task(tokens,cout,U32(packed.size()),options.gelu);
    TransformerLinearProgram result;
    auto &program=result.program;
    program.task.assign(16,0); program.task[0]=1;
    program.kernelRelocations={program.task.size()+task.kernelRelocation};
    program.task.insert(program.task.end(),task.bytes.begin(),task.bytes.end());
    program.constants=std::move(packed); program.taskCount=1;
    program.firstTaskBytes=task.bytes.size();
    program.constantOffsetBytes=(program.task.size()+63)&~std::size_t(63);
    const auto tensor=[&](U32 height,U32 index) {
        const std::uint64_t row=2*tokens,plane=row*height;
        return h13::TensorLayout{index,{1,1,height,tokens,plane,row},
                                 (plane+0x3fff)&~std::uint64_t(0x3fff)};
    };
    program.inputs={tensor(80,5)}; program.output=tensor(cout,4);
    program.formulaBuilt=true;
    result.programRecordCount=0x10; result.programFormatCode=0;
    return result;
}

TransformerLinearProgram encodeWhisperStem2(
    U32 channels, const std::uint8_t *weights, std::size_t weightBytes,
    const std::uint8_t *bias, std::size_t biasBytes,
    TransformerLinearOptions options) {
    if (channels!=384 && channels!=512)
        throw std::invalid_argument("Whisper stem2 requires C384 or C512");
    if (!options.bias || !weights || !bias ||
        weightBytes!=std::size_t(channels)*channels*3*2 ||
        biasBytes!=std::size_t(channels)*2)
        throw std::invalid_argument(
            "Whisper stem2 requires fp16 [C,C,3] weights and [C] bias");
    if (options.gelu && (!options.geluTable || options.geluTableBytes!=128))
        throw std::invalid_argument(
            "Whisper stem2 GELU requires the decoded 128-byte table");
    const auto slices=whisperStem2Slices(channels,options.gelu);
    const auto firstOutputs=whisperStem2FirstOutputs(channels,options.gelu);
    TransformerLinearProgram result;
    auto &program=result.program;
    program.task.assign(16,0); program.task[0]=1;
    U32 kernelBase=0;
    std::size_t firstTaskBytes=0;
    for (U32 index=0;index<slices.size();++index) {
        std::array<U32,16> chunkBytes{};
        for (U32 group=0;group<16;++group) {
            auto packed=packWhisperStem2Group(channels,firstOutputs[index],
                slices[index],group,weights,bias,
                options.gelu ? options.geluTable : nullptr,
                options.gelu ? options.geluTableBytes : 0);
            chunkBytes[group]=U32(packed.size());
            program.constants.insert(program.constants.end(),packed.begin(),packed.end());
        }
        Task task=whisperStem2Task(channels,slices[index],firstOutputs[index],
            index,U32(slices.size()),kernelBase,chunkBytes,options.gelu);
        if (!index) firstTaskBytes=task.bytes.size();
        program.task.resize((program.task.size()+15)&~std::size_t(15),0);
        program.kernelRelocations.push_back(program.task.size()+task.kernelRelocation);
        program.task.insert(program.task.end(),task.bytes.begin(),task.bytes.end());
        for (U32 bytes : chunkBytes) kernelBase+=bytes;
    }
    program.taskCount=U32(slices.size());
    program.firstTaskBytes=firstTaskBytes;
    program.constantOffsetBytes=(program.task.size()+63)&~std::size_t(63);
    const auto tensor=[](U32 height,U32 width,U32 index) {
        const std::uint64_t row=2*width,plane=row*height;
        return h13::TensorLayout{index,{1,1,height,width,plane,row},
                                 (plane+0x3fff)&~std::uint64_t(0x3fff)};
    };
    program.inputs={tensor(channels,3000,5)};
    program.output=tensor(channels,1500,4); program.formulaBuilt=true;
    result.programRecordCount=slices.size()==1 ? 0x10 :
                              slices.size()==2 ? 0x1f : 0x2d;
    result.programFormatCode=0;
    return result;
}

TransformerLinearProgram encodeWhisperTranspose(U32 channels) {
    if (channels!=384 && channels!=512)
        throw std::invalid_argument("Whisper transpose requires C384 or C512");
    Task task=whisperTransposeTask(channels);
    TransformerLinearProgram result;
    auto &program=result.program;
    program.task.assign(16,0); program.task[0]=1;
    program.task.insert(program.task.end(),task.bytes.begin(),task.bytes.end());
    program.taskCount=1; program.firstTaskBytes=task.bytes.size();
    program.constantOffsetBytes=(program.task.size()+63)&~std::size_t(63);
    const auto tensor=[](U32 height,U32 width,U32 index) {
        const std::uint64_t row=2*width,plane=row*height;
        return h13::TensorLayout{index,{1,1,height,width,plane,row},
                                 (plane+0x3fff)&~std::uint64_t(0x3fff)};
    };
    program.inputs={tensor(channels,1500,5)};
    program.output=tensor(1500,channels,4); program.formulaBuilt=true;
    result.programRecordCount=3; result.programFormatCode=0;
    return result;
}

std::string convRefusal(ConvShape s) {
    if (s.kernel!=s.kernelWidth || (s.kernel!=1 && s.kernel!=3))
        return "only measured square 1x1/3x3 kernels are supported";
    if (!s.stride || s.output.width!=(s.input.width+s.stride-1)/s.stride ||
        s.output.height!=(s.input.height+s.stride-1)/s.stride)
        return "only SAME surfaces are supported";
    if (s.input.width!=s.input.height && s.stride!=1)
        return "only the measured square surfaces are supported at stride 2";
    if (!schedule(s)) return "geometry has no measured H16G/H17 schedule (TileHeight, skew, result mode)";
    return {};
}
std::string executableRefusal(ConvShape s) {
    if (auto why=convRefusal(s); !why.empty()) return why;
    if (s.stride==2) return sparseStride2Refusal(s);
    return {};
}
// The H16 task stream opens with u32 1 and twelve zero bytes, the prologue
// the H16G validator and the H16 driver require (and Apple's H16G output
// carries). H17 keeps sixteen zero bytes, the form the J700 runs.
static std::vector<std::uint8_t> streamPrologue(Generation gen) {
    std::vector<std::uint8_t> stream(16,0);
    if (gen==Generation::H16G) stream[0]=1;
    return stream;
}
Description describe(Generation gen, const std::vector<Layer> &layers, bool sparseStride2) {
    if (gen!=Generation::H16G && gen!=Generation::H17)
        throw std::invalid_argument("unsupported convolution generation");
    if (layers.empty() || layers.size()>3) throw std::invalid_argument("only measured one/two/three-task schedules are supported");
    for (const auto &l:layers) if (auto why=convRefusal(l.shape); !why.empty()) throw std::invalid_argument(why);
    const unsigned count=static_cast<unsigned>(layers.size());
    if (count>1) {
        const unsigned pw=count==3 ? 1 : 0;
        const auto &d=layers[pw].shape;
        const auto &f=layers.back().shape;
        if (d.kernel!=3 || d.stride!=2 || d.input.channels!=64 ||
            d.groups!=64 || d.input.width!=112 || f.kernel!=1 ||
            f.input.channels!=64 || f.output.channels!=128 || f.input.width!=56 ||
            (count==3 && (layers[0].shape.kernel!=1 || layers[0].shape.input.channels!=32 ||
                          layers[0].shape.output.channels!=64 || layers[0].shape.input.width!=112)))
            throw std::invalid_argument("L2-resident linked schedule is outside the two measured resident chains (DRAM-chained programs use describeDramChain)");
    }
    Description out;
    out.stream=streamPrologue(gen);
    U32 residentRow=0,residentStride=0;
    U32 source=count==2 ? 0x63c00 : (count==3 ? 0x188e00 : 0);
    U32 kernelBase=0;
    for (unsigned i=0; i<count; ++i) {
        const auto s=layers[i].shape;
        U32 result=0;
        if (i+1==count && i) result=source+s.input.height*residentStride;
        else if (i && count==3) result=0x188e00;
        Task t=task(gen,layers[i],sparseStride2,i,count,source,result,kernelBase,residentRow,residentStride);
        pack(t);
        // Capacity bound of the measured allocations, not a new scheduler.
        const auto &r=t.registers;
        if (r.count(0x4154) && std::uint64_t(result)+s.output.height*r.at(0x4154)>4*1024*1024)
            throw std::invalid_argument("measured L2 allocation exceeds 4 MiB envelope");
        out.stream.resize((out.stream.size()+15)&~std::size_t(15),0);
        out.kernelRelocations.push_back(out.stream.size()+t.kernelRelocation);
        out.stream.insert(out.stream.end(),t.bytes.begin(),t.bytes.end());
        U32 length=0; for (U32 n:layers[i].kernelChunks[0] ? layers[i].kernelChunks : chunks(s,sparseStride2)) length+=n;
        kernelBase+=length;
        if (r.count(0x4150)) {residentRow=r.at(0x4150);residentStride=r.at(0x4154);}
        source=result;
        out.tasks.push_back(std::move(t));
    }
    out.kernelBytes=kernelBase;
    return out;
}
namespace {
// One phase-mask byte: (bit, tap) entries in ascending bit order.
using MaskByte = std::vector<std::pair<unsigned,unsigned>>;
using PhaseRow = std::array<MaskByte,2>;
// Stride-2 phase rows (H16-H17 stride-2 sparse kernel facts, t-4235).
const std::vector<PhaseRow> depthwiseRows = {
    {MaskByte{{0,0},{2,2},{4,6},{6,8}}, MaskByte{{0,1},{4,7}}},
    {MaskByte{{0,3},{2,5}}, MaskByte{{0,4}}},
};
const std::vector<PhaseRow> depthwiseRows32 = {
    {MaskByte{{0,0},{4,2}}, MaskByte{{0,6},{4,8}}},
    {MaskByte{{0,1}}, MaskByte{{0,7}}},
    {MaskByte{{0,3},{4,5}}, MaskByte{}},
    {MaskByte{{0,4}}, MaskByte{}},
};
bool nonzeroHalf(const std::uint8_t *h) { return h[0] || (h[1]&0x7f); }
void half(std::vector<std::uint8_t> &out, const std::uint8_t *h) { out.push_back(h[0]); out.push_back(h[1]); }
// Append one coefficient plane: u16 n, a structural zero, then per phase row
// the two mask bytes followed by the selected halfwords. `lanes` weights
// share each mask entry (adjacent bits, lane order); weight(lane, tap).
template <class Weight>
void plane(std::vector<std::uint8_t> &out, const std::vector<PhaseRow> &rows,
           unsigned repeats, unsigned lanes, Weight weight) {
    const std::size_t at=out.size();
    out.push_back(0); out.push_back(0); out.push_back(0);
    for (unsigned r=0;r<repeats;++r)
        for (const auto &row:rows) {
            std::uint8_t masks[2]={0,0};
            std::vector<std::uint8_t> values;
            for (unsigned m=0;m<2;++m)
                for (const auto &[bit,tap]:row[m])
                    for (unsigned lane=0;lane<lanes;++lane) {
                        const std::uint8_t *h=weight(r,lane,tap);
                        if (!nonzeroHalf(h)) continue;
                        masks[m]|=std::uint8_t(1u<<(bit+lane));
                        half(values,h);
                    }
            out.push_back(masks[0]); out.push_back(masks[1]);
            out.insert(out.end(),values.begin(),values.end());
        }
    const std::size_t n=out.size()-at-3;
    if (n>0xffff) throw std::logic_error("sparse plane exceeds u16 length");
    out[at]=std::uint8_t(n); out[at+1]=std::uint8_t(n>>8);
}
}
std::string sparseStride2Refusal(ConvShape s) {
    const bool dw=s.groups==s.input.channels && s.groups==s.output.channels;
    if (s.stride!=2 || s.kernel!=3 || s.kernelWidth!=3)
        return "sparse kernels are decoded for 3x3 stride 2 only";
    if (dw && (s.input.channels==64 || s.input.channels==128 ||
               s.input.channels==256 || s.input.channels==512)) return {};
    if (s.groups==1 && s.input.channels==3 && s.output.channels==32) return {};
    return "sparse stride-2 grammar is decoded for depthwise C64..C512 and the 3->32 stem only";
}
std::vector<std::uint8_t> packSparseStride2(ConvShape s, const std::uint8_t *weights,
                                            const std::uint8_t *bias,
                                            std::array<std::uint32_t,16> &chunkBytes) {
    if (auto why=sparseStride2Refusal(s); !why.empty()) throw std::invalid_argument(why);
    std::vector<std::uint8_t> out;
    const bool dw=s.groups!=1;
    for (unsigned chunk=0;chunk<16;++chunk) {
        const std::size_t start=out.size();
        if (dw) {
            // Striped: channel c lives in chunk c mod 16, ascending.
            const unsigned perChunk=s.input.channels/16;
            const auto &rows=perChunk>=32 ? depthwiseRows32 : depthwiseRows;
            for (unsigned c=chunk;c<s.input.channels;c+=16) {
                if (bias) half(out,bias+2*c);
                plane(out,rows,1,1,[&](unsigned,unsigned,unsigned tap) {
                    return weights+2*(std::size_t(c)*9+tap);
                });
            }
            (void)perChunk;
        } else {
            // Stem: outputs 2*chunk and 2*chunk+1 share one plane whose two
            // phase rows repeat for input channels 0..2.
            const unsigned o=2*chunk;
            if (bias) { half(out,bias+2*o); half(out,bias+2*(o+1)); }
            plane(out,depthwiseRows,s.input.channels,2,[&](unsigned c,unsigned lane,unsigned tap) {
                return weights+2*((std::size_t(o+lane)*s.input.channels+c)*9+tap);
            });
        }
        while (out.size()%64) out.push_back(0);
        chunkBytes[chunk]=U32(out.size()-start);
    }
    return out;
}

namespace {
using TapGroup = std::vector<unsigned>;
const std::array<TapGroup,8> resnet3x3PhaseGroups = {
    TapGroup{0,2}, TapGroup{6,8}, TapGroup{1}, TapGroup{7},
    TapGroup{3,5}, TapGroup{}, TapGroup{4}, TapGroup{},
};
const std::array<TapGroup,16> resnet7x7PhaseGroups = {
    TapGroup{0,2,4,6}, TapGroup{14,16,18,20},
    TapGroup{28,30,32,34}, TapGroup{42,44,46,48},
    TapGroup{1,3,5}, TapGroup{15,17,19},
    TapGroup{29,31,33}, TapGroup{43,45,47},
    TapGroup{7,9,11,13}, TapGroup{21,23,25,27},
    TapGroup{35,37,39,41}, TapGroup{},
    TapGroup{8,10,12}, TapGroup{22,24,26},
    TapGroup{36,38,40}, TapGroup{},
};

std::vector<unsigned> resnetLaneChunks(unsigned outputs, unsigned cap) {
    unsigned lanes=outputs/16;
    std::vector<unsigned> chunks;
    while (lanes>cap) { chunks.push_back(cap); lanes-=cap; }
    if (lanes) chunks.push_back(lanes);
    return chunks;
}

unsigned resnetOneTapMaskBytes(unsigned lanes) {
    return (lanes+7)/8;
}

template <std::size_t N>
void appendPhasePlane(std::vector<std::uint8_t> &out,
                      const std::array<TapGroup,N> &groups,
                      unsigned cin, unsigned lanes, unsigned first,
                      unsigned taps, const std::uint8_t *weights,
                      const std::uint8_t *bias, unsigned perInputPadding) {
    if (bias)
        out.insert(out.end(),bias+2*first,bias+2*(first+lanes));
    const std::size_t lengthAt=out.size();
    out.push_back(0); out.push_back(0); out.push_back(0);
    const unsigned maxTaps=std::max_element(groups.begin(),groups.end(),
        [](const TapGroup &a,const TapGroup &b){return a.size()<b.size();})->size();
    const std::size_t bodyAt=out.size();
    for (unsigned input=0;input<cin;++input) {
        unsigned structural=0;
        if constexpr (N==1) {
            if (lanes<=8 || (lanes<=16 && (lanes%8==0 || !(input&1)))) {
                const unsigned maskBytes=resnetOneTapMaskBytes(lanes);
                std::vector<std::uint8_t> masks(maskBytes,0),values;
                for (unsigned lane=0;lane<lanes;++lane) {
                    const auto *value=weights+2*((std::size_t(first+lane)*cin+input)*taps);
                    if (!nonzeroHalf(value)) continue;
                    masks[lane/8]|=std::uint8_t(1u<<(lane%8));
                    half(values,value);
                }
                out.insert(out.end(),masks.begin(),masks.end());
                if (lanes<=8 && perInputPadding) { out.push_back(0); structural=1; }
                out.insert(out.end(),values.begin(),values.end());
            } else {
                unsigned consumed=0;
                const unsigned cap=lanes>16 ? 16 : 8;
                while (consumed<lanes) {
                    const unsigned width=std::min(cap,lanes-consumed);
                    std::vector<std::uint8_t> masks((width+7)/8,0);
                    std::vector<std::uint8_t> values;
                    for (unsigned lane=0;lane<width;++lane) {
                        const auto *value=weights+2*((std::size_t(first+consumed+lane)*cin+input)*taps);
                        if (!nonzeroHalf(value)) continue;
                        masks[lane/8]|=std::uint8_t(1u<<(lane%8));
                        half(values,value);
                    }
                    out.insert(out.end(),masks.begin(),masks.end());
                    if (width<cap && perInputPadding) { out.push_back(0); structural=1; }
                    out.insert(out.end(),values.begin(),values.end());
                    consumed+=width;
                }
            }
        } else {
            // Every phase row is padded to the next even lane count and to
            // the widest tap group.  The resulting structural slot stream
            // is encoded in 16-bit nonzero-mask vectors.  This unifies the
            // 1-, 4-, 8-, 11- and 32-lane ResNet stride-two forms.
            const unsigned evenLanes=(lanes+1)&~1u;
            std::vector<const std::uint8_t *> slots;
            for (const auto &group:groups) {
                for (unsigned tapIndex=0;tapIndex<maxTaps;++tapIndex)
                    for (unsigned lane=0;lane<evenLanes;++lane)
                        slots.push_back(tapIndex<group.size() && lane<lanes
                            ? weights+2*((std::size_t(first+lane)*cin+input)*taps+group[tapIndex])
                            : nullptr);
            }
            if (slots.size()%16) throw std::logic_error(
                "ResNet phase slots are not a whole mask vector");
            for (std::size_t at=0;at<slots.size();at+=16) {
                std::uint16_t mask=0;
                for (unsigned bit=0;bit<16;++bit)
                    if (slots[at+bit] && nonzeroHalf(slots[at+bit])) mask|=std::uint16_t(1u<<bit);
                out.push_back(std::uint8_t(mask)); out.push_back(std::uint8_t(mask>>8));
                for (unsigned bit=0;bit<16;++bit)
                    if (mask&(1u<<bit)) half(out,slots[at+bit]);
            }
        }
        unsigned trailingPadding=perInputPadding;
        if constexpr (N==1)
            if (structural) --trailingPadding;
        out.insert(out.end(),trailingPadding,0);
    }
    const std::size_t bytes=out.size()-bodyAt;
    if (bytes>0xffffff) throw std::invalid_argument("ResNet sparse plane exceeds u24 length");
    out[lengthAt]=std::uint8_t(bytes); out[lengthAt+1]=std::uint8_t(bytes>>8);
    out[lengthAt+2]=std::uint8_t(bytes>>16);
}
}

std::vector<std::uint8_t> packResNetDense(
    ConvShape s, const std::uint8_t *weights, const std::uint8_t *bias,
    std::array<std::uint32_t,16> &chunkBytes) {
    if (s.groups!=1 || s.stride!=1 || !s.bias || !weights || !bias ||
        !s.output.channels || s.output.channels%16)
        throw std::invalid_argument(
            "ResNet dense packing requires biased groups-1 stride-one and Cout%16=0");
    const unsigned reduction=s.input.channels*s.kernel*s.kernelWidth;
    const unsigned cap=std::max(s.output.width,s.output.height)<=8 ? 32 : 16;
    const auto chunks=resnetLaneChunks(s.output.channels,cap);
    std::vector<std::uint8_t> out;
    for (unsigned region=0;region<16;++region) {
        const std::size_t start=out.size();
        unsigned first=0;
        for (unsigned lanes:chunks) {
            for (unsigned lane=0;lane<lanes;++lane) half(out,bias+2*(first+region*lanes+lane));
            for (unsigned input=0;input<reduction;++input)
                for (unsigned lane=0;lane<lanes;++lane) {
                    const unsigned output=first+region*lanes+lane;
                    half(out,weights+2*(std::size_t(output)*reduction+input));
                }
            first+=16*lanes;
        }
        while (out.size()%64) out.push_back(0);
        chunkBytes[region]=U32(out.size()-start);
    }
    return out;
}

std::vector<std::uint8_t> packResNetLinearHead(
    U32 cin, U32 cout, const std::uint8_t *weights,
    const std::uint8_t *bias, std::array<U32,16> &chunkBytes) {
    if (!cin || !cout || !weights || !bias)
        throw std::invalid_argument("ResNet linear head needs nonzero dimensions, weights, and bias");
    const unsigned fullChunks=cout/256;
    const unsigned tail=cout-fullChunks*256;
    const unsigned tailLanes=tail/16,tailExtra=tail%16;
    std::vector<std::uint8_t> out;
    for (unsigned region=0;region<16;++region) {
        const std::size_t regionStart=out.size();
        const auto append=[&](unsigned at,unsigned lanes) {
            for (unsigned lane=0;lane<lanes;++lane) half(out,bias+2*(at+lane));
            for (unsigned input=0;input<cin;++input)
                for (unsigned lane=0;lane<lanes;++lane)
                    half(out,weights+2*(std::size_t(at+lane)*cin+input));
        };
        for (unsigned chunk=0;chunk<fullChunks;++chunk)
            append(chunk*256+region*16,16);
        const unsigned lanes=tailLanes+(region<tailExtra);
        if (lanes)
            append(fullChunks*256+region*tailLanes+
                   std::min(region,tailExtra),lanes);
        while (out.size()%64) out.push_back(0);
        chunkBytes[region]=U32(out.size()-regionStart);
    }
    return out;
}

std::vector<std::uint8_t> packResNetStride2(ConvShape s,
                                            const std::uint8_t *weights,
                                            const std::uint8_t *bias,
                                            std::array<std::uint32_t,16> &chunkBytes) {
    if (s.groups!=1 || s.stride!=2 || s.kernel!=s.kernelWidth ||
        (s.kernel!=1 && s.kernel!=3) || !s.bias || !weights || !bias ||
        !s.output.channels || s.output.channels%16)
        throw std::invalid_argument("ResNet stride-2 packing requires biased dense 1x1/3x3 and Cout%16=0");
    std::vector<std::uint8_t> out;
    const unsigned cap=std::max(s.output.width,s.output.height)<=8 ? 32 : 16;
    const auto chunks=resnetLaneChunks(s.output.channels,cap);
    for (unsigned region=0;region<16;++region) {
        const std::size_t start=out.size();
        unsigned base=0;
        for (unsigned lanes:chunks) {
            const unsigned first=base+region*lanes;
            if (s.kernel==3) {
                appendPhasePlane(out,resnet3x3PhaseGroups,s.input.channels,
                                 lanes,first,9,weights,bias,0);
            } else {
                const std::array<TapGroup,1> one={TapGroup{0}};
                const unsigned masks=resnetOneTapMaskBytes(lanes);
                appendPhasePlane(out,one,s.input.channels,lanes,first,1,
                                 weights,bias,lanes/2>masks ? lanes/2-masks : 0);
            }
            base+=16*lanes;
        }
        while (out.size()%64) out.push_back(0);
        chunkBytes[region]=U32(out.size()-start);
    }
    return out;
}

std::vector<std::uint8_t> packResNetStem7x7(ConvShape s,
                                            const std::uint8_t *weights,
                                            const std::uint8_t *bias,
                                            std::array<std::uint32_t,16> &chunkBytes) {
    if (s.groups!=1 || s.stride!=2 || s.kernel!=7 || s.kernelWidth!=7 ||
        s.input.channels!=3 || s.output.channels!=64 || !s.bias ||
        !weights || !bias)
        throw std::invalid_argument("7x7 packing is decoded only for the biased 3->64 ResNet stem");
    std::vector<std::uint8_t> out;
    constexpr unsigned lanes=4;
    for (unsigned region=0;region<16;++region) {
        const std::size_t start=out.size();
        appendPhasePlane(out,resnet7x7PhaseGroups,3,lanes,region*lanes,49,
                         weights,bias,0);
        while (out.size()%64) out.push_back(0);
        chunkBytes[region]=U32(out.size()-start);
    }
    return out;
}

namespace {
struct ResNetRecordFact { U32 header,valueStart,valueCount; };
struct ResNetTaskFact {
    std::array<U32,9> header;
    U32 recordStart,recordCount;
};
#include "H16ResNet50Facts.inc"

std::vector<std::pair<U32,U32>> resnetOutputSlices(ConvShape s) {
    if (s.stride==2 && s.kernel==3 && s.input.channels==256 &&
        s.output.channels==256 && s.input.width==28)
        return {{192,64},{0,176},{176,16}};
    if (s.stride==2 && s.kernel==1 && s.input.channels==512 &&
        s.output.channels==1024 && s.input.width==28)
        return {{800,224},{0,672},{672,128}};
    if (s.stride==1 && s.kernel==3 && s.input.channels==256 &&
        s.output.channels==256 && s.input.width==14)
        return {{224,32},{0,224}};
    if (s.stride==1 && s.kernel==1 && s.input.channels==1024 &&
        s.output.channels==512 && s.input.width==14)
        return {{256,256},{0,256}};
    return {{0,s.output.channels}};
}

U32 resnetRecordBase(U32 header) { return (header&0x7fffu)*4; }
U32 resnetPackagedRecordHeader(U32 header) {
    const U32 base=resnetRecordBase(header),flags=header&0x3f800000u;
    if (base==0x5510 && flags==0x23800000u)
        return (header&~0x3f800000u)|taskBar(8);
    if (base==0x5108 && flags==0x22800000u)
        return (header&~0x3f800000u)|taskBar(7);
    return header;
}
}

ResNet50Program encodeResNet50(
    const std::vector<ResNet50ConvWeights> &convolutions,
    const std::uint8_t *headWeights, std::size_t headWeightBytes,
    const std::uint8_t *headBias, std::size_t headBiasBytes) {
    if (convolutions.size()!=53)
        throw std::invalid_argument("ResNet-50 needs 53 scheduled convolution operations");
    ResNet50Program result;
    auto &program=result.program;
    program.task.assign(16,0); program.task[0]=1;
    for (const auto &conv:convolutions) {
        const auto &s=conv.shape;
        const std::size_t reduction=std::size_t(s.input.channels)*s.kernel*s.kernelWidth;
        if (s.groups!=1 || !s.bias || !conv.weights || !conv.bias ||
            conv.weightBytes!=std::size_t(s.output.channels)*reduction*2 ||
            conv.biasBytes!=std::size_t(s.output.channels)*2)
            throw std::invalid_argument("ResNet convolution weights do not match its biased groups-1 shape");
        for (const auto &[first,count]:resnetOutputSlices(s)) {
            ConvShape slice=s; slice.output.channels=count;
            std::array<U32,16> chunks{};
            const auto *weights=conv.weights+2*std::size_t(first)*reduction;
            const auto *bias=conv.bias+2*first;
            std::vector<std::uint8_t> packed;
            if (s.kernel==7)
                packed=packResNetStem7x7(slice,weights,bias,chunks);
            else if (s.stride==2)
                packed=packResNetStride2(slice,weights,bias,chunks);
            else
                packed=packResNetDense(slice,weights,bias,chunks);
            program.constants.insert(program.constants.end(),packed.begin(),packed.end());
        }
    }
    if (!headWeights || !headBias || headWeightBytes!=std::size_t(2048)*1000*2 ||
        headBiasBytes!=std::size_t(1000)*2)
        throw std::invalid_argument("ResNet-50 head needs [1000,2048] weights and [1000] bias");
    std::array<U32,16> headChunks{};
    auto head=packResNetLinearHead(2048,1000,headWeights,headBias,headChunks);
    program.constants.insert(program.constants.end(),head.begin(),head.end());
    if (program.constants.size()!=53177344)
        throw std::logic_error("ResNet-50 packed constants do not match the measured section extent");

    for (const auto &task:resnetTaskFacts) {
        program.task.resize((program.task.size()+15)&~std::size_t(15),0);
        for (U32 value:task.header) word(program.task,value);
        for (U32 index=0;index<task.recordCount;++index) {
            const auto &record=resnetRecordFacts[task.recordStart+index];
            const U32 base=resnetRecordBase(record.header);
            word(program.task,resnetPackagedRecordHeader(record.header));
            if (base==0x5510)
                program.kernelRelocations.push_back(program.task.size());
            for (U32 value=0;value<record.valueCount;++value)
                word(program.task,resnetRecordValues[record.valueStart+value]);
        }
    }
    if (program.kernelRelocations.size()!=64)
        throw std::logic_error("ResNet-50 task facts do not expose 64 kernel relocations");
    program.taskCount=82;
    program.firstTaskBytes=program.task.size();
    program.constantOffsetBytes=(program.task.size()+63)&~std::size_t(63);
    program.scratchAllocationBytes=0x188000;
    program.formulaBuilt=true;
    result.programRecordCount=0xa5;
    result.programFormatCode=0x4c;
    result.scratchBytes=0x188000;
    return result;
}
namespace {
Task clipAfterConv(h13::ElementwiseShape shape, U32 id, bool last, U32 src, U32 dst, U32 table);
Task peChainTail(Generation gen, const Layer &layer, unsigned taskId, U32 scratchOffset);
std::vector<Task> poolChainTailTasks(Generation gen, const Layer &layer, unsigned firstTaskId,
                                     U32 scratchOffset);
std::vector<Task> poolMiddleTasks(Generation gen, const Layer &layer, unsigned firstTaskId,
                                  U32 sourceOffset, U32 resultOffset);
std::vector<U32> poolChannelSlices(Generation gen, PoolOp op, const PoolShape &shape);
Task classifierTask(U32 cin, U32 width, U32 first, bool bias, unsigned j, unsigned total,
                    U32 sourceSlot, U32 sourceOffset, U32 kernelBase, bool waitPe);
std::array<U32,16> classifierSlotBytes(U32 cin, U32 width, bool bias);
}
static unsigned dramChainTaskCount(Generation gen, const std::vector<Layer> &layers) {
    unsigned n=0;
    for (const auto &l:layers)
        n+=l.classifier ? unsigned(classifierSliceWidths(gen,l.shape).size())
         : l.pool.enabled ? unsigned(poolChannelSlices(gen,l.pool.op,l.pool.shape).size())
         : l.separateLut ? 2u : 1u;
    return n;
}
Description describeDramChain(Generation gen, const std::vector<Layer> &layers,
                              DramEdgeForm form, U32 scratchRegionBytes) {
    if (gen!=Generation::H16G && gen!=Generation::H17)
        throw std::invalid_argument("unsupported convolution generation");
    if (layers.empty() || (layers.size()==1 && !layers.front().separateLut))
        throw std::invalid_argument("a DRAM chain needs two or more tasks");
    // Task IDs go into 8-bit dependency fields (bits 23:16), and each task's
    // kernel-DMA word carries the next ID, so the last task's ID + 1 must fit.
    if (layers.size()>255) throw std::invalid_argument("a DRAM chain has at most 255 tasks");
    const unsigned count=static_cast<unsigned>(layers.size());
    for (unsigned i=0;i<count;++i) {
        const auto &l=layers[i];
        if (l.separateLut && (gen!=Generation::H17 || form!=DramEdgeForm::DependencyOnly ||
                              l.lut || l.relu || l.quant.enabled || l.classifier || l.pe.enabled || l.pool.enabled))
            throw std::invalid_argument("a separate clip table needs an H17 fp16 conv");
        if (l.classifier) {
            if (gen!=Generation::H17 || i+1!=count || form!=DramEdgeForm::DependencyOnly ||
                i<2 || !layers[i-1].pool.enabled)
                throw std::invalid_argument("a sliced classifier is only the last task of an H17 DependencyOnly chain, after a pool");
            if (auto why=classifierRefusal(gen,l.shape); !why.empty()) throw std::invalid_argument(why);
            U32 outH=0,outW=0;
            const auto &pool=layers[i-1].pool;
            if (!poolRefusal(gen,pool.op,pool.shape,&outH,&outW).empty() || outH!=1 || outW!=1 ||
                pool.shape.channels!=l.shape.input.channels)
                throw std::invalid_argument("a sliced classifier reads a pool result of Cin x 1 x 1");
        } else if (l.pe.enabled) {
            if (gen!=Generation::H17 || i+1!=count || form!=DramEdgeForm::DependencyOnly)
                throw std::invalid_argument("a PE layer is only the last task of an H17 DependencyOnly chain");
            const auto same=[](h13::ElementwiseShape a, h13::ElementwiseShape b) {
                return a.channels==b.channels && a.height==b.height && a.width==b.width;
            };
            if (!same(l.pe.shape,layers[0].shape.input) || !same(l.pe.shape,layers[i-1].shape.output))
                throw std::invalid_argument("a PE tail must match the program input and the previous layer's result");
        } else if (l.pool.enabled) {
            const bool head=i+2==count && layers[i+1].classifier;
            if (gen!=Generation::H17 || !i || (i+1!=count && !head) || form!=DramEdgeForm::DependencyOnly)
                throw std::invalid_argument("a PE pool is only the last task of an H17 DependencyOnly chain, or the task before its classifier");
            const auto prev=layers[i-1].shape.output;
            if (l.pool.shape.channels!=prev.channels || l.pool.shape.height!=prev.height ||
                l.pool.shape.width!=prev.width)
                throw std::invalid_argument("a PE pool tail must match the previous layer's result");
            if (auto why=poolRefusal(gen,l.pool.op,l.pool.shape); !why.empty())
                throw std::invalid_argument(why);
        } else if (auto why=convRefusal(l.shape); !why.empty()) throw std::invalid_argument(why);
    }
    const unsigned physical=dramChainTaskCount(gen,layers);
    if (physical>255) throw std::invalid_argument("a DRAM chain has at most 255 tasks");
    const bool h17=gen==Generation::H17;
    Description out;
    out.stream=streamPrologue(gen);
    U32 kernelBase=0;
    unsigned nextTaskId=0, edge=0;
    for (unsigned i=0;i<count;++i,++edge) {
        const auto s=layers[i].shape;
        const bool first=i==0,last=i+1==count && !layers[i].separateLut;
        const U32 source=((edge+1)%2)*scratchRegionBytes;
        const U32 result=(edge%2)*scratchRegionBytes;
        // Pooled head: the pool reads the previous result and writes the
        // other region; every classifier slice reads that region (shared
        // endpoint) and writes its channel range of the output surface.
        // Multi-pass PE reductions with C > 384 and sliced classifiers can
        // expand to multiple physical tasks, so track nextTaskId explicitly
        // and advance the scratch edge only for a complete result.
        if (layers[i].pool.enabled && !last) {
            auto tasks=poolMiddleTasks(gen,layers[i],nextTaskId,
                                       source,result);
            nextTaskId+=unsigned(tasks.size());
            for (auto &t:tasks) {
                out.stream.resize((out.stream.size()+15)&~std::size_t(15),0);
                out.stream.insert(out.stream.end(),t.bytes.begin(),t.bytes.end());
                out.tasks.push_back(std::move(t));
            }
            continue;
        }
        if (layers[i].classifier) {
            const auto widths=classifierSliceWidths(gen,s);
            U32 firstOutput=0;
            for (std::size_t k=0;k<widths.size();++k) {
                Task t=classifierTask(s.input.channels,widths[k],firstOutput,s.bias,
                                      nextTaskId++,physical,3,source,
                                      kernelBase,true);
                out.stream.resize((out.stream.size()+15)&~std::size_t(15),0);
                out.kernelRelocations.push_back(out.stream.size()+t.kernelRelocation);
                out.stream.insert(out.stream.end(),t.bytes.begin(),t.bytes.end());
                for (U32 n:classifierSlotBytes(s.input.channels,widths[k],s.bias)) kernelBase+=n;
                firstOutput+=widths[k];
                out.tasks.push_back(std::move(t));
            }
            continue;
        }
        if (layers[i].pe.enabled) {
            Task t=peChainTail(gen,layers[i],nextTaskId++,source);
            out.stream.resize((out.stream.size()+15)&~std::size_t(15),0);
            out.stream.insert(out.stream.end(),t.bytes.begin(),t.bytes.end());
            out.tasks.push_back(std::move(t));
            continue;
        }
        if (layers[i].pool.enabled) {
            auto tasks=poolChainTailTasks(gen,layers[i],nextTaskId,source);
            nextTaskId+=unsigned(tasks.size());
            for (auto &t:tasks) {
                out.stream.resize((out.stream.size()+15)&~std::size_t(15),0);
                out.stream.insert(out.stream.end(),t.bytes.begin(),t.bytes.end());
                out.tasks.push_back(std::move(t));
            }
            continue;
        }
        // Each task keeps its measured standalone form (dense kernels) and
        // gains the chain's ID, header and DRAM edge fields (r2, DRAM chain).
        const unsigned tid=nextTaskId++;
        Task t=task(gen,layers[i],true,0,1,0,0,kernelBase,0,0);
        auto &r=t.registers;
        t.header={tid,0,(first ? 0x68u : 0u) | (last ? 0x04000000u : 0u),0,
                  first ? kDispatchLimitFirst : (last ? kDispatchLimitFinal :
                      (h17 ? kDispatchLimitMiddleH17 : kDispatchLimitMiddleH16G)),
                  0,0,last ? 0u : 0x1fffffffu,last ? 0x00050009u : 0x00050001u};
        // Keep KernelDMA's sparse bit from task(): stride-2 coefficients stay
        // sparse in the chain (same rule as linkMobileNetL2).
        r[0x5500]=(tid+1)<<16 | (last ? 0x2c0 : 0x240) | (r[0x5500] & 0x20);
        for (unsigned k=0;k<16;++k) r[0x5520+4*k]=tid<<16 | 0x21;
        if (!first) {
            const U32 low=form==DramEdgeForm::Measured ? 0x41 : 0x21;
            r[0x4d00]=(form==DramEdgeForm::None ? 0u : 0x20000000u) | tid<<16 | low;
            if (form==DramEdgeForm::Measured) r[0x4d08]=0x4e;
            r[0x4d10]=source;
            t.sourceSlotFlags=0x21800000;
        }
        r[0x5100]=(r[0x5100]&0xff00ffffu) | tid<<16;
        if (!last) {
            if (form!=DramEdgeForm::None) r[0x5100]=(r[0x5100]&~0xffu) | (h17 ? 0xe1 : 0xf1);
            r[0x5108]=result;
            t.resultSlotFlags=0x21800000;
            for (U32 a:{0x5900u,0x5904u,0x5908u,0x5918u,0x5928u,0x592cu}) r.erase(a);
        } else {
            r[0x5908]=tid<<16 | 0xe0;
        }
        pack(t);
        out.stream.resize((out.stream.size()+15)&~std::size_t(15),0);
        out.kernelRelocations.push_back(out.stream.size()+t.kernelRelocation);
        out.stream.insert(out.stream.end(),t.bytes.begin(),t.bytes.end());
        U32 length=0; for (U32 n:layers[i].kernelChunks[0] ? layers[i].kernelChunks : chunks(s,true)) length+=n;
        kernelBase+=length;
        out.tasks.push_back(std::move(t));
        if (layers[i].separateLut) {
            const bool final=i+1==count;
            ++edge;
            Task clip=clipAfterConv(s.output,nextTaskId++,final,result,
                                    final ? 0 : source,kernelBase);
            out.stream.resize((out.stream.size()+15)&~std::size_t(15),0);
            out.kernelRelocations.push_back(out.stream.size()+clip.kernelRelocation);
            out.stream.insert(out.stream.end(),clip.bytes.begin(),clip.bytes.end());
            out.tasks.push_back(std::move(clip));
            kernelBase+=128;
        }
    }
    // The loader maps the kernel section only up to 256 MiB.
    if (kernelBase>0x10000000u)
        throw std::invalid_argument("a DRAM chain's kernel section exceeds the 256 MiB loader limit");
    out.kernelBytes=kernelBase;
    return out;
}

namespace {
struct MobileLayerShape {
    U32 cin, cout, width, kernel, stride, groups;
};

constexpr std::array<MobileLayerShape,28> mobileNetV1 = {{
    {3,32,224,3,2,1}, {32,32,112,3,1,32}, {32,64,112,1,1,1},
    {64,64,112,3,2,64}, {64,128,56,1,1,1}, {128,128,56,3,1,128},
    {128,128,56,1,1,1}, {128,128,56,3,2,128}, {128,256,28,1,1,1},
    {256,256,28,3,1,256}, {256,256,28,1,1,1}, {256,256,28,3,2,256},
    {256,512,14,1,1,1}, {512,512,14,3,1,512}, {512,512,14,1,1,1},
    {512,512,14,3,1,512}, {512,512,14,1,1,1}, {512,512,14,3,1,512},
    {512,512,14,1,1,1}, {512,512,14,3,1,512}, {512,512,14,1,1,1},
    {512,512,14,3,1,512}, {512,512,14,1,1,1}, {512,512,14,3,2,512},
    {512,1024,7,1,1,1}, {1024,1024,7,3,1,1024},
    {1024,1024,7,1,1,1}, {1024,1024,7,1,1,1},
}};

// Result R strides and bases from the decoded H16G full-edge form.  A zero
// base is deliberately omitted by the encoder: zero is the task-local
// default.  Edge 1 is the sole DRAM spill and therefore has no ring base.
constexpr std::array<U32,27> mobileResultR = {{
    0x1c30,0x1c00,0x3820,0x1c80,0x3830,0x3830,0x3830,
    0x2050,0x4050,0x4050,0x4040,0x2030,
    0x4030,0x4030,0x4030,0x4030,0x4030,0x4030,0x4030,0x4030,0x4030,
    0x4030,0x4020,0x2030,0x4030,0x4030,0x4030,
}};
constexpr std::array<U32,27> mobileResultBase = {{
    0x000000,0x000000,0x000000,0x188e00,0x000000,0x0c4a80,0x189500,
    0x0708c0,0x000000,0x0708c0,0x0e1180,0x151880,
    0x000000,0x0382a0,0x070540,0x0a87e0,0x0e0a80,0x118d20,0x150fc0,
    0x189260,0x1c1500,0x1f97a0,0x031a40,0x069c00,0x000000,0x01c150,
    0x0382a0,
}};
constexpr std::array<U32,28> mobileSchedule = {{
    0x230000,0x230000,0x231100,0x211100,0x243300,0x243300,0x243300,
    0x222200,0x222200,0x222200,0x222200,0x233300,0x233300,0x233300,
    0x233300,0x233300,0x233300,0x233300,0x233300,0x233300,0x233300,
    0x233300,0x233300,0x244404,0x244404,0x244404,0x244404,0x244404,
}};
constexpr std::array<U32,28> mobileCost = {{
    0x04,0x0b,0x0b,0x0c,0x02,0x07,0x05,0x06,0x03,0x03,0x06,0x02,0x03,0x01,
    0x07,0x01,0x07,0x01,0x07,0x01,0x07,0x01,0x07,0x01,0x0f,0x01,0x1e,0x25,
}};
constexpr std::array<U32,28> mobileMask = {{
    0x00001fff,0x00001fff,0x01ffffff,0x7fffffff,0x7f001fff,0x01ffffff,0xfffff01f,
    0xff00079f,0x000007ff,0x00007fff,0x003fff80,0x007fc000,0x0060000f,0x000000ff,
    0x000007f8,0x00007f80,0x0003fc00,0x003fc000,0x01fe0000,0x1fe00000,0xff000000,
    0xf000000f,0x8000007f,0x000000f8,0x000000c3,0x0000000f,0x0000003e,0x00000000,
}};

void requireMobileNet(const std::vector<Layer> &layers) {
    if (layers.size()<2 || layers.size()>mobileNetV1.size())
        throw std::invalid_argument("H16G linked-L2 policies require a 2..28-task prefix of MobileNetV1 224");
    for (std::size_t i=0;i<layers.size();++i) {
        const auto &s=layers[i].shape;
        const auto &want=mobileNetV1[i];
        if (s.input.channels!=want.cin || s.output.channels!=want.cout ||
            s.input.width!=want.width || s.input.height!=want.width ||
            s.kernel!=want.kernel || s.kernelWidth!=want.kernel ||
            s.stride!=want.stride || s.groups!=want.groups || !s.bias ||
            layers[i].relu!=(i+1!=mobileNetV1.size()))
            throw std::invalid_argument("H16G linked-L2 policies require an exact biased MobileNetV1 224 prefix and original ReLU sequence");
    }
}

void eraseRange(std::map<U32,U32> &r, U32 first, U32 last) {
    for (auto it=r.lower_bound(first);it!=r.end() && it->first<=last;)
        it=r.erase(it);
}

// BAR relocation operands are little-endian 64-bit addends.  The old
// ping-pong path copied a nonzero 32-bit offset into both words, turning
// 0x1c0000 into 0x001c0000001c0000.  Zero-offset sentinels could not expose
// that error.  Keep all address-pair writes behind this helper.
void setAddressAddend(std::map<U32,U32> &r, U32 address,
                      std::uint64_t addend) {
    r[address]=static_cast<U32>(addend);
    r[address+4]=static_cast<U32>(addend>>32);
}

U32 mobileSourceCfg(unsigned edge) {
    if (edge==1) return 0x842;
    if (edge<=5 || edge==7 || edge==8) return 0x120;
    return 0x104;
}

bool mobileResident(unsigned edge, unsigned prefix) {
    if (edge==1 || prefix>26) return false;
    const unsigned rank=edge==0 ? 0 : edge-1;
    return rank<prefix;
}

// A DRAM edge produced by a task whose input is resident is not an ordinary
// standalone DRAM edge.  The ordinary 0x500172/0x01302031 form leaves the
// resident source's TileDMA/BAR state live across executions.  Edge 1 is the
// decoded instance of this transition; prefix packages can create one more
// at the end of their resident run.  Use the same explicit spill handshake
// for every such boundary.
bool mobileSpillBridge(unsigned edge, MobileNetL2Variant variant) {
    if (!variant.measuredSpill || mobileResident(edge,variant.residentPrefix))
        return false;
    if (edge==1) return true;
    return edge && mobileResident(edge-1,variant.residentPrefix);
}

// DRAM scratch offset of a non-resident edge.  Edge 1 is the decoded spill
// at offset 0.  Other DRAM edges take the ping-pong region of their index
// parity, except that a task must never write the scratch region it is
// reading: when the previous edge is also in DRAM at that offset, the edge
// takes the other region.  Without this, a prefix package whose resident
// run ends at edge 0 wrote edge 2 over its own edge-1 input.
U32 mobileDramOffset(unsigned edge, MobileNetL2Variant variant) {
    const U32 region=variant.scratchRegionBytes;
    U32 previous=~0u;
    for (unsigned e=0;e<=edge;++e) {
        if (mobileResident(e,variant.residentPrefix)) { previous=~0u; continue; }
        U32 offset=variant.measuredSpill && e==1 ? 0 : U32(e%2)*region;
        if (offset==previous) offset=offset ? 0 : region;
        if (e==edge) return offset;
        previous=offset;
    }
    return 0;
}

std::uint64_t mobileSpan(unsigned edge) {
    const auto &s=mobileNetV1[edge];
    return std::uint64_t((s.width+s.stride-1)/s.stride)*mobileResultR[edge];
}

U32 mobileLinearFirstBase() {
    const auto &s=mobileNetV1[0];
    return align64(2*s.width)*s.cin*s.width;
}

U32 mobileLinearFirstR() {
    const auto &s=mobileNetV1[0];
    const U32 width=(s.width+s.stride-1)/s.stride;
    return s.cout*(2*width)+4*(align64(2*width)-2*width);
}

bool mobileRingOverlap(std::uint64_t a, std::uint64_t an,
                       std::uint64_t b, std::uint64_t bn) {
    constexpr std::uint64_t ring=0x200000;
    if (an+bn>ring) return true;
    for (std::uint64_t aa:{a%ring,a%ring+ring})
        for (std::uint64_t bb:{b%ring,b%ring+ring})
            if (aa<bb+bn && bb<aa+an) return true;
    return false;
}

void proveMobilePlacement() {
    // Task 0 stages its external input immediately after its result.  The
    // spill source of task 2 is not resident in the ring.  Every remaining
    // task with resident input and output must keep both full tensors apart.
    constexpr std::uint64_t inputBytes=224ull*3*448;
    if (mobileRingOverlap(0,mobileSpan(0),mobileSpan(0),inputBytes))
        throw std::logic_error("MobileNet task 0 input overlaps its L2 result");
    for (unsigned taskIndex=3;taskIndex<27;++taskIndex)
        if (mobileRingOverlap(mobileResultBase[taskIndex-1],mobileSpan(taskIndex-1),
                              mobileResultBase[taskIndex],mobileSpan(taskIndex)))
            throw std::logic_error("MobileNet L2 ring placement overlaps a live input");
}

void setSourceTuple(std::map<U32,U32> &r, U32 cfg, U32 base,
                    U32 channels, U32 width, U32 rowStride) {
    r[0x4104]=cfg; r.erase(0x4108);
    if (base) r[0x4110]=base; else r.erase(0x4110);
    const U32 c=(2*width+15)&~U32(15),d=channels*c;
    r[0x4114]=c; r[0x4118]=rowStride; r[0x411c]=d; r[0x4120]=d;
}

void setResultTuple(std::map<U32,U32> &r, U32 cfg, U32 base,
                    U32 channels, U32 width, U32 rowStride) {
    r[0x4148]=cfg;
    if (base) r[0x414c]=base; else r.erase(0x414c);
    const U32 c=(2*width+15)&~U32(15),d=channels*c;
    r[0x4150]=c; r[0x4154]=rowStride; r[0x4158]=d; r[0x415c]=d;
}

void compactMobileNetDefaults(std::map<U32,U32> &r, unsigned taskIndex) {
    // The rung-3 decoded write set relies on task-local defaults for tuple
    // members that are derivable from the shape.  Keep the complete values
    // in the placement plan above; omit only the measured default writes.
    if (taskIndex==0) {
        r.erase(0x4158); r.erase(0x415c);
    } else if (taskIndex==1) {
        r.erase(0x411c); r.erase(0x4120);
        r.erase(0x4150); r.erase(0x4154); r.erase(0x4158); r.erase(0x415c);
    } else if (taskIndex==2) {
        r.erase(0x4158); r.erase(0x415c);
    } else if (taskIndex+1==mobileNetV1.size()) {
        r.erase(0x411c); r.erase(0x4120);
    } else {
        r.erase(0x411c); r.erase(0x4120);
        r.erase(0x4158); r.erase(0x415c);
    }
}
} // namespace

Description describeMobileNetL2(Generation gen, const std::vector<Layer> &layers,
                                MobileNetL2Policy policy) {
    return describeMobileNetL2(gen,layers,MobileNetL2Variant{policy,26,true,0x1c0000});
}

Description describeMobileNetL2(Generation gen, const std::vector<Layer> &layers,
                                MobileNetL2Variant variant) {
    if (gen!=Generation::H16G)
        throw std::invalid_argument("the measured MobileNet linked-L2 policies are H16G-only");
    if (variant.residentPrefix>26)
        throw std::invalid_argument("the MobileNet linked-L2 resident prefix must be 0..26");
    requireMobileNet(layers);
    if (variant.fieldSwap!=MobileNetL2FieldSwap::None && layers.size()!=2)
        throw std::invalid_argument("MobileNet first-edge field swaps require exactly two tasks");
    if (variant.residentPrefix==26) proveMobilePlacement();
    const auto policy=variant.policy;
    Description out;
    out.stream=streamPrologue(gen);
    U32 kernelBase=0;
    for (unsigned i=0;i<layers.size();++i) {
        const bool first=i==0,last=i+1==layers.size();
        Task t=task(gen,layers[i],true,0,1,0,0,kernelBase,0,0);
        auto &r=t.registers;
        t.header={i,0,(first ? 0x68u : 0u) | (last ? 0x04000000u : 0u),0,
                  first ? kDispatchLimitFirst : (last ? kDispatchLimitFinal :
                      kDispatchLimitMiddleH16G),
                  0,0,last ? 0u : 0x1fffffffu,last ? 0x00050009u : 0x00050001u};
        if (policy!=MobileNetL2Policy::Placement) r[0x3c]=mobileSchedule[i];
        if (policy==MobileNetL2Policy::Header) {
            t.header[1]=mobileCost[i];
            t.header[4]=first ? 0x68u : 0x28u;
            t.header[7]=mobileMask[i];
        }
        // Keep KernelDMA's sparse bit on every stride-2 task.  The first
        // linked-L2 implementation rebuilt this word from the task id and
        // terminal class and accidentally cleared bit 0x20, while leaving
        // the coefficient section sparse.  The resulting descriptor ran but
        // interpreted the stem and four downsampling kernels incorrectly.
        r[0x5500]=(i+1)<<16 | (last ? 0x2c0 : 0x240) |
                  (layers[i].shape.stride==2 ? 0x20 : 0);
        if (variant.fieldSwap==MobileNetL2FieldSwap::LinearKernelDMA && i==0)
            r[0x5500]&=~0x20u;
        for (unsigned k=0;k<16;++k) r[0x5520+4*k]=i<<16 | 0x21;

        // Source edge: external input, the sole spill read, or an L2 tuple.
        if (first) {
            // Keep the ordinary external source DMA emitted by task().
            if (variant.fieldSwap==MobileNetL2FieldSwap::SentinelFirstEdgeGeometry)
                r.erase(0x4110);
            else
                r[0x4110]=static_cast<U32>(mobileSpan(0));
        } else if (mobileResident(i-1,variant.residentPrefix)) {
            const unsigned edge=i-1;
            const bool linearFirst = edge==0 &&
                variant.fieldSwap==MobileNetL2FieldSwap::SentinelFirstEdgeGeometry;
            setSourceTuple(r,mobileSourceCfg(edge),
                           linearFirst ? mobileLinearFirstBase() : mobileResultBase[edge],
                           mobileNetV1[i].cin,mobileNetV1[i].width,
                           linearFirst ? mobileLinearFirstR() : mobileResultR[edge]);
            eraseRange(r,0x4d00,0x4dff);
        } else if (mobileSpillBridge(i-1,variant)) {
            // A spill bridge stages into a fresh task-local L2 region.  If
            // this task produces a resident result, put the source after it;
            // otherwise the standalone task's result staging already starts
            // after the source tile and base zero is the local default.
            r[0x4104]=0x842; r.erase(0x4108);
            const U32 base=mobileResident(i,variant.residentPrefix)
                ? mobileResultBase[i]+static_cast<U32>(mobileSpan(i)) : 0;
            if (base) r[0x4110]=base; else r.erase(0x4110);
            const auto &edge=mobileNetV1[i-1];
            const U32 width=(edge.width+edge.stride-1)/edge.stride;
            const U32 row=16*width,plane=row*width;
            r[0x4d00]=0x20000041 | i<<16; r[0x4d08]=0x4e;
            setAddressAddend(r,0x4d10,mobileDramOffset(i-1,variant)); r[0x4d18]=row; r[0x4d1c]=plane;
            r[0x4d68]=0x08002031; t.sourceSlotFlags=0x21800000;
        } else {
            if (i<27 && mobileResident(i,variant.residentPrefix))
                r[0x4110]=mobileResultBase[i]+static_cast<U32>(mobileSpan(i));
            r[0x4d00]=0x20000021 | i<<16;
            setAddressAddend(r,0x4d10,mobileDramOffset(i-1,variant));
            t.sourceSlotFlags=0x21800000;
        }

        // Result edge: one spill, 26 resident edges, or the external output.
        if (last) {
            // Preserve the terminal task's measured direct/staged result
            // class.  The complete MobileNet ends in a direct 1x1 task and
            // therefore uses 0x14a.  A leading prefix can instead end in a
            // staged task (notably dw32 and pw32->64); forcing the full
            // graph's direct bit onto those tasks produces plausible output
            // once, but leaves result state armed and wedges the following
            // EXECUTE.  This is the linked equivalent of task()'s
            // 0x50017a/0x500172 distinction.
            r[0x4148]=variant.fieldSwap==MobileNetL2FieldSwap::LegacyTerminalDirect
                ? 0x14a : (schedule(layers[i].shape)->direct ? 0x14a : 0x142);
            if (i==1 && variant.fieldSwap==MobileNetL2FieldSwap::SentinelFirstEdgeGeometry) {
                const U32 width=(mobileNetV1[0].width+mobileNetV1[0].stride-1)/
                                mobileNetV1[0].stride;
                r[0x414c]=mobileLinearFirstBase()+width*mobileLinearFirstR();
            } else {
                r[0x414c]=mobileResultBase[i-1]+mobileSpan(i-1);
            }
            r[0x5100]=(r[0x5100]&0xff00ffffu) | i<<16;
            r[0x5908]=i<<16 | 0xe0;
        } else if (mobileResident(i,variant.residentPrefix)) {
            const U32 cfg=i==0 ? 0x500170 : 0x140;
            const U32 outWidth=(mobileNetV1[i].width+mobileNetV1[i].stride-1)/mobileNetV1[i].stride;
            const bool linearFirst = i==0 &&
                variant.fieldSwap==MobileNetL2FieldSwap::SentinelFirstEdgeGeometry;
            setResultTuple(r,cfg,linearFirst ? mobileLinearFirstBase() : mobileResultBase[i],
                           mobileNetV1[i].cout,outWidth,
                           linearFirst ? mobileLinearFirstR() : mobileResultR[i]);
            eraseRange(r,0x5100,0x51ff);
            eraseRange(r,0x5900,0x59ff);
        } else if (mobileSpillBridge(i,variant)) {
            // A spill result is staged after its resident input.  The
            // 0x84a/0x842 pair is also the state boundary that makes another
            // EXECUTE independent of TileDMA state left by the first one.
            const U32 inputBase=mobileResultBase[i-1];
            setResultTuple(r,0x84a,inputBase+static_cast<U32>(mobileSpan(i-1)),
                           mobileNetV1[i].cout,
                           (mobileNetV1[i].width+mobileNetV1[i].stride-1)/mobileNetV1[i].stride,
                           mobileResultR[i]);
            const U32 width=(mobileNetV1[i].width+mobileNetV1[i].stride-1)/mobileNetV1[i].stride;
            const U32 row=16*width,plane=row*width;
            r[0x5100]=0x010000f1 | i<<16; setAddressAddend(r,0x5108,mobileDramOffset(i,variant));
            r[0x5110]=row; r[0x5114]=plane; r[0x5138]=0x08302031;
            t.resultSlotFlags=0x21800000;
            eraseRange(r,0x5900,0x59ff);
        } else {
            if (i && mobileResident(i-1,variant.residentPrefix))
                r[0x414c]=mobileResultBase[i-1]+static_cast<U32>(mobileSpan(i-1));
            r[0x5100]=(r[0x5100]&0xff00ff00u) | i<<16 | 0xf1;
            setAddressAddend(r,0x5108,mobileDramOffset(i,variant));
            t.resultSlotFlags=0x21800000;
            eraseRange(r,0x5900,0x59ff);
        }

        if (policy==MobileNetL2Policy::Header && variant.residentPrefix==26 &&
            variant.measuredSpill) compactMobileNetDefaults(r,i);
        pack(t);
        out.stream.resize((out.stream.size()+15)&~std::size_t(15),0);
        out.kernelRelocations.push_back(out.stream.size()+t.kernelRelocation);
        out.stream.insert(out.stream.end(),t.bytes.begin(),t.bytes.end());
        U32 length=0;
        for (U32 n:layers[i].kernelChunks[0] ? layers[i].kernelChunks : chunks(layers[i].shape,true))
            length+=n;
        kernelBase+=length;
        out.tasks.push_back(std::move(t));
    }
    // Tasks start on 16-byte boundaries, but the stream ends exactly at the
    // last task's final word, as in every decoded program. Zero bytes after
    // the last task inside the declared __text leave the engine armed: the
    // next EXECUTE of any program times out.
    out.kernelBytes=kernelBase;
    return out;
}
// Kernel section for a layer whose schedule names chunkOutputs: chunk i holds
// the outputs of group i*groups/16 (groups = Cout/chunkOutputs). In a chunk
// the bias row comes first, then one row per input channel and tap (depthwise:
// per tap), each row holding the group's outputs in order; chunks are padded
// to 64 bytes.
std::vector<std::uint8_t> packGroupedConv(ConvShape s, const std::uint8_t *weights,
                                          std::size_t size, const std::uint8_t *bias,
                                          std::size_t biasBytes, U32 group) {
    const bool dw = s.groups == s.input.channels;
    const U32 cin = dw ? 1 : s.input.channels, taps = s.kernel*s.kernelWidth;
    const U32 cout = s.output.channels;
    if (!weights || size != std::size_t(cout)*cin*taps*2 || s.bias != (bias != nullptr) ||
        (bias && biasBytes != std::size_t(cout)*2) || !group || cout % group ||
        (16*group) % cout)
        throw std::invalid_argument("grouped conv kernel needs Cout*Cin/groups*k*k fp16 weights");
    const U32 groups = cout/group, rows = cin*taps + (s.bias ? 1 : 0);
    const U32 chunk = align64(2*rows*group);
    std::vector<std::uint8_t> out(16*std::size_t(chunk), 0);
    for (U32 i = 0; i < 16; ++i) {
        const U32 first = i*groups/16*group;
        std::size_t at = std::size_t(i)*chunk;
        const auto put = [&](const std::uint8_t *h) { out[at] = h[0]; out[at+1] = h[1]; at += 2; };
        if (s.bias) for (U32 o = 0; o < group; ++o) put(bias + 2*(first+o));
        for (U32 c = 0; c < cin; ++c)
            for (U32 t = 0; t < taps; ++t)
                for (U32 o = 0; o < group; ++o)
                    put(weights + 2*((std::size_t(first+o)*cin + c)*taps + t));
    }
    return out;
}
namespace {
h13::Program standaloneConv(Generation gen, const Layer &layer,
                            std::vector<std::uint8_t> constants) {
    const ConvShape s=layer.shape;
    auto d=describe(gen,{layer},true);
    if (constants.size()!=d.kernelBytes) throw std::logic_error("packed kernel disagrees with the chunk table");
    h13::Program p;
    p.task=std::move(d.stream); p.constants=std::move(constants);
    p.firstTaskBytes=p.task.size(); p.taskCount=1;
    p.constantOffsetBytes=(p.task.size()+63)&~std::size_t(63);
    p.kernelRelocations=std::move(d.kernelRelocations);
    const auto tensor=[](h13::ElementwiseShape shape, U32 index) {
        const std::uint64_t row=align64(2*shape.width),plane=row*shape.height;
        const auto bytes=(plane*shape.channels+0x3fff)&~std::uint64_t(0x3fff);
        return h13::TensorLayout{index,{1,shape.channels,shape.height,shape.width,plane,row},bytes};
    };
    p.inputs={tensor(s.input,5)}; p.output=tensor(s.output,4);
    p.formulaBuilt=true; p.depthwiseConv=s.groups==s.input.channels;
    return p;
}
}
h13::Program encodeConv(Generation gen, ConvShape s, const std::uint8_t *weights, std::size_t size,
                        const std::uint8_t *bias, std::size_t biasBytes, Layer *layerOut) {
    if (auto why=executableRefusal(s); !why.empty()) throw std::invalid_argument(why);
    Layer layer{s,false};
    std::vector<std::uint8_t> constants;
    if (s.stride==2) {
        const std::size_t want=std::size_t(s.output.channels)*s.input.channels/s.groups*9*2;
        if (!weights || size!=want || (s.bias != (bias!=nullptr)) ||
            (bias && biasBytes!=std::size_t(s.output.channels)*2))
            throw std::invalid_argument("stride-2 conv needs Cout*Cin/groups*9 fp16 weights (and Cout bias halfwords)");
        constants=packSparseStride2(s,weights,bias,layer.kernelChunks);
    } else if (const Schedule *p=schedule(s); p && p->chunkOutputs) {
        constants=packGroupedConv(s,weights,size,bias,biasBytes,p->chunkOutputs);
    } else {
        constants=h13::packConvWeights(s,weights,size,bias,biasBytes);
    }
    auto p=standaloneConv(gen,layer,std::move(constants));
    if (layerOut) *layerOut=layer;
    return p;
}

// H17 quantized and palettized conv weights. The register fields (0x4900 neCfgQuant, 0x4904
// neOpQuant, 0x490c scalarBiasExt, 0x4910 neScaleExt), the scale exponent
// and bias-shift rules, the decode tables, and the per-NE block layout follow
// aurora-silicon/vane 5d9e6f9 (Vane/Quant.lean, Vane/Register.lean, Vane/Conv.lean):
//   MIT License, Copyright (c) 2026 Bartosz Nitka
namespace {
// IEEE binary16, round to nearest with ties to even; -0 becomes +0.
std::uint16_t halfBits(double x) {
    if (std::isnan(x)) return 0x7e00;
    const std::uint16_t sign=std::signbit(x) ? 0x8000 : 0;
    double a=std::fabs(x);
    if (a==0) return 0;
    if (a>=65520.0) return sign | 0x7c00;
    int e=0;
    std::frexp(a,&e);                    // a = m * 2^e, m in [0.5, 1)
    const int exponent=std::max(e-1,-14); // subnormals share 2^-14
    const double q=std::ldexp(a,10-exponent);
    double f=std::floor(q);
    const double r=q-f;
    if (r>0.5 || (r==0.5 && std::fmod(f,2.0)!=0)) f+=1;
    const auto m=static_cast<std::uint32_t>(f);
    // m carries the hidden bit for normals; a carry into 2^11 bumps the
    // exponent, which the plain sum below does by construction.
    const std::uint32_t bits=m<1024 ? m : (std::uint32_t(exponent+15)<<10) + (m-1024);
    if (bits>=0x7c00) return sign | 0x7c00;
    const auto out=static_cast<std::uint16_t>(sign | bits);
    return out==0x8000 ? 0 : out;
}
double halfValue(std::uint16_t h) {
    const int exponent=(h>>10)&0x1f, fraction=h&0x3ff;
    const double v=exponent ? std::ldexp(1024.0+fraction,exponent-25)
                            : std::ldexp(double(fraction),-24);
    return (h&0x8000) ? -v : v;
}
bool finiteHalf(std::uint16_t h) { return (h&0x7c00)!=0x7c00; }
}
std::string quantConvRefusal(Generation gen, ConvShape s) {
    if (gen!=Generation::H17) return "quantized conv weights are encoded for H17 only";
    if (auto why=executableRefusal(s); !why.empty()) return why;
    if (s.kernel!=s.kernelWidth || (s.kernel!=1 && s.kernel!=3) || s.stride!=1 || s.groups!=1)
        return "quantized conv weights cover dense 1x1 and 3x3 stride-1 layers only";
    const Schedule *p=schedule(s);
    const U32 lanes=s.output.channels/16;
    const U32 cap=std::max(s.input.height,s.input.width)<=8 ? 32 : 16;
    if (s.output.channels%16 || !lanes || (lanes&(lanes-1)) || lanes>cap ||
        p->chunkOutputs || (p->ocg>=0 && (1u<<p->ocg)!=lanes))
        return "quantized conv weights need Cout/16 output lanes in one chunk per NE";
    return {};
}
h13::Program encodeConvQuant(Generation gen, ConvShape s, const QuantWeights &w,
                             const std::uint8_t *bias, std::size_t biasBytes,
                             Layer *layerOut) {
    if (auto why=quantConvRefusal(gen,s); !why.empty()) throw std::invalid_argument(why);
    const U32 cin=s.input.channels, cout=s.output.channels, lanes=cout/16;
    const U32 taps=s.kernel*s.kernelWidth;
    const bool palette=w.format==QuantFormat::Palette;
    const bool wide=w.format==QuantFormat::Int8 || w.format==QuantFormat::UInt8;
    const bool signedCodes=w.format==QuantFormat::Int8 || w.format==QuantFormat::Int4;
    if (palette ? (w.bits!=1 && w.bits!=2 && w.bits!=4 && w.bits!=6 && w.bits!=8)
                : w.bits!=(wide ? 8u : 4u))
        throw std::invalid_argument("quantized conv code width does not match its format");
    if (!w.codes || w.count!=std::size_t(cout)*cin*taps)
        throw std::invalid_argument("quantized conv needs Cout*Cin*k*k weight codes");
    // A code fits its width: unsigned below 2^bits; signed 4-bit as the
    // two's complement byte of -8..7.
    const auto fits=[&](std::uint8_t c) {
        if (w.bits==8) return true;
        if (signedCodes) return c<=7 || c>=248;
        return c<(1u<<w.bits);
    };
    for (std::size_t i=0; i<w.count; ++i)
        if (!fits(w.codes[i])) throw std::invalid_argument("quantized conv code out of range for its format");
    if (palette) {
        if (!w.scales.empty() || !w.zeroPoints.empty() || w.palette.size()!=(1u<<w.bits))
            throw std::invalid_argument("palette conv needs 2^bits entries and no scales or zero points");
        for (std::uint16_t h : w.palette)
            if (!finiteHalf(h)) throw std::invalid_argument("palette entries must be finite fp16");
    } else {
        if (!w.palette.empty())
            throw std::invalid_argument("integer quantized conv takes no palette");
        if (w.scales.size()!=1 && w.scales.size()!=cout)
            throw std::invalid_argument("quantized conv needs one scale or one per output channel");
        for (double scale : w.scales)
            if (!std::isfinite(scale) || scale<=0)
                throw std::invalid_argument("quantized conv scales must be finite and positive");
        if (!w.zeroPoints.empty() && w.zeroPoints.size()!=cout)
            throw std::invalid_argument("quantized conv needs one zero point per output channel");
        for (std::uint8_t z : w.zeroPoints)
            if (!fits(z)) throw std::invalid_argument("quantized conv zero point out of range for its format");
    }
    if (s.bias!=(bias!=nullptr) || (bias && biasBytes!=std::size_t(cout)*2))
        throw std::invalid_argument("quantized conv bias must hold one fp16 value per output channel");
    Layer layer{s,false};
    auto &q=layer.quant;
    q.enabled=true;
    q.kind=std::uint8_t(w.format);
    q.width=std::uint8_t(w.bits);
    q.palette=palette;
    q.zeroPoints=!w.zeroPoints.empty();
    q.perLaneScale=w.scales.size()>1;
    std::vector<std::uint16_t> stored;
    std::vector<double> effective;
    if (palette) {
        q.tensorScale=0x3c00;
    } else {
        // pexp: the smallest e in 0..30 with minScale * 2^e >= 2^-16.
        const double minScale=*std::min_element(w.scales.begin(),w.scales.end());
        U32 pexp=30;
        for (U32 e=0; e<=30; ++e)
            if (std::ldexp(minScale,int(e))>=std::ldexp(1.0,-16)) { pexp=e; break; }
        stored.resize(cout);
        effective.resize(cout);
        for (U32 o=0; o<cout; ++o) {
            const double raw=w.scales.size()==1 ? w.scales[0] : w.scales[o];
            const std::uint16_t h=halfBits(std::ldexp(raw,int(pexp)));
            if (!h || !finiteHalf(h) || (h&0x8000))
                throw std::invalid_argument("quantized conv scale does not fit a positive finite fp16 after the scale exponent");
            stored[o]=h;
            effective[o]=std::ldexp(halfValue(h),-int(pexp));
        }
        q.scaleExponent=std::uint16_t(pexp);
        q.tensorScale=q.perLaneScale ? 0 : stored[0];
    }
    // Integer formats: the kernel bias row holds bias/scale, shifted right by
    // biasShift, the smallest s in 0..15 with max |bias/scale| / 2^s < 32768.
    // Palettes keep the fp16 bias as it is.
    std::vector<std::uint16_t> folded;
    if (bias) {
        folded.resize(cout);
        std::vector<double> values(cout);
        double maxRatio=0;
        for (U32 o=0; o<cout; ++o) {
            const std::uint16_t h=std::uint16_t(bias[2*o] | bias[2*o+1]<<8);
            if (!finiteHalf(h)) throw std::invalid_argument("quantized conv bias must be finite fp16");
            folded[o]=h;
            values[o]=halfValue(h);
            if (!palette) maxRatio=std::max(maxRatio,std::fabs(values[o]/effective[o]));
        }
        if (!palette) {
            U32 shift=15;
            for (U32 n=0; n<=15; ++n)
                if (std::ldexp(maxRatio,-int(n))<32768.0) { shift=n; break; }
            q.biasShift=std::uint16_t(shift);
            for (U32 o=0; o<cout; ++o) {
                folded[o]=halfBits(std::ldexp(values[o]/effective[o],-int(shift)));
                if (!finiteHalf(folded[o]))
                    throw std::invalid_argument("quantized conv folded bias overflows fp16");
            }
        }
    }
    // Chunk of NE i, outputs [i*lanes, (i+1)*lanes): the decode table (4-bit)
    // or palette, padded to 64 bytes; then [scale row][folded bias row]
    // [zero-point row][codes by input channel, then tap, lane fastest, packed
    // LSB first at the code width], padded to 64 bytes.
    std::vector<std::uint8_t> table;
    if (w.format==QuantFormat::Int4) table={0,1,2,3,4,5,6,7,248,249,250,251,252,253,254,255};
    if (w.format==QuantFormat::UInt4) for (unsigned v=0; v<16; ++v) table.push_back(std::uint8_t(v));
    if (palette) for (std::uint16_t h : w.palette) { table.push_back(std::uint8_t(h)); table.push_back(std::uint8_t(h>>8)); }
    table.resize(align64(U32(table.size())),0);
    const std::size_t codeBits=std::size_t(cin)*taps*lanes*w.bits;
    const U32 chunk=align64(U32(table.size()) + (q.perLaneScale ? 2*lanes : 0) + (bias ? 2*lanes : 0) +
                            (q.zeroPoints ? lanes : 0) + U32((codeBits+7)/8));
    if (chunk>0x10000) throw std::invalid_argument("quantized conv kernel chunk exceeds 64 KiB");
    std::vector<std::uint8_t> constants(16*std::size_t(chunk),0);
    for (U32 i=0; i<16; ++i) {
        std::size_t at=std::size_t(i)*chunk;
        const U32 first=i*lanes;
        std::copy(table.begin(),table.end(),constants.begin()+std::ptrdiff_t(at));
        at+=table.size();
        const auto put=[&](std::uint16_t h) { constants[at++]=std::uint8_t(h); constants[at++]=std::uint8_t(h>>8); };
        if (q.perLaneScale) for (U32 k=0; k<lanes; ++k) put(stored[first+k]);
        if (bias) for (U32 k=0; k<lanes; ++k) put(folded[first+k]);
        if (q.zeroPoints) for (U32 k=0; k<lanes; ++k) constants[at++]=w.zeroPoints[first+k];
        std::size_t bit=0;
        for (U32 c=0; c<cin; ++c)
            for (U32 t=0; t<taps; ++t)
                for (U32 k=0; k<lanes; ++k) {
                    const U32 code=w.codes[(std::size_t(first+k)*cin+c)*taps+t] & ((1u<<w.bits)-1);
                    for (unsigned b=0; b<w.bits; ++b, ++bit)
                        if (code>>b & 1) constants[at+bit/8]|=std::uint8_t(1u<<(bit%8));
                }
    }
    layer.kernelChunks.fill(chunk);
    auto p=standaloneConv(gen,layer,std::move(constants));
    if (layerOut) *layerOut=layer;
    return p;
}
// Fused clip activation. Table layout (64 fp16 words: lo, hi, outLo, outHi,
// 33 samples, left slope and intercept, right slope and intercept, k 0x40,
// mode 0x0001, 21 zero words) and the neOp lut bit follow aurora-silicon/vane
// 5d9e6f9 (Vane/Lut.lean buildLutTable .clip/.relu6, Vane/Conv.lean
// packConvKernelChunks and lowerConvTask):
//   MIT License, Copyright (c) 2026 Bartosz Nitka
std::array<std::uint8_t,128> clipLutTable(std::uint16_t lo, std::uint16_t hi) {
    if (lo==0x8000) lo=0;
    if (hi==0x8000) hi=0;
    if (!finiteHalf(lo) || !finiteHalf(hi) || halfValue(lo)>halfValue(hi))
        throw std::invalid_argument("fused clip needs finite fp16 bounds with lo <= hi");
    // The flat sample value: clip(0).
    const std::uint16_t f0=halfValue(lo)>0 ? lo : halfValue(hi)<0 ? hi : 0;
    std::array<std::uint16_t,64> words{};
    words[0]=lo; words[1]=hi; words[2]=lo; words[3]=hi;
    for (unsigned i=0; i<33; ++i) words[4+i]=f0;
    words[37]=0x3c00; words[38]=0; words[39]=0x3c00; words[40]=0;
    words[41]=0x40; words[42]=0x0001;
    std::array<std::uint8_t,128> out{};
    for (unsigned i=0; i<64; ++i) { out[2*i]=std::uint8_t(words[i]); out[2*i+1]=std::uint8_t(words[i]>>8); }
    return out;
}
h13::Program fuseClipLut(Generation gen, const h13::Program &p, Layer &layer,
                         std::uint16_t lo, std::uint16_t hi) {
    if (gen!=Generation::H17) throw std::invalid_argument("fused clip is encoded for H17 only");
    if (layer.quant.enabled) throw std::invalid_argument("fused clip needs fp16 conv weights");
    if (layer.relu || layer.lut || layer.separateLut) throw std::invalid_argument("conv already has a fused activation");
    const auto table=clipLutTable(lo,hi);
    auto sizes=layer.kernelChunks[0] ? layer.kernelChunks : chunks(layer.shape,true);
    std::size_t total=0;
    for (U32 n : sizes) total+=n;
    if (total!=p.constants.size()) throw std::logic_error("conv kernel disagrees with its chunk table");
    // The measured two-pass 1x1 schedules already stream more than
    // 64 KiB per lane. Keep their kernels intact and clip the fp16 result
    // in the same program. Do not extend the single-pass kernel limit.
    const auto *plan=schedule(layer.shape);
    const bool twoPass=plan && plan->ocg>=0 && layer.shape.output.channels==2*(16u<<plan->ocg);
    if (twoPass && layer.shape.kernel==1 && sizes.front()+table.size()>0x10000) {
        std::vector<h13::Program> stages{p};
        auto &weights=stages.front().constants;
        weights.insert(weights.end(),table.begin(),table.end());
        layer.separateLut=true;
        return linkDramChain(gen,{layer},stages,nullptr);
    }
    std::vector<std::uint8_t> constants;
    constants.reserve(total+16*table.size());
    std::size_t at=0;
    for (U32 &n : sizes) {
        const std::size_t old=n;
        if (n) {
            constants.insert(constants.end(),table.begin(),table.end());
            n+=U32(table.size());
            if (n>0x10000) throw std::invalid_argument("conv kernel chunk with the clip table exceeds 64 KiB");
        }
        constants.insert(constants.end(),p.constants.begin()+std::ptrdiff_t(at),
                         p.constants.begin()+std::ptrdiff_t(at+old));
        at+=old;
    }
    layer.kernelChunks=sizes;
    layer.lut=true;
    return standaloneConv(gen,layer,std::move(constants));
}

// H17 two-source Planar Engine elementwise task. The register addresses, the
// PE common, tile and op words, the L2 staging and DMA geometry, the 2 MiB
// L2 bound and the dependency words follow aurora-silicon/vane 5d9e6f9
// (Vane/Pe.lean, Vane/Register.lean):
//   MIT License, Copyright (c) 2026 Bartosz Nitka
// The tile width, the L2 row padding, the source 2 base bump, the default
// words left out and the record order follow the decoded H17 add templates
// (plugins/H17/H17ElementwiseTemplates.inc), which this formula reproduces.
namespace {
U32 ceilLog2(U32 n) { U32 k=0; while ((std::uint64_t(1)<<k)<n) ++k; return k; }
// 64-bit so a large shape cannot wrap below the 2 MiB L2 check; the
// refusal keeps every register value well inside 32 bits.
struct PeGeometry {
    std::uint64_t k=0, m=0, tile=0, row=0, rowBytes=0, rowStride=0, source2=0,
        result=0, dmaRow=0, dmaPlane=0, l2Bytes=0;
};
PeGeometry peGeometry(h13::ElementwiseShape s) {
    PeGeometry g;
    using U64=std::uint64_t;
    g.k=std::max<U32>(4,ceilLog2(s.width));
    g.tile=s.height;
    g.m=std::min<U64>(8-std::min<U64>(g.k,8),ceilLog2(s.height));
    const U64 strip=std::max<U64>(U64(1)<<std::min<U64>(g.k,8),32);
    g.row=2*std::min<U64>((U64(s.width)+7)&~U64(7),strip);
    g.rowBytes=U64(s.channels)*g.row;
    // Rows of all channels that are a multiple of 1 KiB step 32 bytes
    // further, of 512 bytes 16 bytes further; no step is below 32 bytes.
    const U64 pad=g.rowBytes%0x400==0 ? 0x20 : (g.rowBytes%0x200==0 ? 0x10 : 0);
    g.rowStride=std::max<U64>(g.rowBytes+pad,0x20);
    g.source2=g.tile*g.rowStride;
    if (g.source2%0x400<0x40) g.source2=(g.source2&~U64(0x3ff))+0x40;
    g.result=g.source2+g.tile*g.rowStride;
    g.dmaRow=(2*U64(s.width)+63)&~U64(63);
    g.dmaPlane=s.height*g.dmaRow;
    // Direct result ring: max(2 KiB, min(C, 4) rows of the tile), 64-aligned.
    const U64 ring=std::max<U64>(2048,std::min<U64>(s.channels,4)*g.row*g.tile);
    g.l2Bytes=g.result+((ring+63)&~U64(63));
    return g;
}
void pePack(Task &t, U32 source1Flags=0x23000000, U32 source2Flags=0x23800000,
            U32 resultFlags=0x24000000, bool source2Twice=true) {
    t.bytes.clear();
    for (U32 h : t.header) word(t.bytes,h);
    const auto put=[&t](std::initializer_list<U32> list, U32 flags=0) {
        std::vector<U32> addresses;
        for (U32 a : list) if (t.registers.count(a)) addresses.push_back(a);
        record(t,addresses,flags);
    };
    put({0x5500}); put({0x0004,0x0008,0x000c});
    put({0x0014,0x0018,0x001c,0x0034,0x003c,0x0044,0x0048,0x004c});
    put({0x4d08,0x4d0c,0x4d18,0x4d1c,0x4d30,0x4d34}); put({0x4d68,0x4d6c});
    put({0x4104,0x4108});
    put({0x4114,0x4118,0x411c,0x4120,0x4124,0x4128,0x412c,0x4130,0x4134,0x4148,0x414c});
    put({0x4500}); put({0x5110,0x5114,0x5138});
    put({0x5900,0x5904,0x5908,0x5918,0x5928,0x592c});
    // BAR slots follow the HWX binding order x, y, result (6, 7, 8);
    // Apple's own objects bind the result before y.
    put({0x4d10,0x4d14},source1Flags);
    // Apple's standalone stream carries the source 2 base record twice.
    put({0x4d28,0x4d2c},source2Flags);
    if (source2Twice) put({0x4d28,0x4d2c},source2Flags);
    put({0x5108,0x510c},resultFlags);
    put({0x4d00},0x22000000); put({0x4d04},0x22000000); put({0x5100},0x22000000);
    if (t.bytes.size()/4 > 0x7ff) throw std::invalid_argument("task exceeds TaskSize");
    t.header[0]=U32(t.bytes.size()/4)<<16 | (t.header[0]&0xffff);
    store(t.bytes,0,t.header[0]);
}
}
std::string peBinaryRefusal(Generation gen, h13::ElementwiseShape s) {
    if (gen!=Generation::H17) return "two-source PE tasks are encoded for H17 only";
    if (!s.channels || !s.height || !s.width || s.channels>0xffff || s.height>0xffff)
        return "PE tensor dimensions must be 1..65535";
    if (s.width>256) return "PE elementwise covers widths up to 256 (one strip)";
    if (peGeometry(s).l2Bytes>0x200000) return "PE elementwise full-height staging exceeds the 2 MiB L2";
    return {};
}
Task peBinaryTask(Generation gen, PeBinaryOp op, h13::ElementwiseShape s, unsigned taskId) {
    if (auto why=peBinaryRefusal(gen,s); !why.empty()) throw std::invalid_argument(why);
    if (taskId>0xff) throw std::invalid_argument("PE task ID exceeds the 8-bit dependency field");
    const auto g=peGeometry(s);
    Task t;
    t.header={taskId,0,0x04000068,0,kDispatchLimitFirst,0,0,0,9};
    auto &r=t.registers;
    r[0x5500]=0x80;
    r[0x0004]=s.width; r[0x0008]=s.height; r[0x000c]=s.channels;
    r[0x0014]=s.width; r[0x0018]=s.height; r[0x001c]=s.channels;
    r[0x0034]=U32(g.tile); r[0x003c]=0x30; r[0x0044]=U32(g.m<<4 | g.k); r[0x004c]=0;
    r[0x4d08]=0xce; r[0x4d0c]=0xce;
    // A single row or channel leaves that DMA stride at its default.
    const U32 dmaRow=U32(g.dmaRow),dmaPlane=U32(g.dmaPlane);
    if (s.height>1) { r[0x4d18]=dmaRow; r[0x4d30]=dmaRow; r[0x5110]=dmaRow; }
    if (s.channels>1) { r[0x4d1c]=dmaPlane; r[0x4d34]=dmaPlane; r[0x5114]=dmaPlane; }
    r[0x4d68]=0x1002031; r[0x4d6c]=0x1002031; r[0x5138]=0x1302031;
    r[0x4104]=0x500172; r[0x4108]=0x500172;
    const U32 row=U32(g.row),rowStride=U32(g.rowStride),rowBytes=U32(g.rowBytes);
    r[0x4114]=row; r[0x4118]=rowStride; r[0x411c]=rowBytes; r[0x4120]=rowBytes;
    r[0x4124]=U32(g.source2);
    r[0x4128]=row; r[0x412c]=rowStride; r[0x4130]=rowBytes; r[0x4134]=rowBytes;
    r[0x4148]=0x50017a; r[0x414c]=U32(g.result);
    r[0x4500]=U32(op);
    r[0x5900]=0x12; r[0x5904]=0xa000a0; r[0x5918]=0; r[0x5928]=0x7f0000; r[0x592c]=0x20010701;
    r[0x4d10]=0; r[0x4d14]=0; r[0x4d28]=0; r[0x4d2c]=0; r[0x5108]=0; r[0x510c]=0;
    r[0x4d00]=taskId<<16 | 0x21; r[0x4d04]=taskId<<16 | 0x21;
    r[0x5100]=0x1000000 | taskId<<16 | 0x21;
    pePack(t);
    return t;
}
namespace {
// Last task of a linked DRAM chain (a residual skip): one source is the
// previous layer's result in scratch (BAR 3), the other the program input
// (BAR 6, the slot of task 0's source), the result the program output
// (BAR 7). The rules follow aurora-silicon/vane 5d9e6f9 Vane/Graph.lean
// (MIT License, Copyright (c) 2026 Bartosz Nitka): the scratch source has
// depKind 2 and the consumer's task ID, the source 2 base record is written
// once, a last-only header, and 0x5908 carries the task ID. The standalone
// port configs stay unless continuationSync asks for vane's later-task form
// (both sources wait for the NE, which vane sets for an L2 stage overlap).
Task peChainTail(Generation gen, const Layer &l, unsigned i, U32 scratchOffset) {
    Task t=peBinaryTask(gen,l.pe.op,l.pe.shape,i);
    auto &r=t.registers;
    t.header={i,0,0x04000000,0,kDispatchLimitFinal,0,0,0,9};
    const U32 scratchDependency=0x20000000u | i<<16 | 0x21;
    if (l.pe.skipFirst) { r[0x4d04]=scratchDependency; r[0x4d28]=scratchOffset; }
    else { r[0x4d00]=scratchDependency; r[0x4d10]=scratchOffset; }
    r[0x5908]=i<<16 | 0xe0;
    if (l.pe.continuationSync) { r[0x4104]=0x162; r[0x4108]=0x162; r[0x4148]=0x14a; }
    t.sourceSlotFlags=l.pe.skipFirst ? 0x23000000u : 0x21800000u;
    t.resultSlotFlags=0x23800000u;
    pePack(t,t.sourceSlotFlags,l.pe.skipFirst ? 0x21800000u : 0x23000000u,t.resultSlotFlags,false);
    return t;
}
}
h13::Program encodePeBinary(Generation gen, PeBinaryOp op, h13::ElementwiseShape s) {
    Task t=peBinaryTask(gen,op,s,0);
    h13::Program p;
    p.task=streamPrologue(gen);
    p.task.insert(p.task.end(),t.bytes.begin(),t.bytes.end());
    p.firstTaskBytes=p.task.size(); p.taskCount=1;
    p.constantOffsetBytes=(p.task.size()+63)&~std::size_t(63);
    const auto tensor=[](h13::ElementwiseShape shape, U32 index) {
        const std::uint64_t row=align64(2*shape.width),plane=row*shape.height;
        const auto bytes=(plane*shape.channels+0x3fff)&~std::uint64_t(0x3fff);
        return h13::TensorLayout{index,{1,shape.channels,shape.height,shape.width,plane,row},bytes};
    };
    p.inputs={tensor(s,5),tensor(s,6)}; p.output=tensor(s,4);
    p.formulaBuilt=true;
    return p;
}
namespace {
// PE pooling. The rules follow aurora-silicon/vane 5d9e6f9 Vane/Pool.lean
// (MIT License, Copyright (c) 2026 Bartosz Nitka): window pooling
// (poolAxisGeom, choosePePoolTiling, buildPePoolTaskMulti) and the H,W
// reduction (choosePeReduceTiling, buildPeReduceTaskMulti), standalone
// task 0 with the input and output as DMA surfaces and an empty L2.
using U64=std::uint64_t;
U64 alignUp(U64 n, U64 a) { return (n+a-1)/a*a; }
U64 ceilDiv(U64 n, U64 d) { return (n+d-1)/d; }
U64 sub0(U64 a, U64 b) { return a>b ? a-b : 0; }
struct PoolAxis { U64 in=0,k=0,s=0,out=0,before=0,after=0,used=0,sEff=0; };
std::string poolAxis(U64 in, U64 k, U64 s, U64 before, U64 after, bool height, PoolAxis &a) {
    const std::string n=height ? "H" : "W";
    if (!in || in>0xffff) return "pool "+n+" extent must be 1..65535";
    if (!k) return "pool "+n+" kernel must be at least 1";
    if (s!=1 && s!=2) return "pool "+n+" stride must be 1 or 2";
    if (before>(height ? 63u : 31u)) return "pool "+n+" leading pad exceeds the hardware field";
    if (before>=k || after>=k) return "pool "+n+" padding must be smaller than the kernel";
    if (in+before+after<k) return "pool "+n+" window is larger than the padded input";
    a={in,k,s,(in+before+after-k)/s+1,before,after,0,s};
    if ((a.out-1)*s>=in+before) return "pool "+n+" last window covers no input pixel";
    if (a.out>0xffff) return "pool "+n+" output extent exceeds 65535";
    a.used=std::min(in,sub0((a.out-1)*s+k,before));
    if (a.out==1 && k==in && in>1 && in+before+after<=s) a.sEff=1;
    return {};
}
// Input rows buffered for the largest output row tile of height th.
U64 poolTileRows(const PoolAxis &h, U64 th) {
    U64 rows=0;
    for (U64 o0=0; o0<h.out; o0+=th) {
        const U64 o1=std::min(h.out,o0+th);
        const U64 lo=sub0(o0*h.sEff,h.before);
        const U64 hi=std::min(h.used,sub0((o1-1)*h.sEff+std::max(h.k,h.sEff),h.before));
        rows=std::max(rows,sub0(hi,lo));
    }
    return rows;
}
// L2 source pixels per channel row of one strip.
U64 poolStripPx(const PoolAxis &w, U64 strip) {
    const U64 r=alignUp(w.used,8);
    if (w.out<=strip) return r;
    const U64 tin=strip*w.sEff, left=w.before>0 ? 8 : 0;
    const U64 l=std::max<U64>(24,std::min<U64>(32,sub0(r,2*tin)));
    const U64 right=sub0(w.k,w.before)>w.sEff ? std::max(l,sub0(32,left)) : 0;
    return std::min(r,tin+left+right);
}
// Multi-pass PE reduction (0x003c = 0x50, H > 1 or W > stripW) stores
// per-channel partial sums in a 384-channel SRAM; wider channel counts are
// split across sequential <= 384-channel PE reduction tasks.
constexpr U32 kMaxMultiPassPeReduceChannels = 384;
struct PoolPlan { U64 k=0,tile=0,source=0,result=0; bool direct=true; };
// Source at L2 offset 0, result right after it; both within 2 MiB.
// tryTile(th) gives {source bytes, result bytes}; tiles go full height
// first, then a binary search for the largest fit. Fewest strips win, then
// direct, then the largest strip area, then the narrower strip.
template <class Sizes>
bool choosePoolPlan(U64 height, U64 width, U64 alignedWidth, bool window, U64 channels,
                    bool sliced, const Sizes &sizes, PoolPlan &best) {
    bool found=false; U64 bestStrips=0,bestArea=0,bestStrip=0;
    for (U64 k=9; k>=5; --k) {
        const U64 strip=U64(1)<<k;
        if (!window && channels>kMaxMultiPassPeReduceChannels && (height>1 || width>strip))
            continue;
        const auto fits=[&](U64 th) {
            const auto [source,result]=sizes(k,th);
            const U64 s=alignUp(source,64), r=alignUp(result,64);
            return s+r<=0x200000;
        };
        // Sliced PE reductions keep peTile.m == 0 (k == 9 or tile == 1) and
        // tile == 1 whenever W > stripW so multi-tile accumulation stays row-major;
        // unsliced C <= 384 retains the existing planner for byte-identical HWX.
        const U64 maxH=(!window && sliced && (k!=9 || width>strip)) ? 1 : height;
        U64 tile=0;
        if (fits(maxH)) tile=maxH;
        else for (U64 lo=1,hi=maxH-1; maxH>1 && lo<=hi;) {
            const U64 mid=(lo+hi)/2;
            if (fits(mid)) { tile=mid; lo=mid+1; } else { if (!mid) break; hi=mid-1; }
        }
        if (!tile) continue;
        // H17 has poolMultiStripMinW 32, so every window strip is direct.
        const bool direct=true;
        const U64 strips=ceilDiv(alignedWidth,strip)*ceilDiv(height,tile), area=strip*tile;
        bool better=!found;
        if (found) {
            if (strips!=bestStrips) better=strips<bestStrips;
            else if (window && direct!=best.direct) better=direct;
            else if (area!=bestArea) better=area>bestArea;
            else better=strip<bestStrip;
        }
        if (better) {
            const auto [source,result]=sizes(k,tile);
            best={k,tile,alignUp(source,64),alignUp(result,64),direct};
            bestStrips=strips; bestArea=area; bestStrip=strip; found=true;
        }
    }
    return found;
}
struct PoolPlanFull {
    bool reduce=false; PoolAxis h,w; PoolPlan plan; U64 row=0,rowBytes=0;
};
std::string poolValidate(Generation gen, PoolOp op, const PoolShape &s, PoolPlanFull &f) {
    if (gen!=Generation::H17) return "PE pooling is encoded for H17 only";
    if (!s.channels || s.channels>0xffff) return "pool channels must be 1..65535";
    if (op==PoolOp::Mean) {
        if (auto why=poolAxis(s.height,s.height,1,0,0,true,f.h); !why.empty()) return why;
        if (auto why=poolAxis(s.width,s.width,1,0,0,false,f.w); !why.empty()) return why;
        f.reduce=true;
    } else {
        if (auto why=poolAxis(s.height,s.kernelH,s.strideH,s.padTop,s.padBottom,true,f.h); !why.empty()) return why;
        if (auto why=poolAxis(s.width,s.kernelW,s.strideW,s.padLeft,s.padRight,false,f.w); !why.empty()) return why;
        const bool small=s.kernelH<=5 && s.kernelW<=5;
        const bool global=s.kernelH==s.height && s.kernelW==s.width && f.h.out==1 && f.w.out==1 &&
            !s.padTop && !s.padBottom && !s.padLeft && !s.padRight;
        if (!small && !global)
            return "PE pooling covers windows up to 5x5 and unpadded global pools";
        f.reduce=!small;
    }
    const U64 c=s.channels;
    // Every surface fits 256 MiB, both together 512 MiB.
    const U64 in=alignUp(c*s.height*alignUp(2*U64(s.width),64),0x4000);
    const U64 out=f.reduce ? alignUp(c*64,0x4000)
                           : alignUp(c*f.h.out*alignUp(2*f.w.out,64),0x4000);
    if (in>(U64(256)<<20) || out>(U64(256)<<20) || in+out>(U64(512)<<20))
        return "pool surfaces exceed the 256 MiB surface or 512 MiB program limit";
    return {};
}
bool poolPlanSingle(const PoolShape &s, PoolPlanFull &f, bool sliced=false) {
    const U64 c=s.channels;
    bool ok;
    if (f.reduce) {
        const U64 wAligned=alignUp(s.width,8);
        ok=choosePoolPlan(s.height,s.width,wAligned,false,c,sliced,[&](U64 k, U64 th) {
            const U64 row=2*std::min<U64>(wAligned,std::max<U64>(U64(1)<<k,32));
            return std::pair<U64,U64>{th*c*row,2048};
        },f.plan);
        if (ok) f.row=2*std::min<U64>(wAligned,std::max<U64>(U64(1)<<f.plan.k,32));
    } else {
        const U64 owAligned=alignUp(f.w.out,8);
        ok=choosePoolPlan(f.h.out,f.w.out,owAligned,true,c,false,[&](U64 k, U64 th) {
            const U64 strip=U64(1)<<k, row=2*poolStripPx(f.w,strip);
            const U64 drow=2*std::min<U64>(owAligned,std::max<U64>(strip,32));
            const U64 ring=std::max<U64>(2048,std::min(c*drow*th,4*drow*th));
            return std::pair<U64,U64>{poolTileRows(f.h,th)*c*row,ring};
        },f.plan);
        if (ok) f.row=2*poolStripPx(f.w,U64(1)<<f.plan.k);
    }
    if (ok) f.rowBytes=c*f.row;
    return ok;
}
std::string poolPlanAndSlices(Generation gen, PoolOp op, const PoolShape &s,
                              PoolPlanFull &f, std::vector<U32> &slices) {
    slices.clear();
    if (auto why=poolValidate(gen,op,s,f); !why.empty()) return why;
    if (poolPlanSingle(s,f)) {
        slices.push_back(s.channels);
        return {};
    }
    if (!f.reduce || s.channels<=kMaxMultiPassPeReduceChannels)
        return "no PE pool tiling fits the 2 MiB L2";
    for (U32 rem=s.channels; rem;) {
        const U32 chunk=std::min<U32>(kMaxMultiPassPeReduceChannels,rem);
        slices.push_back(chunk);
        rem-=chunk;
    }
    if (slices.size()>255) return "PE pool channel slices exceed 255 tasks";
    PoolShape first=s;
    first.channels=slices.front();
    if (!poolPlanSingle(first,f,true)) return "no PE pool tiling fits the 2 MiB L2";
    return {};
}
std::vector<U32> poolChannelSlices(Generation gen, PoolOp op, const PoolShape &s) {
    PoolPlanFull f;
    std::vector<U32> slices;
    if (auto why=poolPlanAndSlices(gen,op,s,f,slices); !why.empty())
        throw std::invalid_argument(why);
    return slices;
}
U32 floatBits(float v) { U32 b; std::memcpy(&b,&v,4); return b; }
}
std::string poolRefusal(Generation gen, PoolOp op, const PoolShape &s, U32 *outH, U32 *outW) {
    PoolPlanFull f;
    std::vector<U32> slices;
    auto why=poolPlanAndSlices(gen,op,s,f,slices);
    if (why.empty()) {
        if (outH) *outH=f.reduce ? 1 : U32(f.h.out);
        if (outW) *outW=f.reduce ? 1 : U32(f.w.out);
    }
    return why;
}
namespace {
// Header, then every register present so far as plain writes in address
// order, grouped like vane's packPlainWrites (vane 5d9e6f9, MIT License,
// Copyright (c) 2026 Bartosz Nitka): a run of up to 64 words, or a 17-word
// scatter when it takes more. The caller appends the BAR records.
void packPlainGreedy(Task &t) {
    t.bytes.clear();
    for (U32 h : t.header) word(t.bytes,h);
    std::vector<U32> plain;
    for (const auto &[a,v] : t.registers) plain.push_back(a);
    for (std::size_t i=0; i<plain.size();) {
        const U32 base=plain[i]/4;
        std::size_t run=1, scatter=1;
        while (i+run<plain.size() && run<64 && plain[i+run]/4==base+run) ++run;
        while (i+scatter<plain.size() && plain[i+scatter]/4<=base+16) ++scatter;
        const std::size_t n=scatter>run ? scatter : run;
        record(t,std::vector<U32>(plain.begin()+i,plain.begin()+i+n));
        i+=n;
    }
}
struct PoolTaskPlacement {
    unsigned taskId=0;
    bool firstInProgram=true;
    bool lastInProgram=true;
    bool sourceInScratch=false;
    bool resultInScratch=false;
    U32 sourceOffset=0;
    U32 resultOffset=0;
    bool waitNe5=false;
    bool waitPe22=false;
    bool legacyStandalonePorts=false;
    bool srcDepKind2=false;
};
// One PE pool task. Standalone single-slice: task 0, input slot 6, output
// slot 7. Multi-slice PE reductions (C > 384) emit sequential <= 384-channel
// tasks sharing L2 offset 0, ordered by src1 waitPe22 (bit 22) so both L2
// staging and downstream DRAM visibility (e.g. a sliced classifier waiting on
// PE) are strictly serialized. Chained tasks read scratch (slot 3), with slice
// 0 waiting on NE (waitNe5 + depKind 2) and writing output (slot 7) or scratch
// (slot 3, low byte 0xe1) for a middle pool.
Task poolTask(Generation gen, PoolOp op, const PoolShape &s, const PoolTaskPlacement &place) {
    if (place.taskId>0xff) throw std::invalid_argument("PE task ID exceeds the 8-bit dependency field");
    PoolPlanFull f;
    if (auto why=poolValidate(gen,op,s,f); !why.empty()) throw std::invalid_argument(why);
    if (!poolPlanSingle(s,f)) throw std::invalid_argument("no PE pool tiling fits the 2 MiB L2");
    const U32 c=s.channels, k=U32(f.plan.k), tile=U32(f.plan.tile);
    const U32 m=f.reduce ? 0u : std::min<U32>(9-k,ceilLog2(tile));
    const U32 row=U32(f.row), u=U32(f.rowBytes);
    const U32 dmaRow=U32(alignUp(2*U64(s.width),64));
    Task t;
    t.header={place.taskId,0,
              (place.firstInProgram ? 0x68u : 0u) | (place.lastInProgram ? 0x04000000u : 0u),
              0,
              place.firstInProgram ? kDispatchLimitFirst
                  : (place.lastInProgram ? kDispatchLimitFinal : kDispatchLimitMiddleH17),
              0,0,0,place.lastInProgram ? 9u : 1u};
    auto &r=t.registers;
    const bool max=op==PoolOp::Max;
    r[0x0024]=1; r[0x0034]=tile; r[0x0044]=m<<4 | k; r[0x004c]=0;
    if (place.firstInProgram || place.legacyStandalonePorts) {
        r[0x4104]=0x500172; r[0x4108]=0x500130; r[0x4148]=0x50017a;
    } else {
        r[0x4104]=0x142u | (place.waitNe5 ? 1u<<5 : 0u) | (place.waitPe22 ? 1u<<22 : 0u);
        r[0x4148]=0x14a;
    }
    if (max) r[0x4100]=4;
    r[0x4110]=0; r[0x4114]=row; r[0x4118]=u; r[0x411c]=u; r[0x4120]=u;
    r[0x414c]=U32(f.plan.source);
    r[0x4d08]=0xce; r[0x4d68]=0x1002031; r[0x5138]=0x1302031;
    if (place.lastInProgram) {
        r[0x5500]=0x80;
        r[0x5900]=0x12; r[0x5904]=0xa000a0; r[0x5908]=(place.taskId<<16) | 0xe0;
        r[0x5918]=0; r[0x5928]=0x7f0000; r[0x592c]=0x20010701;
    }
    U32 outH=1,outW=1;
    if (f.reduce) {
        r[0x0004]=s.width; r[0x0008]=s.height; r[0x000c]=c; r[0x0010]=1;
        r[0x0014]=s.width; r[0x0018]=s.height; r[0x001c]=c; r[0x0020]=1;
        r[0x003c]=0x50;
        r[0x4500]=max ? 2 : 0;
        if (!max) r[0x4514]=floatBits(float(1.0/double(U64(s.height)*s.width)));
        if (s.height>1) r[0x4d18]=dmaRow;
        if (c>1) { r[0x4d1c]=s.height*dmaRow; r[0x5114]=64; }
    } else {
        outH=U32(f.h.out); outW=U32(f.w.out);
        r[0x0004]=U32(f.w.used); r[0x0008]=U32(f.h.used); r[0x000c]=c;
        r[0x0014]=outW; r[0x0018]=outH; r[0x001c]=c;
        r[0x0028]=s.kernelW | s.kernelH<<6 | U32(f.w.sEff)<<13 | U32(f.h.sEff)<<15 |
            U32(f.w.before)<<17 | U32(f.h.before)<<22 | 0x50000000u;
        r[0x003c]=0x10;
        r[0x4500]=max ? 2 : (s.excludePad ? 0 : 1);
        r[0x4d18]=dmaRow; r[0x4d1c]=s.height*dmaRow;
        const U32 outRow=U32(alignUp(2*U64(outW),64));
        r[0x5110]=outRow; r[0x5114]=outH*outRow;
    }
    packPlainGreedy(t);
    // Input base (slot 6, or scratch slot 3 in a chain), its dependency,
    // output base (slot 7, or scratch slot 3 for a middle pool), its dependency.
    const U32 id=place.taskId<<16;
    r[0x4d10]=place.sourceOffset; r[0x4d14]=0;
    r[0x4d00]=(place.srcDepKind2 ? 0x20000000u : 0u) | id | 0x21;
    r[0x5108]=place.resultOffset; r[0x510c]=0;
    r[0x5100]=(place.resultInScratch ? 0x10000e1u : 0x1000021u) | id;
    t.sourceSlotFlags=place.sourceInScratch ? taskBar(3) : taskBar(6);
    t.resultSlotFlags=place.resultInScratch ? taskBar(3) : taskBar(7);
    record(t,{0x4d10,0x4d14},t.sourceSlotFlags); record(t,{0x4d00},taskBar(4));
    record(t,{0x5108,0x510c},t.resultSlotFlags); record(t,{0x5100},taskBar(4));
    if (t.bytes.size()/4>0x7ff) throw std::invalid_argument("task exceeds TaskSize");
    t.header[0]=U32(t.bytes.size()/4)<<16 | place.taskId;
    store(t.bytes,0,t.header[0]);
    return t;
}
std::vector<Task> poolTasks(Generation gen, PoolOp op, const PoolShape &s, bool chained,
                            unsigned firstTaskId, U32 scratchOffset, bool continuationSync,
                            bool middle=false, U32 resultOffset=0) {
    if (middle && !chained) throw std::logic_error("a middle pool is a chained task");
    const auto slices=poolChannelSlices(gen,op,s);
    const U64 inPlane=U64(s.height)*alignUp(2*U64(s.width),64);
    std::vector<Task> out;
    out.reserve(slices.size());
    U64 c0=0;
    for (std::size_t idx=0; idx<slices.size(); ++idx) {
        PoolShape slice=s;
        slice.channels=slices[idx];
        const U64 srcOff=(chained ? U64(scratchOffset) : 0u)+c0*inPlane;
        const U64 dstOff=(middle ? U64(resultOffset) : 0u)+c0*64;
        if (srcOff>0xffffffffu || dstOff>0xffffffffu)
            throw std::invalid_argument("PE pool slice offset exceeds 32-bit DMA base");
        PoolTaskPlacement place;
        place.taskId=firstTaskId+unsigned(idx);
        place.firstInProgram=!chained && idx==0;
        place.lastInProgram=!middle && idx+1==slices.size();
        place.sourceInScratch=chained;
        place.resultInScratch=middle;
        place.sourceOffset=U32(srcOff);
        place.resultOffset=U32(dstOff);
        place.waitNe5=chained;
        place.waitPe22=idx>0;
        place.legacyStandalonePorts=chained && !middle && !continuationSync && slices.size()==1;
        place.srcDepKind2=chained && idx==0;
        out.push_back(poolTask(gen,op,slice,place));
        c0+=slices[idx];
    }
    return out;
}
std::vector<Task> poolChainTailTasks(Generation gen, const Layer &l, unsigned firstTaskId,
                                     U32 scratchOffset) {
    return poolTasks(gen,l.pool.op,l.pool.shape,true,firstTaskId,scratchOffset,
                     l.pool.continuationSync,false,0);
}
std::vector<Task> poolMiddleTasks(Generation gen, const Layer &l, unsigned firstTaskId,
                                  U32 sourceOffset, U32 resultOffset) {
    return poolTasks(gen,l.pool.op,l.pool.shape,true,firstTaskId,sourceOffset,
                     true,true,resultOffset);
}
}
h13::Program encodePool(Generation gen, PoolOp op, const PoolShape &s) {
    auto tasks=poolTasks(gen,op,s,false,0,0,false);
    U32 outH=1,outW=1;
    poolRefusal(gen,op,s,&outH,&outW);
    const U32 c=s.channels;
    h13::Program p;
    p.task=streamPrologue(gen);
    for (const auto &t:tasks) {
        p.task.resize((p.task.size()+15)&~std::size_t(15),0);
        p.task.insert(p.task.end(),t.bytes.begin(),t.bytes.end());
    }
    p.firstTaskBytes=p.task.size(); p.taskCount=U32(tasks.size());
    p.constantOffsetBytes=(p.task.size()+63)&~std::size_t(63);
    const auto tensor=[](U32 ch, U32 h, U32 w, U32 index) {
        const std::uint64_t rowBytes=align64(2*w),plane=rowBytes*h;
        const auto bytes=(plane*ch+0x3fff)&~std::uint64_t(0x3fff);
        return h13::TensorLayout{index,{1,ch,h,w,plane,rowBytes},bytes};
    };
    p.inputs={tensor(c,s.height,s.width,5)}; p.output=tensor(c,outH,outW,4);
    p.formulaBuilt=true;
    return p;
}
// H17 dense fp16 classifier after a pooled head: a 1x1 conv on a 1x1 surface,
// split into NE tasks of at most 512 outputs that all read the pooled scratch
// surface and write disjoint output-channel ranges of the network output.
// Slicing, per-NE block order, kernel layout and task words follow
// aurora-silicon/vane 5d9e6f9 (Vane/Conv.lean, Tiling.lean, Graph.lean,
// TaskStream.lean), MIT License, Copyright (c) 2026 Bartosz Nitka.
namespace {
using ClassifierBlocks=std::array<std::vector<std::pair<U32,U32>>,16>;
// Output-channel group count: the smallest power of two covering the
// per-NE output count, at most 16.
U32 classifierOcg(U32 width) {
    const U32 perNe=(width+15)/16;
    U32 ocg=0;
    while (ocg<4 && (1u<<ocg)<perNe) ++ocg;
    return ocg;
}
// Per NE (slot): blocks of (first output relative to the slice, count). Full
// rounds of 16 blocks of 1<<ocg outputs, then the tail split as evenly as
// possible, the first NEs taking one extra.
ClassifierBlocks classifierBlocks(U32 width) {
    const U32 block=1u<<classifierOcg(width);
    const U32 rounds=width/(16*block), tail=width%(16*block);
    const U32 shortCount=tail/16, extra=tail%16;
    ClassifierBlocks out;
    for (U32 g=0;g<16;++g) {
        for (U32 r=0;r<rounds;++r) out[g].push_back({r*16*block+g*block,block});
        const U32 n=shortCount+(g<extra ? 1 : 0);
        if (n) out[g].push_back({rounds*16*block+g*shortCount+std::min(g,extra),n});
    }
    return out;
}
std::array<U32,16> classifierSlotBytes(U32 cin, U32 width, bool bias) {
    const auto blocks=classifierBlocks(width);
    std::array<U32,16> out{};
    for (U32 g=0;g<16;++g) {
        U32 n=0;
        for (const auto &b:blocks[g]) n+=b.second;
        out[g]=align64(2*(cin+(bias ? 1 : 0))*n);
    }
    return out;
}
bool classifierSliceFits(U32 cin, U32 width, bool bias) {
    if (!width || width>512) return false;
    for (U32 n:classifierSlotBytes(cin,width,bias)) if (!n || n>0x10000) return false;
    return true;
}
// The whole width when it fits; otherwise the widest repeating width that
// fits together with its remainder, trying multiples of 32, then 16, 8, 1.
std::vector<U32> classifierSlices(U32 cin, U32 cout, bool bias) {
    if (classifierSliceFits(cin,cout,bias)) return {cout};
    for (U32 step:{32u,16u,8u,1u})
        for (U32 width=512-512%step;width;width-=step) {
            const U32 full=cout/width, tail=cout%width;
            if (classifierSliceFits(cin,width,bias) && (!tail || classifierSliceFits(cin,tail,bias))) {
                std::vector<U32> out(full,width);
                if (tail) out.push_back(tail);
                return out;
            }
        }
    return {};
}
// One classifier slice: physical task j of total, D=width outputs starting at
// output channel first. Source: the pooled surface (slot 3 in a chain),
// depKind 2. Result: the output surface (slot 7) at 64*first. src1 waits on
// the PE (bit 22) after a pool.
Task classifierTask(U32 cin, U32 width, U32 first, bool bias, unsigned j, unsigned total,
                    U32 sourceSlot, U32 sourceOffset, U32 kernelBase, bool waitPe) {
    if (j+1>0xff) throw std::invalid_argument("classifier task ID exceeds the 8-bit kernel-DMA field");
    const bool last=j+1==total;
    const U32 id=U32(j)<<16;
    Task t;
    t.header=last ? std::array<U32,9>{j,0,0x04000000,0,kDispatchLimitFinal,0,0,0,0x00050009}
                  : std::array<U32,9>{j,0,0,0,kDispatchLimitMiddleH17,0,0,0,0x00050001};
    auto &r=t.registers;
    r[0x0004]=1; r[0x0008]=1; r[0x000c]=cin;
    r[0x0014]=1; r[0x0018]=1; r[0x001c]=width;
    r[0x0028]=0x5000a041; r[0x0034]=1; r[0x003c]=0x210000; r[0x0040]=classifierOcg(width);
    r[0x004c]=0x200000;
    r[0x4104]=0x142 | (waitPe ? 1u<<22 : 0u);
    r[0x4110]=0; r[0x4114]=16; r[0x4118]=16*cin; r[0x411c]=16*cin; r[0x4120]=16*cin;
    r[0x4148]=0x14a; r[0x414c]=16*cin;
    r[0x4900]=0x10000082; r[0x4904]=0x103c00 | (bias ? 0x10u : 0u); r[0x4910]=0x3c00;
    r[0x4d08]=0xce; r[0x4d18]=64; r[0x4d1c]=64; r[0x4d68]=0x1002031;
    r[0x5110]=64; r[0x5114]=64; r[0x5138]=0x1302031;
    r[0x5500]=(j+1)<<16 | (last ? 0x2c0 : 0x240);
    const auto sizes=classifierSlotBytes(cin,width,bias);
    U32 offset=0;
    for (U32 g=0;g<16;++g) {
        r[0x5520+4*g]=id | 0x21; r[0x5560+4*g]=offset; r[0x55a0+4*g]=sizes[g];
        offset+=sizes[g];
    }
    if (last) {
        r[0x5900]=0x12; r[0x5904]=0xa000a0; r[0x5908]=id | 0xe0;
        r[0x5918]=0; r[0x5928]=0x7f0000; r[0x592c]=0x20010701;
    }
    packPlainGreedy(t);
    r[0x5510]=kernelBase; r[0x5514]=0;
    r[0x4d10]=sourceOffset; r[0x4d14]=0; r[0x4d00]=0x20000021 | id;
    r[0x5108]=64*first; r[0x510c]=0; r[0x5100]=0x1000021 | id;
    t.kernelSlotFlags=taskBar(8); t.sourceSlotFlags=taskBar(sourceSlot); t.resultSlotFlags=taskBar(7);
    record(t,{0x5510,0x5514},t.kernelSlotFlags);
    record(t,{0x4d10,0x4d14},t.sourceSlotFlags); record(t,{0x4d00},taskBar(4));
    record(t,{0x5108,0x510c},t.resultSlotFlags); record(t,{0x5100},taskBar(4));
    if (t.bytes.size()/4>0x7ff) throw std::invalid_argument("task exceeds TaskSize");
    t.header[0]=U32(t.bytes.size()/4)<<16 | j;
    store(t.bytes,0,t.header[0]);
    return t;
}
// Kernel bytes of one slice: per NE, each block's bias halfwords (when
// enabled), then for each input channel the block's weights in output order;
// zero padding to 64 bytes after the NE's last block.
std::vector<std::uint8_t> packClassifierSlice(ConvShape s, U32 first, U32 width,
                                              const std::uint8_t *weights,
                                              const std::uint8_t *bias) {
    const U32 cin=s.input.channels;
    std::vector<std::uint8_t> out;
    const auto half=[&](const std::uint8_t *p) { out.push_back(p[0]); out.push_back(p[1]); };
    for (const auto &blocks:classifierBlocks(width)) {
        for (const auto &[relative,count]:blocks) {
            const U32 start=first+relative;
            if (bias) for (U32 o=start;o<start+count;++o) half(bias+2*std::size_t(o));
            for (U32 i=0;i<cin;++i)
                for (U32 o=start;o<start+count;++o) half(weights+2*(std::size_t(o)*cin+i));
        }
        out.resize((out.size()+63)&~std::size_t(63),0);
    }
    return out;
}
}
std::string classifierRefusal(Generation gen, ConvShape s) {
    if (gen!=Generation::H17) return "a sliced classifier is encoded for H17 only";
    if (s.kernel!=1 || s.kernelWidth!=1 || s.stride!=1 || s.groups!=1 ||
        s.input.height!=1 || s.input.width!=1 || s.output.height!=1 || s.output.width!=1)
        return "a sliced classifier is a dense 1x1 conv on a 1x1 surface";
    // The slicing, waits and L2 placement are traced for these sizes only
    // (vane 5d9e6f9 examples for a 7x7 pooled head). Cin 1280 is traced too,
    // but no measured prefix produces 1280 channels yet.
    if (s.input.channels!=1024 || (s.output.channels!=1000 && s.output.channels!=1024))
        return "a sliced classifier covers Cin 1024 and Cout 1000 or 1024";
    if (classifierSlices(s.input.channels,s.output.channels,s.bias).empty())
        return "no classifier slice fits a 64 KiB kernel slot";
    return {};
}
std::vector<std::uint32_t> classifierSliceWidths(Generation gen, ConvShape s) {
    if (auto why=classifierRefusal(gen,s); !why.empty()) throw std::invalid_argument(why);
    return classifierSlices(s.input.channels,s.output.channels,s.bias);
}
// The standalone form exists only so a linked compile can encode every layer
// before linking; the chain replaces it (slot 6 source, no PE wait). It is
// not a dispatchable program on its own.
h13::Program encodeClassifier(Generation gen, ConvShape s, const std::uint8_t *weights,
                              std::size_t size, const std::uint8_t *bias, std::size_t biasBytes,
                              Layer *layerOut) {
    const auto widths=classifierSliceWidths(gen,s);
    const U32 cin=s.input.channels, cout=s.output.channels;
    if (!weights || size!=std::size_t(cout)*cin*2 || s.bias!=(bias!=nullptr) ||
        (bias && biasBytes!=std::size_t(cout)*2))
        throw std::invalid_argument("a classifier needs Cout*Cin fp16 weights (and Cout bias halfwords)");
    h13::Program p;
    p.task=streamPrologue(gen);
    U32 first=0, kernelBase=0;
    for (std::size_t k=0;k<widths.size();++k) {
        Task t=classifierTask(cin,widths[k],first,s.bias,unsigned(k),unsigned(widths.size()),
                              6,0,kernelBase,false);
        p.task.resize((p.task.size()+15)&~std::size_t(15),0);
        p.kernelRelocations.push_back(p.task.size()+t.kernelRelocation);
        p.task.insert(p.task.end(),t.bytes.begin(),t.bytes.end());
        const auto bytes=packClassifierSlice(s,first,widths[k],weights,bias);
        U32 want=0; for (U32 n:classifierSlotBytes(cin,widths[k],s.bias)) want+=n;
        if (bytes.size()!=want) throw std::logic_error("classifier kernel bytes disagree with the slot table");
        p.constants.insert(p.constants.end(),bytes.begin(),bytes.end());
        kernelBase+=want; first+=widths[k];
    }
    p.firstTaskBytes=p.task.size(); p.taskCount=U32(widths.size());
    p.constantOffsetBytes=(p.task.size()+63)&~std::size_t(63);
    const auto tensor=[](U32 ch, U32 index) {
        const std::uint64_t bytes=(std::uint64_t(64)*ch+0x3fff)&~std::uint64_t(0x3fff);
        return h13::TensorLayout{index,{1,ch,1,1,64,64},bytes};
    };
    p.inputs={tensor(cin,5)}; p.output=tensor(cout,4);
    p.formulaBuilt=true;
    if (layerOut) { *layerOut=Layer{s,false}; layerOut->classifier=true; }
    return p;
}
void fuseRelu(h13::Program &p) {
    // Repack through the descriptor's register record; do not scan arbitrary
    // payload words for a MAC literal.
    std::size_t cursor=16+9*4;
    while (cursor<p.task.size()) {
        U32 h=0; for (unsigned b=0;b<4;++b) h|=U32(p.task[cursor+b])<<(8*b);
        cursor+=4;
        const U32 base=(h&0x7fff)*4;
        std::vector<U32> addresses{base};
        if (h&0x80000000) {
            for (unsigned bit=0;bit<16;++bit) if (h&(1u<<(15+bit))) addresses.push_back(base+4*(bit+1));
        } else for (unsigned i=1;i<=((h>>15)&0x3f);++i) addresses.push_back(base+4*i);
        for (U32 a:addresses) {
            if (a==0x4904) {
                // Set the MAC ReLU bit; keep the bias bit and the rest.
                U32 v=0; for (unsigned b=0;b<4;++b) v|=U32(p.task[cursor+b])<<(8*b);
                store(p.task,cursor,v|0x10000); return;
            }
            cursor+=4;
        }
    }
    throw std::logic_error("H16/H17 task has no NE MAC configuration");
}
h13::Program linkDramChain(Generation gen, const std::vector<Layer> &layers,
                           const std::vector<h13::Program> &programs,
                           std::vector<h13::LinkedLayer> *layout) {
    if (layers.size()!=programs.size() || layers.empty() || (layers.size()==1 && !layers.front().separateLut))
        throw std::invalid_argument("a DRAM chain needs one encoded program per layer and at least two tasks");
    // Intermediates ping-pong between two scratch regions, each sized for the
    // largest intermediate surface.
    std::uint64_t region=0;
    for (std::size_t i=0;i<programs.size();++i) if (i+1<programs.size() || layers[i].separateLut)
        region=std::max<std::uint64_t>(region,programs[i].output.allocationBytes);
    region=(region+0x3fff)&~std::uint64_t(0x3fff);
    if (region>0x80000000ull) throw std::invalid_argument("intermediate surface exceeds the scratch envelope");
    const auto d=describeDramChain(gen,layers,DramEdgeForm::DependencyOnly,U32(region));
    h13::Program out;
    out.task=d.stream;
    U32 firstTask=0, edge=0;
    for (std::size_t i=0;i<programs.size();++i) {
        // Each standalone section is packed back to back; the chain's kernel
        // bases include the table after a multi-pass kernel. Only that
        // extra task has its own edge; classifier and pool slices share one.
        out.constants.insert(out.constants.end(),programs[i].constants.begin(),programs[i].constants.end());
        const U32 tasks=layers[i].separateLut ? 2u : programs[i].taskCount;
        const auto src=(edge+1)%2*region;
        if (layers[i].separateLut) ++edge;
        if (layout) layout->push_back({firstTask,tasks,i!=0,src,i+1!=programs.size(),edge%2*region});
        ++edge;
        firstTask+=tasks;
    }
    if (out.constants.size()!=d.kernelBytes) throw std::logic_error("chain kernel bytes disagree with the descriptors");
    if (firstTask!=d.tasks.size()) throw std::logic_error("chain task count disagrees with the descriptors");
    out.firstTaskBytes=out.task.size(); out.taskCount=U32(d.tasks.size());
    out.constantOffsetBytes=(out.task.size()+63)&~std::size_t(63);
    out.kernelRelocations=d.kernelRelocations;
    out.scratchAllocationBytes=layers.size()==1 ? region : 2*region;
    out.inputs=programs.front().inputs; out.output=programs.back().output;
    out.formulaBuilt=true;
    return out;
}

h13::Program linkMobileNetL2(Generation gen, const std::vector<Layer> &layers,
                             const std::vector<h13::Program> &programs,
                             MobileNetL2Policy policy,
                             std::vector<h13::LinkedLayer> *layout) {
    return linkMobileNetL2(gen,layers,programs,
                           MobileNetL2Variant{policy,26,true,0x1c0000},layout);
}

h13::Program linkMobileNetL2(Generation gen, const std::vector<Layer> &layers,
                             const std::vector<h13::Program> &programs,
                             MobileNetL2Variant variant,
                             std::vector<h13::LinkedLayer> *layout) {
    requireMobileNet(layers);
    if (gen!=Generation::H16G || programs.size()!=layers.size())
        throw std::invalid_argument("the MobileNet linked-L2 policy needs one H16G layer program per prefix task");
    for (std::size_t i=0;i<programs.size();++i) {
        if (!programs[i].formulaBuilt || programs[i].taskCount!=1 ||
            programs[i].inputs.size()!=1)
            throw std::invalid_argument("every MobileNet linked-L2 layer must be one formula-built convolution task");
        if (i && (programs[i-1].output.nchw!=programs[i].inputs[0].nchw ||
                  programs[i-1].output.elementSize!=programs[i].inputs[0].elementSize))
            throw std::invalid_argument("a MobileNet linked-L2 layer input differs from its producer output");
    }
    const auto d=describeMobileNetL2(gen,layers,variant);
    h13::Program out;
    out.task=d.stream;
    if (layout) layout->clear();
    for (std::size_t i=0;i<programs.size();++i) {
        out.constants.insert(out.constants.end(),programs[i].constants.begin(),programs[i].constants.end());
        if (layout) {
            const auto edgeCode=[&](std::size_t edge) {
                if (!mobileResident(static_cast<unsigned>(edge),variant.residentPrefix)) return 0;
                return mobileSourceCfg(static_cast<unsigned>(edge))==0x104 ? 3 : 4;
            };
            const bool readsScratch=i && !mobileResident(U32(i-1),variant.residentPrefix);
            const bool writesScratch=i+1<programs.size() &&
                                     !mobileResident(U32(i),variant.residentPrefix);
            h13::LinkedLayer entry{U32(i),1,readsScratch,
                readsScratch ? mobileDramOffset(unsigned(i-1),variant) : 0u,
                writesScratch,
                writesScratch ? mobileDramOffset(unsigned(i),variant) : 0u};
            entry.inputEdge=i ? edgeCode(i-1) : 0;
            entry.outputEdge=i+1<programs.size() ? edgeCode(i) : 0;
            const bool linearFirst=variant.fieldSwap==
                MobileNetL2FieldSwap::SentinelFirstEdgeGeometry;
            if (entry.inputEdge)
                entry.l2Source=linearFirst && i==1
                    ? mobileLinearFirstBase() : mobileResultBase[i-1];
            if (entry.outputEdge) {
                entry.l2Result=linearFirst && i==0
                    ? mobileLinearFirstBase() : mobileResultBase[i];
                const U32 outHeight=(mobileNetV1[i].width+mobileNetV1[i].stride-1)/mobileNetV1[i].stride;
                entry.l2ResultBytes=std::uint64_t(outHeight)*
                    (linearFirst && i==0 ? mobileLinearFirstR() : mobileResultR[i]);
            }
            layout->push_back(entry);
        }
    }
    if (out.constants.size()!=d.kernelBytes)
        throw std::logic_error("MobileNet linked-L2 kernel bytes disagree with the descriptors");
    out.firstTaskBytes=out.task.size(); out.taskCount=U32(programs.size());
    out.constantOffsetBytes=(out.task.size()+63)&~std::size_t(63);
    out.kernelRelocations=d.kernelRelocations;
    unsigned dramEdges=0;
    bool onlyMeasuredEdge1=true;
    for (unsigned edge=0;edge+1<layers.size();++edge)
        if (!mobileResident(edge,variant.residentPrefix)) {
            ++dramEdges;
            onlyMeasuredEdge1 &= variant.measuredSpill && edge==1;
        }
    out.scratchAllocationBytes=!dramEdges ? 0
        : onlyMeasuredEdge1 ? 0xc4000 : 2*variant.scratchRegionBytes;
    out.inputs=programs.front().inputs; out.output=programs.back().output;
    out.formulaBuilt=true;
    return out;
}

namespace {
U32 attentionAlign64(U32 value) { return (value+63u)&~63u; }
constexpr U32 attentionBar(U32 slot) { return taskBar(slot); }

void packAttentionLayoutTask(Task &task) {
    task.bytes.clear();
    for (U32 value : task.header) word(task.bytes,value);
    record(task,{0x5500});
    record(task,{0x0004,0x0008,0x000c});
    std::vector<U32> common{0x0014,0x0018,0x001c,0x0030,0x0034,0x003c};
    if (task.registers.count(0x0040)) common.push_back(0x0040);
    common.push_back(0x004c);
    record(task,common);
    record(task,{0x4d08,0x4d18,0x4d1c});
    record(task,{0x4d68});
    record(task,{0x4104,0x4108});
    record(task,{0x4114,0x4118,0x411c,0x4120,0x4148,0x414c});
    record(task,{0x4904,0x4910});
    record(task,{0x5110,0x5114,0x5138});
    record(task,{0x5900,0x5904,0x5918,0x5928,0x592c});
    record(task,{0x4d10,0x4d14},attentionBar(6));
    record(task,{0x5108,0x510c},attentionBar(7));
    record(task,{0x4d00},0x22000000);
    record(task,{0x5100},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16;
    store(task.bytes,0,task.header[0]);
}

Task attentionLayoutTask(U32 tokens,U32 heads,U32 headDimension,
                         AttentionLayout operation) {
    const bool split=operation==AttentionLayout::Split;
    const bool splitTranspose=operation==AttentionLayout::SplitTranspose;
    const U32 width=heads*headDimension;
    const U32 widthBytes=2*width;
    const U32 headRowBytes=2*headDimension;
    const U32 totalBytes=tokens*widthBytes;
    const U32 sourceSkew=widthBytes>=1024 ? 0x50 : 0;
    Task task;
    task.header={0,0,0x04000068,0,0x68,0,0,0,0x00050009};
    auto &r=task.registers;
    r[0x0004]=headDimension;
    r[0x0008]=split ? tokens : heads;
    r[0x000c]=split ? heads : tokens;
    r[0x0014]=headDimension;
    r[0x0018]=split ? tokens : heads;
    r[0x001c]=split ? heads : tokens;
    r[0x0030]=splitTranspose ? 0x84000 : 0x14000;
    r[0x0034]=split ? 4 : heads;
    if (split) r[0x003c]=0x160000+(heads/2u)*0x10000;
    else r[0x003c]=splitTranspose ? 0x30211100 : 0x210000;
    if (split) {
        const U32 exponent=heads<=2 ? 6 : heads<=3 ? 6 : heads<=5 ? 5
                           : heads<=6 ? 4 : 3;
        r[0x0040]=1u<<exponent;
    } else if (!splitTranspose) r[0x0040]=0;
    r[0x004c]=0x100000;
    r[0x4104]=0x500172; r[0x4108]=0x500130;
    r[0x4114]=headRowBytes;
    if (split) {
        r[0x4118]=widthBytes+sourceSkew;
        r[0x411c]=widthBytes; r[0x4120]=widthBytes;
        r[0x414c]=4*r[0x4118];
    } else {
        r[0x4118]=tokens*headRowBytes;
        r[0x411c]=r[0x4118]; r[0x4120]=r[0x4118];
        r[0x414c]=totalBytes;
    }
    r[0x4148]=0x50017a;
    r[0x4904]=0x103c0c; r[0x4910]=0x3c00;
    r[0x4d00]=0x21; r[0x4d08]=0xce;
    r[0x4d10]=0; r[0x4d14]=0;
    r[0x4d18]=split ? widthBytes
                  : splitTranspose ? headRowBytes : tokens*headRowBytes;
    r[0x4d1c]=split ? headRowBytes
                  : splitTranspose ? widthBytes : headRowBytes;
    r[0x4d68]=0x1002031;
    r[0x5100]=0x01000031; r[0x5108]=0; r[0x510c]=0;
    if (splitTranspose) {
        r[0x5110]=attentionAlign64(2*tokens)*headDimension;
        r[0x5114]=attentionAlign64(2*tokens);
    } else if (split) {
        r[0x5110]=headRowBytes; r[0x5114]=tokens*headRowBytes;
    } else {
        r[0x5110]=headRowBytes; r[0x5114]=widthBytes;
    }
    r[0x5138]=0x1302031;
    r[0x5500]=headRowBytes;
    r[0x5900]=0x12; r[0x5904]=0x00a000a0;
    r[0x5918]=0; r[0x5928]=0x007f0000; r[0x592c]=0x20010701;
    packAttentionLayoutTask(task);
    return task;
}
}

std::string attentionLayoutRefusal(U32 tokens,U32 heads,U32 headDimension,
                                   AttentionLayout operation) {
    (void)operation;
    if (!tokens || !heads || !headDimension) return "attention layout dimensions must be nonzero";
    if (std::uint64_t(tokens)*heads*headDimension*2>std::numeric_limits<U32>::max())
        return "attention layout surface exceeds the 32-bit packet envelope";
    if (headDimension%16) return "attention layout head dimension must be a multiple of 16";
    if (tokens!=128 && tokens!=1500 && tokens!=64 && tokens!=256 && tokens!=512)
        return "attention layout sequence has neither measured nor held-out coverage";
    return {};
}

TransformerAttentionProgram encodeAttentionLayout(
    U32 tokens,U32 heads,U32 headDimension,AttentionLayout operation) {
    if (auto why=attentionLayoutRefusal(tokens,heads,headDimension,operation);
        !why.empty()) throw std::invalid_argument(why);
    Task task=attentionLayoutTask(tokens,heads,headDimension,operation);
    TransformerAttentionProgram out;
    out.program.task=streamPrologue(Generation::H16G);
    out.program.task.insert(out.program.task.end(),task.bytes.begin(),task.bytes.end());
    out.program.taskCount=1;
    out.program.firstTaskBytes=task.bytes.size();
    out.program.constantOffsetBytes=(out.program.task.size()+63)&~std::size_t(63);
    out.program.formulaBuilt=true;
    out.programRecordCount=3;
    const U32 baseFormat=heads*11u/2u;
    out.programFormatCode=baseFormat+
        (operation==AttentionLayout::SplitTranspose && heads>=8 ? 1u : 0u);
    out.revealed=tokens==1500 && headDimension==64 && (heads==6 || heads==8);
    return out;
}

namespace {
std::size_t appendAttentionTask(std::vector<std::uint8_t> &stream,Task &task) {
    stream.resize((stream.size()+15)&~std::size_t(15),0);
    const std::size_t start=stream.size();
    stream.insert(stream.end(),task.bytes.begin(),task.bytes.end());
    return start;
}

// A standalone PV stages probabilities through fp16 scratch before the matrix
// engine consumes them.  At S=1500 the normalized values are small enough
// that the unit-scale staging path loses useful accumulator precision.  A
// power-of-two scale is exact in fp16: stage P*128 and fold 1/128 into the PV
// output scale.  The captured fused path kept its softmax intermediate
// resident at unit scale, but the device showed the same PV precision
// signature.  Stage the resident probabilities into the second score plane
// at the same exact power-of-two scale before the fused PV tail.
constexpr U32 pvProbabilityStageScale=0x5800; // fp16 128
constexpr U32 pvResultScale=0x2000;           // fp16 1/128

void packQKLoad(Task &task) {
    task.bytes.clear(); for (U32 value:task.header) word(task.bytes,value);
    record(task,{0x0004,0x0008,0x000c});
    record(task,{0x0014,0x0018,0x001c,0x0024,0x0034,0x003c,0x0044,0x004c});
    record(task,{0x4d08,0x4d1c,0x4d24}); record(task,{0x4d68});
    record(task,{0x4104,0x4108});
    record(task,{0x4114,0x4118,0x411c,0x4120,0x4148,0x414c});
    record(task,{0x5114,0x511c,0x5138});
    record(task,{0x4d10,0x4d14},attentionBar(6));
    record(task,{0x5108,0x510c},attentionBar(3));
    record(task,{0x4d00},0x22000000); record(task,{0x5100},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16; store(task.bytes,0,task.header[0]);
}

void packQKCompute(Task &task,bool final,U32 resultFlags=attentionBar(8)) {
    task.bytes.clear(); for (U32 value:task.header) word(task.bytes,value);
    word(task.bytes,0); // extended H16 runtime/runtime matmul header
    record(task,{0x5500,0x5518,0x551c});
    std::vector<U32> tileTable;
    for (U32 address=0x5564;address<=0x55dc;address+=4) tileTable.push_back(address);
    record(task,tileTable);
    record(task,{0x0004,0x0008,0x000c});
    record(task,{0x0014,0x0018,0x001c,0x0024,0x0034,0x003c,0x004c});
    record(task,{0x4d08,0x4d1c,0x4d24}); record(task,{0x4d68});
    record(task,{0x4104,0x4114,0x4118,0x411c,0x4120});
    record(task,{0x4148,0x414c});
    record(task,{0x4900,0x4904,0x4910});
    record(task,{0x5114,0x511c,0x5138});
    if (final) record(task,{0x5900,0x5904,0x5908,0x5918,0x5928,0x592c});
    record(task,{0x5510,0x5514},attentionBar(3));
    record(task,{0x4d10,0x4d14},attentionBar(7));
    record(task,{0x5108,0x510c},resultFlags);
    record(task,{0x4d00},0x22000000); record(task,{0x5100},0x22000000);
    for (U32 lane=0;lane<16;++lane)
        record(task,{0x5520+4*lane},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16 | (task.header[0]&0xffff);
    store(task.bytes,0,task.header[0]);
}

Task qkLoadTask(U32 tokens,U32 heads,U32 headDimension) {
    Task task; task.header={0,0,0x68,0,kDispatchLimitFirst,0,0,0,1};
    auto &r=task.registers; const U32 rowBytes=2*headDimension;
    const U32 planeBytes=tokens*rowBytes;
    const U32 paddedRow=attentionAlign64(2*tokens);
    r[4]=headDimension;r[8]=1;r[12]=tokens;
    r[0x14]=headDimension;r[0x18]=1;r[0x1c]=tokens;
    r[0x24]=heads;r[0x34]=1;r[0x3c]=0x20;r[0x44]=6;r[0x4c]=0;
    r[0x4104]=0x500172;r[0x4108]=0x500130;r[0x4114]=rowBytes;
    r[0x4118]=planeBytes;r[0x411c]=planeBytes;r[0x4120]=planeBytes;
    r[0x4148]=0x50087a;r[0x414c]=planeBytes;
    r[0x4d00]=0x21;r[0x4d08]=0xce;r[0x4d10]=0;r[0x4d14]=0;
    r[0x4d1c]=rowBytes;r[0x4d24]=planeBytes;r[0x4d68]=0x1002031;
    r[0x5100]=0x10000f1;r[0x5108]=0;r[0x510c]=0;
    r[0x5114]=0x400;r[0x511c]=paddedRow*headDimension;
    r[0x5138]=0x8302031;packQKLoad(task);return task;
}

Task qkComputeTask(U32 tokens,U32 heads,U32 headDimension,U32 stage,bool final,
                   U32 outputScale=0x3c00) {
    Task task; task.header={stage,0,final?0x04000000u:0u,0,
        final?kDispatchLimitFinal:kDispatchLimitMiddleH16G,0,0,0,
        final?0x0005000bu:0x00050003u};
    auto &r=task.registers; const U32 headPairs=(heads+1)/2;
    const U32 paddedRow=attentionAlign64(2*tokens);
    const U32 halfPaddedPlane=paddedRow*headDimension/2;
    const U32 scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=1;r[12]=headDimension;
    r[0x14]=tokens;r[0x18]=1;r[0x1c]=tokens;
    r[0x24]=headPairs;r[0x34]=1;r[0x3c]=0x20200000;r[0x4c]=0x100000;
    r[0x4104]=final?0x142:0x100142;r[0x4114]=0x100;
    r[0x4118]=0x4000;r[0x411c]=0x4000;r[0x4120]=0x4000;
    r[0x4148]=0x14a;r[0x414c]=0x4000;
    r[0x4900]=0x10082;r[0x4904]=0x103c00;
    // The two compute tasks own the low and high head halves independently.
    // Applying the MIL score scale only to the terminal task left heads
    // floor(H/2)..H-1 exactly 64x too large for the Whisper 1/64 scale.
    r[0x4910]=outputScale;
    r[0x4d00]=(stage<<16)|0x21;r[0x4d08]=0xce;
    r[0x4d10]=final?0:heads*halfPaddedPlane;r[0x4d14]=0;
    r[0x4d1c]=paddedRow;r[0x4d24]=paddedRow*headDimension;
    r[0x4d68]=0x1002031;
    r[0x5100]=0x01000031|(stage<<16);r[0x5108]=final?0:heads*scorePlane/2;
    r[0x510c]=0;r[0x5114]=paddedRow;r[0x511c]=scorePlane;
    r[0x5138]=0x1302031;
    r[0x5500]=final?0x302c0:0x20240;r[0x5510]=final?0:heads*halfPaddedPlane;
    r[0x5514]=0;r[0x5518]=paddedRow*headDimension;r[0x551c]=0x4000;
    for (U32 lane=0;lane<15;++lane) r[0x5564+4*lane]=(lane+1)*0x400;
    for (U32 lane=0;lane<16;++lane) r[0x55a0+4*lane]=0x400;
    for (U32 lane=0;lane<16;++lane)
        r[0x5520+4*lane]=(stage<<16)|(final?0x41:0xc1);
    if (final) {
        r[0x5900]=0x12;r[0x5904]=0x00a000a0;r[0x5908]=0x200e0;
        r[0x5918]=0;r[0x5928]=0x007f0000;r[0x592c]=0x20010701;
    }
    packQKCompute(task,final);return task;
}

Task qkTransposeStageTask(U32 tokens,U32 heads,U32 headDimension) {
    const bool shortSchedule=heads==6;
    Task task;task.header={1,0,0,0,shortSchedule?0x28u:0x20u,0,0,
        shortSchedule?0x0003ffffu:0x00ffffffu,0x00050001};
    auto &r=task.registers;const U32 rowBytes=2*headDimension;
    const U32 planeBytes=tokens*rowBytes;
    const U32 paddedRow=attentionAlign64(2*tokens);
    const U32 paddedPlane=paddedRow*headDimension;
    r[4]=headDimension;r[8]=1;r[12]=tokens;r[0x14]=headDimension;
    r[0x18]=1;r[0x1c]=tokens;r[0x24]=heads;r[0x30]=0x84000;
    r[0x34]=1;r[0x3c]=0x30211100;r[0x4c]=0x100000;
    r[0x4104]=0x142;r[0x4110]=heads*paddedPlane;r[0x4114]=rowBytes;
    r[0x4118]=planeBytes;r[0x411c]=planeBytes;r[0x4120]=planeBytes;
    r[0x4148]=0x400140;r[0x4150]=paddedRow;r[0x415c]=paddedPlane;
    r[0x4904]=0x103c0c;r[0x4910]=0x3c00;
    r[0x4d00]=0x10021;r[0x4d08]=0xce;r[0x4d10]=0;r[0x4d14]=0;
    r[0x4d1c]=rowBytes;r[0x4d24]=planeBytes;r[0x4d68]=0x1002031;
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);
    record(task,{0x0004,0x0008,0x000c});
    record(task,{0x0014,0x0018,0x001c,0x0024,0x0030,0x0034,0x003c,0x004c});
    record(task,{0x4d08,0x4d1c,0x4d24});record(task,{0x4d68});
    record(task,{0x4104,0x4110,0x4114,0x4118,0x411c,0x4120});
    record(task,{0x4148,0x4150,0x415c});record(task,{0x4904,0x4910});
    record(task,{0x4d10,0x4d14},attentionBar(7));record(task,{0x4d00},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|1;store(task.bytes,0,task.header[0]);
    return task;
}

Task qkTransposeComputeTask(U32 tokens,U32 heads,U32 headDimension,
                            U32 stage,bool final) {
    const bool shortSchedule=heads==6;
    Task task;task.header={stage,0,final?0x04000000u:0u,0,
        shortSchedule?0x28u:(final?kDispatchLimitFinal:kDispatchLimitMiddleH16G),0,0,
        final?0u:(shortSchedule?0x0003ffffu:0x00ffffffu),
        final?0x0005000bu:0x00050003u};
    auto &r=task.registers;const U32 pairs=(heads+1)/2;
    const U32 paddedRow=attentionAlign64(2*tokens);
    const U32 paddedPlane=paddedRow*headDimension;
    const U32 scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=1;r[12]=headDimension;r[0x14]=tokens;
    r[0x18]=1;r[0x1c]=tokens;r[0x24]=pairs;r[0x34]=1;
    r[0x3c]=0x20200000;r[0x4c]=0x100000;
    if (!final) {r[0x4104]=0x120;r[0x4110]=heads*paddedPlane/2;}
    r[0x4114]=paddedRow;r[0x4120]=paddedPlane;
    r[0x4148]=0x14a;r[0x414c]=heads*paddedPlane;
    r[0x4900]=0x10082;r[0x4904]=0x103c00;r[0x4910]=0x3c00;
    r[0x5100]=0x01000031|(stage<<16);
    r[0x5108]=final?0:heads*scorePlane/2;r[0x510c]=0;
    r[0x5114]=paddedRow;r[0x511c]=scorePlane;r[0x5138]=0x1302031;
    r[0x5500]=final?0x402c0:0x30240;r[0x5510]=final?0:heads*paddedPlane/2;
    r[0x5514]=0;r[0x5518]=paddedPlane;r[0x551c]=0x4000;
    for(U32 lane=0;lane<15;++lane)r[0x5564+4*lane]=(lane+1)*0x400;
    for(U32 lane=0;lane<16;++lane)r[0x55a0+4*lane]=0x400;
    for(U32 lane=0;lane<16;++lane)
        r[0x5520+4*lane]=(stage<<16)|(final?0x41:0xc1);
    if(final){r[0x5900]=0x12;r[0x5904]=0x00a000a0;r[0x5908]=0x300e0;
        r[0x5918]=0;r[0x5928]=0x007f0000;r[0x592c]=0x20010701;}
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);word(task.bytes,0);
    record(task,{0x5500,0x5518,0x551c});
    std::vector<U32> table;for(U32 a=0x5564;a<=0x55dc;a+=4)table.push_back(a);record(task,table);
    record(task,{0x0004,0x0008,0x000c});
    record(task,{0x0014,0x0018,0x001c,0x0024,0x0034,0x003c,0x004c});
    if(!final)record(task,{0x4104,0x4110,0x4114,0x4120});
    else record(task,{0x4114,0x4120,0x4148,0x414c});
    if(!final)record(task,{0x4148,0x414c});
    record(task,{0x4900,0x4904,0x4910});record(task,{0x5114,0x511c,0x5138});
    if(final)record(task,{0x5900,0x5904,0x5908,0x5918,0x5928,0x592c});
    record(task,{0x5510,0x5514},attentionBar(3));
    record(task,{0x5108,0x510c},attentionBar(8));record(task,{0x5100},0x22000000);
    for(U32 lane=0;lane<16;++lane)record(task,{0x5520+4*lane},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|stage;store(task.bytes,0,task.header[0]);
    return task;
}

Task pvLoadTask(U32 tokens,U32 heads,bool fused=false) {
    const U32 taskIndex=fused?11:0;
    Task task;task.header={taskIndex,0,fused?0u:0x68u,0,
        fused?(heads==6?0x28u:kDispatchLimitMiddleH16G):0x68u,
        0,0,0,0x00050001};
    auto &r=task.registers;const U32 paddedRow=attentionAlign64(2*tokens);
    const U32 scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=1;r[12]=tokens;r[0x14]=tokens;r[0x18]=1;r[0x1c]=tokens;
    r[0x24]=heads;r[0x30]=0x14000;r[0x34]=1;r[0x3c]=0x200000;
    r[0x40]=0;r[0x4c]=0x100000;
    r[0x4104]=0x500172;r[0x4108]=0x500130;r[0x4114]=0x100;
    r[0x4118]=tokens*0x100;r[0x411c]=tokens*0x100;r[0x4120]=tokens*0x100;
    r[0x4148]=0x50087a;r[0x414c]=tokens*0x100;
    r[0x4904]=0x103c0c;r[0x4910]=pvProbabilityStageScale;
    r[0x4d00]=(taskIndex<<16)|0x21;r[0x4d08]=0xce;
    r[0x4d10]=0;r[0x4d14]=0;
    r[0x4d1c]=paddedRow;r[0x4d24]=scorePlane;r[0x4d68]=0x1002031;
    r[0x5100]=0x10000f1|(taskIndex<<16);
    r[0x5108]=fused?heads*scorePlane:0;r[0x510c]=0;
    r[0x5114]=tokens*16;r[0x511c]=scorePlane;r[0x5138]=0x8302031;
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);
    record(task,{0x0004,0x0008,0x000c});
    record(task,{0x0014,0x0018,0x001c,0x0024,0x0030,0x0034,0x003c,0x0040,0x004c});
    record(task,{0x4d08,0x4d1c,0x4d24});record(task,{0x4d68});
    record(task,{0x4104,0x4108});
    record(task,{0x4114,0x4118,0x411c,0x4120,0x4148,0x414c});
    record(task,{0x4904,0x4910});record(task,{0x5114,0x511c,0x5138});
    record(task,{0x4d10,0x4d14},attentionBar(fused?3:6));
    record(task,{0x5108,0x510c},attentionBar(3));
    record(task,{0x4d00},0x22000000);record(task,{0x5100},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|taskIndex;
    store(task.bytes,0,task.header[0]);return task;
}

Task pvHeadTask(U32 tokens,U32 heads,U32 headDimension,U32 stage,
                bool fused=false) {
    const bool final=stage==heads;const U32 rowBytes=2*headDimension;
    const U32 taskIndex=fused?11+stage:stage;
    const U32 planeBytes=tokens*rowBytes;const U32 paddedRow=attentionAlign64(2*tokens);
    const U32 scorePlane=tokens*paddedRow;const U32 remaining=heads-stage;
    Task task;task.header={taskIndex,0,final?0x04000000u:0u,0,
        heads==6?0x28u:(final?kDispatchLimitFinal:kDispatchLimitMiddleH16G),0,0,0,
        final?0x0005000bu:0x00050003u};auto &r=task.registers;
    r[4]=headDimension;r[8]=1;r[12]=tokens;r[0x14]=headDimension;
    r[0x18]=1;r[0x1c]=tokens;r[0x34]=1;r[0x3c]=0x20200004;r[0x4c]=0x100000;
    r[0x4104]=0x142|(fused&&stage==1?0x100000:0);r[0x4114]=rowBytes;r[0x4118]=planeBytes;
    r[0x411c]=planeBytes;r[0x4120]=planeBytes;
    r[0x4148]=0x14a|(fused&&stage==1&&heads==8?0x100000:0);r[0x414c]=planeBytes;
    r[0x4900]=0x10082;r[0x4904]=0x103c00;
    r[0x4910]=pvResultScale;
    r[0x4d00]=(taskIndex<<16)|0x21;r[0x4d08]=0xce;r[0x4d10]=remaining*planeBytes;
    r[0x4d14]=0;r[0x4d1c]=rowBytes;r[0x4d68]=0x1002031;
    r[0x5100]=0x01000031|(taskIndex<<16);r[0x5108]=remaining*planeBytes;
    r[0x510c]=0;r[0x5114]=rowBytes;r[0x5138]=0x1302031;
    r[0x5500]=((taskIndex+1)<<16)|(final?0x2c0:0x240);
    r[0x5510]=(fused?heads*scorePlane:0)+remaining*scorePlane;
    r[0x5514]=0;r[0x551c]=2*planeBytes;
    const U32 tileBytes=tokens*16;
    for(U32 lane=0;lane<15;++lane)r[0x5564+4*lane]=(lane+1)*tileBytes;
    for(U32 lane=0;lane<16;++lane)r[0x55a0+4*lane]=tileBytes;
    for(U32 lane=0;lane<16;++lane)r[0x5520+4*lane]=(taskIndex<<16)|(final?0x41:0xc1);
    if(final){r[0x5900]=0x12;r[0x5904]=0x00a000a0;r[0x5908]=(taskIndex<<16)|0xe0;
        r[0x5918]=0;r[0x5928]=0x007f0000;r[0x592c]=0x20010701;}
    task.bytes.clear();for(U32 value:task.header)word(task.bytes,value);word(task.bytes,fused?0x0a:0);
    record(task,{0x5500,0x551c});std::vector<U32> table;
    for(U32 a=0x5564;a<=0x55dc;a+=4)table.push_back(a);record(task,table);
    record(task,{0x0004,0x0008,0x000c});
    record(task,{0x0014,0x0018,0x001c,0x0034,0x003c,0x004c});
    record(task,{0x4d08,0x4d1c});record(task,{0x4d68});
    record(task,{0x4104,0x4114,0x4118,0x411c,0x4120});record(task,{0x4148,0x414c});
    record(task,{0x4900,0x4904,0x4910});record(task,{0x5114,0x5138});
    if(final)record(task,{0x5900,0x5904,0x5908,0x5918,0x5928,0x592c});
    record(task,{0x5510,0x5514},attentionBar(3));
    record(task,{0x4d10,0x4d14},attentionBar(fused ? 8 : 7));
    record(task,{0x5108,0x510c},attentionBar(fused ? 9 : 8));
    record(task,{0x4d00},0x22000000);
    record(task,{0x5100},0x22000000);for(U32 lane=0;lane<16;++lane)
        record(task,{0x5520+4*lane},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|taskIndex;store(task.bytes,0,task.header[0]);return task;
}

Task fusedQKLoadTask(U32 tokens,U32 heads,U32 headDimension) {
    Task task=qkLoadTask(tokens,heads,headDimension);auto &r=task.registers;
    const U32 scorePlane=tokens*attentionAlign64(2*tokens);
    task.header[4]=heads==6?0x68:kDispatchLimitFirst;r[0x4508]=0x3e000000;
    r[0x5108]=heads*scorePlane;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x24,0x34,0x3c,0x44,0x4c});
    record(task,{0x4d08,0x4d1c,0x4d24});record(task,{0x4d68});
    record(task,{0x4104,0x4108});record(task,{0x4114,0x4118,0x411c,0x4120,0x4148,0x414c});
    record(task,{0x4508});record(task,{0x5114,0x511c,0x5138});
    record(task,{0x4d10,0x4d14},attentionBar(6));record(task,{0x5108,0x510c},attentionBar(3));
    record(task,{0x4d00},0x22000000);record(task,{0x5100},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16;store(task.bytes,0,task.header[0]);return task;
}

Task fusedQKComputeTask(U32 tokens,U32 heads,U32 headDimension,U32 stage) {
    Task task=qkComputeTask(tokens,heads,headDimension,stage,false);auto &r=task.registers;
    const U32 paddedRow=attentionAlign64(2*tokens),scorePlane=tokens*paddedRow;
    const U32 halfPaddedPlane=paddedRow*headDimension/2;
    task.header[4]=heads==6?0x28:kDispatchLimitMiddleH16G;
    r[0x4148]=0x44a;r[0x5100]=0x010000f1|(stage<<16);
    r[0x5114]=4*paddedRow;r[0x5138]=0x04302031;
    r[0x5500]=((stage+1)<<16)|0x240;
    r[0x5510]=heads*(scorePlane+(stage==1?halfPaddedPlane:0));
    if(stage==2){r[0x4104]=0x142;r[0x4d10]=0;r[0x5108]=0;
        for(U32 lane=0;lane<16;++lane)r[0x5520+4*lane]=(stage<<16)|0x41;}
    packQKCompute(task,false,attentionBar(3));return task;
}

Task fusedSoftmaxTileTask(U32 tokens,U32 heads,U32 index) {
    Task task;task.header={index,0,0,0,heads==6?0x28u:kDispatchLimitMiddleH16G,0,0,7,1};
    auto &r=task.registers;const U32 channels=index==3?348:384;
    const U32 paddedRow=attentionAlign64(2*tokens),scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=1;r[12]=channels;r[0x14]=tokens;r[0x18]=1;r[0x1c]=channels;
    r[0x24]=heads;r[0x34]=1;r[0x3c]=0x50;r[0x44]=9;r[0x4c]=0;
    r[0x4100]=4;r[0x4104]=index==3?0x400442:0x442;r[0x4110]=heads*tokens*16;
    r[0x4114]=1024;r[0x4118]=index==3?0x57000:0x60000;
    r[0x411c]=r[0x4118];r[0x4120]=r[0x4118];
    if(index==3)r[0x4148]=0x120;
    if(index<=5)r[0x414c]=index==3?0x4800:index==4?0x3000:0x1800;
    r[0x4150]=16;r[0x415c]=tokens*16;r[0x4500]=2;
    const U32 begins[]={0,0,0,0x100300c1,0x11040021,0x12050021,0x130600e1};
    const U32 offsets[]={0,0,0,0x34e000,0x234000,0x11a000,0};
    r[0x4d00]=begins[index];r[0x4d08]=index==6?0xee:0xce;
    r[0x4d10]=offsets[index];r[0x4d14]=0;r[0x4d1c]=4*paddedRow;
    r[0x4d24]=scorePlane;r[0x4d68]=0x4002031;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);record(task,{4,8,12});
    record(task,{0x14,0x18,0x1c,0x24,0x34,0x3c,0x44,0x4c});
    record(task,{0x4d08,0x4d1c,0x4d24});record(task,{0x4d68});
    record(task,{0x4100,0x4104,0x4110,0x4114,0x4118,0x411c,0x4120});
    std::vector<U32> l2;
    if(r.count(0x4148))l2.push_back(0x4148);if(r.count(0x414c))l2.push_back(0x414c);
    l2.push_back(0x4150);l2.push_back(0x415c);record(task,l2);record(task,{0x4500});
    record(task,{0x4d10,0x4d14},attentionBar(3));record(task,{0x4d00},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|index;store(task.bytes,0,task.header[0]);return task;
}

Task fusedSoftmaxMaxTask(U32 tokens,U32 heads) {
    Task task;task.header={7,0,0,0,heads==6?0x28u:kDispatchLimitMiddleH16G,0,0,0,0};auto &r=task.registers;
    const U32 paddedRow=attentionAlign64(2*tokens),scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=heads;r[12]=tokens;r[0x14]=tokens;r[0x18]=heads;r[0x1c]=tokens;
    r[0x34]=heads;r[0x3c]=0x30;r[0x44]=0x34;r[0x48]=16;r[0x4c]=0;
    r[0x4104]=0x442;r[0x4108]=0x400100;r[0x4110]=heads*tokens*48;
    r[0x4114]=32;r[0x4118]=tokens*32;r[0x411c]=tokens*32;r[0x4120]=tokens*32;
    r[0x4128]=16;r[0x412c]=tokens*16;r[0x4148]=0x103;r[0x414c]=heads*tokens*16;
    r[0x4150]=32;r[0x4154]=tokens*32;r[0x4158]=tokens*32;r[0x415c]=tokens*32;
    r[0x4500]=0xc0000;r[0x4508]=0x3fb8a000;r[0x4d00]=0x14070041;
    r[0x4d08]=0x4e;r[0x4d10]=0;r[0x4d14]=0;r[0x4d18]=scorePlane;
    r[0x4d1c]=4*paddedRow;r[0x4d68]=0x4002031;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);record(task,{4,8,12});
    record(task,{0x14,0x18,0x1c,0x34,0x3c,0x44,0x48,0x4c});
    record(task,{0x4d08,0x4d18,0x4d1c});record(task,{0x4d68});
    record(task,{0x4104,0x4108,0x4110,0x4114,0x4118,0x411c,0x4120,0x4128,0x412c});
    record(task,{0x4148,0x414c,0x4150,0x4154,0x4158,0x415c});record(task,{0x4500,0x4508});
    record(task,{0x4d10,0x4d14},attentionBar(3));record(task,{0x4d00},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|7;store(task.bytes,0,task.header[0]);return task;
}

Task fusedSoftmaxExpTask(U32 tokens,U32 heads) {
    Task task;task.header={8,0,0,0,heads==6?0x28u:kDispatchLimitMiddleH16G,0,0,
        (1u<<(heads+1))-1,0x00050001};auto &r=task.registers;
    const U32 paddedRow=attentionAlign64(2*tokens),scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=heads;r[12]=tokens;r[0x14]=tokens;r[0x18]=heads;r[0x1c]=tokens;
    r[0x30]=0x14000;r[0x34]=heads;r[0x3c]=0x233300;r[0x40]=0;r[0x4c]=0x100000;
    r[0x4104]=0x103;r[0x4110]=heads*tokens*16;r[0x4114]=32;
    r[0x4118]=tokens*32;r[0x411c]=tokens*32;r[0x4120]=tokens*32;
    r[0x4148]=0x142;r[0x414c]=heads*tokens*80;r[0x4150]=64;
    r[0x4154]=tokens*64+16;r[0x4158]=tokens*64;r[0x415c]=tokens*64;
    r[0x4900]=0x10082;r[0x4904]=0x123c0c;r[0x4910]=0x3c00;
    r[0x5100]=0x800f1;r[0x5104]=0x2c000033;r[0x5108]=heads*scorePlane;
    r[0x510c]=0;r[0x5110]=paddedRow;r[0x5114]=heads*paddedRow;r[0x5138]=0x1302031;
    r[0x5500]=0x90240;for(U32 lane=0;lane<16;++lane)r[0x5520+4*lane]=0x80020;
    r[0x5610]=0x80021;r[0x5614]=128;r[0x5618]=0;r[0x561c]=0;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);
    std::vector<U32> first{0x5500};for(U32 a=0x5520;a<=0x5540;a+=4)first.push_back(a);record(task,first);
    std::vector<U32> second;for(U32 a=0x5544;a<=0x555c;a+=4)second.push_back(a);record(task,second);
    record(task,{0x5610,0x5614});record(task,{4,8,12});
    record(task,{0x14,0x18,0x1c,0x30,0x34,0x3c,0x40,0x4c});
    record(task,{0x4104,0x4110,0x4114,0x4118,0x411c,0x4120});
    record(task,{0x4148,0x414c,0x4150,0x4154,0x4158,0x415c});
    record(task,{0x4900,0x4904,0x4910});record(task,{0x5104,0x5110,0x5114,0x5138});
    task.kernelRelocation=task.bytes.size()+4;record(task,{0x5618,0x561c},attentionBar(10));
    record(task,{0x5108,0x510c},attentionBar(3));record(task,{0x5100},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|8;store(task.bytes,0,task.header[0]);return task;
}

Task fusedSoftmaxSumTask(U32 tokens,U32 heads) {
    Task task;task.header={9,0,0,0,heads==6?0x28u:kDispatchLimitMiddleH16G,0,0,7,1};auto &r=task.registers;
    const U32 paddedRow=attentionAlign64(2*tokens),scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=1;r[12]=heads;r[0x14]=tokens;r[0x18]=1;r[0x1c]=heads;
    r[0x24]=tokens;r[0x34]=1;r[0x3c]=0x50;r[0x44]=9;r[0x4c]=0;
    r[0x4104]=0x152;r[0x4110]=heads*tokens*16;r[0x4114]=1024;
    r[0x4118]=heads*1024;r[0x411c]=heads*1024;r[0x4120]=heads*1024;
    r[0x4150]=16;r[0x415c]=heads*16;r[0x4500]=0x1000;
    r[0x4d00]=0x10090021;r[0x4d08]=0xce;r[0x4d10]=heads*scorePlane;
    r[0x4d14]=0;r[0x4d1c]=paddedRow;r[0x4d24]=heads*paddedRow;r[0x4d68]=0x1002031;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);record(task,{4,8,12});
    record(task,{0x14,0x18,0x1c,0x24,0x34,0x3c,0x44,0x4c});
    record(task,{0x4d08,0x4d1c,0x4d24});record(task,{0x4d68});
    record(task,{0x4104,0x4110,0x4114,0x4118,0x411c,0x4120});
    record(task,{0x4150,0x415c});record(task,{0x4500});
    record(task,{0x4d10,0x4d14},attentionBar(3));record(task,{0x4d00},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|9;store(task.bytes,0,task.header[0]);return task;
}

Task fusedSoftmaxNormalizeTask(U32 tokens,U32 heads) {
    Task task;task.header={10,0,0,0,heads==6?0x28u:kDispatchLimitMiddleH16G,0,0,7,1};auto &r=task.registers;
    const U32 paddedRow=attentionAlign64(2*tokens),scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=1;r[12]=tokens;r[0x14]=tokens;r[0x18]=1;r[0x1c]=tokens;
    r[0x24]=heads;r[0x34]=1;r[0x3c]=0x30;r[0x44]=9;r[0x48]=1;r[0x4c]=0;
    r[0x4104]=0x400100;r[0x4108]=0x162;r[0x4114]=heads*16;r[0x4120]=16;
    r[0x4124]=heads*tokens*16;r[0x4128]=1024;r[0x412c]=tokens*1024;
    r[0x4130]=tokens*1024;r[0x4134]=tokens*1024;r[0x4148]=0x84a;
    r[0x414c]=tokens*1024+heads*tokens*16;r[0x4500]=0x80004;
    r[0x4d04]=0x110a0041;r[0x4d0c]=0x4e;r[0x4d28]=heads*scorePlane;
    r[0x4d2c]=0;r[0x4d34]=heads*paddedRow;r[0x4d3c]=paddedRow;r[0x4d6c]=0x1002031;
    r[0x5100]=0x010a00f1;r[0x5104]=0x11000033;r[0x5108]=0;r[0x510c]=0;
    r[0x5114]=tokens*16;r[0x511c]=scorePlane;r[0x5138]=0x8302031;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);record(task,{4,8,12});
    record(task,{0x14,0x18,0x1c,0x24,0x34,0x3c,0x44,0x48,0x4c});
    record(task,{0x4d0c,0x4d34,0x4d3c});record(task,{0x4d6c});
    record(task,{0x4104,0x4108});
    record(task,{0x4114,0x4120,0x4124,0x4128,0x412c,0x4130,0x4134,0x4148,0x414c});
    record(task,{0x4500});record(task,{0x5104,0x5114,0x511c,0x5138});
    record(task,{0x4d28,0x4d2c},attentionBar(3));record(task,{0x5108,0x510c},attentionBar(3));
    record(task,{0x4d04},0x22000000);record(task,{0x5100},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|10;store(task.bytes,0,task.header[0]);return task;
}

Task softmaxSetupTask(U32 tokens,U32 heads) {
    // The five-task standalone program keeps the captured serialized schedule
    // for every head count.  The 0x68/0x28 form belongs to softmax inside the
    // much larger fused/full-model schedule; using it here wedges EXECUTE.
    Task task;task.header={0,0,0x68,0,kDispatchLimitFirst,0,0,7,1};auto &r=task.registers;
    const U32 paddedRow=attentionAlign64(2*tokens),scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=1;r[12]=heads;r[0x14]=tokens;r[0x18]=1;r[0x1c]=heads;
    r[0x24]=tokens;r[0x34]=1;r[0x3c]=0x50;r[0x44]=heads+1;r[0x4c]=0;
    r[0x4100]=4;r[0x4104]=0x500172;r[0x4108]=0x500130;
    r[0x4110]=heads*tokens*16;r[0x4114]=heads*128;
    r[0x4118]=heads*1024;r[0x411c]=heads*1024;r[0x4120]=heads*1024;
    r[0x4148]=0x500130;r[0x4150]=2*heads;r[0x415c]=16*heads;r[0x4500]=2;
    r[0x4d00]=0x21;r[0x4d08]=0xce;r[0x4d10]=0;r[0x4d14]=0;
    r[0x4d1c]=scorePlane;r[0x4d24]=paddedRow;r[0x4d68]=0x1002031;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x24,0x34,0x3c,0x44,0x4c});
    record(task,{0x4d08,0x4d1c,0x4d24});record(task,{0x4d68});
    record(task,{0x4100,0x4104,0x4108,0x4110,0x4114,0x4118,0x411c,0x4120});
    record(task,{0x4148,0x4150,0x415c});record(task,{0x4500});
    record(task,{0x4d10,0x4d14},attentionBar(6));record(task,{0x4d00},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16;store(task.bytes,0,task.header[0]);return task;
}

Task softmaxMaxTask(U32 tokens,U32 heads) {
    Task task;task.header={1,0,0,0,kDispatchLimitMiddleH16G,0,0,0,0};auto &r=task.registers;
    const U32 paddedRow=attentionAlign64(2*tokens),scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=tokens;r[12]=heads;r[0x14]=tokens;r[0x18]=tokens;r[0x1c]=heads;
    r[0x34]=tokens;r[0x3c]=0x30;r[0x44]=0x44;r[0x48]=2*heads;r[0x4c]=0;
    r[0x4104]=0x142;r[0x4108]=0x400100;r[0x4110]=heads*tokens*50;
    r[0x4114]=8*heads;r[0x4118]=66*heads;r[0x411c]=64*heads;r[0x4120]=64*heads;
    r[0x4128]=2*heads;r[0x412c]=16*heads;r[0x4148]=0x103;
    r[0x414c]=heads*tokens*16;r[0x4150]=4*heads;r[0x4154]=34*heads;
    r[0x4158]=32*heads;r[0x415c]=32*heads;r[0x4500]=heads*0x18000;
    r[0x4508]=0x3fb8a000;r[0x4d00]=0x100c1;r[0x4d08]=0xce;
    r[0x4d10]=0;r[0x4d14]=0;r[0x4d18]=paddedRow;r[0x4d1c]=scorePlane;
    r[0x4d68]=0x1002031;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x34,0x3c,0x44,0x48,0x4c});
    record(task,{0x4d08,0x4d18,0x4d1c});record(task,{0x4d68});
    record(task,{0x4104,0x4108,0x4110,0x4114,0x4118,0x411c,0x4120,0x4128,0x412c});
    record(task,{0x4148,0x414c,0x4150,0x4154,0x4158,0x415c});
    record(task,{0x4500,0x4508});record(task,{0x4d10,0x4d14},attentionBar(6));
    record(task,{0x4d00},0x22000000);task.header[0]=U32(task.bytes.size()/4)<<16|1;
    store(task.bytes,0,task.header[0]);return task;
}

Task softmaxExpTask(U32 tokens,U32 heads) {
    // The captured H=8 dependency mask is 0x3ff: two fixed predecessors plus
    // one completion per head.  Keeping that literal for H=6 waits for two
    // completions which can never be produced and wedges EXECUTE.
    const U32 dependencyMask=(U32(1)<<(heads+2))-1;
    Task task;task.header={2,0,0,0,kDispatchLimitMiddleH16G,0,0,
        dependencyMask,0x00050001};auto &r=task.registers;
    r[4]=tokens;r[8]=tokens;r[12]=heads;r[0x14]=tokens;r[0x18]=tokens;r[0x1c]=heads;
    r[0x30]=0x14000;r[0x34]=tokens;r[0x3c]=0x1c4400;r[0x40]=heads;r[0x4c]=0x100000;
    r[0x4104]=0x103;r[0x4110]=heads*tokens*16;r[0x4114]=4*heads;
    r[0x4118]=34*heads;r[0x411c]=32*heads;r[0x4120]=32*heads;
    r[0x4148]=0x84a;r[0x414c]=heads*174000;
    r[0x4900]=0x10082;r[0x4904]=0x123c0c;r[0x4910]=0x3c00;
    r[0x5100]=0x010200f1;r[0x5108]=0;r[0x510c]=0;
    r[0x5110]=tokens*16;r[0x5138]=0x8302031;
    r[0x5500]=0x30240;for(U32 lane=0;lane<16;++lane)r[0x5520+4*lane]=0x20020;
    r[0x5610]=0x20021;r[0x5614]=128;r[0x5618]=0;r[0x561c]=0;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);
    std::vector<U32> first{0x5500};for(U32 a=0x5520;a<=0x5540;a+=4)first.push_back(a);record(task,first);
    std::vector<U32> second;for(U32 a=0x5544;a<=0x555c;a+=4)second.push_back(a);record(task,second);
    record(task,{0x5610,0x5614});record(task,{4,8,12});
    record(task,{0x14,0x18,0x1c,0x30,0x34,0x3c,0x40,0x4c});
    record(task,{0x4104,0x4110,0x4114,0x4118,0x411c,0x4120});record(task,{0x4148,0x414c});
    record(task,{0x4900,0x4904,0x4910});record(task,{0x5110,0x5138});
    task.kernelRelocation=task.bytes.size()+4;record(task,{0x5618,0x561c},attentionBar(8));
    record(task,{0x5108,0x510c},attentionBar(3));record(task,{0x5100},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|2;store(task.bytes,0,task.header[0]);return task;
}

Task softmaxSumTask(U32 tokens,U32 heads) {
    Task task;task.header={3,0,0,0,kDispatchLimitMiddleH16G,0,0,7,1};auto &r=task.registers;
    r[4]=tokens;r[8]=1;r[12]=heads;r[0x14]=tokens;r[0x18]=1;r[0x1c]=heads;
    r[0x24]=tokens;r[0x34]=1;r[0x3c]=0x50;r[0x44]=heads+1;r[0x4c]=0;
    r[0x4104]=0x852;r[0x4110]=heads*tokens*16;r[0x4114]=heads*128;
    r[0x4118]=heads*1024;r[0x411c]=heads*1024;r[0x4120]=heads*1024;
    r[0x4150]=2*heads;r[0x415c]=16*heads;r[0x4500]=0x1000;
    r[0x4d00]=0x10030021;r[0x4d08]=0xce;r[0x4d10]=0;r[0x4d14]=0;
    r[0x4d24]=tokens*16;r[0x4d68]=0x8002031;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x24,0x34,0x3c,0x44,0x4c});
    record(task,{0x4d08,0x4d24});record(task,{0x4d68});
    record(task,{0x4104,0x4110,0x4114,0x4118,0x411c,0x4120});
    record(task,{0x4150,0x415c});record(task,{0x4500});
    record(task,{0x4d10,0x4d14},attentionBar(3));record(task,{0x4d00},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|3;store(task.bytes,0,task.header[0]);return task;
}

Task softmaxNormalizeTask(U32 tokens,U32 heads) {
    Task task;task.header={4,0,0x04000000,0,kDispatchLimitFinal,0,0,0,9};auto &r=task.registers;
    const U32 paddedRow=attentionAlign64(2*tokens),scorePlane=tokens*paddedRow;
    r[4]=tokens;r[8]=tokens;r[12]=heads;r[0x14]=tokens;r[0x18]=tokens;r[0x1c]=heads;
    r[0x34]=4*heads;r[0x3c]=0x30;r[0x44]=heads+1;r[0x48]=1;r[0x4c]=0;
    r[0x4104]=0x400100;r[0x4108]=0x842;r[0x4114]=2*heads;r[0x4118]=16*heads;
    r[0x4124]=heads*tokens*16;r[0x4128]=heads*128;r[0x412c]=heads*1024;
    r[0x4130]=heads*1024;r[0x4134]=heads*1024;r[0x4148]=0x14a;
    r[0x414c]=heads*56768;r[0x4500]=0x80004;
    r[0x4d04]=0x21040041;r[0x4d0c]=0x4e;r[0x4d28]=0;r[0x4d2c]=0;
    r[0x4d30]=tokens*16;r[0x4d6c]=0x8002031;
    r[0x5100]=0x01040031;r[0x5108]=0;r[0x510c]=0;r[0x5110]=paddedRow;
    r[0x5114]=scorePlane;r[0x5138]=0x1302031;r[0x5500]=128;
    r[0x5900]=0x12;r[0x5904]=0x00a000a0;r[0x5908]=0x400e0;
    r[0x5918]=0;r[0x5928]=0x007f0000;r[0x592c]=0x20010701;
    task.bytes.clear();for(U32 v:task.header)word(task.bytes,v);record(task,{0x5500});
    record(task,{4,8,12});record(task,{0x14,0x18,0x1c,0x34,0x3c,0x44,0x48,0x4c});
    record(task,{0x4d0c,0x4d30});record(task,{0x4d6c});record(task,{0x4104,0x4108});
    record(task,{0x4114,0x4118,0x4124,0x4128,0x412c,0x4130,0x4134,0x4148,0x414c});
    record(task,{0x4500});record(task,{0x5110,0x5114,0x5138});
    record(task,{0x5900,0x5904,0x5908,0x5918,0x5928,0x592c});
    record(task,{0x4d28,0x4d2c},attentionBar(3));record(task,{0x5108,0x510c},attentionBar(7));
    record(task,{0x4d04},0x22000000);record(task,{0x5100},0x22000000);
    task.header[0]=U32(task.bytes.size()/4)<<16|4;store(task.bytes,0,task.header[0]);return task;
}
}

std::string attentionMatmulRefusal(U32 tokens,U32 heads,U32 headDimension,
                                   AttentionMatmul operation) {
    (void)operation;
    if (auto why=attentionLayoutRefusal(tokens,heads,headDimension,
        AttentionLayout::Split);!why.empty()) return why;
    return {};
}

TransformerAttentionProgram encodeAttentionMatmul(
    U32 tokens,U32 heads,U32 headDimension,AttentionMatmul operation,
    std::uint16_t outputScale) {
    if (auto why=attentionMatmulRefusal(tokens,heads,headDimension,operation);
        !why.empty()) throw std::invalid_argument(why);
    TransformerAttentionProgram out;out.program.task=streamPrologue(Generation::H16G);
    Task load=operation==AttentionMatmul::PV ? pvLoadTask(tokens,heads)
                                             : qkLoadTask(tokens,heads,headDimension);
    appendAttentionTask(out.program.task,load);
    if(operation==AttentionMatmul::QK){
        Task compute=qkComputeTask(tokens,heads,headDimension,1,false,outputScale);
        Task store=qkComputeTask(tokens,heads,headDimension,2,true,outputScale);
        appendAttentionTask(out.program.task,compute);appendAttentionTask(out.program.task,store);
        out.program.taskCount=3;out.programRecordCount=7;
        out.programFormatCode=heads==6?209:heads==8?278:35*heads-1;
    }else if(operation==AttentionMatmul::QKTransposeY){
        if(heads==6){load.header[4]=0x68;store(load.bytes,16,0x68);}
        out.program.task=streamPrologue(Generation::H16G);appendAttentionTask(out.program.task,load);
        Task transpose=qkTransposeStageTask(tokens,heads,headDimension);
        Task compute=qkTransposeComputeTask(tokens,heads,headDimension,2,false);
        Task store=qkTransposeComputeTask(tokens,heads,headDimension,3,true);
        appendAttentionTask(out.program.task,transpose);appendAttentionTask(out.program.task,compute);
        appendAttentionTask(out.program.task,store);out.program.taskCount=4;
        out.programRecordCount=9;out.programFormatCode=heads==6?200:heads==8?266:33*heads+2;
    }else{
        for(U32 stage=1;stage<=heads;++stage){Task head=pvHeadTask(tokens,heads,headDimension,stage);
            appendAttentionTask(out.program.task,head);}
        out.program.taskCount=heads+1;out.programRecordCount=2*heads+3;
        out.programFormatCode=heads==6?791:heads==8?1054:132*heads-1;
    }
    out.program.firstTaskBytes=load.bytes.size();
    out.program.constantOffsetBytes=(out.program.task.size()+63)&~std::size_t(63);
    out.program.scratchAllocationBytes=operation==AttentionMatmul::PV
        ? heads*tokens*attentionAlign64(2*tokens)
        : heads*attentionAlign64(2*tokens)*headDimension;
    out.scratchBytes=out.program.scratchAllocationBytes;
    out.program.formulaBuilt=true;
    out.revealed=tokens==1500&&headDimension==64&&(heads==6||heads==8);
    return out;
}

std::string attentionSoftmaxRefusal(U32 tokens,U32 heads) {
    if(tokens!=1500 || heads!=8)
        return "standalone softmax requires the measured S=1500, H=8 form";
    return {};
}

TransformerAttentionProgram encodeAttentionSoftmax(U32 tokens,U32 heads) {
    if(auto why=attentionSoftmaxRefusal(tokens,heads);!why.empty())
        throw std::invalid_argument(why);
    TransformerAttentionProgram out;out.program.task=streamPrologue(Generation::H16G);
    Task tasks[]={softmaxSetupTask(tokens,heads),softmaxMaxTask(tokens,heads),
        softmaxExpTask(tokens,heads),softmaxSumTask(tokens,heads),
        softmaxNormalizeTask(tokens,heads)};
    for(Task &task:tasks){const std::size_t start=appendAttentionTask(out.program.task,task);
        if(task.kernelRelocation)out.program.kernelRelocations.push_back(start+task.kernelRelocation);}
    out.program.taskCount=5;out.program.firstTaskBytes=tasks[0].bytes.size();
    out.program.constantOffsetBytes=(out.program.task.size()+63)&~std::size_t(63);
    out.program.scratchAllocationBytes=std::uint64_t(heads)*tokens*tokens*2;
    out.scratchBytes=out.program.scratchAllocationBytes;
    out.program.formulaBuilt=true;out.programRecordCount=11;
    out.programFormatCode=heads==8?1054:132*heads-1;
    out.revealed=tokens==1500&&heads==8;return out;
}

TransformerAttentionProgram encodeFusedAttention(
    U32 tokens,U32 heads,U32 headDimension) {
    if(auto why=attentionMatmulRefusal(tokens,heads,headDimension,
        AttentionMatmul::PV);!why.empty())throw std::invalid_argument(why);
    if(tokens!=1500 || headDimension!=64 || (heads!=6 && heads!=8))
        throw std::invalid_argument("fused attention is limited to measured Whisper geometry");
    TransformerAttentionProgram out;out.program.task=streamPrologue(Generation::H16G);
    std::vector<Task> tasks;tasks.push_back(fusedQKLoadTask(tokens,heads,headDimension));
    tasks.push_back(fusedQKComputeTask(tokens,heads,headDimension,1));
    tasks.push_back(fusedQKComputeTask(tokens,heads,headDimension,2));
    for(U32 index=3;index<=6;++index)tasks.push_back(fusedSoftmaxTileTask(tokens,heads,index));
    tasks.push_back(fusedSoftmaxMaxTask(tokens,heads));
    tasks.push_back(fusedSoftmaxExpTask(tokens,heads));
    tasks.push_back(fusedSoftmaxSumTask(tokens,heads));
    tasks.push_back(fusedSoftmaxNormalizeTask(tokens,heads));
    tasks.push_back(pvLoadTask(tokens,heads,true));
    for(U32 stage=1;stage<=heads;++stage)
        tasks.push_back(pvHeadTask(tokens,heads,headDimension,stage,true));
    for(std::size_t index=0;index<tasks.size();++index) {
        Task &task=tasks[index];const std::size_t start=appendAttentionTask(out.program.task,task);
        if(index==8)out.program.kernelRelocations.push_back(start+task.kernelRelocation);
    }
    out.program.taskCount=U32(tasks.size());out.program.firstTaskBytes=tasks[0].bytes.size();
    out.program.constantOffsetBytes=(out.program.task.size()+63)&~std::size_t(63);
    // The operation exposes one padded score surface, while the captured
    // fused program allocates two complete score surfaces for the engine's
    // implicit ping-pong walk.  Q staging starts at the first surface's end
    // and fits inside that second half.  Allocating only score+Q made the
    // visible bases look bounded but left the implicit second score walk
    // outside the mapped __DATA segment.
    const std::uint64_t paddedRow=attentionAlign64(2*tokens);
    out.scratchBytes=std::uint64_t(heads)*paddedRow*tokens;
    out.program.scratchAllocationBytes=2*out.scratchBytes;
    out.program.formulaBuilt=true;
    out.programRecordCount=2*heads+26;
    out.programFormatCode=heads==6?791:heads==8?1054:132*heads-1;
    out.revealed=headDimension==64&&(heads==6||heads==8);return out;
}
// H17 transformer steps on fp16 [1, C, H, W] surfaces. A step is one task, or
// one task per chunk of rows:
//   rms_norm:    s = 1/sqrt(mean square(W)+epsilon), x*s, then *gamma
//   silu, gelu:  the gate from one or two tables of x (NE), x*gate
//   elementwise: one two-source PE task; a source repeats along the axes it
//                does not have
//   matmul:      the rows of x are the run-time kernels of an NE task over the
//                columns of y. A PE task packs them by eight, value by value,
//                so that the 16 cores take 128 rows. The NE turns y of x @ y'.
// A result reaches the next step through the L2 where chunks of rows fit, else
// through DRAM scratch (BAR 3). Constants stay in the kernel section, whose BAR
// slot follows the surfaces. The PE staging, repeat flags, reduction, bias and
// post-operation fields, the NE table and matmul tasks, the C/W exchange, the
// table layout, the L2 ports with their live mask and the dependency words
// follow aurora-silicon/vane 3176eeb (Vane/Pe.lean, Vane/Pool.lean,
// Vane/Lut.lean, Vane/Matmul.lean, Vane/View.lean, Vane/Tiling.lean,
// Vane/Register.lean, Vane/Backend/SyncAndEmit.lean):
//   MIT License, Copyright (c) 2026 Bartosz Nitka
namespace {
using StepShape = h13::ElementwiseShape;
constexpr U64 kStepL2 = 0x200000, kStepPage = 0x4000, kStepSegment = 0x10000000;
constexpr U32 kStepResident = 0, kStepScratch = 3, kStepInput = 6, kStepTable = 128;
constexpr std::size_t kStepTasks = 255;  // the kernel stage names ids below 255
// A fp16 surface: at an offset in a BAR slot, or at an L2 address.
struct StepSurface {
    StepShape shape{};
    U32 slot=kStepInput, offset=0;
    U32 pack=1;     // channels that share a row in DRAM, value by value
    // Bytes between rows, planes and heads in DRAM. 0: contiguous.
    U32 row=0, plane=0, head=0;
    int writer=-1;  // the last task that writes it
};
// A task that lacks its ports, DMA words, header, output stage and BAR
// records. `lanes` are the rows that an NE task takes as run-time kernels.
struct StepTask {
    Task task;
    U32 ne=0;       // 0: PE, else the operation field of the header
    StepSurface x, y, out, lanes;
    bool two=false;
    int table=-1;   // offset of an activation table in the kernel section
    U32 live=0;     // 64 KiB blocks of the L2 that hold results
};
struct StepChain {
    std::vector<StepTask> tasks;
    U32 kernels=0;           // BAR slot of the kernel section
    U32 from=0, to=kStepL2;  // L2 for the staging of the next task
    U32 live=0;
};
U32 stepRow(U32 width) { return U32(alignUp(2*U64(width),64)); }
U32 residentRow(U32 width) { return 2*U32(alignUp(width,8)); }
bool resident(const StepSurface &s) { return s.slot==kStepResident; }
U32 packedRow(const StepSurface &s) { return s.row ? s.row : stepRow(s.shape.width*s.pack); }
// The NE cores that the rows of a left operand feed.
U32 stepLanes(const StepSurface &s) { return (s.shape.channels+s.pack-1)/s.pack; }
U64 stepRows(StepShape s) { return U64(s.channels)*s.height; }
// A surface in pages. Its tasks may be wider than it is, and the Linux driver
// bounds the last row at 2 * width bytes of the task, so it reserves that.
U64 stepBytes(StepShape s, U32 width) {
    return alignUp((stepRows(s)-1)*stepRow(s.width)+stepRow(width),kStepPage);
}
void addStep(StepChain &chain, StepTask step) {
    step.live=chain.live;
    chain.tasks.push_back(std::move(step));
}
// Completes task `id`. `waits` holds the 0x4104 waits for the engines used by
// the tasks before it (NE bit 5, PE bit 22), so the tasks run in order.
void packStep(StepChain &chain, U32 index, U32 &waits, U32 firstId=0, bool final=true) {
    StepTask &step=chain.tasks[index];
    const U32 id=firstId+index;
    Task &t=step.task;
    auto &r=t.registers;
    const bool last=final && index+1==chain.tasks.size();
    const U32 lanes=stepLanes(step.lanes);
    const bool made=lanes && step.lanes.slot==kStepScratch;  // kernels of an earlier task
    t.header={id,0,(id ? 0u : 0x68u) | (last ? 0x04000000u : 0u),0,
              !id ? kDispatchLimitFirst : last ? kDispatchLimitFinal : kDispatchLimitMiddleH17,
              0,0,last ? 0 : step.live,step.ne<<16 | (last ? 9u : 1u) | (made ? 2u : 0u)};
    const auto port=[&](const StepSurface &s) {
        return (resident(s) ? 0x100u : 0x142u) | (id ? waits : 0x500030u);
    };
    r[0x4104]=port(step.x);
    if (step.two) r[0x4108]=port(step.y); else if (!id) r[0x4108]=0x500130;
    // Bits 11:8 hold the channels per row, in the L2 as in the DMA format.
    r[0x4148]=(resident(step.out) ? 0x40u : 0x4au) | step.out.pack<<8 | (id ? 0u : 0x500030u);
    waits|=step.ne ? 1u<<5 : 1u<<22;
    // In the L2 a reduction has no stride for an axis of length 1, the others do.
    const bool reduces=r.count(0x4514), lone=reduces && r.at(0x000c)==1;
    const auto held=[&](U32 address, const StepSurface &s, bool stride) {
        const U32 row=residentRow(s.shape.width);
        r[address]=s.offset;
        if (!lone) r[address+4]=row;
        if (stride) r[address+8]=s.shape.channels*row;
    };
    const auto strides=[&](U32 address, const StepSurface &s) {
        const U32 row=packedRow(s);
        if (s.shape.height>1) r[address]=row;
        if (s.shape.channels>s.pack) r[address+4]=s.plane ? s.plane : s.shape.height*row;
    };
    if (resident(step.x)) held(0x4110,step.x,!reduces || step.x.shape.height>1);
    else { r[0x4d08]=0xce; r[0x4d68]=0x1002031; strides(0x4d18,step.x); }
    if (step.two && resident(step.y)) held(0x4124,step.y,true);
    else if (step.two) { r[0x4d0c]=0xce; r[0x4d6c]=0x1002031; strides(0x4d30,step.y); }
    if (resident(step.out)) held(0x414c,step.out,!reduces);
    else { r[0x5138]=0x302031 | step.out.pack<<24; strides(0x5110,step.out); }
    if (step.table>=0 || lanes)
        r[0x5500]=(id+1)<<16 | 0x240 | (r.count(0x551c) ? 0x400 : 0) | (last ? 0x80 : 0);
    else if (last) r[0x5500]=0x80;
    if (step.table>=0) { r[0x5610]=id<<16 | 0x21; r[0x5614]=kStepTable; }  // fetches the table
    if (lanes) {
        // The kernels of an earlier task stay live until their last reader.
        bool keep=false;
        for (std::size_t i=index+1; i<chain.tasks.size(); ++i) {
            const auto &later=chain.tasks[i].lanes;
            keep|=made && later.shape.channels && later.slot==kStepScratch &&
                later.writer==step.lanes.writer;
        }
        for (U32 lane=0; lane<16; ++lane)
            if (lane>=lanes ? id>0 : made)
                r[0x5520+4*lane]=id<<16 | (lane>=lanes ? 0x20 : keep ? 0xc1 : 0x41);
    }
    if (last) {
        r[0x5900]=0x12; r[0x5904]=0xa000a0; r[0x5908]=id<<16 | 0xe0;
        r[0x5918]=0; r[0x5928]=0x7f0000; r[0x592c]=0x20010701;
    }
    packPlainGreedy(t);
    if (made) {  // a tenth header word names the task that made the kernels
        std::vector<std::uint8_t> maker;
        word(maker,U32(step.lanes.writer));
        t.bytes.insert(t.bytes.begin()+4*t.header.size(),maker.begin(),maker.end());
    }
    std::size_t relocation=0;
    const auto place=[&](U32 address, U32 slot, U32 offset) {
        if (slot==chain.kernels) relocation=t.bytes.size()+4;
        r[address]=offset; r[address+4]=0;
        record(t,{address,address+4},taskBar(slot));
    };
    const auto wait=[&](U32 address, int writer, bool ne) {
        r[address]=id<<16 | 0x21;
        // Kind 1 of the wait for a scratch writer also covers batches. The NE
        // waits for the task before it.
        if (ne && id) r[address]|=1u<<28;
        else if (writer>=0) r[address]|=1u<<28 | std::min<U32>(15,id-1-U32(writer))<<24;
        record(t,{address},taskBar(4));
    };
    if (step.table>=0) place(0x5618,chain.kernels,U32(step.table));
    if (lanes) place(0x5510,step.lanes.slot,step.lanes.offset);
    if (lanes && !made) for (U32 lane=0; lane<lanes; ++lane) {
        r[0x5520+4*lane]=id<<16 | 0x21;
        record(t,{0x5520+4*lane},taskBar(4));
    }
    if (!resident(step.x)) place(0x4d10,step.x.slot,step.x.offset);
    if (step.two && !resident(step.y)) place(0x4d28,step.y.slot,step.y.offset);
    if (!resident(step.out)) place(0x5108,step.out.slot,step.out.offset);
    t.kernelRelocation=relocation;
    if (!resident(step.x)) wait(0x4d00,step.x.writer,step.ne);
    if (step.two && !resident(step.y)) wait(0x4d04,step.y.writer,false);
    if (!resident(step.out)) {
        r[0x5100]=(step.out.slot==kStepScratch ? 0x10000e1u : 0x1000021u) | id<<16;
        record(t,{0x5100},taskBar(4));
    }
    if (t.bytes.size()/4>0x7ff) throw std::logic_error("transformer step exceeds TaskSize");
    t.header[0]=U32(t.bytes.size()/4)<<16 | id;
    store(t.bytes,0,t.header[0]);
}
// The size of a task and the L2 rows of a source: from, row, channels rows.
void stepSize(Task &t, StepShape s, U32 tile) {
    auto &r=t.registers;
    r[0x0004]=s.width; r[0x0008]=s.height; r[0x000c]=s.channels;
    r[0x0014]=s.width; r[0x0018]=s.height; r[0x001c]=s.channels;
    r[0x0024]=1; r[0x0034]=tile;
}
void stepStaging(Task &t, U32 address, U32 from, U32 row, U32 channels) {
    auto &r=t.registers;
    r[address]=from; r[address+4]=row;
    r[address+8]=r[address+12]=r[address+16]=channels*row;
}
// The most rows of a plane in a tile, 8 MiB. The engines walk a strip over all
// rows and planes of a tile before the next strip, and on a longer way every
// visit needs an address translation again.
U32 nearRows(U32 width) { return 0x800000/stepRow(width); }
// The channels of a reduction over W. The rows of the tensor are contiguous,
// so they count as channels, at most 384, times a batch, whatever C and H are.
U32 rowChannels(U64 rows, U32 most=kMaxMultiPassPeReduceChannels) {
    U32 n=U32(std::min<U64>(rows,most));
    while (rows%n) --n;
    return n;
}
// L2 rows of a reduction in strips of 512 columns, then the ring of its result.
U32 reductionRow(U32 width) { return 2*std::min<U32>(U32(alignUp(width,8)),512); }
U32 reductionRows(const StepSurface &x, U32 from, U32 to) {
    const U32 most=kMaxMultiPassPeReduceChannels;
    if (from+2048>to) return 0;
    const U32 width=x.shape.width;
    return resident(x) ? most
        : std::min({most,nearRows(width),(to-from-2048)/reductionRow(width)});
}
// 1/sqrt(mean square(W)+epsilon) of every row.
void rootMeanSquareStep(StepChain &chain, float epsilon, const StepSurface &x,
                        const StepSurface &out) {
    const U32 width=x.shape.width, rows=x.shape.channels*x.shape.height;
    const U32 row=reductionRow(width);
    const U32 n=rowChannels(rows,reductionRows(x,chain.from,chain.to)), batch=rows/n;
    StepTask step;
    auto &r=step.task.registers;
    stepSize(step.task,{n,1,width},1);
    r[0x0010]=1; r[0x0020]=1; r[0x0024]=batch;
    r[0x003c]=0x50; r[0x0044]=9; r[0x004c]=0;
    if (!resident(x)) stepStaging(step.task,0x4110,chain.from,row,n);
    r[0x414c]=chain.from+(resident(x) ? 0 : align64(n*row));
    r[0x4500]=0x2010;  // square, sum, reciprocal root
    r[0x450c]=floatBits(epsilon); r[0x4514]=floatBits(float(1.0/width));
    if (batch>1) {
        if (resident(x)) r[0x4120]=n*residentRow(width); else r[0x4d24]=n*stepRow(width);
        if (resident(out)) r[0x415c]=n*residentRow(1); else r[0x511c]=n*stepRow(1);
    }
    step.x=x; step.out=out;
    step.x.shape={n,1,width}; step.out.shape={n,1,1};
    addStep(chain,std::move(step));
}
// L2 of one PE tile: the sources, then the ring of the direct result.
struct StepTile { U32 k=0, height=0, row1=0, row2=0, source2=0, result=0; };
// The widest strip (512 columns, 256 with two sources) that holds a row of
// every channel, then the tallest tile. Height 0: nothing fits.
StepTile stepTile(const StepSurface &x, const StepSurface *y, const StepSurface &out,
                  U32 from=0, U32 to=kStepL2) {
    const auto s=out.shape;
    const auto repeats=[&](const StepSurface &v) {
        return resident(v) && (v.shape.width<s.width || v.shape.height<s.height ||
                               v.shape.channels<s.channels);
    };
    // The PE repeats a source of the L2 only in a tile of the whole height.
    const bool whole=repeats(x) || (y && repeats(*y));
    for (U32 k=y ? 8 : 9; k>=5; --k)
        for (U32 height=std::min(s.height,nearRows(s.width));
             height && (!whole || height==s.height); --height) {
            const auto row=[&](StepShape v) {
                // A source that repeats over H is fetched once: when several tiles
                // read it, the L2 holds all of its columns.
                const bool kept=v.height<s.height && height<s.height;
                const U64 columns=alignUp(v.width,8);
                return 2*(kept ? columns : std::min<U64>(columns,U64(1)<<k));
            };
            const auto bytes=[&](const StepSurface &v) -> U64 {
                return resident(v) ? 0
                    : alignUp((v.shape.height>1 ? height : 1)*v.shape.channels*row(v.shape),64);
            };
            const U64 source2=from+bytes(x), result=source2+(y ? bytes(*y) : 0);
            const U64 ring=resident(out) ? 0
                : std::max<U64>(2048,std::min<U32>(s.channels,4*out.pack)*row(s)*height);
            if (result+alignUp(ring,64)<=to)
                return {k,height,U32(row(x.shape)),y ? U32(row(y->shape)) : 0,U32(source2),U32(result)};
        }
    return {};
}
// out = x op y, or x + bias.
void peStep(StepChain &chain, U32 op, float bias, const StepSurface &x,
            const StepSurface *y, const StepSurface &out) {
    const auto s=out.shape;
    const auto g=stepTile(x,y,out,chain.from,chain.to);
    if (!g.height) throw std::logic_error("PE step has no L2 tile");
    StepTask step;
    auto &r=step.task.registers;
    stepSize(step.task,s,g.height);
    r[0x003c]=y ? 0x30 : 0x20;
    r[0x0044]=std::min((y ? 8 : 9)-g.k,ceilLog2(g.height))<<4 | g.k; r[0x004c]=0;
    // A source repeats over W (bit 0), H (1) or C (3); source 2 from bit 4.
    const auto repeats=[&](StepShape v) {
        return (v.width<s.width ? 1u : 0u) | (v.height<s.height ? 2u : 0u) |
            (v.channels<s.channels ? 8u : 0u);
    };
    if (y) r[0x0048]=repeats(x.shape) | repeats(y->shape)<<4;
    if (!resident(x)) stepStaging(step.task,0x4110,chain.from,g.row1,x.shape.channels);
    if (y && !resident(*y)) stepStaging(step.task,0x4124,g.source2,g.row2,y->shape.channels);
    r[0x414c]=g.result;
    if (op) r[0x4500]=op;
    if (!y) r[0x4504]=floatBits(bias);
    step.x=x; step.out=out; step.two=y;
    if (y) step.y=*y;
    addStep(chain,std::move(step));
}
// How the 16 NE cores share a table task. One core takes 128 columns of a row:
// 2^planes channels run at once, a strip is 128 or (on two cores) 256 columns
// wide, and 2^units strips run at once.
struct TableCores { U32 planes=0, wide=0, units=0, log=0; };
TableCores tableCores(const StepShape &s) {
    TableCores c;
    c.planes=std::min<U32>(4,ceilLog2(s.channels));
    c.wide=c.planes<4 && s.width>128;
    c.units=std::min<U32>(3,4-c.planes-c.wide);
    c.log=c.planes+c.wide+c.units;
    return c;
}
// Bytes of the L2 that one row of x takes; behind the rows of a tile comes the
// result ring, 512 bytes per core.
U32 tableRow(const StepShape &s) {
    return 2*std::min<U32>(U32(alignUp(s.width,8)),128u<<tableCores(s).wide);
}
U32 tableTile(const StepSurface &x, const StepSurface &out, U32 from=0, U32 to=kStepL2) {
    const auto s=x.shape;
    const U32 ring=resident(out) ? 0 : 512u<<tableCores(s).log;
    if (from+ring>to) return 0;
    if (resident(x)) return s.height;
    const U32 near=std::max(1u,nearRows(s.width)/s.channels);
    return U32(std::min<U64>(std::min(s.height,near),(to-from-ring)/(U64(s.channels)*tableRow(s))));
}
// f(scale * (x + shift)), f an activation table of the kernel section.
void tableStep(StepChain &chain, U32 table, double shift, double scale, const StepSurface &x,
               const StepSurface &out) {
    const auto s=x.shape;
    const auto cores=tableCores(s);
    const U32 row=tableRow(s), tile=tableTile(x,out,chain.from,chain.to);
    if (!tile) throw std::logic_error("table step has no L2 tile");
    StepTask step;
    auto &r=step.task.registers;
    stepSize(step.task,s,tile);
    r[0x0030]=0x14000; r[0x003c]=cores.planes<<19; r[0x0040]=cores.wide<<3 | cores.units<<4;
    r[0x004c]=0x200000;
    if (!resident(x)) stepStaging(step.task,0x4110,chain.from,row,s.channels);
    r[0x414c]=chain.from+(resident(x) ? 0 : align64(tile*s.channels*row));
    r[0x4900]=0x10082;
    r[0x4904]=0x103c08 | (shift ? 0u : 1u<<2) | 1u<<17;  // no input shift, table activation
    if (shift) { r[0x0050]=1; r[0x490c]=halfBits(shift); }
    r[0x4910]=halfBits(scale);
    step.x=x; step.out=out; step.ne=cores.log+1; step.table=int(table);
    addStep(chain,std::move(step));
}
// Both the convolution and the table use the NE. Wait for the previous
// task to write its scratch surface before reading it through the tile DMA.
Task clipAfterConv(StepShape shape, U32 id, bool last, U32 src, U32 dst, U32 table) {
    StepChain chain;
    chain.kernels=kStepInput+2;
    U32 waits=1u<<5;
    tableStep(chain,table,0,1,{shape,kStepScratch,src},{shape,last ? kStepInput+1 : kStepScratch,dst});
    packStep(chain,0,waits,id,last);
    return std::move(chain.tasks.front().task);
}
// The strip of an NE task over W columns, 128 or 64 wide, and the steps down to
// the parts that cover W: shifts of 128.
struct StepStrip { U32 shift=0, cover=0; };
StepStrip stepStrip(U32 width, U32 shift) {
    const auto first=[](U32 w) {
        U32 i=0;
        while (i<6 && w%(128u>>i)) ++i;
        return i;
    };
    const U32 strip=128u>>shift;
    U32 cover=6;
    for (U32 align : {8u,16u,32u,64u}) {
        const U32 w=U32(alignUp(width,align)), rest=w%strip;
        U32 c=w<=strip ? first(w) : first(strip);
        if (w>strip && rest) c=std::max(c,first(rest));
        cover=std::min(cover,std::min(4u,c));
    }
    return {shift,std::max(shift,cover)};
}
// L2 row of an NE source with strips of 128 >> shift columns.
U32 stripRow(U32 width, U32 shift) {
    return 2*std::min<U32>(U32(alignUp(width,8)),std::max(128u>>shift,32u));
}
// out = lanes @ y for every head: y holds K channels of N columns, each of up to
// 16 lanes a row of K values or a pack of rows.
void matmulStep(StepChain &chain, const StepSurface &lanes, U32 heads,
                const StepSurface &y, const StepSurface &out) {
    const U32 rows=lanes.shape.channels, inner=lanes.shape.width, width=y.shape.width;
    const U32 m=stepLanes(lanes), chunk=packedRow(lanes);
    const U32 f=ceilLog2(m), group=ceilLog2(lanes.pack), ring=512u<<(f+group);
    const auto bytes=[&](U32 shift) {
        return resident(y) ? 0 : align64(inner*stripRow(width,shift));
    };
    U32 shift=0;
    while (shift<2 && U64(chain.from)+bytes(shift)+ring>chain.to) ++shift;
    if (shift>1) throw std::logic_error("matmul step has no L2 tile");
    const auto strip=stepStrip(width,shift);
    const bool several=rows*heads>1;
    StepTask step;
    auto &r=step.task.registers;
    r[0x0004]=width; r[0x0008]=1; r[0x000c]=inner;
    r[0x0014]=width; r[0x0018]=1; r[0x001c]=rows;
    if (heads>1) r[0x0024]=heads;
    r[0x0028]=0x5000a041; r[0x0034]=1;
    r[0x003c]=(alignUp(width,8)<=64 ? 4u : 0u) | strip.shift<<8 | strip.shift<<12 |
        strip.cover<<16 | f<<19 | (several ? 1u<<29 : 0u);
    r[0x0040]=group; r[0x004c]=0x200000;
    if (!resident(y)) stepStaging(step.task,0x4110,chain.from,stripRow(width,shift),inner);
    r[0x414c]=chain.from+bytes(shift);
    r[0x4900]=0x10010082; r[0x4904]=0x103c00; r[0x4910]=0x3c00;
    for (U32 lane=0; lane<m; ++lane) {
        r[0x5560+4*lane]=lane*chunk; r[0x55a0+4*lane]=chunk;
    }
    if (several) r[0x551c]=(m>1 ? m : heads)*chunk;
    if (heads>1) { r[0x5518]=lanes.head; r[0x4d24]=y.head; r[0x511c]=out.head; }
    step.x=y; step.out=out; step.lanes=lanes; step.ne=f+1;
    addStep(chain,std::move(step));
}
// Exchanges the C and W of up to 128 channels of every head: x holds r channels
// of K columns, out K channels of r.
void turnStep(StepChain &chain, U32 heads, const StepSurface &x, const StepSurface &out) {
    const U32 rows=x.shape.channels, width=x.shape.width;
    const U32 log=rows<=16 ? 0 : ceilLog2(rows)-4;
    // Few channels of few columns would need another result staging at 128.
    const bool narrow=rows>8 && rows<=16 && width<32;
    const auto strip=stepStrip(width,narrow ? 1 : 0);
    StepTask step;
    auto &r=step.task.registers;
    r[0x0004]=width; r[0x0008]=1; r[0x000c]=rows;
    r[0x0014]=width; r[0x0018]=1; r[0x001c]=rows;
    r[0x0024]=heads; r[0x0030]=1u<<(16+log) | 0x4000; r[0x0034]=1;
    r[0x003c]=0x10200000 | (log ? 1u<<29 : 0u) | strip.shift<<8 | strip.shift<<12 | strip.cover<<16;
    r[0x0040]=log; r[0x004c]=0x200000;
    stepStaging(step.task,0x4110,chain.from,stripRow(width,strip.shift),rows);
    r[0x414c]=chain.from+align64(rows*stripRow(width,strip.shift));
    r[0x4904]=0x103c0c; r[0x4910]=0x3c00;
    if (heads>1) { r[0x4d24]=x.head; r[0x511c]=out.head; }
    step.x=x; step.out=out; step.ne=5;
    addStep(chain,std::move(step));
}
// The tables of the activations: 2^u, 1/u, erf(x/sqrt(2))/2 and
// tanh(sqrt(2/pi)*(x+0.044715*x^3))/2.
enum class StepTable : std::uint8_t { Exp2, Inverse, Erf, Tanh };
// An NE activation table: the input range, the results outside it, 33
// samples, the slope and intercept of both tails, the step and the mode.
std::vector<std::uint8_t> stepTable(StepTable f) {
    std::array<double,41> v{};
    std::uint16_t step=5, mode=0x0a;
    if (f==StepTable::Exp2) {            // from the samples 2^(i/32)
        v[0]=-24; v[1]=16; v[3]=HUGE_VAL;
        for (int i=0; i<33; ++i) v[4+i]=std::exp2(i/32.0);
    } else if (f==StepTable::Inverse) {  // from the samples 32/i
        mode=0x67; v[0]=-HUGE_VAL; v[1]=HUGE_VAL;
        for (int i=1; i<33; ++i) v[4+i]=32.0/i;
    } else {                             // from the samples f(i/8), odd
        step=3; mode=0x60;
        v[0]=-4; v[1]=4; v[2]=v[38]=-0.5; v[3]=v[40]=0.5;
        for (int i=0; i<33; ++i) {
            const double x=i/8.0;
            v[4+i]=(f==StepTable::Erf ? std::erf(x*std::sqrt(0.5))
                : std::tanh(std::sqrt(2/std::acos(-1.0))*(x+0.044715*x*x*x)))/2;
        }
    }
    std::array<std::uint16_t,kStepTable/2> words{};
    for (std::size_t i=0; i<v.size(); ++i) words[i]=halfBits(v[i]);
    words[41]=step; words[42]=mode;
    std::vector<std::uint8_t> out;
    for (std::uint16_t w : words) {
        out.push_back(std::uint8_t(w));
        out.push_back(std::uint8_t(w>>8));
    }
    return out;
}
// A value of a step program: an input, a constant or the result of a node.
struct StepValue {
    StepShape shape{};
    StepSurface home;       // its place in DRAM
    U64 bytes=0;            // what its tasks need there
    int maker=-1, last=-1;  // the node that makes it, the last node that reads it
    bool held=false;        // lives in the L2 only
    U32 address=0;
};
struct StepNode {
    enum class Kind : std::uint8_t { RootMeanSquare, Table, Pe, Matmul, Turn, Pack } kind;
    int x=-1, y=-1, out=-1; // values
    U32 op=0;               // of the PE
    float number=0;         // epsilon or bias
    U32 table=0;            // offset in the kernel section
    double shift=0, scale=1;  // of the table's input
    int rest=-1;            // the left operand again, for the rows after its last pack
};
struct StepGraph {
    std::vector<StepValue> values;
    std::vector<StepNode> nodes;
    struct Constant { int value; const std::uint8_t *data; bool turned; };
    std::vector<Constant> constants;
    U64 constantBytes=0;    // also without the data
    std::map<StepTable,U32> tables;
};
int addValue(StepGraph &g, StepShape s, StepSurface home={}) {
    home.shape=s;
    g.values.push_back({s,home});
    return int(g.values.size())-1;
}
int addNode(StepGraph &g, StepNode node, StepShape result) {
    node.out=addValue(g,result);
    const int at=int(g.nodes.size());
    g.values[node.out].maker=at;
    // The tasks of a row-wise node are as wide as its result.
    const bool wise=node.kind!=StepNode::Kind::Matmul && node.kind!=StepNode::Kind::Turn;
    const U32 wide=wise ? result.width : 0;
    for (int v : {node.x,node.y,node.rest,node.out}) if (v>=0) {
        auto &value=g.values[v];
        value.last=at;
        value.bytes=std::max(value.bytes,stepBytes(value.shape,std::max(wide,value.shape.width)));
    }
    g.nodes.push_back(node);
    return node.out;
}
// Rows of a constant in the kernel section, 64-byte aligned, C and W exchanged
// when `turned`. Its tasks are `width` wide, see stepBytes. Without data only
// its size counts.
int addConstant(StepGraph &g, U32 slot, StepShape s, U32 width, const std::uint8_t *data,
                bool turned) {
    const int v=addValue(g,s,{s,slot,U32(g.constantBytes)});
    g.constantBytes+=(stepRows(s)-1)*stepRow(s.width)+stepRow(width);
    g.constants.push_back({v,data,turned});
    return v;
}
U32 addTable(StepGraph &g, StepTable f) {
    const auto [at,fresh]=g.tables.emplace(f,U32(g.constantBytes));
    if (fresh) g.constantBytes+=kStepTable;
    return at->second;
}
// Only materialize the kernel section after the driver bounds have passed.
// During shape checking even a missing blob can describe a very large tensor.
void writeConstants(const StepGraph &g, std::vector<std::uint8_t> &bytes) {
    bytes.resize(g.constantBytes,0);
    for (const auto &[f,offset] : g.tables) {
        const auto table=stepTable(f);
        std::copy(table.begin(),table.end(),bytes.begin()+offset);
    }
    for (const auto &[v,data,turned] : g.constants) {
        const auto &home=g.values[v].home;
        const auto s=home.shape;
        const std::size_t plane=std::size_t(s.height)*s.width, row=stepRow(s.width);
        for (U32 c=0; c<s.channels; ++c) for (U32 h=0; h<s.height; ++h) {
            auto *out=bytes.data()+home.offset+(std::size_t(c)*s.height+h)*row;
            const auto *in=data+2*c*plane;
            if (!turned) std::memcpy(out,in+2*h*s.width,2*s.width);
            else for (U32 w=0; w<s.width; ++w)
                std::memcpy(out+2*w,in+2*(std::size_t(w)*s.height+h),2);
        }
    }
}
// Whether a node works row by row: every operand has all the rows of the result,
// or one row for all.
bool rowWise(const StepGraph &g, const StepNode &n) {
    if (n.kind==StepNode::Kind::Matmul || n.kind==StepNode::Kind::Turn) return false;
    const U64 rows=stepRows(g.values[n.out].shape);
    bool same=true;
    for (int v : {n.x,n.y}) if (v>=0) {
        const U64 own=stepRows(g.values[v].shape);
        same&=own==rows || own==1;
    }
    return same;
}
// The end of the nodes from `first` on that take the same chunks of rows.
std::size_t rowRun(const StepGraph &g, std::size_t first) {
    std::size_t end=first;
    const U64 rows=stepRows(g.values[g.nodes[first].out].shape);
    while (end<g.nodes.size() && rowWise(g,g.nodes[end]) &&
           stepRows(g.values[g.nodes[end].out].shape)==rows) ++end;
    return end;
}
// Consecutive nodes on chunks of `rows` rows, or one node on whole tensors (0).
struct StepRun { std::size_t first=0, end=0; U32 rows=0; };
struct StepRoom { U32 from=0, to=kStepL2; };
// `n` rows of a value from row `at` on, or its single row.
StepSurface rowsOf(const StepValue &v, U64 at, U32 n) {
    StepSurface s=v.home;
    if (v.held) { s.slot=kStepResident; s.offset=v.address; }
    else if (stepRows(v.shape)==1) return s;
    else s.offset+=U32(at/s.pack*packedRow(s));
    s.shape={n,1,v.shape.width};
    return s;
}
bool stepFits(const StepNode &n, const StepSurface &x, const StepSurface &y,
              const StepSurface &out, const StepRoom &room) {
    switch (n.kind) {
    case StepNode::Kind::RootMeanSquare: return reductionRows(x,room.from,room.to);
    case StepNode::Kind::Table: return tableTile(x,out,room.from,room.to);
    default: return stepTile(x,n.y<0 ? nullptr : &y,out,room.from,room.to).height;
    }
}
// A value of a node on whole tensors. Its rows are contiguous, so a node that
// works row by row splits them into C and H as it likes: into one plane, because
// planes that lie far apart cost an address translation per visit. A table gets
// the planes that keep four NE cores busy, as many as the DRAM feeds.
StepSurface wholeOf(const StepGraph &g, const StepNode &n, int v) {
    if (v<0) return {};
    StepSurface s=g.values[v].home;
    if (!rowWise(g,n)) return s;
    const U64 rows=stepRows(s.shape);
    const U32 width=s.shape.width;
    const bool table=n.kind==StepNode::Kind::Table;
    for (const U32 planes : {table ? std::min(16u,(width+511)/width) : 1u,1u})
        for (U32 c=planes; c<=std::min<U64>(rows,2048); ++c)
            if (!(rows%c) && rows/c<=0xffff) {
                s.shape={c,U32(rows/c),width};
                return s;
            }
    return s;
}
bool wholeFits(const StepGraph &g, const StepNode &n) {
    if (n.kind==StepNode::Kind::Pack) return true;
    return stepFits(n,wholeOf(g,n,n.x),wholeOf(g,n,n.y),wholeOf(g,n,n.out),{});
}
// Gives the held values of a run on `rows` rows their L2 addresses, and every
// node the largest range that is left for its staging. Empty when a node does
// not fit.
std::vector<StepRoom> placeRun(StepGraph &g, const StepRun &run, U32 rows) {
    struct Range { U32 from, to; int last; };
    std::vector<Range> used;
    std::vector<StepRoom> rooms;
    for (std::size_t i=run.first; i<run.end; ++i) {
        const auto &n=g.nodes[i];
        auto &out=g.values[n.out];
        used.erase(std::remove_if(used.begin(),used.end(),[&](const Range &r) {
            return r.last<int(i);
        }),used.end());
        if (out.held) {
            const U64 bytes=alignUp(U64(rows)*residentRow(out.shape.width),64);
            U64 at=0;
            for (const auto &r : used) if (at<r.to && r.from<at+bytes) at=r.to;
            if (at+bytes>kStepL2) return {};
            out.address=U32(at);
            used.push_back({U32(at),U32(at+bytes),out.last});
            std::sort(used.begin(),used.end(),[](const Range &a, const Range &b) {
                return a.from<b.from;
            });
        }
        StepRoom room{0,0};
        U32 from=0;
        for (const auto &r : used) {
            if (r.from-from>room.to-room.from) { room.from=from; room.to=r.from; }
            from=r.to;
        }
        if (kStepL2-from>room.to-room.from) { room.from=from; room.to=kStepL2; }
        if (!stepFits(n,rowsOf(g.values[n.x],0,rows),
                      n.y<0 ? StepSurface{} : rowsOf(g.values[n.y],0,rows),rowsOf(out,0,rows),room))
            return {};
        rooms.push_back(room);
    }
    return rooms;
}
// The 64 KiB blocks of the L2 with the results of a chunk of n rows that node i
// writes or later nodes read.
U32 heldBlocks(const StepGraph &g, const StepRun &run, std::size_t i, U32 n) {
    U32 blocks=0;
    for (std::size_t k=run.first; k<=i; ++k) {
        const auto &v=g.values[g.nodes[k].out];
        if (!v.held || v.last<int(i)) continue;
        const U32 to=v.address+n*residentRow(v.shape.width);
        for (U32 b=v.address>>16; b<=(to-1)>>16; ++b) blocks|=1u<<b;
    }
    return blocks;
}
U64 runTasks(const StepGraph &g, const StepRun &run) {
    if (!run.rows) return 1;
    return (stepRows(g.values[g.nodes[run.first].out].shape)+run.rows-1)/run.rows*(run.end-run.first);
}
// How a matmul walks its operands: heads at once, columns at a time, and the
// first `packed` rows of a head in packs.
struct StepMatmul {
    U32 heads=1, rows=1, packed=0, pack=1, inner=1, width=1, columns=1;
    bool held=false;
};
U64 headTasks(const StepMatmul &p) {
    return (U64(p.packed)+16*p.pack-1)/(16*p.pack)+(U64(p.rows)-p.packed+15)/16;
}
StepMatmul matmulPlan(const StepGraph &g, const StepNode &n, bool load) {
    const auto &a=g.values[n.x], &b=g.values[n.y];
    const U32 heads=b.shape.channels;
    StepMatmul p{heads,U32(stepRows(g.values[n.out].shape)/heads),0,a.home.pack,
                 b.shape.height,b.shape.width,b.shape.width};
    if (p.pack>1) p.packed=U32(stepRows(a.shape)/heads);
    // Several tasks read the right operand from the L2, one head at a time, in
    // slices that leave 128 KiB for staging.
    const U32 most=U32((kStepL2-0x20000)/(2*p.inner))&~31u;
    if (load && headTasks(p)>1 && most) {
        const U32 slices=(p.width+most-1)/most;
        p.columns=std::min(p.width,U32(alignUp((p.width+slices-1)/slices,32)));
        p.held=true;
    }
    return p;
}
U64 matmulTasks(const StepMatmul &p) {
    if (!p.held) return headTasks(p);
    return U64(p.heads)*((p.width+p.columns-1)/p.columns)*(headTasks(p)+1);
}
void emitMatmul(StepChain &chain, StepGraph &g, const StepNode &n, const StepMatmul &p) {
    const auto &b=g.values[n.y].home;
    auto &result=g.values[n.out].home;
    const U32 row=stepRow(p.width), together=p.held ? 1 : p.heads;
    for (U32 head=0; head<p.heads; head+=together)
        for (U32 column=0; column<p.width; column+=p.columns) {
            const U32 width=std::min(p.columns,p.width-column);
            StepSurface y=b;
            y.row=row; y.head=p.inner*row; y.offset+=head*y.head+2*column;
            if (p.held) {
                const U32 bytes=p.inner*residentRow(width);
                const StepSurface held{{1,p.inner,width},kStepResident,0};
                chain.from=align64(bytes); chain.live=(2u<<((bytes-1)>>16))-1;
                y.shape=held.shape;
                peStep(chain,0,0,y,nullptr,held);
                y=held;
            }
            y.shape={p.inner,1,width};
            for (U32 at=0; at<p.rows;) {
                // Whole packs first, then single rows.
                const bool packs=at<p.packed;
                StepSurface lanes=g.values[packs || n.rest<0 ? n.x : n.rest].home, out=result;
                const U32 rows=packs ? p.packed : p.rows, m=std::min(16*lanes.pack,rows-at);
                lanes.head=rows/lanes.pack*packedRow(lanes);
                lanes.offset+=head*lanes.head+at/lanes.pack*packedRow(lanes);
                lanes.shape={m,1,p.inner};
                out.shape={m,1,width};
                out.row=row; out.head=p.rows*row; out.offset+=head*out.head+at*row+2*column;
                matmulStep(chain,lanes,together,y,out);
                at+=m;
            }
            chain.from=chain.live=0;
        }
    result.writer=int(chain.tasks.size())-1;
}
// Packs the rows of every head, 512 of a head at a time: they count as channels.
constexpr U32 kPackRows = 512;
void emitPack(StepChain &chain, StepGraph &g, const StepNode &n) {
    const auto &x=g.values[n.x];
    auto &result=g.values[n.out];
    const auto [heads,rows,width]=result.shape;
    const U32 pack=result.home.pack, row=stepRow(width), line=packedRow(result.home);
    for (U32 at=0; at<rows; at+=kPackRows) {
        StepSurface from=x.home, to=result.home;
        from.shape=to.shape={std::min(kPackRows,rows-at),heads,width};
        from.offset+=at*row; from.plane=row; from.row=U32(stepRows(x.shape)/heads)*row;
        to.offset+=at/pack*line; to.plane=line; to.row=rows/pack*line;
        peStep(chain,0,0,from,nullptr,to);
    }
    result.home.writer=int(chain.tasks.size())-1;
}
// Turns [heads, N, K] into [heads, K, N], 128 of the N rows at a time.
void emitTurn(StepChain &chain, StepGraph &g, const StepNode &n) {
    const auto &x=g.values[n.x].home;
    auto &result=g.values[n.out].home;
    const auto s=x.shape;
    const U32 row=stepRow(s.width), turned=stepRow(s.height);
    for (U32 at=0; at<s.height; at+=128) {
        StepSurface from=x, to=result;
        const U32 rows=std::min<U32>(128,s.height-at);
        from.shape={rows,1,s.width}; from.offset+=at*row; from.head=s.height*row;
        to.shape={s.width,1,rows}; to.row=turned; to.head=s.width*turned; to.offset+=2*at;
        turnStep(chain,s.channels,from,to);
    }
    result.writer=int(chain.tasks.size())-1;
}
void emitRun(StepChain &chain, StepGraph &g, const StepRun &run) {
    const auto emit=[&](const StepNode &n, const StepSurface &x, const StepSurface &y,
                        const StepSurface &out) {
        switch (n.kind) {
        case StepNode::Kind::RootMeanSquare: rootMeanSquareStep(chain,n.number,x,out); break;
        case StepNode::Kind::Table: tableStep(chain,n.table,n.shift,n.scale,x,out); break;
        default: peStep(chain,n.op,n.number,x,n.y<0 ? nullptr : &y,out);
        }
        if (!resident(out)) g.values[n.out].home.writer=int(chain.tasks.size())-1;
    };
    if (!run.rows) {
        const auto &n=g.nodes[run.first];
        emit(n,wholeOf(g,n,n.x),wholeOf(g,n,n.y),wholeOf(g,n,n.out));
        return;
    }
    const U64 rows=stepRows(g.values[g.nodes[run.first].out].shape);
    const auto rooms=placeRun(g,run,run.rows);
    for (U64 at=0; at<rows; at+=run.rows) {
        const U32 count=U32(std::min<U64>(run.rows,rows-at));
        for (std::size_t i=run.first; i<run.end; ++i) {
            const auto &n=g.nodes[i];
            const auto &room=rooms.at(i-run.first);
            chain.from=room.from; chain.to=room.to; chain.live=heldBlocks(g,run,i,count);
            emit(n,rowsOf(g.values[n.x],at,count),
                 n.y<0 ? StepSurface{} : rowsOf(g.values[n.y],at,count),
                 rowsOf(g.values[n.out],at,count));
        }
    }
    chain.from=chain.live=0; chain.to=kStepL2;
}
// The program of a chain. Not empty when the Linux driver does not load it: it
// takes 256 MiB per segment and 512 MiB in all, with the task text and a page
// after it.
std::string finishSteps(Generation gen, StepChain &chain, const StepGraph &g, std::size_t inputs,
                        U64 scratch, h13::Program *out) {
    h13::Program p;
    const auto tensor=[&](const StepValue &v, U32 index) {
        const U64 row=stepRow(v.shape.width), plane=row*v.shape.height;
        return h13::TensorLayout{index,{1,v.shape.channels,v.shape.height,v.shape.width,plane,row},
                                 v.bytes};
    };
    for (std::size_t i=0; i<inputs; ++i) p.inputs.push_back(tensor(g.values[i],5+U32(i)));
    p.output=tensor(g.values[g.nodes.back().out],4);
    p.task=streamPrologue(gen);
    U32 waits=0;
    for (U32 id=0; id<chain.tasks.size(); ++id) {
        packStep(chain,id,waits);
        const auto &t=chain.tasks[id].task;
        p.task.resize((p.task.size()+15)&~std::size_t(15),0);
        if (t.kernelRelocation) p.kernelRelocations.push_back(p.task.size()+t.kernelRelocation);
        p.task.insert(p.task.end(),t.bytes.begin(),t.bytes.end());
    }
    p.firstTaskBytes=p.task.size(); p.taskCount=U32(chain.tasks.size());
    p.constantOffsetBytes=(p.task.size()+63)&~std::size_t(63);
    p.scratchAllocationBytes=scratch;
    p.formulaBuilt=true;
    U64 load=alignUp(p.task.size(),kStepPage)+kStepPage, largest=0;
    const auto count=[&](U64 bytes) { load+=bytes; largest=std::max(largest,bytes); };
    for (const auto &v : p.inputs) count(v.allocationBytes);
    count(p.output.allocationBytes); count(scratch); count(alignUp(g.constantBytes,kStepPage));
    if (load>0x20000000) return "the program exceeds the 512 MiB the Linux driver loads";
    if (largest>kStepSegment)
        return "a segment exceeds the 256 MiB limit of the Linux driver";
    if (out) {
        writeConstants(g,p.constants);
        *out=std::move(p);
    }
    return {};
}
// Matmuls keep their order. Every other operation moves behind the matmuls
// that it does not feed, next to the operations that share its rows.
std::vector<std::size_t> stepOrder(std::size_t inputs, const std::vector<StepOperation> &operations) {
    const std::size_t n=operations.size();
    const auto turns=[&](std::size_t i) { return operations[i].kind==StepOperation::Kind::Matmul; };
    std::vector<std::size_t> before(n,n), order(n);
    for (std::size_t i=n; i--;) {
        if (turns(i)) before[i]=i;
        for (int v : {operations[i].x,operations[i].y}) if (v>=int(inputs)) {
            auto &own=before[std::size_t(v)-inputs];
            own=std::min(own,before[i]);
        }
    }
    std::iota(order.begin(),order.end(),std::size_t(0));
    std::stable_sort(order.begin(),order.end(),[&](std::size_t a, std::size_t b) {
        return std::pair(before[a],turns(a))<std::pair(before[b],turns(b));
    });
    return order;
}
// The nodes of the operations. Not empty when one is outside the envelope.
std::string lowerSteps(StepGraph &g, U32 kernels, bool packs, const std::vector<StepShape> &inputs,
                       const std::vector<StepOperation> &operations) {
    using Kind=StepOperation::Kind;
    using Node=StepNode::Kind;
    const auto sized=[](StepShape s) {
        return s.channels && s.height && s.width &&
            s.channels<=0xffff && s.height<=0xffff && s.width<=0xffff;
    };
    const char *const range="C, H and W must be 1..65535";
    for (std::size_t i=0; i<inputs.size(); ++i) {
        if (!sized(inputs[i])) return range;
        addValue(g,inputs[i],{inputs[i],kStepInput+U32(i)});
    }
    std::vector<int> made(operations.size(),-1);
    // A projection can share the packed rows of an earlier one. The input
    // fixes the width and total rows, but a broadcast right operand flattens
    // the heads, so their grouping and the interleave must match too.
    std::map<std::tuple<int,U32,U32>,int> packed;
    for (const std::size_t at : stepOrder(inputs.size(),operations)) {
        const auto &o=operations[at];
        const auto value=[&](int v) {
            return v<int(inputs.size()) ? v : made[std::size_t(v)-inputs.size()];
        };
        const int x=value(o.x);
        const auto s=g.values[x].shape;
        const auto multiply=[&](int a, int b) {
            return addNode(g,{Node::Pe,a,b,-1,U32(PeBinaryOp::Mul)},s);
        };
        if (o.kind==Kind::RmsNorm) {
            if (!finiteHalf(o.epsilon) || !(halfValue(o.epsilon)>0))
                return "epsilon must be a positive finite fp16 value";
            const bool affine=o.constantShape.width;
            const auto &c=o.constantShape;
            if (affine && (c.channels!=1 || c.height!=1 || c.width!=s.width))
                return "gamma must hold W fp16 values";
            const U64 rows=stepRows(s);
            if (rows/rowChannels(rows)>0xffff)
                return "C * H rows do not split into 65535 batches of up to 384";
            StepNode root{Node::RootMeanSquare,x};
            root.number=float(halfValue(o.epsilon));
            const int scale=addNode(g,root,{s.channels,s.height,1});
            // |x*s| is at most sqrt(W), so gamma comes last and nothing overflows early.
            made[at]=multiply(x,scale);
            if (affine) made[at]=multiply(made[at],addConstant(g,kernels,c,c.width,o.constant,false));
        } else if (o.kind==Kind::Activation) {
            // y = x * gate. silu's gate is 1/(1+exp(-x)), the sigmoid gelu's the
            // same of 1.702 * x: two tables. The others are 1/2 plus an odd table.
            const bool silu=o.activation==Activation::Silu;
            StepNode table{Node::Table,x}, gate{Node::Pe};
            if (silu || o.activation==Activation::GeluSigmoid) {
                table.table=addTable(g,StepTable::Exp2);
                table.scale=(silu ? -1 : -1.702)/std::log(2.0);
                gate.kind=Node::Table; gate.table=addTable(g,StepTable::Inverse); gate.shift=1;
            } else {
                table.table=addTable(g,o.activation==Activation::Gelu ? StepTable::Erf : StepTable::Tanh);
                gate.number=0.5f;
            }
            gate.x=addNode(g,table,s);
            made[at]=multiply(x,addNode(g,gate,s));
        } else if (o.kind==Kind::Elementwise) {
            const auto t=o.y<0 ? o.constantShape : g.values[value(o.y)].shape;
            if (!sized(t)) return range;
            const auto fit=[](U32 a, U32 b) { return a==b || a==1 || b==1; };
            if (!fit(s.channels,t.channels) || !fit(s.height,t.height) || !fit(s.width,t.width))
                return "the operands need the same C, H and W or 1";
            const int y=o.y<0
                ? addConstant(g,kernels,t,std::max(s.width,t.width),o.constant,false) : value(o.y);
            made[at]=addNode(g,{Node::Pe,x,y,-1,U32(o.elementwise)},
                {std::max(s.channels,t.channels),std::max(s.height,t.height),std::max(s.width,t.width)});
        } else {
            const auto t=o.y<0 ? o.constantShape : g.values[value(o.y)].shape;
            if (!sized(t)) return range;
            const StepShape b=o.transposeY ? StepShape{t.channels,t.width,t.height} : t;
            if (b.height!=s.width) return "the rows of x need the K values of the rows of y";
            if (b.channels!=1 && b.channels!=s.channels)
                return "the right operand needs the C of x or 1";
            if (s.width>0x8000) return "a row of x exceeds the 64 KiB of a run-time kernel";
            if (U64(align64(b.height*stripRow(b.width,1)))+0x2000>kStepL2)
                return "a strip of the right operand exceeds the 2 MiB L2";
            // Packs of eight rows, fewer where a pack exceeds the 64 KiB of a core.
            StepNode product{Node::Matmul,x};
            const U64 rows=stepRows(s)/b.channels;
            U32 pack=packs && rows>32 ? 8 : 1;
            while (pack>1 && (stepRow(s.width*pack)>0x10000 ||
                              align64(b.height*stripRow(b.width,1))+0x2000*pack>kStepL2)) pack/=2;
            if (pack>1) {
                auto [it,fresh]=packed.try_emplace({x,b.channels,pack});
                if (fresh) {
                    it->second=addNode(g,{Node::Pack,x},{b.channels,U32(rows-rows%pack),s.width});
                    g.values[it->second].home.pack=pack;
                }
                product.x=it->second;
                if (rows%pack) product.rest=x;
            }
            int y=o.y<0 ? addConstant(g,kernels,b,b.width,o.constant,o.transposeY) : value(o.y);
            if (o.y>=0 && o.transposeY) {
                y=addNode(g,{Node::Turn,y},b);
                // The Linux driver bounds each 128 of the N rows as if the task
                // had not turned them.
                const U64 row=stepRow(b.width);
                for (U32 from=0; from<b.width; from+=128)
                    g.values[y].bytes=std::max(g.values[y].bytes,alignUp(2*(U64(from)+b.height)+
                        (std::min<U32>(128,b.width-from)-1)*row+(b.channels-1)*b.height*row,kStepPage));
            }
            product.y=y;
            made[at]=addNode(g,product,{s.channels,s.height,b.width});
        }
        if (g.constantBytes>kStepSegment)
            return "the kernel section exceeds the 256 MiB segment limit of the Linux driver";
    }
    return {};
}
// A PE task on chunks sees the rows as channels, just as a pack does.
// Write its result interleaved directly when only the pack reads it. A
// partial pack needs the plain result too, for the trailing single rows.
void foldPacks(StepGraph &g) {
    using Kind=StepNode::Kind;
    std::size_t next=0;
    for (std::size_t i=0; i<g.nodes.size(); ++i) {
        const auto n=g.nodes[i];
        if (n.kind==Kind::Pack && next && g.values[n.x].last==int(i) &&
            g.nodes[next-1].kind==Kind::Pe && g.nodes[next-1].out==n.x &&
            rowWise(g,g.nodes[next-1]) && rowWise(g,n)) {
            g.nodes[next-1].out=n.out;
        } else g.nodes[next++]=n;
    }
    if (next==g.nodes.size()) return;
    g.nodes.resize(next);
    for (std::size_t i=0; i<next; ++i) {
        const auto &n=g.nodes[i];
        g.values[n.out].maker=int(i);
        for (int v : {n.x,n.y,n.rest,n.out}) if (v>=0) g.values[v].last=int(i);
    }
}
// Runs of nodes: chunks of rows whose results stay in the L2, or whole tensors.
std::vector<StepRun> stepRuns(StepGraph &g, bool chunks) {
    if (chunks) foldPacks(g);
    std::vector<StepRun> runs;
    for (std::size_t first=0; first<g.nodes.size();) {
        const std::size_t end=chunks ? rowRun(g,first) : first;
        StepRun run{first,std::max(end,first+1)};
        // Chunks pay off with a result in the L2, or when a whole tensor needs them.
        bool parts=false, packs=false;
        U32 wide=1;
        for (std::size_t i=first; i<end; ++i) {
            auto &v=g.values[g.nodes[i].out];
            packs|=v.home.pack>1;
            wide=std::max(wide,v.shape.width);
            v.held=i+1<g.nodes.size() && v.last<int(end);
            parts|=v.held || (v.home.pack>1 && g.nodes[i].kind==StepNode::Kind::Pe) ||
                   !wholeFits(g,g.nodes[i]);
        }
        if (parts) {
            // The largest chunk that fits, within 8 MiB like a tile, then chunks of one
            // size, a multiple of 16, or of 8 for packs of rows.
            const U64 rows=stepRows(g.values[g.nodes[first].out].shape);
            U32 low=0, high=U32(std::min<U64>({rows,0xffff,nearRows(wide)}));
            while (low<high) {
                const U32 middle=(low+high+1)/2;
                if (placeRun(g,run,middle).empty()) high=middle-1; else low=middle;
            }
            if (low>16) low&=~15u; else if (packs) low&=~7u;
            if (low) {
                const U64 parts=(rows+low-1)/low;
                run.rows=U32(std::min<U64>(low,alignUp((rows+parts-1)/parts,16)));
            }
        }
        if (!run.rows) {
            for (std::size_t i=run.first; i<run.end; ++i) {
                // Whole tensors use an explicit pack. Retry without folding.
                if (g.nodes[i].kind==StepNode::Kind::Pe && g.values[g.nodes[i].out].home.pack>1)
                    return {};
                g.values[g.nodes[i].out].held=false;
                runs.push_back({i,i+1});
            }
        } else runs.push_back(run);
        first=run.end;
    }
    return runs;
}
// Places the results that pass through DRAM, one scratch range for all of them.
// A range serves again after the run of its last reader; run-time kernels keep
// theirs.
U64 placeScratch(StepGraph &g, const std::vector<StepRun> &runs, U32 output) {
    std::vector<std::size_t> run(g.nodes.size());
    for (std::size_t i=0; i<runs.size(); ++i)
        for (std::size_t n=runs[i].first; n<runs[i].end; ++n) run[n]=i;
    struct Range { U64 from, to; std::size_t first, last; };
    std::vector<Range> used;
    U64 total=0;
    for (std::size_t n=0; n<g.nodes.size(); ++n) {
        auto &v=g.values[g.nodes[n].out];
        if (n+1==g.nodes.size()) v.home.slot=output;
        if (v.held || n+1==g.nodes.size()) continue;
        Range own{0,0,run[n],run[v.last]};
        for (const auto &reader : g.nodes)
            if (reader.kind==StepNode::Kind::Matmul && (reader.x==g.nodes[n].out || reader.rest==g.nodes[n].out))
                own.first=0, own.last=runs.size();
        for (bool moved=true; moved;) {
            moved=false;
            for (const auto &r : used)
                if (own.from<r.to && r.from<own.from+v.bytes && own.first<=r.last && r.first<=own.last) {
                    own.from=r.to; moved=true;
                }
        }
        own.to=own.from+v.bytes;
        v.home.slot=kStepScratch; v.home.offset=U32(own.from);
        used.push_back(own);
        total=std::max(total,own.to);
    }
    return total;
}
std::string buildSteps(Generation gen, bool packs, const std::vector<StepShape> &inputs,
                       const std::vector<StepOperation> &operations, h13::Program *out) {
    if (gen!=Generation::H17) return "transformer steps are encoded for H17 only";
    // The Linux driver has slots for four surfaces and the kernel section.
    if (inputs.empty() || inputs.size()>3) return "a step program has one to three inputs";
    if (operations.empty()) return "a step program needs an operation";
    if (operations.size()>kStepTasks) return "the program needs more than 255 tasks";
    std::vector<bool> read(inputs.size()+operations.size(),false);
    for (std::size_t i=0; i<operations.size(); ++i) {
        const auto &op=operations[i];
        if (op.x<0) return "a step needs a runtime first operand";
        if (op.y>=0 && op.kind!=StepOperation::Kind::Matmul &&
            op.kind!=StepOperation::Kind::Elementwise)
            return "a unary step cannot read a second runtime operand";
        const auto &c=op.constantShape;
        if (out && c.width && (!op.constant || op.constantBytes!=2*stepRows(c)*c.width))
            return "a step constant needs its full fp16 data";
        for (int v : {op.x,op.y}) if (v>=0) {
            if (std::size_t(v)>=inputs.size()+i) return "a step reads the result of a later step";
            read[v]=true;
        }
    }
    for (std::size_t i=0; i<read.size(); ++i) if (read[i]!=(i+1<read.size()))
        return "every input and every result but the last must feed a step";
    const U32 output=kStepInput+U32(inputs.size()), kernels=output+1;
    StepGraph lowered;
    if (auto why=lowerSteps(lowered,kernels,packs,inputs,operations); !why.empty()) return why;
    for (const bool load : {true,false}) for (const bool chunks : {true,false}) {
        StepGraph g=lowered;
        const auto runs=stepRuns(g,chunks);
        if (runs.empty()) continue;
        const U64 scratch=placeScratch(g,runs,output);
        // Whole tensors need a row of every channel in the L2.
        U64 count=0;
        for (const auto &run : runs) {
            const auto &n=g.nodes[run.first];
            if (n.kind==StepNode::Kind::Matmul) count+=matmulTasks(matmulPlan(g,n,load));
            else if (n.kind==StepNode::Kind::Turn) count+=(g.values[n.x].shape.height+127)/128;
            else if (n.kind==StepNode::Kind::Pack && !run.rows)
                count+=(g.values[n.out].shape.height+kPackRows-1)/kPackRows;
            else if (!run.rows && !wholeFits(g,n)) return "one row of every channel exceeds the 2 MiB L2";
            else count+=runTasks(g,run);
        }
        if (count>kStepTasks) continue;
        StepChain chain;
        chain.kernels=kernels;
        for (const auto &run : runs) {
            const auto &n=g.nodes[run.first];
            if (n.kind==StepNode::Kind::Matmul) emitMatmul(chain,g,n,matmulPlan(g,n,load));
            else if (n.kind==StepNode::Kind::Turn) emitTurn(chain,g,n);
            else if (n.kind==StepNode::Kind::Pack && !run.rows) emitPack(chain,g,n);
            else emitRun(chain,g,run);
        }
        return finishSteps(gen,chain,g,inputs.size(),scratch,out);
    }
    return "the program needs more than 255 tasks";
}
// Packs are a copy of the left operand. A program near the limits of the driver
// may only have room for single rows.
std::string buildSteps(Generation gen, const std::vector<StepShape> &inputs,
                       const std::vector<StepOperation> &operations, h13::Program *out) {
    std::string why;
    for (const bool packs : {true,false}) {
        if (why=buildSteps(gen,packs,inputs,operations,out); why.empty()) break;
    }
    return why;
}
}
std::string stepsRefusal(Generation gen, const std::vector<h13::ElementwiseShape> &inputs,
                         const std::vector<StepOperation> &operations) {
    return buildSteps(gen,inputs,operations,nullptr);
}
h13::Program encodeSteps(Generation gen, const std::vector<h13::ElementwiseShape> &inputs,
                         const std::vector<StepOperation> &operations) {
    h13::Program p;
    if (auto why=buildSteps(gen,inputs,operations,&p); !why.empty())
        throw std::invalid_argument(why);
    return p;
}
}
