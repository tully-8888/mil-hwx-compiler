#!/usr/bin/env python3
"""H17 dense fp16 convolutions built from rules: 1x1 and 3x3 at stride 1, any channel counts and surface.

Each program is checked against the limits its words have to keep (kernel memory, L2, task order), and its kernel
section against the weights. No device is needed. test_h16_h17_conv_cli.py covers the layers with a recorded schedule.

Usage: tests/test_h17_dense_conv_cli.py path-to-mil-hwxc
"""
from array import array
import hashlib
from pathlib import Path
import struct
import sys
import tempfile

from conv_programs import H17, Conv, compile_mil, program

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research'))
from h13_td import register_words  # noqa: E402
from mint_oracles import parse_hwx  # noqa: E402

COMPILER = str(Path(sys.argv[1]).resolve())
LINKED = H17 + ('--schedule', 'linked')
H16G = ('--target', 'H16G', '--format', 'hwx')
KERNEL_MEMORY, L2 = 0x10000, 0x200000
LAYERS = (
    Conv(3, 64, 128, 14, 14, True),
    Conv(3, 3, 2, 9, 40, False, 'relu'),
    Conv(3, 16, 1, 14, 300, True, 'relu'),
    Conv(1, 8, 1, 5, 7),
    Conv(3, 4, 7, 20, 130, True, 'clip'),
    Conv(3, 256, 256, 14, 14, True, 'relu'),
    Conv(3, 320, 320, 14, 14),
    Conv(3, 512, 512, 7, 7, False, 'clip'),
    Conv(1, 512, 1024, 14, 14, True),
    Conv(1, 512, 1024, 28, 28, True),
    Conv(1, 1024, 1024, 14, 14, True),
    Conv(1, 1024, 1024, 56, 56),
    Conv(1, 16, 513, 3, 9, True),
    Conv(1, 4, 136, 33, 500),
    Conv(3, 32, 32, 540, 960, True, 'relu'),  # the H16G schedule of this layer never finishes on H17
)
SPLIT = {  # outputs of each task; the other layers are one task
    Conv(3, 256, 256, 14, 14, True, 'relu'): [128, 128],
    Conv(3, 320, 320, 14, 14): [128, 128, 64],  # full rounds: 176 + 144 fit too, but take as long as 256 + 256
    Conv(3, 512, 512, 7, 7, False, 'clip'): [64] * 8,
    Conv(1, 512, 1024, 14, 14, True): [512, 512],  # the bias takes one task's kernels past 64 KiB
    Conv(1, 512, 1024, 28, 28, True): [512, 512],
    Conv(1, 1024, 1024, 14, 14, True): [496, 496, 32],  # three reads of the source instead of four
    Conv(1, 1024, 1024, 56, 56): [512, 512],  # the tasks share L2
    Conv(1, 16, 513, 3, 9, True): [511, 2],  # never one output
}
# SHA-256 over the programs of LAYERS: pins emitted HWX bytes against regressions.
SHA256 = 'da869b02f3edf63d63c34c2556e433be716093a1e06b997c0cf9ec03f8f2dac7'
CHAINS = (  # tasks of each layer
    ([Conv(3, 64, 96, 28, 28, True, 'relu'), Conv(3, 96, 96, 28, 28, True, 'relu'), Conv(1, 96, 64, 28, 28)],
     [1, 1, 1]),
    ([Conv(1, 128, 128, 56, 56, True), Conv(3, 128, 128, 56, 56, True, 'clip'), 'add'], [1, 1, 1]),
    ([Conv(3, 256, 1024, 7, 7, True, 'relu'), 'mean', Conv(1, 1024, 1000, 1, 1, True)], [8, 3, 3]),
)
RECORDED = {Conv(1, 128, 128, 56, 56, True)}  # of CHAINS
WIDE = Conv(1, 64, 64, 1080, 1920)  # 256 MiB a surface
REFUSED = (
    (H17, [Conv(3, 16, 32, 8, 8, stride=2)], 'geometry has no measured H16G/H17 schedule'),
    (H17, [Conv(3, 64, 64, 14, 14, groups=32)], 'geometry has no measured H16G/H17 schedule'),
    (H17, [Conv(5, 16, 16, 8, 8)], 'square 1x1/3x3 kernels'),
    (H17, [Conv(3, 3641, 1, 2, 2)], '64 KiB kernel memory'),
    (H17, [Conv(1, 32768, 2, 1, 1, activation='clip')], '64 KiB kernel memory'),
    (H17, [Conv(3, 3640, 2, 2, 160)], 'one row of the input surface exceeds the 2 MiB L2'),
    (H17, [Conv(1, 64, 65, 1080, 1920)], '256 MiB loader limit'),
    (H17, [Conv(1, 64, 64, 1024, 2048)], '512 MiB loader limit'),
    (LINKED, [WIDE, WIDE], '256 MiB loader limit'),
    (H17, [Conv(3, 32, 32, 540, 960, True, groups=32)], 'measured schedule for H16G only'),
    (H16G, [Conv(3, 64, 128, 14, 14)], 'geometry has no measured H16G/H17 schedule'),
)


def align(value, unit=64):
    return -(-value // unit) * unit


def sections(data):
    """Section name -> (bytes, relocation offsets), the first of each name."""
    found, cursor = {}, 32
    for _ in range(struct.unpack_from('<I', data, 16)[0]):
        command, length = struct.unpack_from('<II', data, cursor)
        if command == 0x19:
            for i in range(struct.unpack_from('<I', data, cursor + 64)[0]):
                at = cursor + 72 + 80 * i
                size, offset = struct.unpack_from('<QI', data, at + 40)
                first, count = struct.unpack_from('<II', data, at + 56)
                relocations = [struct.unpack_from('<I', data, first + 8 * n)[0] for n in range(count)]
                name = data[at:at + 16].split(b'\0')[0].decode()
                found.setdefault(name, (data[offset:offset + size], relocations))
        cursor += length
    return found


def group_runs(outputs, groups, block, group):
    """(first output, count) runs of one engine group: a block of every full round, then its share of the rest."""
    full, rest = divmod(outputs, groups * block)
    share, extra = divmod(rest, groups)
    count = share + (group < extra)
    return ([((r * groups + group) * block, block) for r in range(full)] +
            [(full * groups * block + group * share + min(group, extra), count)] * (count > 0))


def rows_read(op, tile):
    """Input rows of the tile that reads the most."""
    halo = op.kernel // 2
    return max(min(op.height, top + tile + halo) - max(0, top - halo) for top in range(0, op.height, tile))


def check_layer(op, tasks, kernel, coefficients, table, base=0, result=0, linked=False):
    """Every output once, its coefficients, the L2 window and the waits. tasks: {task id: registers}. Returns the end of
    the layer's kernel bytes."""
    weights, bias = (array('H', data) for data in coefficients)
    scalar = bias[0] if op.bias and op.outputs == 1 else 0
    if op.outputs == 1:
        bias = array('H')
    table = table if op.activation == 'clip' else b''
    row = op.inputs * op.kernel ** 2
    first, windows = 0, []
    for words in tasks.values():
        outputs, groups, block = words[0x1c], 1 << (words[0x3c] >> 19), 1 << (words[0x40] & 7)
        assert (words[0x04], words[0x08], words[0x0c]) == (op.width, op.height, op.inputs)
        assert words[0x5108] == result + first * align(2 * op.width) * op.height
        assert words[0x5510] == base
        offset = 0
        for slot in range(16):
            group, other = divmod(slot, 16 // groups)
            runs = [] if other else group_runs(outputs, groups, block, group)
            assert words.get(0x5520 + 4 * slot, 0) & 1 == bool(runs)
            if not runs:
                continue
            chunk = array('H', table)
            for start, count in runs:
                start += first
                chunk += bias[start:start + count]
                rows = array('H', bytes(2 * count * row))
                for n in range(count):
                    rows[n::count] = weights[(start + n) * row:(start + n + 1) * row]
                chunk += rows
            chunk = chunk.tobytes()
            size = align(len(chunk))
            assert size <= KERNEL_MEMORY
            assert (words[0x5560 + 4 * slot], words[0x55a0 + 4 * slot]) == (offset, size)
            assert kernel[base + offset:base + offset + size] == chunk + bytes(size - len(chunk))
            offset += size
        base += offset

        # A tile keeps its input rows and the result ring in L2. A row holds one strip and, for 3x3, its halo.
        strip = 256 if words[0x40] & 8 else 128
        assert strip == (256 if op.outputs == 1 else 128)
        assert words[0x4114] >= 2 * min(align(op.width, 8), strip + (32 if op.kernel == 3 else 0))
        assert words[0x4118] == words[0x411c] == words[0x4120] == op.inputs * words[0x4114]
        end = words[0x414c] + (512 << (4 + (words[0x40] & 7)))
        assert words[0x4110] + rows_read(op, words[0x34]) * words[0x411c] <= words[0x414c] and end <= L2
        windows.append((words[0x4110], end))
        # Bits 16:18 divide a strip into parts, and the last strip is a whole number of them. Bits 0:15 stay clear.
        last = (align(op.width) - 1) % strip + 1
        assert not words[0x3c] & 0xffff and last % (strip >> (words[0x3c] >> 16 & 7)) == 0

        activation = {'': 0, 'relu': 0x10000, 'clip': 0x20000}[op.activation]
        assert words[0x4904] == 0x103c00 | activation | (0x10 if bias else 0)
        assert words.get(0x490c, 0) == scalar and (0x490c in words) == (op.outputs == 1)
        first += outputs
    assert first == op.outputs
    apart = all(left[1] <= right[0] for left, right in zip(windows, windows[1:]))
    for task, words in tasks.items():
        waits = task > 0 and (linked or not apart)
        assert words[0x4d00] == (0x10000000 if waits else 0) | task << 16 | 0x21, hex(words[0x4d00])
        assert words[0x4104] == (0x500172 if not task else 0x162 if waits else 0x142), hex(words[0x4104])
    return base


def check_stream(data, loads=None):
    """The registers of all tasks. loads: whether each task has a kernel, in order; all of them by default."""
    text, relocations = sections(data)['__text']
    decoded = parse_hwx(data, 'h17')
    assert not decoded['task_decode_errors']
    tasks, at, kernels = decoded['task_descriptors'], 16, []
    last = len(tasks) - 1
    assert loads is None or len(loads) == len(tasks)
    for i, task in enumerate(tasks):
        header = [int(word, 16) for word in task['header_words']]
        words = register_words(task)
        at = align(at, 16)
        assert header[0] == task['size_bytes'] // 4 << 16 | i
        assert header[2] == (0x68 if i == 0 else 0) | (0x04000000 if i == last else 0)
        assert (0x5908 in words) == (i == last)  # the interrupt
        if loads is None or loads[i]:
            kernels.append((at, at + task['size_bytes'], words[0x5510]))
        at += task['size_bytes']
    assert at == len(text)  # zero bytes behind the last task stop the engine
    assert len(relocations) == len(kernels)
    for place, (start, end, base) in zip(relocations, kernels):
        assert start < place < end and struct.unpack_from('<I', text, place)[0] == base
    return [register_words(task) for task in tasks]


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        def compiled(ops, flags=H17, seed=1):
            mil, blob, coefficients = program(ops, seed)
            result = compile_mil(COMPILER, root, mil, blob, flags)
            assert not isinstance(result, str), (ops, result)
            return *result, coefficients

        # The clip table of a layer with a recorded schedule.
        _, (data,), _ = compiled([Conv(1, 64, 64, 64, 64, activation='clip')])
        table = sections(data)['__kern_0'][0][:128]

        digest = hashlib.sha256()
        for op in LAYERS:
            _, (data,), (coefficients,) = compiled([op])
            tasks, kernel = check_stream(data), sections(data)['__kern_0'][0]
            assert [words[0x1c] for words in tasks] == SPLIT.get(op, [op.outputs]), op
            assert check_layer(op, dict(enumerate(tasks)), kernel, coefficients, table) == len(kernel), op
            digest.update(data)
        assert digest.hexdigest() == SHA256, digest.hexdigest()

        for ops, counts in CHAINS:
            manifest, (data,), coefficients = compiled(ops, LINKED)
            layers = manifest['programs'][0]['layers']
            assert [layer['taskDescriptors'] for layer in layers] == counts, layers
            loads = [op not in ('mean', 'add') for op, n in zip(ops, counts) for _ in range(n)]
            tasks, kernel = check_stream(data, loads), sections(data)['__kern_0'][0]
            # Intermediate surfaces take turns in two regions of the scratch allocation.
            region = align(max(align(2 * op.width) * op.height * op.outputs for op in ops[:-1] if op != 'mean'), 0x4000)
            task = base = 0
            coefficients = iter(coefficients)
            for i, (op, count) in enumerate(zip(ops, counts)):
                own = {task + n: tasks[task + n] for n in range(count)}
                task += count
                if isinstance(op, str) or op.height == 1:
                    continue  # PE tasks and the classifier
                pair = next(coefficients)
                result = i % 2 * region if i + 1 < len(ops) else 0
                for index, words in own.items():
                    assert index == 0 or words[0x4d00] == 0x10000021 | index << 16, hex(words[0x4d00])
                    assert words.get(0x4d10, 0) == ((i - 1) % 2 * region if i else 0)
                if op in RECORDED:
                    assert words.get(0x5108, 0) == result
                    base += len(sections(compiled([op])[1][0])['__kern_0'][0])
                else:
                    base = check_layer(op, own, kernel, pair, table, base, result, linked=True)

        for flags, ops, text in REFUSED:
            mil, blob, _ = program(ops)
            result = compile_mil(COMPILER, root, mil, blob, flags)
            assert isinstance(result, str) and text in result, (ops, text, result)
        compiled([WIDE])
        mil, blob, _ = program([Conv(3, 64, 128, 14, 14)], int8=True)
        assert 'quantized conv weights need a measured schedule' in compile_mil(COMPILER, root, mil, blob)
        # ANEBinaryPoint reaches every task of a split rule-built dense 3x3 conv.
        mil, blob, _ = program([Conv(3, 256, 256, 14, 14, True, 'relu')])
        mil_bp = mil.replace('[buildInfo = ', '[ANEBinaryPoint = int32(20), buildInfo = ')
        _, (bp_data,) = compile_mil(COMPILER, root, mil_bp, blob, H17)
        bp_tasks = check_stream(bp_data)
        assert len(bp_tasks) == 2 and all((w[0x4904] & 0x3f00) == 0 for w in bp_tasks), bp_tasks
    print(f'H17 dense convolutions: PASS ({len(LAYERS)} layers, {len(CHAINS)} linked chains, '
          f'{len(REFUSED) + 1} refusals)')


if __name__ == '__main__':
    main()
