#!/usr/bin/env python3
"""Check H17 step programs: rms_norm, silu, gelu, elementwise ops, matmul and
graphs of them. The tasks, DMA streams that stay inside their surfaces by the
bound the Linux driver applies at LOAD, tables, constants, refusals by name."""
import json
import math
from pathlib import Path
import struct
import tempfile

from test_h16_h17_conv_cli import compile_case, kernel_bytes, parse_hwx

MUL = 0x80004
MODES = {'EXACT': lambda x: math.erf(x * 0.5 ** 0.5) / 2,
         'TANH_APPROXIMATION': lambda x: math.tanh((2 / math.pi) ** 0.5 * (x + 0.044715 * x ** 3)) / 2}


def kind(shape):
    return f'tensor<fp16, [{", ".join(map(str, shape))}]>'


def function(body, **inputs):
    """A function of fp16 inputs that returns z."""
    arguments = ', '.join(f'{kind(shape)} {name}' for name, shape in inputs.items())
    return ('program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            f'  func main<ios18>({arguments}) {{\n{body}  }} -> (z);\n}}\n')


def step(result, call, name='z'):
    return f'    {kind(result)} {name} = {call}[name = string("{name}")];\n'


def constant(name, shape, values):
    kind_ = kind(shape) if shape else 'fp16'
    text = values[0] if not shape else list(values)
    return f'    {kind_} {name} = const()[name = string("{name}"), val = {kind_}({text})];\n'


def program(call, constants='', **inputs):
    """One operation on fp16 inputs; the result has the shape they repeat to."""
    return function(constants + step([max(sizes) for sizes in zip(*inputs.values())], call), **inputs)


def matmul(x, y, transpose_y=False):
    heads = [max(sizes) for sizes in zip(x[:-2], y[:-2])] if len(x) == len(y) else x[:-2]
    result = (*heads, x[-2], y[-2] if transpose_y else y[-1])
    flags = ''.join(f'    bool t{axis} = const()[name = string("t{axis}"), val = bool({str(value).lower()})];\n'
                    for axis, value in (('x', False), ('y', transpose_y)))
    return function(flags + step(result, 'matmul(transpose_x = tx, transpose_y = ty, x = x, y = y)'), x=x, y=y)


def align(size):
    return (size + 63) & ~63


def rms_norm(shape, axis=-1, epsilon='fp16(0x1p-17)', gamma=None):
    constants = (f'    tensor<int32, [1]> ax = const()[name = string("ax"), val = tensor<int32, [1]>([{axis}])];\n'
                 f'    {epsilon[:4]} ep = const()[name = string("ep"), val = {epsilon}];\n')
    if gamma:
        constants += constant('g', (len(gamma),), gamma)
    return program(f'rms_norm(axes = ax, epsilon = ep, {"gamma = g, " if gamma else ""}x = x)', constants, x=shape)


def gelu(shape, mode):
    return program('gelu(mode = m, x = x)', f'    string m = const()[name = string("m"), val = string("{mode}")];\n', x=shape)


def compiled(root, name, mil, extra=()):
    """The register images of the tasks, after a check of every DMA stream."""
    result, output = compile_case(root, name, mil, extra)
    assert result.returncode == 0, (name, result.stderr)
    manifest = json.loads((output / 'manifest.json').read_text())['programs'][0]
    data = (output / 'program-0.hwx').read_bytes()
    parsed = parse_hwx(data, 'h17')
    assert not parsed['task_decode_errors'], name
    # BAR slots: 3 scratch, then from 6 the inputs, the output and the kernel section.
    size = {3: manifest['scratchBytes']}
    for tensor in (*manifest['inputs'], *manifest['outputs']):
        size[6 + len(size) - 1] = tensor['allocationBytes']
    size[6 + len(size) - 1] = manifest['constantBytes']
    tasks = []
    for index, descriptor in enumerate(parsed['task_descriptors']):
        task = {int(a, 16): int(v, 16) for block in descriptor['blocks'].values()
                for a, v in block['words'].items()}
        slot = {int(r['address'], 16): int(r['header'], 16) >> 23 & 0x3f
                for r in descriptor['records'] if int(r['header'], 16) >> 29 == 1}
        for base, dims, config, layout in ((0x4d10, 0x4, 0x4d00, 0x4d68), (0x4d28, 0x4, 0x4d04, 0x4d6c),
                                           (0x5108, 0x14, 0x5100, 0x5138)):
            if task.get(config):
                pack = task[layout] >> 24 & 15  # channels that share a row, value by value
                counts = [task[dims + 4], -(-task[dims + 8] // pack), task.get(dims + 12, 1), task.get(0x24, 1)]
                end = task[base] + 2 * pack * task[dims] + sum(
                    (n - 1) * task.get(base + 8 + 4 * k, 0) for k, n in enumerate(counts))
                assert (end + 63) & ~63 <= size[slot[base]], (name, index, hex(base), end, size)
        lanes = [(task[0x5560 + 4 * k], task[0x55a0 + 4 * k]) for k in range(16) if 0x55a0 + 4 * k in task]
        if lanes:  # rows of the left operand, or packs of them, as run-time kernels
            end = task[0x5510] + max(map(sum, lanes)) + (task.get(0x24, 1) - 1) * task.get(0x5518, 0)
            assert len(lanes) == -(-task[0x1c] >> task[0x40]) and end <= size[slot[0x5510]], (name, index, end)
        if task.get(0x4904, 0) >> 17 & 1:  # a table task waits for its 128 bytes, so it must fetch them
            assert (task.get(0x5610), task.get(0x5614)) == (index << 16 | 0x21, 128), (name, index)
            assert task[0x5618] + 128 <= size[slot[0x5618]], (name, index)
        tasks.append(task | {'slot': slot})
    return tasks, data


def chunks(name, tasks, pattern):
    """How often the tasks repeat a pattern of operation words, once per chunk of rows."""
    count = len(tasks) // len(pattern)
    assert count and [t.get(0x4500, 0) for t in tasks] == pattern * count, (name, len(tasks))
    return count


def rows_once(name, tasks, count, row):
    """Every row of z once, from the same row of x."""
    written = []
    for task in tasks:
        if task['slot'].get(0x5108) == 7:
            assert task['slot'][0x4d10] == 6 and task[0x4d10] == task[0x5108], name
            first = task[0x5108] // row
            written += range(first, first + task[0x18] * task[0x1c])
    assert sorted(written) == list(range(count)), (name, len(written))


def products(name, tasks, heads, rows, columns, inner):
    """Every element of the product once, from the row of x with its number."""
    row, line = align(2 * columns), align(2 * inner)
    packed, written = {}, set()
    for task in tasks:
        pack = task.get(0x5138, 0) >> 24 & 15
        if pack > 1:  # the PE packs rows of x, which it reads as channels
            assert task[0x4148] >> 8 & 15 == pack and task['slot'][0x4d10] == 6, name
            for head in range(task[0x18]):
                for channel in range(task[0x1c]):
                    source = task[0x4d10] + head * task.get(0x4d18, 0) + channel * task.get(0x4d1c, 0)
                    target = task[0x5108] + head * task.get(0x5110, 0) + channel // pack * task.get(0x5114, 0)
                    packed[target, channel % pack] = source // line
        if 0x5510 not in task:
            continue
        group = 1 << task[0x40]
        for head in range(task.get(0x24, 1)):
            for channel in range(task[0x1c]):
                lane, part = divmod(channel, group)
                out = task[0x5108] + head * task.get(0x511c, 0) + channel * row
                kernel = task[0x5510] + head * task.get(0x5518, 0) + task[0x5560 + 4 * lane]
                assert (packed[kernel, part] if group > 1 else kernel // line) == out // row, (name, out, kernel)
                first = out % row // 2
                assert first + task[0x14] <= columns, (name, first)
                written.update((out // row, column) for column in range(first, first + task[0x14]))
    assert len(written) == heads * rows * columns and max(written) == (heads * rows - 1, columns - 1), name


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        # The rows of a reduction are at most 384 channels times a batch, and a
        # chunk of rows spans at most 8 MiB.
        for shape in ((1, 1, 197, 192), (1, 8, 197, 64), (1, 64, 512, 512), (1, 1, 1, 1)):
            tasks, _ = compiled(root, 'rms-' + 'x'.join(map(str, shape)), rms_norm(shape))
            chunks(shape, tasks, [0x2010, MUL])
            assert sum(t[0xc] * t[0x24] for t in tasks[::2]) == shape[1] * shape[2], shape
            assert all(t[0x1c] * align(2 * shape[3]) <= 1 << 23 for t in tasks[1::2]), shape
            for t in tasks[::2]:
                assert t[0xc] <= 384 and t[0x450c] == 0x37000000, shape  # 2^-17
                assert t[0x4514] == struct.unpack('<I', struct.pack('<f', 1 / shape[3]))[0], shape
        gamma = [1.5, -2, 0, 0.25, 1, 1, 1, 3]
        tasks, data = compiled(root, 'rms-gamma', rms_norm((1, 2, 4, 8), axis=3, gamma=gamma))
        assert [t[0x4500] for t in tasks] == [0x2010, MUL, MUL]
        assert kernel_bytes(data)[:16] == struct.pack('<8e', *gamma)

        # The table of exp, then the table of 1/u with 1 added to its input.
        for name, mil, scale in (('silu', program('silu(x = x)', x=(1, 3, 5, 200)), -1 / math.log(2)),
                                 ('sigmoid', gelu((1, 3, 5, 200), 'SIGMOID_APPROXIMATION'), -1.702 / math.log(2))):
            tasks, data = compiled(root, name, mil)
            assert chunks(name, tasks, [0, 0, MUL]) == 1, name
            assert [t.get(0x5618) for t in tasks] == [0, 128, None], name
            assert tasks[0][0x4910] == struct.unpack('<H', struct.pack('<e', scale))[0], name
            assert (tasks[1][0x50], tasks[1][0x490c], tasks[1][0x4910]) == (1, 0x3c00, 0x3c00), name
            table = struct.unpack_from('<41e', kernel_bytes(data))
            assert table[:4] == (-24, 16, 0, math.inf) and table[4] == 1 and table[36] == 2, table
            assert all(abs(v - 2 ** (k / 32)) <= 2 ** -11 for k, v in enumerate(table[4:37])), table
            table = struct.unpack_from('<41e', kernel_bytes(data), 128)
            assert table[:4] == (-math.inf, math.inf, 0, 0), table
            assert all(abs(v * k / 32 - 1) <= 2 ** -11 for k, v in enumerate(table[4:37]) if k), table
        for mode, odd in MODES.items():
            tasks, data = compiled(root, mode, gelu((1, 1, 197, 3072), mode))
            rows_once(mode, tasks, 197, 6144)
            table = struct.unpack_from('<41e', kernel_bytes(data))
            assert table[:4] == (-4, 4, -0.5, 0.5) and table[37:] == (0, -0.5, 0, 0.5), table
            assert all(abs(v - odd(k / 8)) <= 2 ** -12 for k, v in enumerate(table[4:37])), table

        # 0x48: source 1 repeats over W, H, C in bits 0, 1, 3; source 2 from bit 4.
        # The rows of all channels are one plane where no operand repeats over C or H alone.
        for op, x, y, repeats in (('mul', (1, 1, 512, 1536), (1, 1, 512, 1536), 0),
                                  ('mul', (1, 4, 8, 768), (1, 4, 8, 1), 0x10),
                                  ('add', (1, 4, 8, 768), (1, 1, 1, 768), 0x20),
                                  ('sub', (1, 4, 1, 64), (1, 1, 8, 1), 0x92),
                                  ('maximum', (1, 1, 1, 1), (1, 4, 8, 300), 0x3)):
            tasks, _ = compiled(root, f'{op}-{repeats}', program(f'{op}(x = x, y = y)', x=x, y=y))
            assert [t.get(0x48, 0) for t in tasks] == [repeats], (op, x, y)
        # The DMA fetches a source that repeats over H once. When several tiles of
        # rows read it, the L2 holds all of its columns, not one strip of them.
        for stage, x, y in ((0x4114, (1, 64, 1, 1042), (1, 64, 257, 1042)), (0x4128, (1, 64, 257, 1042), (1, 64, 1, 1042))):
            (task, *more), _ = compiled(root, f'repeat-{stage}', program('add(x = x, y = y)', x=x, y=y))
            assert not more and task[0x34] < 257 and (task[stage], task[stage + 4]) == (2096, 64 * 2096), (x, y)

        # A constant or scalar second operand, or a constant first one, and any
        # rank up to four. One that repeats over W has room for a row of its task.
        values = [k / 8 for k in range(12)]
        for name, call, shape, mil, row in (
                ('constant', 'sub(x = x, y = c)', (3, 1, 4), constant('c', (3, 1, 4), values), values[:4]),
                ('swapped', 'mul(x = c, y = x)', (3, 1, 4), constant('c', (3, 1, 4), values), values[:4]),
                ('scalar', 'mul(x = x, y = c)', (5, 700), constant('c', (), values[1:2]), values[1:2]),
                ('column', 'add(x = x, y = c)', (12, 700), constant('c', (12, 1), values), values[:1])):
            tasks, data = compiled(root, name, function(mil + step(shape, call), x=shape))
            assert [t['slot'][0x4d28] for t in tasks] == [8], name  # after x and z
            assert kernel_bytes(data)[:2 * len(row)] == struct.pack(f'<{len(row)}e', *row), name
        compiled(root, 'rank-1', program('silu(x = x)', x=(4096,)))

        # matmul: the rows of x are kernels over the columns of y, one row or a
        # pack of eight per core. The NE turns y of x @ y' first, 128 of its rows
        # at a time.
        for x, y, transpose in (((1, 4, 40, 64), (1, 4, 64, 100), False), ((197, 64), (64, 200), False),
                                ((2, 1100, 40), (2, 40, 9), False), ((33, 5000), (5000, 3), False),
                                ((3, 5, 7), (7, 9), False), ((2, 20, 48), (2, 200, 48), True),
                                ((1, 16, 1), (1, 1, 1), False)):
            name = f'matmul-{"x".join(map(str, x))}-{transpose}'
            tasks, _ = compiled(root, name, matmul(x, y, transpose))
            heads, rows, inner = (1, *x)[-3:]
            products(name, tasks, heads, rows, y[-2] if transpose else y[-1], inner)
            turns = [t for t in tasks if t.get(0x4904) == 0x103c0c]
            assert len(turns) == (2 if transpose else 0), name
        weights = [k / 64 for k in range(8 * 24)]
        for transpose, stored in ((False, weights), (True, [weights[24 * k + n] for n in range(24) for k in range(8)])):
            shape = (24, 8) if transpose else (8, 24)
            flags = f'    bool f = const()[name = string("f"), val = bool({str(transpose).lower()})];\n'
            tasks, data = compiled(root, f'weights-{transpose}', function(
                constant('w', shape, stored) + flags + step((1, 1, 20, 24), 'matmul(transpose_y = f, x = x, y = w)'),
                x=(1, 1, 20, 8)))
            products('weights', tasks, 1, 20, 24, 8)
            kernel = kernel_bytes(data)
            assert all(kernel[64 * k:64 * k + 48] == struct.pack('<24e', *weights[24 * k:24 * k + 24]) for k in range(8))

        # A linked graph is one program: the feed-forward block of a language
        # model, x + (silu(n Wg) * (n Wu)) Wd with n = rms_norm(x) * gamma.
        flags = '    bool f = const()[name = string("f"), val = bool(false)];\n'
        times = lambda x, w: f'matmul(transpose_x = f, transpose_y = f, x = {x}, y = {w})'
        block = (flags + constant('g', (8,), weights[:8]) + constant('wg', (8, 24), weights) + constant('wu', (8, 24), weights)
                 + constant('wd', (24, 8), weights)
                 + '    tensor<int32, [1]> ax = const()[name = string("ax"), val = tensor<int32, [1]>([-1])];\n'
                 + '    fp16 ep = const()[name = string("ep"), val = fp16(0x1p-17)];\n'
                 + step((1, 1, 20, 8), 'rms_norm(axes = ax, epsilon = ep, gamma = g, x = x)', 'n')
                 + step((1, 1, 20, 24), times('n', 'wg'), 'a') + step((1, 1, 20, 24), times('n', 'wu'), 'b')
                 + step((1, 1, 20, 24), 'silu(x = a)', 's') + step((1, 1, 20, 24), 'mul(x = s, y = b)', 'p')
                 + step((1, 1, 20, 8), times('p', 'wd'), 'd') + step((1, 1, 20, 8), 'add(x = x, y = d)'))
        tasks, _ = compiled(root, 'feed-forward', function(block, x=(1, 1, 20, 8)), ('--schedule', 'linked'))
        assert sum(0x5510 in t for t in tasks) == 6 and [t['slot'].get(0x5108) for t in tasks].count(7) == 1
        assert tasks[-1]['slot'][0x5108] == 7 and tasks[-1][0x4500] == 0x80000
        # Gate and up share the normalized rows. For full packs the PE
        # writes gamma's product straight into kernel order. For 69 rows the
        # last five still need the ordinary result of the normalization.
        for rows in (64, 69):
            mil = block.replace(', 20,', f', {rows},')
            tasks, _ = compiled(root, f'packed-ffn-{rows}', function(mil, x=(1, 1, rows, 8)),
                                ('--schedule', 'linked'))
            packs = [t for t in tasks if t.get(0x5138, 0) >> 24 == 8]
            assert len(packs) == 2 and all(t[0x1c] == 64 for t in packs)
            assert all(t.get(0x4500, 0) == (MUL if rows == 64 else 0) for t in packs)
            kernels = [t[0x5510] for t in tasks if 0x5510 in t and t[0x40] == 3]
            assert kernels == [packs[0][0x5108], packs[0][0x5108], packs[1][0x5108]]
        # 27 pack tasks, two loads and 216 products, then an add. Packing
        # the same input twice would exceed the 255-task limit.
        shape = (13824, 32)
        pair = flags + step(shape, times('x', 'a'), 'u') + step(shape, times('x', 'b'), 'v')
        tasks, _ = compiled(root, 'shared-pack-limit', function(pair + step(shape, 'add(x = u, y = v)'),
                             x=shape, a=(32, 32), b=(32, 32)), ('--schedule', 'linked'))
        assert len(tasks) == 246
        # Three inputs: a * b + c.
        tasks, _ = compiled(root, 'three', function(
            step((1, 1, 64, 512), 'mul(x = a, y = b)', 'p') + step((1, 1, 64, 512), 'add(x = p, y = c)'),
            a=(1, 1, 64, 512), b=(1, 1, 64, 512), c=(1, 1, 1, 512)), ('--schedule', 'linked'))
        assert [t[0x4500] for t in tasks] == [MUL, 0x80000]
        # A graph of one operation, here one that has an encoder of its own per op.
        pair = program('add(x = x, y = y)', x=(1, 4, 16, 64), y=(1, 4, 16, 64))
        assert [t[0x4500] for t in compiled(root, 'one', pair, ('--schedule', 'linked'))[0]] == [0x80000]

        # Tensors that the L2 does not hold go through it in chunks of rows.
        tasks, _ = compiled(root, 'rows', program('silu(x = x)', x=(1, 8191, 1, 128)))
        assert sum(t[0x18] * t[0x1c] for t in tasks) == 3 * 8191
        # 255 tasks: 51 that pack 512 rows and 204 products of 128 rows. 512 MiB
        # of surfaces, scratch and code. One row and 16 KiB more are refused below.
        assert len(compiled(root, 'task-limit', matmul((1, 1, 26112, 32), (32, 32)))[0]) == 255
        compiled(root, 'load-limit', program('silu(x = x)', x=(1, 64, 32764, 32)))
        # Shape checking must reject this kernel section before allocating
        # space for the weight or the following activation tables.
        huge = (1, 1024, 1024, 1024)
        weight = (f'    {kind(huge)} w = const()[name = string("w"), val = {kind(huge)}('
                  'BLOBFILE(path = string("@model_path/w.bin"), offset = uint64(64)))];\n')
        oversized = function(weight + step(huge, 'add(x = x, y = w)', 'a') +
                             step(huge, 'silu(x = a)'), x=(1,))
        result, output = compile_case(root, 'huge-weight', oversized, ('--schedule', 'linked'))
        assert result.returncode != 0 and '256 MiB' in result.stderr and not output.exists(), result.stderr
        for name, mil, diagnostic in (
                ('unknown-flag', matmul((8, 8), (8, 8)).replace('transpose_y = ty', 'transpose_yy = ty'), 'transpose_y'),
                ('load', program('silu(x = x)', x=(1, 64, 32765, 32)), '512 MiB'),
                ('segment', program('add(x = x, y = y)', x=(1, 4097, 1, 32), y=(1, 1, 1024, 32)), '256 MiB'),
                ('l2', program('mul(x = x, y = y)', x=(1, 65535, 1, 64), y=(1, 1, 2, 64)), '2 MiB L2'),
                ('tasks', matmul((1, 1, 26113, 32), (32, 32)), '255 tasks'),
                ('kernel', matmul((1, 1, 1, 32769), (32769, 1)), '64 KiB'),
                ('heads', matmul((1, 1, 4, 8), (1, 2, 8, 4)), 'the C of x or 1'),
                ('transpose', matmul((8, 8), (8, 8)).replace('name = string("tx"), val = bool(false)', 'name = string("tx"), val = bool(true)'), 'transpose_x'),
                ('left', function(constant('c', (8, 8), [1] * 64) + step((8, 4), 'matmul(x = c, y = x)'), x=(8, 4)), 'first operand'),
                ('unused', function(step((8, 4), 'silu(x = x)'), x=(8, 4), y=(8, 4)), 'must feed a step'),
                ('broadcast', program('mul(x = x, y = y)', x=(1, 4, 8, 768), y=(1, 2, 8, 768)), 'same C, H and W or 1'),
                ('batch', program('silu(x = x)', x=(2, 3, 5, 7)), 'the batch of four 1'),
                ('axis', rms_norm((1, 4, 8, 8), axis=1), 'last axis'),
                ('gamma', rms_norm((1, 4, 8, 8), gamma=[1, 2, 3, 4]), 'W fp16 values'),
                ('epsilon-zero', rms_norm((1, 4, 8, 8), epsilon='fp16(0.0)'), 'positive'),
                # Rounds to 2^-25 as fp32 and then to zero as fp16.
                ('epsilon-fp32', rms_norm((1, 4, 8, 8), epsilon='fp32(0x1.0000001p-25)'), 'fp16 range'),
                ('epsilon-underflow', rms_norm((1, 4, 8, 8), epsilon='fp32(1e-999)'), 'fp16 range')):
            result, output = compile_case(root, f'refuse-{name}', mil)
            assert result.returncode != 0 and 'H17 ' in result.stderr and diagnostic in result.stderr, (name, result.stderr)
            assert not output.exists(), name
    print('H17 transformer CLI PASS: rms_norm, silu, gelu, elementwise, matmul, linked graphs, DMA bounds, refusals')


if __name__ == '__main__':
    main()
