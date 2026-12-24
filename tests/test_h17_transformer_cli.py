#!/usr/bin/env python3
"""Check H17 rms_norm, silu, gelu and elementwise ops on two runtime tensors:
the task chain, DMA streams that stay inside their surfaces by the bound the
Linux driver applies at LOAD, the computed tables, and refusals by name."""
import json
import math
from pathlib import Path
import struct
import tempfile

from test_h16_h17_conv_cli import compile_case, kernel_bytes, parse_hwx

MUL = 0x80004
MODES = {'EXACT': lambda x: math.erf(x * 0.5 ** 0.5) / 2,
         'TANH_APPROXIMATION': lambda x: math.tanh((2 / math.pi) ** 0.5 * (x + 0.044715 * x ** 3)) / 2}


def program(call, constants='', **inputs):
    """One operation on fp16 inputs; the result has the shape they repeat to."""
    kind = lambda shape: f'tensor<fp16, [{", ".join(map(str, shape))}]>'
    result = [max(sizes) for sizes in zip(*inputs.values())]
    arguments = ', '.join(f'{kind(shape)} {name}' for name, shape in inputs.items())
    return ('program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            f'  func main<ios18>({arguments}) {{\n{constants}'
            f'    {kind(result)} z = {call}[name = string("z")];\n  }} -> (z);\n}}\n')


def rms_norm(shape, axis=-1, epsilon='fp16(0x1p-17)', gamma=None):
    constants = (f'    tensor<int32, [1]> ax = const()[name = string("ax"), val = tensor<int32, [1]>([{axis}])];\n'
                 f'    {epsilon[:4]} ep = const()[name = string("ep"), val = {epsilon}];\n')
    if gamma:
        kind = f'tensor<fp16, [{len(gamma)}]>'
        constants += f'    {kind} g = const()[name = string("g"), val = {kind}({gamma})];\n'
    return program(f'rms_norm(axes = ax, epsilon = ep, {"gamma = g, " if gamma else ""}x = x)', constants, x=shape)


def gelu(shape, mode):
    return program('gelu(mode = m, x = x)', f'    string m = const()[name = string("m"), val = string("{mode}")];\n', x=shape)


def compiled(root, name, mil):
    """The register images of the tasks, after a check of every DMA stream."""
    result, output = compile_case(root, name, mil)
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
        for base, dims, config in ((0x4d10, 0x4, 0x4d00), (0x4d28, 0x4, 0x4d04), (0x5108, 0x14, 0x5100)):
            if task.get(config):
                counts = [task[dims + 4], task[dims + 8], task.get(dims + 12, 1), task[0x24]]
                end = task[base] + 2 * task[dims] + sum(
                    (n - 1) * task.get(base + 8 + 4 * k, 0) for k, n in enumerate(counts))
                assert (end + 63) & ~63 <= size[slot[base]], (name, index, hex(base), end, size)
        if 0x4910 in task:  # a table task waits for its 128 bytes, so it must fetch them
            assert (task.get(0x5610), task.get(0x5614)) == (index << 16 | 0x21, 128), (name, index)
            assert task[0x5618] + 128 <= size[slot[0x5618]], (name, index)
        tasks.append(task)
    return tasks, data


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        # The rows of a reduction are at most 384 channels times a batch.
        for shape, channels, batch in (((1, 1, 197, 192), 197, 1), ((1, 8, 197, 64), 197, 8),
                                       ((1, 1, 2048, 2048), 256, 8), ((1, 1, 1, 1), 1, 1)):
            tasks, _ = compiled(root, 'rms-' + 'x'.join(map(str, shape)), rms_norm(shape))
            assert [t[0x4500] for t in tasks] == [0x2010, MUL], shape
            assert (tasks[0][0xc], tasks[0][0x24]) == (channels, batch), shape
            assert tasks[0][0x450c] == 0x37000000, shape  # 2^-17
            assert tasks[0][0x4514] == struct.unpack('<I', struct.pack('<f', 1 / shape[3]))[0], shape
        gamma = [1.5, -2, 0, 0.25, 1, 1, 1, 3]
        tasks, data = compiled(root, 'rms-gamma', rms_norm((1, 2, 4, 8), axis=3, gamma=gamma))
        assert [t[0x4500] for t in tasks] == [0x2010, MUL, MUL]
        assert kernel_bytes(data)[:16] == struct.pack('<8e', *gamma)

        # The table of exp, then the table of 1/u with 1 added to its input.
        for name, mil, scale in (('silu', program('silu(x = x)', x=(1, 3, 5, 200)), -1 / math.log(2)),
                                 ('sigmoid', gelu((1, 3, 5, 200), 'SIGMOID_APPROXIMATION'), -1.702 / math.log(2))):
            tasks, data = compiled(root, name, mil)
            assert [t.get(0x4500) for t in tasks] == [None, None, MUL], name
            assert [t.get(0x5618) for t in tasks] == [0, 128, None], name
            assert tasks[0][0x4910] == struct.unpack('<H', struct.pack('<e', scale))[0], name
            assert (tasks[1][0x50], tasks[1][0x490c], tasks[1][0x4910]) == (1, 0x3c00, 0x3c00), name
            table = struct.unpack_from('<41e', kernel_bytes(data))
            assert table[:4] == (-24, 16, 0, math.inf) and table[4] == 1 and table[36] == 2, table
            assert all(abs(v - 2 ** (k / 32)) <= 2 ** -11 for k, v in enumerate(table[4:37])), table
            table = struct.unpack_from('<41e', kernel_bytes(data), 128)
            assert table[:4] == (-math.inf, math.inf, 0, 0), table
            assert all(abs(v * k / 32 - 1) <= 2 ** -11 for k, v in enumerate(table[4:37]) if k), table
        for mode, function in MODES.items():
            tasks, data = compiled(root, mode, gelu((1, 1, 197, 3072), mode))
            assert [t.get(0x4500, 0) for t in tasks] == [0, 0, MUL], mode
            table = struct.unpack_from('<41e', kernel_bytes(data))
            assert table[:4] == (-4, 4, -0.5, 0.5) and table[37:] == (0, -0.5, 0, 0.5), table
            assert all(abs(v - function(k / 8)) <= 2 ** -12 for k, v in enumerate(table[4:37])), table

        # 0x48: source 1 repeats over W, H, C in bits 0, 1, 3; source 2 from bit 4.
        for op, x, y, repeats in (('mul', (1, 1, 512, 1536), (1, 1, 512, 1536), 0),
                                  ('mul', (1, 4, 8, 768), (1, 4, 8, 1), 0x10),
                                  ('add', (1, 4, 8, 768), (1, 1, 1, 768), 0xa0),
                                  ('sub', (1, 4, 1, 64), (1, 1, 8, 1), 0x92),
                                  ('maximum', (1, 1, 1, 1), (1, 4, 8, 300), 0xb)):
            tasks, _ = compiled(root, f'{op}-{repeats}', program(f'{op}(x = x, y = y)', x=x, y=y))
            assert [t.get(0x48, 0) for t in tasks] == [repeats], (op, x, y)
        # The DMA fetches a source that repeats over H once. When several tiles of
        # rows read it, the L2 holds all of its columns, not one strip of them.
        for stage, x, y in ((0x4114, (1, 64, 1, 1042), (1, 64, 257, 1042)), (0x4128, (1, 64, 257, 1042), (1, 64, 1, 1042))):
            (task, *more), _ = compiled(root, f'repeat-{stage}', program('add(x = x, y = y)', x=x, y=y))
            assert not more and task[0x34] < 257 and (task[stage], task[stage + 4]) == (2096, 64 * 2096), (x, y)

        # 512 MiB of surfaces, scratch and code load; 16 KiB more do not.
        compiled(root, 'load-limit', program('silu(x = x)', x=(1, 64, 32764, 32)))
        for name, mil, diagnostic in (
                ('load', program('silu(x = x)', x=(1, 64, 32765, 32)), '512 MiB'),
                ('segment', program('add(x = x, y = y)', x=(1, 4097, 1, 32), y=(1, 1, 1024, 32)), '256 MiB'),
                ('l2', program('silu(x = x)', x=(1, 8191, 1, 128)), '2 MiB L2'),
                ('broadcast', program('mul(x = x, y = y)', x=(1, 4, 8, 768), y=(1, 2, 8, 768)), 'same C, H and W or 1'),
                ('batch', program('silu(x = x)', x=(2, 3, 5, 7)), '[1, C, H, W]'),
                ('axis', rms_norm((1, 4, 8, 8), axis=1), 'last axis'),
                ('gamma', rms_norm((1, 4, 8, 8), gamma=[1, 2, 3, 4]), 'W values'),
                ('epsilon-zero', rms_norm((1, 4, 8, 8), epsilon='fp16(0.0)'), 'positive'),
                # Rounds to 2^-25 as fp32 and then to zero as fp16.
                ('epsilon-fp32', rms_norm((1, 4, 8, 8), epsilon='fp32(0x1.0000001p-25)'), 'fp16 range'),
                ('epsilon-underflow', rms_norm((1, 4, 8, 8), epsilon='fp32(1e-999)'), 'fp16 range')):
            result, output = compile_case(root, f'refuse-{name}', mil)
            assert result.returncode != 0 and 'H17 ' in result.stderr and diagnostic in result.stderr, (name, result.stderr)
            assert not output.exists(), name
    print('H17 transformer CLI PASS: rms_norm, silu, gelu, elementwise broadcast, DMA bounds, refusals')


if __name__ == '__main__':
    main()
