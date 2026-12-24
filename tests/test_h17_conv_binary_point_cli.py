#!/usr/bin/env python3
"""The MIL program attribute ANEBinaryPoint on H17 convolutions: the value reaches bits 8:13 of 0x4904 in every task and
nothing else, a program without it keeps its bytes, and a request that has no encoding is refused by name.

Usage: tests/test_h17_conv_binary_point_cli.py path-to-mil-hwxc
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
import mint_oracles as mint  # noqa: E402
from h13_td import diff_tasks, register_words  # noqa: E402

COMPILER = str(Path(sys.argv[1]).resolve())
LINKED = H17 + ('--schedule', 'linked')
PLAIN = [Conv(1, 64, 128, 112, 112)]
CASES = (
    (H17, PLAIN),
    (H17, [Conv(1, 64, 64, 64, 64, bias=True)]),
    (H17, [Conv(1, 64, 64, 64, 64, activation='relu')]),
    (H17, [Conv(1, 64, 64, 64, 64, bias=True, activation='clip')]),
    (H17, [Conv(3, 64, 64, 112, 112, bias=True, activation='relu')]),
    (H17, [Conv(3, 128, 128, 56, 56, bias=True, groups=128)]),
    (H17, [Conv(3, 64, 64, 112, 112, activation='relu', stride=2, groups=64)]),
    (LINKED, [Conv(3, 64, 64, 112, 112, activation='relu', stride=2, groups=64),
              Conv(1, 64, 128, 56, 56, activation='clip'), Conv(1, 128, 128, 56, 56, bias=True)]),
)
# SHA-256 over the programs of CASES without the attribute, as the compiler emitted them before it read the attribute.
DEFAULT_SHA256 = '4e1b96a213d8ceb777ef4caef15194aa67f0e890e513681924876119e00ba335'

INVALID = ('int32(3)', 'int32(32)', 'int32(-1)', 'int32(4294967312)', 'int32(18446744073709551620)', 'int32(0x10)',
           'int32(16.0)', 'int32(x = 16)', 'int32(16, 16)', 'int32()', '16', 'fp16(16)', 'string("16")',
           'tensor<int32, []>(16)', 'int32(16), ANEBinaryPoint = int32(16)')
UNNAMED = ('ANEBinaryPoint(int32(24))', 'ANEBinaryPoint')


def uniform(mil, elements=0):
    """A program from mint_oracles and its weight file. mint.blob leaves the type out of the chunk header."""
    return mil, struct.pack('<II56xIIQQ40x', 1, 2, 0xDEADBEEF, 1, 2 * elements, 128) + mint.half_payload(elements)


FIXTURE = (ROOT / 'tests/fixtures/conv_relu.mil').read_text().replace('/weights/weight', '/weights')
UNSUPPORTED = (  # each program compiles without the attribute
    ('h17', H17, program([Conv(1, 64, 64, 64, 64)], int8=True)),
    ('h17', LINKED, program([Conv(1, 128, 128, 56, 56), Conv(1, 128, 128, 56, 56), 'add'])),
    ('h17', LINKED, program([Conv(1, 128, 256, 28, 28), Conv(1, 256, 256, 28, 28), 'mean'])),
    ('h17', H17, uniform(mint.matmul(256, 256, 1, True)['mil'], 256 * 256)),
    ('h17', H17, uniform(mint.binary_runtime('add', (1, 64, 1, 1))['mil'])),    # decoded template
    ('h17', H17, uniform(mint.binary_runtime('add', (1, 64, 28, 28))['mil'])),  # formula PE task
    ('h17', H17, uniform(mint.unary('relu', 64)['mil'])),
    ('h14', ('--target', 'H14'), program(PLAIN)),
    ('h18', ('--target', 'H18', '--format', 'hwx'), uniform(mint.unary('relu', 64)['mil'])),
    ('mil.import', ('--target', 'H13'), program(PLAIN)),
    ('mil.import', ('--target', 'H16G'), uniform(FIXTURE, 256 * 256)),
    ('mil.import', ('--target', 'H16G', '--format', 'hwx'), program(PLAIN)),
    ('mil.import', ('--target', 'H14', '--schedule', 'spatial'),
     uniform(mint.convolution(1, 64, 128, 112, False)['mil'], 64 * 128)),
)


def requesting(mil, value):
    assert mil.count('[buildInfo = ') == 1
    return mil.replace('[buildInfo = ', f'[ANEBinaryPoint = {value}, buildInfo = ')


def tasks(data):
    return mint.parse_hwx(data, 'h17')['task_descriptors']


def check_programs(programs, defaults, b):
    """Only the 0x4904 words differ, one for each task, and only in the binary-point field."""
    for data, default in zip(programs, defaults, strict=True):
        assert len(data) == len(default)
        changed = [(old, new) for old, new in zip(array('I', default), array('I', data)) if old != new]
        expected = []
        for left, right in zip(tasks(default), tasks(data), strict=True):
            old = register_words(left)[0x4904]
            new = old & ~0x3f00 | ((b - 20) & 63) << 8
            assert old & 0x3f00 == 0x3c00, hex(old)  # binary point 16
            difference = {'kind': 'register', 'address': '0x04904', 'left': f'0x{old:08x}', 'right': f'0x{new:08x}'}
            assert diff_tasks(left, right) == [difference] * (b != 16), (b, diff_tasks(left, right))
            expected += [(old, new)] * (b != 16)
        assert changed == expected, (b, changed)


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)

        def refusal(mil, blob, flags=H17):
            text = compile_mil(COMPILER, root, mil, blob, flags)
            assert isinstance(text, str), (flags, mil)
            return text

        digest = hashlib.sha256()
        for flags, ops in CASES:
            mil, blob, _ = program(ops)
            _, defaults = compile_mil(COMPILER, root, mil, blob, flags)
            for data in defaults:
                digest.update(data)
            for b in range(4, 32) if ops is PLAIN else (4, 20, 31):
                _, programs = compile_mil(COMPILER, root, requesting(mil, f'int32({b})'), blob, flags)
                check_programs(programs, defaults, b)
        assert digest.hexdigest() == DEFAULT_SHA256, digest.hexdigest()

        mil, blob, _ = program(PLAIN)
        # Leading zeros are still decimal.
        assert compile_mil(COMPILER, root, requesting(mil, 'int32(004)'), blob)[1] == \
            compile_mil(COMPILER, root, requesting(mil, 'int32(4)'), blob)[1]
        for value in INVALID:
            assert 'error [mil.import.invalid-binary-point]' in refusal(requesting(mil, value), blob), value
        for attribute in UNNAMED:
            text = refusal(mil.replace('[buildInfo = ', f'[{attribute}, buildInfo = '), blob)
            assert 'error [mil.import.invalid-binary-point]' in text, attribute
        operation = mil.replace('[name = string("y0")]', '[name = string("y0"), ANEBinaryPoint = int32(16)]')
        assert operation != mil
        assert 'error [mil.import.invalid-binary-point]' in refusal(operation, blob)
        for prefix, flags, (mil, blob, *_) in UNSUPPORTED:
            result = compile_mil(COMPILER, root, mil, blob, flags)
            assert not isinstance(result, str), (flags, mil, result)
            text = refusal(requesting(mil, 'int32(20)'), blob, flags)
            assert f'error [{prefix}.unsupported-binary-point]' in text, (flags, mil, text)
    print(f'H17 convolution binary point: PASS ({len(CASES)} programs, B 4-31, '
          f'{len(INVALID) + len(UNNAMED) + 1} invalid and {len(UNSUPPORTED)} unsupported requests refused)')


if __name__ == '__main__':
    main()
