"""MIL programs of fp16 convolution chains, and the compiler call the H17 convolution tests share."""
import json
import random
import shutil
import struct
import subprocess
from typing import NamedTuple

from timeouts import scaled_timeout

H17 = ('--target', 'H17', '--format', 'hwx')


class Conv(NamedTuple):
    kernel: int
    inputs: int
    outputs: int
    height: int
    width: int
    bias: bool = False
    activation: str = ''  # '', 'relu' or 'clip' (0 to 6)
    stride: int = 1
    groups: int = 1


def program(ops, seed=1, int8=False):
    """A chain as (MIL text, weight file, [(weights, bias) of each convolution] as bytes).

    ops are Conv, 'mean' over the surface and 'add' of the program input. int8 stores weights as codes with one scale.
    """
    source = random.Random(seed)
    blob, body, coefficients = bytearray(struct.pack('<II56x', 1, 2)), [], []

    def tensor(element, dims):
        return f'tensor<{element}, [{", ".join(map(str, dims))}]>'

    def stored(dims, data, element='fp16'):
        at = len(blob)
        blob.extend(struct.pack('<IIQQ40x', 0xDEADBEEF, 1 if element == 'fp16' else 4, len(data), at + 64) + data)
        blob.extend(bytes(-len(blob) % 64))
        return f'{tensor(element, dims)}(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64({at})))'

    def constant(kind, name, value):
        body.append(f'{kind} {name} = const()[name = string("{name}"), val = {value}];')

    def operation(name, call):
        body.append(f'{tensor("fp16", (1, *shape))} {name} = {call}[name = string("{name}")];')
        return name

    result, shape = 'x', (ops[0].inputs, ops[0].height, ops[0].width)
    inputs = tensor('fp16', (1, *shape))
    constant('string', 'pt', 'string("same")')
    constant(tensor('int32', (4,)), 'pd', tensor('int32', (4,)) + '([0, 0, 0, 0])')
    constant(tensor('int32', (2,)), 'dl', tensor('int32', (2,)) + '([1, 1])')
    for i, op in enumerate(ops):
        if op == 'mean':
            shape = (shape[0], 1, 1)
            constant(tensor('int32', (2,)), 'ax', tensor('int32', (2,)) + '([2, 3])')
            constant('bool', 'kd', 'bool(true)')
            result = operation(f'y{i}', f'reduce_mean(axes = ax, keep_dims = kd, x = {result})')
            continue
        if op == 'add':
            result = operation(f'y{i}', f'add(x = {result}, y = x)')
            continue
        assert shape == (op.inputs, op.height, op.width), (shape, op)
        shape = (op.outputs, -(-op.height // op.stride), -(-op.width // op.stride))
        dims = (op.outputs, op.inputs // op.groups, op.kernel, op.kernel)
        count = dims[0] * dims[1] * dims[2] * dims[3]
        if int8:
            weights = source.randbytes(count)
            body.append(f'{tensor("fp16", dims)} w{i} = constexpr_blockwise_shift_scale(data = '
                        f'{stored(dims, weights, "int8")}, scale = {stored((1, 1, 1, 1), struct.pack("<e", 2 ** -6))})'
                        f'[name = string("w{i}")];')
        else:
            weights = source.randbytes(2 * count)
            constant(tensor('fp16', dims), f'w{i}', stored(dims, weights))
        # One output keeps its bias in a register, which has to be finite.
        bias = source.randbytes(2 * op.outputs) if op.outputs > 1 else b'\x5b\x3a'
        if op.bias:
            constant(tensor('fp16', (op.outputs,)), f'b{i}', stored((op.outputs,), bias))
        coefficients.append((weights, bias if op.bias else b''))
        constant(tensor('int32', (2,)), f'st{i}', tensor('int32', (2,)) + f'([{op.stride}, {op.stride}])')
        constant('int32', f'gr{i}', f'int32({op.groups})')
        call = (f'conv({f"bias = b{i}, " if op.bias else ""}dilations = dl, groups = gr{i}, pad = pd, pad_type = pt, '
                f'strides = st{i}, weight = w{i}, x = {result})')
        result = operation(f'c{i}' if op.activation else f'y{i}', call)
        if op.activation == 'relu':
            result = operation(f'y{i}', f'relu(x = {result})')
        elif op.activation == 'clip':
            constant('fp16', f'lo{i}', 'fp16(0.0)')
            constant('fp16', f'hi{i}', 'fp16(6.0)')
            result = operation(f'y{i}', f'clip(alpha = lo{i}, beta = hi{i}, x = {result})')
    lines = '\n'.join('    ' + line for line in body)
    mil = (f'program(1.3)\n[buildInfo = dict<string, string>({{}})]\n{{\n  func main<ios18>({inputs} x) {{\n{lines}\n'
           f'  }} -> ({result});\n}}\n')
    return mil, bytes(blob), coefficients


def compile_mil(compiler, root, mil, blob, flags=H17):
    """(manifest, [HWX programs]) of a package, or the error text of a refusal, which must leave no package."""
    output = root / 'package'
    shutil.rmtree(output, ignore_errors=True)
    (root / 'weights.bin').write_bytes(blob)
    (root / 'model.mil').write_text(mil)
    result = subprocess.run([compiler, '--mil', str(root / 'model.mil'), '--model-root', str(root),
                             '--output', str(output), *flags],
                            capture_output=True, text=True, timeout=scaled_timeout(120))
    if result.returncode == 0:
        return (json.loads((output / 'manifest.json').read_text()),
                [path.read_bytes() for path in sorted(output.glob('program-*.hwx'))])
    assert result.returncode == 65 and not output.exists(), (result.returncode, result.stderr)
    return result.stderr
