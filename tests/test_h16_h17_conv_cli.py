#!/usr/bin/env python3
"""Check executable HWX packages (dense and sparse stride-2), linked DRAM chains
and concrete refusal boundaries."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'research'))
from mint_oracles import blob, half_payload, parse_hwx  # noqa: E402
from h13_td import diff_tasks  # noqa: E402

COMPILER = str(Path(sys.argv[1]).resolve())
TARGET = sys.argv[2]
ISA = {'H16G': 'h16', 'H17': 'h17'}[TARGET]


def compile_case(root, name, mil, extra=()):
    source = root / f'{name}.mil'
    source.write_text(mil)
    output = root / name
    result = subprocess.run([COMPILER, '--mil', str(source), '--model-root', str(root),
                             '--target', TARGET, '--format', 'hwx', '--output', str(output),
                             *extra], capture_output=True, text=True, timeout=120)
    return result, output


def main():
    count = 0
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for path in sorted((ROOT / 'research/oracles' / ISA).glob('conv_desc_*.json')):
            oracle = json.loads(path.read_text())
            if len(oracle['task_descriptors']) != 1:
                continue
            (root / 'weights.bin').write_bytes(blob(half_payload(oracle['weights']['payload_bytes'] // 2)))
            if path.stem in ('conv_desc_pw_c1024_n1024_s14', 'conv_desc_pw_c1024_n1024_s28'):
                continue  # output-channel split: two tasks, filtered by the count above
            result, output = compile_case(root, path.stem, oracle['mil'])
            assert result.returncode == 0, (path.stem, result.stderr)
            manifest = json.loads((output / 'manifest.json').read_text())
            assert manifest['target'] == TARGET and manifest['artifactFormat'] == 'hwx'
            assert manifest['deviceValidated'] is False
            assert len(manifest['programs']) == 1
            assert manifest['programs'][0]['encoder'] == 'h16-h17-formula-conv'
            got = parse_hwx((output / 'program-0.hwx').read_bytes(), ISA)
            assert not got['task_decode_errors'], got['task_decode_errors']
            diffs = diff_tasks(got['task_descriptors'][0], oracle['task_descriptors'][0])
            assert all(d['kind'] == 'header' and d['index'] == 1 for d in diffs), (path.name, diffs)
            assert got['kernel_section']['sha256'] == oracle['kernel_section']['sha256'], path.name
            assert got['constant_section']['nonzero_bytes'] == 0, path.name
            assert got['program_descriptor']['task_count'] == 1
            assert got['tensor_descriptors'] == oracle['tensor_descriptors'], path.name
            assert task_prologue((output / 'program-0.hwx').read_bytes()) == PROLOGUE, path.name
            # Check the kernel relocation's section, width and operand. H17
            # elementwise constants use a different relocation target.
            data = (output / 'program-0.hwx').read_bytes()
            import struct
            cursor = 32
            sections = []
            for _ in range(struct.unpack_from('<I', data, 16)[0]):
                command, length = struct.unpack_from('<II', data, cursor)
                if command == 0x19:
                    for i in range(struct.unpack_from('<I', data, cursor + 64)[0]):
                        at = cursor + 72 + i * 80
                        sections.append((data[at:at+16].split(b'\0')[0], at))
                cursor += length
            text = next(at for name, at in sections if name == b'__text')
            kern_index = next(i+1 for i, (name, _) in enumerate(sections) if name == b'__kern_0')
            reloc, nreloc = struct.unpack_from('<II', data, text + 56)
            assert nreloc == 1
            address, target = struct.unpack_from('<II', data, reloc)
            assert target == 0x07000000 | kern_index, (TARGET, hex(target), kern_index)
            assert address < got['task_descriptors'][0]['size_bytes'] + 16
            count += 1
        # Changing user weights must change __KERN_0, not the descriptor or
        # the zero __const allocation. This detects accidental template replay.
        oracle = json.loads((ROOT / f'research/oracles/{ISA}/conv_desc_cmp_pw_c64_n64_s64.json').read_text())
        changed = bytearray(half_payload(4096))
        changed[0:2] = b'\x00\x34'
        import struct
        valid = bytearray(128 + len(changed))
        struct.pack_into('<II', valid, 0, 1, 2)
        struct.pack_into('<IIQQ', valid, 64, 0xDEADBEEF, 1, len(changed), 128)
        valid[128:] = changed
        (root / 'weights.bin').write_bytes(valid)
        result, output = compile_case(root, 'nonuniform', oracle['mil'])
        assert result.returncode == 0, result.stderr
        got = parse_hwx((output / 'program-0.hwx').read_bytes(), ISA)
        assert got['kernel_section']['sha256'] == hashlib.sha256(changed).hexdigest()
        assert got['constant_section']['nonzero_bytes'] == 0
        # No output directory may appear after any refusal.
        biased = oracle['mil'].replace('    tensor<fp16, [1, 64, 64, 64]> y = conv(',
            '    tensor<fp16, [64]> b = const()[name = string("b"), val = tensor<fp16, [64]>(' + str([0] * 64) + ')];\n'
            '    tensor<fp16, [1, 64, 64, 64]> y = conv(bias = b, ')
        assert biased != oracle['mil']
        result, output = compile_case(root, 'biased', biased)
        assert result.returncode == 0, result.stderr
        assert parse_hwx((output / 'program-0.hwx').read_bytes(), ISA)['task_descriptors'][0]['blocks']['0x04900']['words']['0x04904'] == '0x00103c10'
        neighbours = {
            'valid': (oracle['mil'].replace('string("same")', 'string("valid")'), (), 'SAME'),
            'dilated': (oracle['mil'].replace('tensor<int32, [2]>([1, 1])', 'tensor<int32, [2]>([2, 2])'), (), 'SAME'),
            'linked': (oracle['mil'], ('--schedule', 'linked'), 'two or more convolutions'),
            'linked-l2': (oracle['mil'], ('--schedule', 'linked-l2'),
                          'needs two or more convolutions' if TARGET == 'H16G'
                          else 'H16G also accepts'),
            'anec': (oracle['mil'], ('--format', 'anec'), 'HWX' if TARGET == 'H16G' else 'hwx'),
        }
        for name, (mil, extra, diagnostic) in neighbours.items():
            result, output = compile_case(root, f'refuse-{name}', mil, extra)
            assert result.returncode != 0 and diagnostic in result.stderr, (name, result.stderr)
            assert not output.exists(), name
        linked_chain(root)
        if TARGET == 'H17':
            h17_pe_reduce_slices(root)
    print(f'{TARGET} conv CLI PASS: {count} kernel packages (dense and sparse), bias, nonuniform weights, '
          f'linked DRAM chain, padding/dilation/schedule/format refusals')


def linked_chain(root):
    """A three-layer chain (sparse stride-2 depthwise, then two 1x1) compiles
    per-op and linked; the linked object carries the same kernels back to back,
    one task per layer and a scratch-backed descriptor."""
    import random
    import struct
    rng = random.Random(7)
    shapes = [('W0', [64, 1, 3, 3], 2, 64, 'x', [1, 64, 112, 112], [1, 64, 56, 56]),
              ('W1', [128, 64, 1, 1], 1, 1, 'r0', None, [1, 128, 56, 56]),
              ('W2', [128, 128, 1, 1], 1, 1, 'r1', None, [1, 128, 56, 56])]
    blob_bytes = bytearray(struct.pack('<II', 1, 2) + bytes(56))
    body = []
    for i, (w, shape, stride, groups, src, _, out) in enumerate(shapes):
        n = shape[0] * shape[1] * shape[2] * shape[3]
        values = b''.join(struct.pack('<e', rng.choice([0.0, -0.0, 0.25, -0.5, 0.125]) if i == 0
                                      else rng.randint(-8, 8) / 64) for _ in range(n))
        meta = len(blob_bytes)
        blob_bytes += struct.pack('<IIQQ', 0xDEADBEEF, 1, len(values), meta + 64) + bytes(40) + values
        blob_bytes += bytes((-len(blob_bytes)) % 64)
        t = 'tensor<fp16, [' + ', '.join(map(str, shape)) + ']>'
        o = 'tensor<fp16, [' + ', '.join(map(str, out)) + ']>'
        body += [f'    string p{i} = const()[name = string("p{i}"), val = string("same")];',
                 f'    tensor<int32, [2]> s{i} = const()[name = string("s{i}"), val = tensor<int32, [2]>([{stride}, {stride}])];',
                 f'    tensor<int32, [4]> d{i} = const()[name = string("d{i}"), val = tensor<int32, [4]>([0, 0, 0, 0])];',
                 f'    tensor<int32, [2]> l{i} = const()[name = string("l{i}"), val = tensor<int32, [2]>([1, 1])];',
                 f'    int32 g{i} = const()[name = string("g{i}"), val = int32({groups})];',
                 f'    {t} {w} = const()[name = string("{w}"), val = {t}(BLOBFILE(path = string("@model_path/chain.bin"), offset = uint64({meta})))];',
                 f'    {o} c{i} = conv(dilations = l{i}, groups = g{i}, pad = d{i}, pad_type = p{i}, strides = s{i}, weight = {w}, x = {src})[name = string("c{i}")];',
                 f'    {o} r{i} = relu(x = c{i})[name = string("r{i}")];']
    (root / 'chain.bin').write_bytes(blob_bytes)
    mil = ('program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
           '  func main<ios18>(tensor<fp16, [1, 64, 112, 112]> x) {\n' + '\n'.join(body) +
           '\n  } -> (r2);\n}\n')
    result, perop = compile_case(root, 'chain-perop', mil)
    assert result.returncode == 0, result.stderr
    result, linked = compile_case(root, 'chain-linked', mil, ('--schedule', 'linked'))
    assert result.returncode == 0, result.stderr
    manifest = json.loads((linked / 'manifest.json').read_text())
    assert manifest['schedule'] == 'linked' and len(manifest['programs']) == 1
    assert manifest['programs'][0]['taskDescriptors'] == 3
    assert manifest['scratch']['bytes'] > 0 and manifest['scratch']['channel'] == 3
    got = parse_hwx((linked / 'program-0.hwx').read_bytes(), ISA)
    assert not got['task_decode_errors'], got['task_decode_errors']
    assert got['program_descriptor']['task_count'] == 3
    assert task_prologue((linked / 'program-0.hwx').read_bytes()) == PROLOGUE
    kernels = b''
    for i in range(3):
        data = (perop / f'program-{i}.hwx').read_bytes()
        section = parse_hwx(data, ISA)['kernel_section']
        kernels += kernel_bytes(data)
        assert len(kernel_bytes(data)) >= section['size']
    assert hashlib.sha256(kernel_bytes((linked / 'program-0.hwx').read_bytes())).hexdigest() == \
        hashlib.sha256(kernels).hexdigest()
    tasks = got['task_descriptors']
    # Sparse stride-2 kernel on the first task; DRAM edges between tasks.
    assert tasks[0]['blocks']['0x04900']['words']['0x04900'] == ('0x10000182' if TARGET == 'H17' else '0x00000182')
    for i in (1, 2):
        assert int(tasks[i]['blocks']['0x04d00']['words']['0x04d00'], 16) == 0x20000021 | i << 16
        assert int(tasks[i - 1]['blocks']['0x05100']['words']['0x05100'], 16) & 0xff == \
            (0xe1 if TARGET == 'H17' else 0xf1)


def h17_pe_reduce_slices(root):
    """Multi-pass H17 PE reductions above 384 channels split into <= 384-channel
    tasks both standalone and inside a linked conv -> reduce_mean -> classifier."""
    import struct
    for c, h, w, want_slices in ((64, 7, 7, [64]), (384, 7, 7, [384]),
                                 (512, 7, 7, [384, 128]),
                                 (1024, 7, 7, [384, 384, 256]),
                                 (1024, 8, 8, [384, 384, 256])):
        mil = (
            'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            f'  func main<ios18>(tensor<fp16, [1, {c}, {h}, {w}]> x) {{\n'
            '    tensor<int32, [2]> ax = const()[name = string("ax"), val = tensor<int32, [2]>([2, 3])];\n'
            '    bool kd = const()[name = string("kd"), val = bool(true)];\n'
            f'    tensor<fp16, [1, {c}, 1, 1]> y = reduce_mean(axes = ax, keep_dims = kd, x = x)[name = string("y")];\n'
            '  } -> (y);\n}\n')
        result, output = compile_case(root, f'reduce-c{c}-{h}x{w}', mil)
        assert result.returncode == 0, (c, h, w, result.stderr)
        got = parse_hwx((output / 'program-0.hwx').read_bytes(), ISA)
        assert not got['task_decode_errors'], got['task_decode_errors']
        tasks = got['task_descriptors']
        assert len(tasks) == len(want_slices), (c, len(tasks), want_slices)
        assert got['program_descriptor']['task_count'] == len(want_slices)
        c0 = 0
        in_plane = h * ((2 * w + 63) & ~63)
        for idx, sc in enumerate(want_slices):
            w0 = tasks[idx]['blocks']['0x00000']['words']
            w41 = tasks[idx]['blocks']['0x04100']['words']
            w4d = tasks[idx]['blocks']['0x04d00']['words']
            w51 = tasks[idx]['blocks']['0x05100']['words']
            assert int(w0['0x0000c'], 16) == sc
            assert (int(w0['0x00044'], 16) >> 4) == 0  # peTile.m == 0
            assert int(w4d['0x04d10'], 16) == c0 * in_plane
            assert int(w51['0x05108'], 16) == c0 * 64
            assert int(w41['0x04104'], 16) == (0x500172 if idx == 0 else 0x400142)
            c0 += sc

    # Linked conv 512->1024 7x7 -> reduce_mean -> 1024->1000 classifier.
    blob_bytes = bytearray(struct.pack('<II', 1, 2) + bytes(56))
    offsets = []
    for n in (1024 * 512, 1024, 1000 * 1024, 1000):
        meta = len(blob_bytes)
        offsets.append(meta)
        payload = bytes(2 * n)
        blob_bytes += struct.pack('<IIQQ', 0xDEADBEEF, 1, len(payload), meta + 64) + bytes(40) + payload
        blob_bytes += bytes((-len(blob_bytes)) % 64)
    (root / 'pooled_cls.bin').write_bytes(blob_bytes)
    mil = (
        'program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
        '  func main<ios18>(tensor<fp16, [1, 512, 7, 7]> x) {\n'
        '    tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([1, 1])];\n'
        '    string pt = const()[name = string("pt"), val = string("same")];\n'
        '    tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n'
        '    tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];\n'
        '    int32 gr = const()[name = string("gr"), val = int32(1)];\n'
        f'    tensor<fp16, [1024, 512, 1, 1]> w1 = const()[name = string("w1"), val = tensor<fp16, [1024, 512, 1, 1]>(BLOBFILE(path = string("@model_path/pooled_cls.bin"), offset = uint64({offsets[0]})))];\n'
        f'    tensor<fp16, [1024]> b1 = const()[name = string("b1"), val = tensor<fp16, [1024]>(BLOBFILE(path = string("@model_path/pooled_cls.bin"), offset = uint64({offsets[1]})))];\n'
        '    tensor<fp16, [1, 1024, 7, 7]> c1 = conv(bias = b1, dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = w1, x = x)[name = string("c1")];\n'
        '    tensor<int32, [2]> ax = const()[name = string("ax"), val = tensor<int32, [2]>([2, 3])];\n'
        '    bool kd = const()[name = string("kd"), val = bool(true)];\n'
        '    tensor<fp16, [1, 1024, 1, 1]> p = reduce_mean(axes = ax, keep_dims = kd, x = c1)[name = string("p")];\n'
        f'    tensor<fp16, [1000, 1024, 1, 1]> w2 = const()[name = string("w2"), val = tensor<fp16, [1000, 1024, 1, 1]>(BLOBFILE(path = string("@model_path/pooled_cls.bin"), offset = uint64({offsets[2]})))];\n'
        f'    tensor<fp16, [1000]> b2 = const()[name = string("b2"), val = tensor<fp16, [1000]>(BLOBFILE(path = string("@model_path/pooled_cls.bin"), offset = uint64({offsets[3]})))];\n'
        '    tensor<fp16, [1, 1000, 1, 1]> y = conv(bias = b2, dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = w2, x = p)[name = string("y")];\n'
        '  } -> (y);\n}\n')
    result, linked = compile_case(root, 'pooled-cls-linked', mil, ('--schedule', 'linked'))
    assert result.returncode == 0, result.stderr
    manifest = json.loads((linked / 'manifest.json').read_text())
    layers = manifest['programs'][0]['layers']
    assert [l['taskDescriptors'] for l in layers] == [1, 3, 3], layers
    got = parse_hwx((linked / 'program-0.hwx').read_bytes(), ISA)
    assert not got['task_decode_errors'], got['task_decode_errors']
    tasks = got['task_descriptors']
    assert len(tasks) == 7
    # Pool tasks 1..3: 384, 384, 256 channels; tasks 2..3 serialize via waitPe22.
    assert [int(tasks[i]['blocks']['0x00000']['words']['0x0000c'], 16) for i in (1, 2, 3)] == [384, 384, 256]
    assert int(tasks[1]['blocks']['0x04100']['words']['0x04104'], 16) == 0x162
    assert int(tasks[2]['blocks']['0x04100']['words']['0x04104'], 16) == 0x400162
    assert int(tasks[3]['blocks']['0x04100']['words']['0x04104'], 16) == 0x400162
    # Classifier tasks 4..6 follow the last pool task ID and wait on PE.
    for tid in (4, 5, 6):
        assert int(tasks[tid]['blocks']['0x04d00']['words']['0x04d00'], 16) == (0x20000021 | tid << 16)
        assert int(tasks[tid]['blocks']['0x04100']['words']['0x04104'], 16) == 0x400142


    # The clip table does not fit in the wide 1x1 kernels. Its own NE
    # task flips the scratch region the pool reads, including every slice.
    clip = ('    fp16 lo = const()[name = string("lo"), val = fp16(0.0)];\n'
            '    fp16 hi = const()[name = string("hi"), val = fp16(6.0)];\n'
            '    tensor<fp16, [1, 1024, 7, 7]> r = clip(alpha = lo, beta = hi, x = c1)[name = string("r")];\n')
    mil = mil.replace('x = c1)', 'x = r)').replace('    bool kd', clip + '    bool kd')
    result, linked = compile_case(root, 'clipped-pooled-cls', mil, ('--schedule', 'linked'))
    assert result.returncode == 0, result.stderr
    program = json.loads((linked / 'manifest.json').read_text())['programs'][0]
    assert [l['taskDescriptors'] for l in program['layers']] == [2, 3, 3]
    data = (linked / 'program-0.hwx').read_bytes()
    tasks = parse_hwx(data, ISA)['task_descriptors']
    regs = [{int(a, 16): int(v, 16) for b in t['blocks'].values() for a, v in b['words'].items()} for t in tasks]
    assert len(regs) == 8 and regs[0][0x5108] == regs[1][0x4d10] == 0
    assert regs[1][0x5614] == 128 and regs[1][0x5618] == 2 * 513 * 1024
    assert regs[1][0x5108] == program['scratchBytes'] // 2 == regs[2][0x4d10]
    assert all(t[0x4d10] == 0 for t in regs[5:])


# The first 16 task-stream bytes: the H16 prologue (u32 1, twelve zero bytes)
# on H16G, sixteen zero bytes on H17.
PROLOGUE = (b'\x01' if TARGET == 'H16G' else b'\x00') + bytes(15)


def task_prologue(data):
    """The first 16 bytes of the __TEXT/__text task stream of an HWX object."""
    import struct
    cursor = 32
    for _ in range(struct.unpack_from('<I', data, 16)[0]):
        command, length = struct.unpack_from('<II', data, cursor)
        if command == 0x19:
            for i in range(struct.unpack_from('<I', data, cursor + 64)[0]):
                at = cursor + 72 + i * 80
                if data[at:at + 16].split(b'\0')[0] == b'__text':
                    offset = struct.unpack_from('<I', data, at + 48)[0]
                    return data[offset:offset + 16]
        cursor += length
    raise AssertionError('no __text section')


def kernel_bytes(data):
    """The __KERN_0/__kern_0 section bytes of an HWX object."""
    import struct
    cursor = 32
    for _ in range(struct.unpack_from('<I', data, 16)[0]):
        command, length = struct.unpack_from('<II', data, cursor)
        if command == 0x19:
            for i in range(struct.unpack_from('<I', data, cursor + 64)[0]):
                at = cursor + 72 + i * 80
                if data[at:at + 16].split(b'\0')[0] == b'__kern_0':
                    size, offset = struct.unpack_from('<QI', data, at + 40)
                    return data[offset:offset + size]
        cursor += length
    raise AssertionError('no __kern_0 section')


if __name__ == '__main__':
    main()
