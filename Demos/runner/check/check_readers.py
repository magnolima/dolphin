"""Run from the repository root after building reader_probe.dpr (see Demos/runner/README.md)."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open

SANDBOX = Path("output")
PROBE = SANDBOX / "reader_probe.exe"
DOLPHIN = Path("output/model/reddit-posts_gpu/model.safetensors")
QWEN = SANDBOX / "models/qwen2.5-0.5b-instruct-q8_0.gguf"


def equal(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"{label}: {str(actual)[:120]} != {str(expected)[:120]}")


class Dump:
    def __init__(self, model, work, header_only=False, reference=None):
        path = work / "dump.bin"
        self.header_only = header_only
        self.reference = reference
        command = [PROBE, model, path]
        if header_only:
            command.append("--header-only")
        elif reference is not None:
            command.append("--raw")
        subprocess.run(command, check=True)
        self.data = path.read_bytes()
        self.pos = 0

    def number(self):
        value, = struct.unpack_from("<q", self.data, self.pos)
        self.pos += 8
        return value

    def blob(self):
        length = self.number()
        start = self.pos
        self.pos += length
        if length < 0 or self.pos > len(self.data):
            raise AssertionError("Invalid probe record")
        return self.data[start:self.pos]

    def text(self):
        return self.blob().decode("utf-8")

    def tensors(self, expected):
        count = self.number()
        self.max_diff = 0.0
        equal(count, len(expected), "tensor count")
        for _ in range(count):
            name = self.text()
            dtype = self.text()
            shape = tuple(self.number() for _ in range(self.number()))
            offset, size = self.number(), self.number()
            if self.reference is not None:
                weight = self.reference.get_tensor(name)
                equal(size, weight.nbytes, name)
                data = memoryview(self.data)[self.pos:self.pos + size]
                self.pos += size
                actual = np.frombuffer(data, dtype=weight.dtype).reshape(shape)
                difference = np.max(np.abs(actual - weight), initial=0)
                self.max_diff = max(self.max_diff, float(difference))
                digest = hashlib.sha256(data).hexdigest()
            else:
                digest = None if self.header_only else self.text().lower()
            equal((dtype, shape, offset, size, digest), expected.pop(name), name)
        equal(self.pos, len(self.data), "end of dump")
        return count


def check_dolphin(work):
    with DOLPHIN.open("rb") as source:
        length, = struct.unpack("<Q", source.read(8))
        header = json.loads(source.read(length))
    expected = {}
    total = 0
    with safe_open(DOLPHIN, framework="numpy") as model:
        dump = Dump(DOLPHIN, work, reference=model)
        for name in model.keys():
            weight = model.get_tensor(name)
            offset = 8 + length + header[name]["data_offsets"][0]
            expected[name] = (model.get_slice(name).get_dtype(), weight.shape, offset,
                              weight.nbytes, hashlib.sha256(weight).hexdigest())
            total += weight.nbytes
        count = dump.tensors(expected)
        equal(dump.max_diff, 0.0, "max absolute difference")
    print(f"Dolphin PASS: {count} tensors, {total} bytes, max absolute difference {dump.max_diff:g}")


def check_gguf(path, work, header_only=False):
    dump = Dump(path, work, header_only)
    model = gguf.GGUFReader(str(path))
    equal(dump.number(), model.fields["GGUF.version"].contents(), "version")
    equal(dump.number(), model.alignment, "alignment")
    fields = {k: v for k, v in model.fields.items() if not k.startswith("GGUF.")}
    count = dump.number()
    equal(count, len(fields), "metadata count")
    for _ in range(count):
        key = dump.text()
        field = fields.pop(key)
        equal(dump.number(), field.types[0], key)
        equal(dump.number(), field.types[-1], key)
        equal(dump.number(), len(field.data), key)
        if field.types[-1] == gguf.GGUFValueType.STRING:
            for index in field.data:
                equal(dump.text(), bytes(field.parts[index]).decode("utf-8"), key)
        else:
            equal(dump.blob(), b"".join(bytes(field.parts[i]) for i in field.data), key)
    expected = {}
    total = 0
    for tensor in model.tensors:
        digest = None if header_only else hashlib.sha256(tensor.data).hexdigest()
        expected[tensor.name] = (tensor.tensor_type.name, tuple(tensor.shape),
                                 tensor.data_offset, tensor.n_bytes, digest)
        total += tensor.n_bytes
    detail = f"{total} bytes"
    if header_only:
        types = {t.tensor_type for t in model.tensors}
        largest = max(t.data_offset for t in model.tensors)
        detail = f"header only, {len(types)} types, max offset {largest}"
    print(f"{path.name} PASS: {dump.tensors(expected)} tensors, {detail}, {count} metadata fields")


def safefile(header, data):
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + data


def tensor(dtype, shape, start, end):
    return dict(dtype=dtype, shape=shape, data_offsets=[start, end])


def check_shards(work):
    # Deliberately include signed zero and a subnormal. Compare original bits.
    expected = {}
    mapping = {}
    for name, dtype, bits in [("a", "F16", [0x3C00, 0x8000]), ("b", "BF16", [0x3F80, 1])]:
        raw = np.array(bits, dtype="<u2").tobytes()
        path = work / f"{name}.safetensors"
        encoded = safefile({name: tensor(dtype, [2], 0, 4)}, raw)
        path.write_bytes(encoded)
        mapping[name] = path.name
        expected[name] = (dtype, (2,), len(encoded) - 4, 4, hashlib.sha256(raw).hexdigest())
    index = work / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": mapping}))
    Dump(index, work).tensors(expected)
    print("Sharded SafeTensors PASS: F16 and BF16")


def gguf_fixture(*, version=2, alignment=64, dims=(32,), dtype=8, offset=0):
    key = b"general.alignment"
    header = struct.pack("<4sIQQ", b"GGUF", version, 1, 1)
    header += struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, alignment)
    header += struct.pack("<Q1sI", 1, b"x", len(dims))
    header += struct.pack(f"<{len(dims)}QIQ", *dims, dtype, offset)
    return header + bytes(-len(header) % 64) + bytes(34)


def check_failures(work):
    valid = gguf_fixture()
    sample = work / "alignment64.gguf"
    sample.write_bytes(valid)
    check_gguf(sample, work)
    cases = {
        "magic.gguf": bytes(24),
        "version.gguf": gguf_fixture(version=4),
        "short_key.gguf": valid[:34],
        "key_size.gguf": valid[:24] + bytes([255]) * 8,
        "alignment.gguf": gguf_fixture(alignment=3),
        "zero_alignment.gguf": gguf_fixture(alignment=0),
        "rank.gguf": gguf_fixture(dims=(32,) * 5),
        "overflow.gguf": gguf_fixture(dims=(32, 2**62)),
        "block.gguf": gguf_fixture(dims=(33,)),
        "type.gguf": gguf_fixture(dtype=999),
        "offset.gguf": gguf_fixture(offset=1),
        "past_end.gguf": gguf_fixture(offset=2**63 - 64),
        "short.gguf": valid[:-1],
        "short.safetensors": bytes(5),
        "header.safetensors": struct.pack("<Q", 2**63 - 1),
        "shape.safetensors": safefile({"a": tensor("F16", [-1], 0, 0)}, b""),
        "overflow.safetensors": safefile({"a": tensor("F32", [2**62], 0, 4)}, bytes(4)),
        "missing.safetensors": safefile({"a": {}}, b""),
        "type.safetensors": safefile({"a": tensor("ZZ", [1], 0, 4)}, bytes(4)),
        "gap.safetensors": safefile({"a": tensor("F32", [1], 4, 8)}, bytes(8)),
        "overlap.safetensors": safefile({k: tensor("F32", [1], 0, 4) for k in "ab"}, bytes(8)),
        "size.safetensors": safefile({"a": tensor("F32", [1], 0, 4)}, bytes(3)),
        "unclaimed.safetensors": safefile({"a": tensor("F32", [1], 0, 4)}, bytes(5)),
    }
    for name, mapping in [
        ("traversal", {"a": "../a.safetensors"}),
        ("missing", {"b": "a.safetensors"}),
        ("swapped", {"a": "b.safetensors", "b": "a.safetensors"}),
    ]:
        cases[name + ".safetensors.index.json"] = json.dumps({"weight_map": mapping}).encode()
    for name, data in cases.items():
        path = work / name
        path.write_bytes(data)
        result = subprocess.run([PROBE, path, work / "bad.bin"], capture_output=True)
        if result.returncode != 1 or not result.stderr.startswith(b"EWeightFormat:"):
            raise AssertionError(f"{name}: exit {result.returncode}, {result.stderr!r}")
    print(f"Rejected malformed inputs PASS: {len(cases)} cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-gguf", type=Path, help="Optional header-only comparison")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=SANDBOX) as folder:
        work = Path(folder)
        check_dolphin(work)
        check_gguf(QWEN, work)
        check_shards(work)
        check_failures(work)
        if args.extra_gguf:
            check_gguf(args.extra_gguf, work, header_only=True)
