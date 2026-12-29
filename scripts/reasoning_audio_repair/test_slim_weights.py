import json
import os
import struct
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

from . import slim_weights as slim
from . import weight_header
from .common import Rejected, sha


def fixture():
    arrays = [
        ("block.0.A_log", "F32", [2], struct.pack("<2f", -0.0, 1.234567)),
        ("vision_tower.x", "BF16", [1], b"\xff\xff"),
        ("block.0.dt_bias", "F32", [3], struct.pack("<3f", 0.125, -1.5, 1 + 2 ** -11)),
        ("model.visual.layer", "F16", [2], b"\x00\x7c\x00\x7c"),
        ("tokens", "BF16", [2, 2], struct.pack("<4H", 0x3f80, 0xc000, 0x8000, 0x3380)),
    ]
    meta, data = {}, bytearray()
    for key, dtype, shape, raw in arrays:
        meta[key] = {"shape": shape, "dtype": dtype, "data_offsets": [len(data), len(data) + len(raw)]}
        data.extend(raw)
    body = json.dumps(meta, sort_keys=True).encode()
    return struct.pack("<Q", len(body)) + body + bytes(data)


def reference(blob, size=4, expected=None):
    with tempfile.TemporaryFile() as f:
        f.write(blob)
        f.flush()
        fd = f.fileno()
        inventory = weight_header.read_header(fd)
        return slim.reference(fd, inventory, expected or sha(blob), size)


class CastTests(unittest.TestCase):
    def test_literal_half_and_exact_float32(self):
        values = reference(fixture())
        self.assertEqual([w.name for w in values], ["block.0.A_log", "block.0.dt_bias", "tokens"])
        self.assertEqual([w.target for w in values], ["F32", "F16", "F16"])
        self.assertEqual([w.digest for w in values], [
            sha(struct.pack("<2f", -0.0, 1.234567)),
            sha(struct.pack("<3e", 0.125, -1.5, 1.0)),
            sha(struct.pack("<4e", 1, -2, -0.0, 2 ** -24)),
        ])
        self.assertEqual(values[-1].shape, (2, 2))

    def test_exhaustive_bfloat16_values(self):
        source = bytearray()
        expected = bytearray()
        for word in range(65536):
            if (word & 0x7fff) >= 0x4780:
                continue
            value, = struct.unpack("<f", struct.pack("<I", word << 16))
            source.extend(struct.pack("<H", word))
            expected.extend(struct.pack("<e", value))
        self.assertEqual(bytes(slim.cpu_cast(source, "BF16", "F16")), expected)

    def test_missing_or_invalid_precision(self):
        for source, raw in (("BF16", 0x7f80), ("BF16", 0x7fc1), ("BF16", 0x4780), ("F16", 0xfc00)):
            with self.assertRaises(Rejected):
                slim.cpu_cast(struct.pack("<H", raw), source, "F16")
        with self.assertRaises(Rejected):
            slim.cpu_cast(b"1234", "F32", "BF16")

    def test_all_bytes_authenticated_including_omissions(self):
        blob = fixture()
        altered = bytearray(blob)
        altered[-26] ^= 1
        with self.assertRaisesRegex(Rejected, "weight_digest"):
            reference(bytes(altered), expected=sha(blob))

    def test_bounded_reads_and_partial_final_chunk(self):
        blob = fixture()
        with patch.object(os, "pread", wraps=os.pread) as read:
            a = reference(blob, 8)
        length = len(blob) - 34
        reads = [(c.args[1], c.args[2]) for c in read.call_args_list if c.args[2] >= length]
        self.assertEqual(sum(n for n, _ in reads), 34)
        self.assertLessEqual(max(n for n, _ in reads), 8)
        self.assertEqual(a, reference(blob, slim.BLOCK))
        for size in (0, 3, 10, slim.BLOCK + 4, False):
            with self.assertRaises(Rejected):
                reference(blob, size)

    def test_identity_binds_shape_source_destination_and_order(self):
        a, b, c = reference(fixture())
        proof = slim.identity([a, b, c])
        for rows in ([b, a, c], [a, b, replace(c, shape=(4,))], [a, b, replace(c, source="F16")],
                     [a, b, replace(c, target="F32")], [a, b, replace(c, digest="a" * 64)]):
            self.assertNotEqual(slim.identity(rows), proof)


class MaterializationTests(unittest.TestCase):
    def setUp(self):
        self.weights = reference(fixture())
        self.mapping = {w.name: w for w in reversed(self.weights)}
        self.mapping["model.visual.extra"] = object()
        self.mapping["vision_tower.extra"] = object()

    def cast(self, weight, **overrides):
        return slim.materialize(self.mapping, self.weights, lambda name: not name.endswith("A_log"),
                                lambda value, spec: replace(value, **overrides) if spec.name == weight else value,
                                lambda value, spec: value.digest)

    def test_consumes_each_input_once_and_restores_mapping_order(self):
        original = list(self.mapping)[:3]
        seen = []

        def cast(value, spec):
            self.assertNotIn(spec.name, self.mapping)
            self.assertEqual(len(self.mapping), 2 - len(seen))
            seen.append(spec.size)
            return value

        result = slim.materialize(self.mapping, self.weights, lambda n: not n.endswith("A_log"),
                                  cast, lambda value, spec: value.digest)
        self.assertEqual(seen, sorted(seen, reverse=True))
        self.assertEqual(list(result), original)
        self.assertFalse(self.mapping)

    def test_unexpected_tensor(self):
        self.mapping["addon"] = object()
        with self.assertRaisesRegex(Rejected, "tensor_inventory"):
            self.cast("tokens")

    def test_missing_tensor(self):
        del self.mapping["tokens"]
        with self.assertRaisesRegex(Rejected, "tensor_inventory"):
            self.cast("tokens")

    def test_runtime_rule_drift(self):
        with self.assertRaisesRegex(Rejected, "runtime_predicate"):
            slim.materialize(self.mapping, self.weights, lambda _: True, None, None)

    def test_byte_drift(self):
        with self.assertRaisesRegex(Rejected, "cast_mismatch"):
            self.cast("tokens", digest="f" * 64)

    def test_shape_drift(self):
        with self.assertRaisesRegex(Rejected, "cast_mismatch"):
            self.cast("tokens", shape=(4,))


if __name__ == "__main__":
    unittest.main()
