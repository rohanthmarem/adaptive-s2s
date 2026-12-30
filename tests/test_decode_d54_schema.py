import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.decode_d54 import audit
from scripts.decode_d54.schema import Metadata


def integer(kind, value):
    return struct.pack("<" + kind, value)


class Tables:
    def __init__(self):
        self.data = bytearray(b"\0\0\0\0ORTM")
        self.payloads = []

    def align(self, width, offset=0):
        self.data.extend(b"\0" * (-(len(self.data) + offset) % width))

    def link(self, field, target):
        addr = target()
        struct.pack_into("<I", self.data, field, addr - field)

    def table(self, fields):
        def write():
            count = max(fields) + 1
            self.align(2)
            vtable = len(self.data)
            self.data.extend(struct.pack("<HH", 4 + count * 2, 8 + count * 8))
            for i in range(count):
                self.data.extend(integer("H", (i + 1) * 8 if i in fields else 0))
            self.align(8)
            table = len(self.data)
            self.data.extend(integer("i", table - vtable) + b"\0" * (4 + count * 8))
            for i, value in fields.items():
                at = table + (i + 1) * 8
                if callable(value):
                    self.link(at, value)
                else:
                    self.data[at:at + len(value)] = value
            return table
        return write

    def vector(self, entries):
        def write():
            self.align(4)
            at = len(self.data)
            self.data.extend(integer("I", len(entries)) + b"\0" * (4 * len(entries)))
            for i, entry in enumerate(entries):
                self.link(at + 4 + 4 * i, entry)
            return at
        return write

    def raw(self, data, width=1, *, string=False, payload=False):
        def write():
            self.align(max(4, width), 4)
            at = len(self.data)
            self.data.extend(integer("I", len(data) // width) + data)
            if string:
                self.data.append(0)
            if payload:
                self.payloads.append((at + 4, at + 4 + len(data)))
            return at
        return write

    def string(self, text):
        return self.raw(text.encode(), string=True)

    def names(self, labels):
        return self.vector([self.string(label) for label in labels])

    def ints(self, values):
        return self.raw(struct.pack("<" + "q" * len(values), *values), 8)

    def port(self, name, dims):
        def dimension(d):
            value = {0: b"\x02", 2: self.string(d)} if type(d) is str else {0: b"\x01", 1: integer("q", d)}
            return self.table({0: self.table(value)})
        shape = self.table({0: self.vector([dimension(d) for d in dims])})
        tensor = self.table({0: integer("i", 1), 1: shape})
        return self.table({0: self.string(name), 2: self.table({1: b"\x01", 2: tensor})})

    def node(self, i, op, inputs, out, attrs=()):
        return self.table({3: integer("i", 13), 4: integer("I", i), 5: self.string(op),
                           8: self.names(inputs), 9: self.names([out]), 10: self.vector(attrs)})

    def model(self, *, version="6", external=-1, output="v_cross", perm=(0, 1, 3, 2, 4),
              raw_size=16, rewrite=False, subgraph=False):
        layout = self.table({0: self.string("layout"), 2: self.ints([5]), 3: integer("i", 7),
                             4: self.raw(struct.pack("<5q", 1, 1, -1, 2, 4))})
        weight = self.table({0: self.string("weights"), 2: self.ints([4]), 3: integer("i", 1),
                             4: self.raw(b"x" * raw_size, payload=True), 6: integer("q", external)})
        attr = self.table({0: self.string("perm"), 2: integer("i", 5 if subgraph else 7), 9: self.ints(perm)})
        ports = [self.port("memory", (1, "seq", 8)), self.port("k_cross", (1, 1, 2, "seq", 4)),
                 self.port(output, (1, 1, 2, "seq", 4))]
        nodes = [self.node(2, "Identity", ["k_cross"], output),
                 self.node(0, "Reshape", ["memory", "layout"], "heads"),
                 self.node(1, "Transpose", ["heads"], "k_cross", [attr])]
        fields = {0: self.vector([weight, layout]), 1: self.vector(ports), 2: self.vector(nodes),
                  5: self.names(["memory"]), 6: self.names(["k_cross", output])}
        if rewrite:
            fields[8] = self.table({0: self.vector([self.table({0: self.string("runtime")})])})
        opsets = self.vector([self.table({1: integer("q", 13)})])
        model = self.table({1: opsets, 7: self.table(fields)})
        self.link(0, self.table({0: self.string(version), 1: model}))
        return bytes(self.data)


def inspect(raw):
    with tempfile.TemporaryFile() as f:
        f.write(raw)
        f.flush()
        return audit.inspect(f)


class Schema(unittest.TestCase):
    def test_static_graph_versions_and_shuffled_order(self):
        for version in ("5", "6"):
            result = inspect(Tables().model(version=version))
            self.assertEqual(result["decision"], "structural_pass")
            self.assertEqual(result["format"], version)
            self.assertEqual(result["live_nodes"], 3)

    def test_initializer_payload_outside_structural_reads(self):
        tables, reads = Tables(), []

        class Monitor(Metadata):
            def read(self, at, size):
                reads.append((at, at + size))
                return super().read(at, size)

        with patch.object(audit, "Metadata", Monitor):
            inspect(tables.model())
        self.assertTrue(tables.payloads and reads)
        self.assertFalse(any(a < d and c < b for a, b in reads for c, d in tables.payloads))

    def test_version_external_payload_alias_subgraph_and_malformed_storage(self):
        for opt in (dict(version="7"), dict(external=0), dict(output="replacement"), dict(subgraph=True),
                    dict(raw_size=15)):
            with self.subTest(opt=opt), self.assertRaises(ValueError):
                inspect(Tables().model(**opt))

    def test_unknown_rewrites_and_bad_axis_are_vetoes(self):
        for opt in (dict(rewrite=True), dict(perm=(0, 1, 2, 3, 4))):
            self.assertEqual(inspect(Tables().model(**opt))["decision"], "veto_unresolved")

    def test_corruption_does_not_issue_an_outcome(self):
        raw = Tables().model()
        for broken in (b"", raw[:120], raw[:4] + b"ONNX" + raw[8:], b"\xff" * 4 + raw[4:]):
            with self.assertRaises(ValueError):
                inspect(broken)

    def test_only_registered_graph_opens_and_binding_is_rechecked(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = Path(tmp).resolve() / "synthetic"
            data = Tables().model()
            graph.write_bytes(data)
            identity = {"graph": str(graph), "graph_sha256": hashlib.sha256(data).hexdigest(),
                        "limits": {"graph_mib": 1}}
            with patch.object(audit, "registration", return_value=identity) as register:
                result = audit.run("f" * 64)
                self.assertEqual(register.call_count, 2)
                self.assertFalse(any(result[k] for k in ("timings_read", "speech_access", "runtime_execution")))
            with patch.object(audit, "registration", side_effect=[identity, {}]):
                with self.assertRaises(ValueError):
                    audit.run("f" * 64)
