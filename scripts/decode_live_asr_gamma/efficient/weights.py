from __future__ import annotations

import os
import struct


class OrtGraph:
    def __init__(self, stream):
        self.fd = stream.fileno()
        self.remaining = 8 * 2**20
        if self.read(4, 4) != b"ORTM":
            raise ValueError("Expected an ORT FlatBuffer")
        model = self.offset(self.number(0), 1)
        self.graph = self.offset(model, 7)

    def read(self, at, size):
        if not 0 <= size <= min(16384, self.remaining) or at < 0:
            raise ValueError("Excessive graph metadata")
        self.remaining -= size
        data = os.pread(self.fd, size, at)
        if len(data) != size:
            raise ValueError("Truncated ORT metadata")
        return data

    def number(self, at, fmt="<I"):
        return struct.unpack(fmt, self.read(at, struct.calcsize(fmt)))[0]

    def field(self, table, key):
        vtable = table - self.number(table, "<i")
        pos = 4 + 2 * key
        if pos >= self.number(vtable, "<H"):
            return 0
        distance = self.number(vtable + pos, "<H")
        return table + distance if distance else 0

    def offset(self, table, key):
        field = self.field(table, key)
        return field + self.number(field) if field else 0

    def name(self, at):
        return self.read(at + 4, self.number(at)).decode() if at else ""

    def vector(self, table, key):
        start = self.offset(table, key)
        if start:
            for i in range(self.number(start)):
                index = start + 4 * (i + 1)
                yield index + self.number(index)

    def constant_matrices(self):
        for initializer in self.vector(self.graph, 0):
            dims = self.offset(initializer, 2)
            kind = self.field(initializer, 3)
            data = self.offset(initializer, 4)
            if dims and self.number(dims) >= 2 and kind and self.number(kind) == 2 and data:
                yield self.name(self.offset(initializer, 0)), self.number(data)

    def inventory(self, ops):
        weights = dict(self.constant_matrices())
        result = {op: [0, 0] for op in ops}
        counted = set()
        for node in self.vector(self.graph, 2):
            op = self.name(self.offset(node, 5))
            if op in result:
                inputs = self.vector(node, 8)
                next(inputs)
                name = self.name(next(inputs))
                if name in weights:
                    result[op][0] += 1
                    if name not in counted:
                        result[op][1] += weights[name]
                        counted.add(name)
        return list(result.values())


def inventory(root, spec):
    results = {}
    for name in spec["files"]:
        with (root / name).open("rb") as stream:
            results[name] = OrtGraph(stream).inventory(spec["ops"])
    return results
