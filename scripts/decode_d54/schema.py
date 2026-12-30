from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from scripts.decode_live_asr_gamma.efficient.weights import OrtGraph


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Tensor:
    dtype: int
    dims: tuple | None
    values: tuple | None = None


@dataclass(frozen=True)
class Node:
    index: int
    op: str
    inputs: tuple
    outputs: tuple
    attrs: dict = field(default_factory=dict)
    domain: str = "ai.onnx"
    version: int = 13
    primitive: bool = True


@dataclass(frozen=True)
class Graph:
    ports: dict
    constants: dict
    nodes: tuple
    rewrite: bool = False
    version: str = "6"


def distinct(items):
    result = {}
    for name, value in items:
        require(name and name not in result, "empty or duplicate name")
        result[name] = value
    return result


def shape_inputs(nodes):
    needed = set()
    producers = {}
    for node in nodes:
        if node.domain != "ai.onnx":
            continue
        if node.op in ("Reshape", "Unsqueeze", "Squeeze") and len(node.inputs) > 1:
            needed.add(node.inputs[1])
        if node.op in ("Concat", "Gather", "Unsqueeze", "Squeeze", "Identity"):
            producers.update((name, node.inputs) for name in node.outputs if name)
    pending = list(needed)
    while pending:
        for name in producers.get(pending.pop(), ()):
            if name and name not in needed:
                needed.add(name)
                pending.append(name)
    return needed


class Metadata(OrtGraph):
    def __init__(self, stream):
        self.size = os.fstat(stream.fileno()).st_size
        super().__init__(stream)
        session = self.number(0)
        self.version = self.name(self.offset(session, 0))
        require(self.graph and self.version in {"5", "6"}, "ORT format")
        model = self.offset(session, 1)
        self.opsets = distinct((self.name(self.offset(row, 0)) or "ai.onnx", self.scalar(row, 1, "q"))
                               for row in self.vector(model, 1))

    def read(self, at, size):
        require(at + size <= self.size, "invalid metadata extent")
        return super().read(at, size)

    def field(self, table, key):
        require(8 <= table < self.size, "table extent")
        return super().field(table, key)

    def scalar(self, table, slot, kind="i", default=0):
        at = self.field(table, slot)
        return self.number(at, "<" + kind) if at else default

    def vector(self, table, slot):
        start = self.offset(table, slot)
        if start:
            require(self.number(start) <= 16384, "too many metadata entries")
        yield from super().vector(table, slot)

    def strings(self, table, slot):
        return tuple(self.name(item) for item in self.vector(table, slot))

    def integers(self, table, slot):
        at = self.offset(table, slot)
        size = self.number(at) if at else 0
        require(size <= 16, "oversized shape or axes")
        return tuple(self.number(at + 4 + 8 * i, "<q") for i in range(size))

    def tensor_info(self, item):
        info = self.offset(item, 2)
        if not info or self.scalar(info, 1, "B") != 1:
            return Tensor(0, None)
        tensor = self.offset(info, 2)
        dtype = self.scalar(tensor, 0)
        shape = self.offset(tensor, 1)
        if not shape:
            return Tensor(dtype, None)
        dims = []
        for dim in self.vector(shape, 0):
            val = self.offset(dim, 0)
            tag = self.scalar(val, 0, "b") if val else 0
            require(tag in (0, 1, 2), "unsupported dimension tag")
            if tag == 1:
                dims.append(self.scalar(val, 1, "q"))
            else:
                dims.append((self.name(self.offset(val, 2)) or None) if tag == 2 else None)
        require(len(dims) <= 8, "rank")
        return Tensor(dtype, tuple(dims))

    def node(self, item):
        domain = self.name(self.offset(item, 2)) or "ai.onnx"
        version = self.scalar(item, 3)
        op = self.name(self.offset(item, 5))
        require(op and 0 < version <= self.opsets.get(domain, 0), "operator declaration")
        attrs = {}
        for attr in self.vector(item, 10):
            name = self.name(self.offset(attr, 0))
            kind = self.scalar(attr, 2)
            require(name and name not in attrs and kind not in (5, 10), "attribute or subgraph")
            attrs[name] = (self.scalar(attr, 4, "q") if kind == 2 else
                           self.integers(attr, 9) if kind == 7 else None)
        require(not self.strings(item, 12), "implicit graph inputs")
        return Node(self.scalar(item, 4, "I"), op, self.strings(item, 8), self.strings(item, 9),
                    attrs, domain, version, self.scalar(item, 6) == 0)

    def initializer(self, item, needed):
        dims = self.integers(item, 2)
        dtype = self.scalar(item, 3)
        require(len(dims) <= 8 and all(0 < d <= self.size for d in dims), "initializer shape")
        require(self.scalar(item, 6, "q", -1) == -1 and not self.offset(item, 5), "nonlocal initializer")
        data = self.offset(item, 4)
        size = math.prod(dims)
        widths = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 10: 2, 11: 8, 12: 4, 13: 8, 16: 2}
        require(data and dtype in widths and self.number(data) == size * widths[dtype]
                and data + 4 + size * widths[dtype] <= self.size, "initializer extent")
        values = None
        if dtype == 7 and needed and len(dims) <= 1 and size <= 16:
            values = tuple(self.number(data + 4 + 8 * i, "<q") for i in range(size))
        return Tensor(dtype, dims, values)

    def parse(self):
        graph = self.graph
        require(self.strings(graph, 5) == ("memory",) and
                self.strings(graph, 6) == ("k_cross", "v_cross"), "different cross-attention interface")
        require(not tuple(self.vector(graph, 7)), "sparse initializers")
        nodes = tuple(self.node(item) for item in self.vector(graph, 2))
        info = distinct((self.name(self.offset(v, 0)), v) for v in self.vector(graph, 1)
                        if self.offset(v, 0) and self.name(self.offset(v, 0)))
        names = ("memory", "k_cross", "v_cross")
        require(all(name in info for name in names), "missing interface type")
        ports = {name: self.tensor_info(info[name]) for name in names}
        needed = shape_inputs(nodes)
        initializers = distinct((self.name(self.offset(v, 0)), v) for v in self.vector(graph, 0))
        constants = {key: self.initializer(item, key in needed) for key, item in initializers.items()}
        runtime = self.offset(graph, 8)
        rewrite = bool(runtime and tuple(self.vector(runtime, 0)))
        return Graph(ports, constants, nodes, rewrite, self.version)
