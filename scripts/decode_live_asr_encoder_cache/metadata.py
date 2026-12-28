from __future__ import annotations

import fcntl
import hashlib
import os
import struct
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

from decode_live_asr_gamma.efficient.weights import OrtGraph


F_RDAHEAD = getattr(fcntl, "F_RDAHEAD", 45)


class Metadata(OrtGraph):
    def __init__(self, stream, receipt, check):
        self.identity = os.fstat(stream.fileno())
        self.size = self.identity.st_size
        self.check = check
        self.receipt = receipt
        self.receipt.update(size_bytes=self.size, requested_bytes=0, requests=0)
        self.digest = hashlib.sha256()
        super().__init__(stream)

    def read(self, offset, size):
        if offset + size > self.size:
            raise ValueError("invalid_metadata_extent")
        if not self.receipt["requests"] % 512:
            self.check()
        data = super().read(offset, size)
        self.digest.update(struct.pack("<QI", offset, size))
        self.digest.update(data)
        self.receipt["requests"] += 1
        self.receipt["requested_bytes"] += size
        return data

    def scalar(self, table, index, fmt="I"):
        offset = self.field(table, index)
        return self.number(offset, "<" + fmt) if offset else 0

    def ports(self, table, index):
        return tuple(self.name(v) for v in self.vector(table, index))

    def shape(self, info):
        kind = self.offset(info, 2)
        if not kind or self.scalar(kind, 1, "B") != 1:
            return None
        tensor = self.offset(kind, 2)
        shape = self.offset(tensor, 1) if tensor else 0
        if not shape:
            return None
        dims = []
        for dim in self.vector(shape, 0):
            value = self.offset(dim, 0)
            tag = self.scalar(value, 0, "B") if value else 0
            if tag == 1:
                dims.append(self.scalar(value, 1, "q"))
            elif tag == 2:
                dims.append(self.name(self.offset(value, 2)))
            else:
                dims.append(None)
        return dims

    def node(self, table):
        domain = self.name(self.offset(table, 2)) or "ai.onnx"
        op = self.name(self.offset(table, 5))
        axis = None
        if op in ("LayerNormalization", "SimplifiedLayerNormalization", "LpNormalization"):
            axis = -1
            for attr in self.vector(table, 10):
                if self.name(self.offset(attr, 0)) == "axis" and self.scalar(attr, 2, "i") == 2:
                    axis = self.scalar(attr, 4, "q")
        return Node(
            self.scalar(table, 4), domain, op, self.scalar(table, 3, "i"), axis,
            self.ports(table, 8), self.ports(table, 9),
        )

    def inspect(self):
        self.receipt["ort_format"] = self.name(self.offset(self.number(0), 0))
        graph = self.graph
        if not graph:
            return "opaque_graph"
        inputs = self.ports(graph, 5)
        outputs = self.ports(graph, 6)
        nodes = [self.node(table) for table in self.vector(graph, 2)]
        shapes = {self.name(self.offset(t, 0)): self.shape(t) for t in self.vector(graph, 1)}
        return boundary(inputs, outputs, nodes, shapes, self.receipt)


@dataclass(frozen=True)
class Node:
    index: int
    domain: str
    op: str
    version: int
    axis: int | None
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


def relevant(nodes, outputs):
    producers = {v: n for n in nodes for v in n.outputs if v}
    pending = list(outputs)
    active = set()
    while pending:
        node = producers.get(pending.pop())
        if node is not None and node.index not in active:
            active.add(node.index)
            if node.op not in ("Shape", "Size", "ConstantOfShape"):
                pending.extend(node.inputs)
    return [n for n in nodes if n.index in active]


def boundary(inputs, outputs, nodes, shapes, receipt):
    receipt.update(
        graph_inputs={k: shapes.get(k) for k in inputs},
        graph_outputs={k: shapes.get(k) for k in outputs},
        nodes=len(nodes),
        operators=dict(Counter(n.domain + "." + n.op for n in nodes)),
    )
    if not nodes or "features" not in inputs or not outputs:
        return "opaque_encoder_interface"
    active = relevant(nodes, outputs)
    consumers = defaultdict(list)
    for n in active:
        for value in n.inputs:
            if value:
                consumers[value].append(n)
    preserving = {
        "Abs", "Add", "Cast", "Clip", "Div", "Erf", "Gelu", "Identity", "LayerNormalization",
        "Mul", "Neg", "Pow", "Relu", "Sigmoid", "SimplifiedLayerNormalization", "Sqrt", "Sub", "Tanh",
    }
    frontier = deque([("features", ())])
    seen = {"features"}
    dynamic = []
    while frontier:
        value, path = frontier.popleft()
        for n in consumers[value]:
            if n.op in ("DynamicQuantizeLinear", "DynamicQuantizeMatMul") and n.inputs[0] == value:
                dynamic.append((n, value, path))
            if n.op in ("Shape", "Size", "ConstantOfShape"):
                continue
            for output in n.outputs:
                if output and output not in seen:
                    seen.add(output)
                    frontier.append((output, path + (n.op,)))
    receipt["dynamic_on_data_path"] = dict(Counter(n.op for n, _, _ in dynamic))
    features = shapes.get("features")
    for n, value, path in dynamic:
        if n.op != "DynamicQuantizeLinear" or n.domain != "ai.onnx":
            continue
        shape = shapes.get(value)
        direct = all(op in preserving for op in path)
        full_window = (
            features and len(features) == 3 and isinstance(features[1], str)
            and features[1] and shape and features[1] in shape
        )
        if direct or full_window:
            receipt["witness"] = {
                "index": n.index, "domain": n.domain, "operator": n.op, "version": n.version,
                "input_shape": shape, "shape_preserving_from_features": bool(direct),
                "path_from_features": path, "output_shapes": [shapes.get(v) for v in n.outputs],
                "consumers": [sorted(set(c.op for c in consumers[v])) for v in n.outputs],
            }
            return "whole_window_dynamic_quantization"
    if dynamic:
        n, value, path = dynamic[0]
        receipt["witness"] = {
            "index": n.index, "domain": n.domain, "operator": n.op, "version": n.version,
            "input_shape": shapes.get(value), "path_from_features": path,
        }
        return "dynamic_scale_scope_unresolved"
    for n in active:
        if n.axis is None or not n.inputs or n.inputs[0] not in seen:
            continue
        shape = shapes.get(n.inputs[0])
        if features and len(features) == 3 and features[1] and shape and features[1] in shape:
            axis = n.axis % len(shape)
            time = shape.index(features[1])
            if axis == time or (n.op != "LpNormalization" and axis < time):
                receipt["witness"] = {
                    "index": n.index, "operator": n.op, "axis": axis, "time": time, "input_shape": shape,
                }
                return "whole_window_normalization"
    if len(inputs) < 2 or len(outputs) < 2:
        return "no_layer_state_io"
    if any(n.op in ("ReduceMean", "ReduceMax", "ReduceMin", "InstanceNormalization", "GroupNormalization")
           for n in active):
        return "unverified_reduction_axes"
    state_inputs = set(inputs) - {"features"}
    if not all(consumers.get(k) for k in state_inputs):
        return "no_layer_state_dependency"
    if any(not shapes.get(k) for k in inputs + outputs):
        return "opaque_state_shapes"
    if len(inputs) != len(outputs) or not all(
        any(shapes.get(i) == shapes.get(o) for o in outputs) for i in state_inputs
    ):
        return "unresolved_state_boundary"
    return None


def inspect(protocol, receipt, check):
    path = Path(protocol["graph"])
    if path.name != "encoder.ort" or not path.resolve().is_relative_to(Path(protocol["pinned"]).resolve()):
        raise ValueError("unexpected_encoder_path")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb", buffering=0) as stream:
        fd = stream.fileno()
        fcntl.fcntl(fd, F_RDAHEAD, 0)
        reader = Metadata(stream, receipt, check)
        try:
            decision = reader.inspect()
            if os.fstat(fd).st_mtime_ns != reader.identity.st_mtime_ns or os.fstat(fd).st_size != reader.size:
                raise ValueError("changed_encoder_container")
            return decision
        finally:
            receipt["metadata_sha256"] = reader.digest.hexdigest()
