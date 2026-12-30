from __future__ import annotations

import math
from collections import Counter
from graphlib import TopologicalSorter

from .schema import Tensor, require


VERSIONS = {
    "Identity": {1, 13, 14, 16, 19, 21, 23, 24},
    "Cast": {6, 9, 13, 19, 21, 23, 24},
    "Shape": {1, 13, 15, 19, 21, 23, 24},
    "Gather": {1, 11, 13},
    "Reshape": {5, 13, 14, 19, 21, 23, 24},
    "Transpose": {1, 13, 21, 23, 24},
    "Unsqueeze": {1, 11, 13, 21, 23, 24},
    "Squeeze": {1, 11, 13, 21, 23, 24},
    "Concat": {4, 11, 13},
    "MatMul": {9, 13},
    "MatMulInteger": {10},
    "Mul": {7, 13, 14},
    "Add": {7, 13, 14},
    "QuantizeLinear": {10, 13, 19, 21, 23, 24},
    "DequantizeLinear": {10, 13, 19, 21, 23, 24},
}
OUTPUTS = ("k_cross", "v_cross")
TIME = "T"


class Unsupported(Exception):
    pass


def prove(ok, reason):
    if not ok:
        raise Unsupported(reason)


def topology(graph):
    require(set(graph.ports) == {"memory", *OUTPUTS}, "ports")
    sources = {"memory", *graph.constants}
    require("memory" not in graph.constants and not set(OUTPUTS) & sources, "port shadowed")
    by_index, producer = {}, {}
    for node in graph.nodes:
        require(node.index not in by_index and any(node.outputs), "node identity")
        by_index[node.index] = node
        for name in filter(None, node.outputs):
            require(name not in sources and name not in producer, "duplicate producer")
            producer[name] = node.index
    require(all(o in producer for o in OUTPUTS), "unbound output")
    dependencies = {}
    for i, node in by_index.items():
        needed = set(filter(None, node.inputs)) - sources
        require(needed <= producer.keys(), "missing producer")
        dependencies[i] = {producer[x] for x in needed}
    ordered = [by_index[i] for i in TopologicalSorter(dependencies).static_order()]

    def ancestry(output, data_only):
        required, found = {output}, set()
        for node in reversed(ordered):
            if not required.intersection(node.outputs):
                continue
            found.add(node.index)
            args = node.inputs
            if data_only and node.domain == "ai.onnx":
                if node.op == "Shape":
                    args = ()
                elif node.op in ("Reshape", "Squeeze", "Unsqueeze"):
                    args = args[:1]
            required.update(filter(None, args))
        return found

    live = set.union(*(ancestry(o, False) for o in OUTPUTS))
    return [n for n in ordered if n.index in live], [ancestry(o, True) for o in OUTPUTS]


def axis(i, rank):
    prove(isinstance(i, int) and -rank <= i < rank, "axis")
    return i % rank


def layout(shape, target):
    prove(TIME in shape and target and len(target) <= 8 and target.count(-1) <= 1, "reshape rank")
    prove(all(v != 0 or i < len(shape) for i, v in enumerate(target)), "zero copy")
    dims = tuple(shape[i] if v == 0 else v for i, v in enumerate(target))
    prove(all(v == TIME or v == -1 or isinstance(v, int) and v > 0 for v in dims), "reshape dimensions")
    old_axis = shape.index(TIME)
    before, after = math.prod(shape[:old_axis]), math.prod(shape[old_axis + 1:])
    fixed = math.prod(d for d in dims if d not in (-1, TIME))
    if -1 in dims:
        if TIME in dims:
            prove((before * after) % fixed == 0, "indivisible reshape")
            inferred = before * after // fixed
        else:
            prove(fixed == before * after, "time factor")
            inferred = TIME
        dims = tuple(inferred if d == -1 else d for d in dims)
    prove(dims.count(TIME) == 1, "missing or repeated time")
    new_axis = dims.index(TIME)
    prove(math.prod(dims[:new_axis]) == before and math.prod(dims[new_axis + 1:]) == after, "time mixed")
    return dims


def project(node, args):
    op, attrs, version = node.op, node.attrs, node.version
    prove(node.primitive and node.domain == "ai.onnx" and version in VERSIONS.get(op, ()), "operator")
    prove(len(node.outputs) == 1 and args and all(args), "arity or upstream")
    x = args[0]
    dims = x.dims
    if op == "Identity" and len(args) == 1 and not attrs:
        return x
    if op == "Shape" and len(args) == 1 and not attrs:
        return Tensor(7, (len(dims),), dims)
    if op == "Gather" and len(args) == 2 and set(attrs) <= {"axis"}:
        idx = args[1]
        prove(x.dtype == idx.dtype == 7 and len(dims) == 1 and axis(attrs.get("axis", 0), 1) == 0
              and x.values and idx.values and len(idx.dims) <= 1, "shape gather")
        return Tensor(7, idx.dims, tuple(x.values[axis(i, dims[0])] for i in idx.values))
    if op == "Concat" and set(attrs) == {"axis"}:
        a = axis(attrs["axis"], len(dims))
        prove(dims[a] != TIME and all(v.dtype == x.dtype and len(v.dims) == len(dims)
              and v.dims[:a] + v.dims[a + 1:] == dims[:a] + dims[a + 1:] and v.dims[a] != TIME
              for v in args), "time concat or incompatible shapes")
        size = sum(v.dims[a] for v in args)
        if x.dtype == 7:
            prove(len(dims) == 1 and size <= 16 and all(v.values for v in args), "shape concat")
            return Tensor(7, (size,), tuple(i for v in args for i in v.values))
        return Tensor(x.dtype, dims[:a] + (size,) + dims[a + 1:])
    if op in ("Unsqueeze", "Squeeze"):
        if version < 13:
            prove(len(args) == 1 and set(attrs) == {"axes"}, "axes attribute")
            axes = attrs["axes"]
        else:
            prove(len(args) == 2 and not attrs and args[1].dtype == 7 and len(args[1].dims) == 1, "axes input")
            axes = args[1].values
        prove(isinstance(axes, tuple) and axes, "unknown axes")
        insert = op == "Unsqueeze"
        rank = len(dims) + (len(axes) if insert else 0)
        edits = {axis(i, rank) for i in axes}
        prove(len(edits) == len(axes) and rank <= 8, "duplicate axes or rank")
        if insert:
            it = iter(dims)
            target = tuple(1 if i in edits else next(it) for i in range(rank))
        else:
            prove(all(dims[i] == 1 for i in edits), "non-singleton")
            target = tuple(d for i, d in enumerate(dims) if i not in edits)
        return Tensor(x.dtype, target, x.values)
    if op == "Reshape" and len(args) == 2 and (not attrs or version >= 14 and attrs == {"allowzero": 0}):
        prove(args[1].dtype == 7 and len(args[1].dims) == 1, "reshape target")
        return Tensor(x.dtype, layout(dims, args[1].values))
    if op == "Transpose" and len(args) == 1 and set(attrs) <= {"perm"}:
        order = attrs.get("perm", tuple(reversed(range(len(dims)))))
        prove(isinstance(order, tuple) and sorted(order) == list(range(len(dims))), "permutation")
        return Tensor(x.dtype, tuple(dims[i] for i in order))
    if op == "Cast" and len(args) == 1 and set(attrs) == {"to"}:
        prove(x.dtype in (1, 2, 3, 6, 10) and attrs["to"] in (1, 10), "cast")
        return Tensor(attrs["to"], dims)
    if op in ("Add", "Mul") and len(args) == 2 and not attrs:
        a, b = args if TIME in dims else args[::-1]
        prove(a.dtype == b.dtype and a.dtype in (1, 10) and TIME in a.dims and TIME not in b.dims
              and b.dims in ((), (1,), (a.dims[-1],)), "nonconstant broadcast")
        return Tensor(a.dtype, a.dims)
    if op in ("QuantizeLinear", "DequantizeLinear") and len(args) in (2, 3) and not attrs:
        prove(args[1] == Tensor(1, ()), "non-scalar scale")
        zero = args[2] if len(args) == 3 else Tensor(2, ())
        prove(zero.dtype in (2, 3) and not zero.dims, "zero point")
        if op == "QuantizeLinear":
            prove(x.dtype == 1, "quantize type")
            return Tensor(zero.dtype, dims)
        prove(x.dtype in (2, 3) and (len(args) == 2 or zero.dtype == x.dtype), "dequantize type")
        return Tensor(1, dims)
    if op in ("MatMul", "MatMulInteger") and len(args) >= 2 and not attrs:
        b = args[1]
        prove(len(dims) >= 2 and len(b.dims) == 2 and TIME not in b.dims and TIME in dims[:-1]
              and dims[-1] == b.dims[0], "contraction crosses time or dynamic weights")
        if op == "MatMul":
            prove(len(args) == 2 and x.dtype == b.dtype and x.dtype in (1, 10), "matrix types")
            dtype = x.dtype
        else:
            prove(len(args) <= 4 and x.dtype in (2, 3) and b.dtype in (2, 3)
                  and all(z == Tensor(v.dtype, ()) for z, v in zip(args[2:], (x, b))), "integer matrix types")
            dtype = 6
        return Tensor(dtype, dims[:-1] + (b.dims[-1],))
    raise Unsupported("attributes or arguments")


def memory_input(port):
    d = port.dims
    prove(port.dtype == 1 and d and len(d) == 3 and (d[0] == 1 or not isinstance(d[0], int))
          and not isinstance(d[1], int) and isinstance(d[2], int) and d[2] > 0
          and (d[1] is None or d[0] != d[1]), "input schema")
    return Tensor(1, (1, TIME, d[2]))


def verify_output(port, value, symbols):
    dims = value.dims
    prove(value.dtype == port.dtype == 1 and port.dims and len(dims) == len(port.dims) == 5
          and dims[1] == 1 and dims[3] == TIME and dims.count(TIME) == 1, "cross layout")
    for declared, observed in zip(port.dims, dims, strict=True):
        if isinstance(declared, str):
            prove(symbols.setdefault(declared, observed) == observed, "symbol conflict")
        elif declared is not None:
            prove(declared == observed, "output extent")


def assess(graph):
    ordered, ancestors = topology(graph)
    reasons, counts = Counter(), Counter()
    quant = {name: [0, 0] for name in ("whole_tensor", "fused_unproven", "derived_params", "unknown_scope")}
    values = dict(graph.constants)
    dependent = {"memory"}
    if graph.rewrite:
        reasons["runtime optimization"] += 1
    try:
        values["memory"] = memory_input(graph.ports["memory"])
    except Unsupported as exc:
        reasons[str(exc)] += 1
    for node in ordered:
        args = [values.get(name) for name in node.inputs]
        op = node.op
        counts[op if op in VERSIONS or op in ("DynamicQuantizeLinear", "DynamicQuantizeMatMul") else "other"] += 1
        hazard = None
        if node.inputs and node.inputs[0] in dependent:
            if node.domain == "ai.onnx" and op == "DynamicQuantizeLinear":
                hazard = ("whole_tensor" if node.version == 11 and args[0] and args[0].dtype == 1
                          and TIME in args[0].dims and node.primitive and not node.attrs
                          and len(args) == 1 and len(node.outputs) == 3 else "unknown_scope")
            if node.domain == "com.microsoft" and op == "DynamicQuantizeMatMul":
                hazard = "fused_unproven"
        if node.domain == "ai.onnx" and op in ("QuantizeLinear", "DequantizeLinear"):
            if dependent.intersection(node.inputs[1:]):
                hazard = "derived_params"
        if hazard:
            for i, path in enumerate(ancestors):
                quant[hazard][i] += int(node.index in path)
        if dependent.intersection(node.inputs):
            dependent.update(filter(None, node.outputs))
        try:
            values[node.outputs[0]] = project(node, args)
        except Unsupported as exc:
            reasons[str(exc)] += 1
    if not reasons:
        symbols = {key: dim for key, dim in zip(graph.ports["memory"].dims, values["memory"].dims)
                   if isinstance(key, str)}
        try:
            for output in OUTPUTS:
                verify_output(graph.ports[output], values[output], symbols)
            prove(values[OUTPUTS[0]] == values[OUTPUTS[1]], "incompatible KV layouts")
        except Unsupported as exc:
            reasons[str(exc)] += 1
    blocked = any(any(pair) for pair in quant.values())
    decision = "veto_quantization" if blocked else "veto_unresolved" if reasons else "structural_pass"
    row_bytes = None
    if decision == "structural_pass":
        row_bytes = 2 * 4 * math.prod(d for d in values[OUTPUTS[0]].dims if d != TIME)
    return {
        "decision": decision, "axis": [1, 3] if decision == "structural_pass" else None, "format": graph.version,
        "kv_output_bytes_per_row": row_bytes,
        "live_nodes": len(ordered), "dead_nodes": len(graph.nodes) - len(ordered), "operators": dict(counts),
        "quantization": quant, "output_order": list(OUTPUTS), "unsupported": dict(reasons),
        "runtime_byte_parity": None, "latency_share": None, "promotion": False,
    }
