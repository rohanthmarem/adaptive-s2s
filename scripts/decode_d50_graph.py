from __future__ import annotations

import hashlib
from collections import Counter
from types import SimpleNamespace

from scripts.reasoning_audio_repair.common import pin, require, sha
from scripts.synthesis_fast.bundle import fields, payload


def describe(path, proto):
    node_type = type(proto().graph.node.add())
    output_type = type(proto().graph.output.add())
    with path.open("rb") as source:
        parts = list(fields(source, 0, path.stat().st_size))
        graph, = (part for part in parts if part.number == 7)
        outer = []
        for part in parts:
            if part != graph:
                source.seek(part.start)
                outer.append(source.read(part.end - part.start))
        nodes, outputs = [], []
        non_nodes = hashlib.sha256()
        for part in fields(source, graph.payload, graph.end):
            if part.number == 1:
                nodes.append(node_type.FromString(payload(source, part)))
                continue
            if part.number == 12:
                outputs.append(output_type.FromString(payload(source, part)).name)
            source.seek(part.start)
            remaining = part.end - part.start
            while remaining:
                chunk = source.read(min(remaining, 1 << 20))
                require(chunk, "truncated_graph")
                non_nodes.update(chunk)
                remaining -= len(chunk)
    return SimpleNamespace(nodes=nodes, outputs=outputs, outer=outer, non_nodes=non_nodes.hexdigest())


def compare_nodes(before, after, outputs, expected):
    produced = {}
    uses = Counter(outputs)
    for i, node in enumerate(before):
        uses.update(node.input)
        for name in filter(None, node.output):
            require(name not in produced, "duplicate_producer")
            produced[name] = i
    changes, removed = {}, set()
    for i, node in enumerate(before):
        if (node.domain, node.op_type) != ("adaptive.speech", "SpeechSnake"):
            continue
        summed, alpha, inverse = node.input
        add = produced[summed]
        product, shift = before[add].input
        mul = produced[product]
        scale, features = before[mul].input
        require(produced[scale] < mul < add < i and produced[features] < mul
                and before[produced[scale]].op_type == "Add" and before[produced[features]].op_type == "Div",
                "affine_producers")
        for position, op, name in ((mul, "Mul", product), (add, "Add", summed)):
            source = before[position]
            require(not source.domain and source.op_type == op and not source.attribute
                    and list(source.output) == [name] and uses[name] == 1 and position not in removed,
                    "affine_boundary")
            removed.add(position)
        replacement = type(node)()
        replacement.CopyFrom(node)
        replacement.domain = "adaptive.fast"
        replacement.op_type = "SpeechAffineSnake"
        replacement.input[:] = [features, scale, shift, alpha, inverse]
        changes[i] = replacement
    require(len(changes) == expected and len(removed) == 2 * expected
            and len(after) == len(before) - len(removed), "affine_count")
    sequence = [changes.get(i, n) for i, n in enumerate(before) if i not in removed]
    for predicted, observed in zip(sequence, after, strict=True):
        require(predicted.SerializeToString() == observed.SerializeToString(), "ordered_graph")
    return {"fused": len(changes), "removed": len(removed), "preserved": len(after) - expected,
            "ordered_nodes_sha256": pin([sha(n.SerializeToString()) for n in after])}


def compare(source, destination, proto):
    before, after = describe(source, proto), describe(destination, proto)
    extra = proto()
    extra.opset_import.add(domain="adaptive.fast", version=1)
    require(before.outer + [extra.SerializeToString()] == after.outer and before.non_nodes == after.non_nodes
            and before.outputs == after.outputs, "graph_envelope")
    evidence = compare_nodes(before.nodes, after.nodes, before.outputs, 48)
    return evidence | {"unchanged_fields_sha256": before.non_nodes,
                       "original_model_fields_sha256": sha(b"".join(before.outer))}
