import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from scripts.decode_d54 import audit
from scripts.decode_d54.proof import assess
from scripts.decode_d54.schema import Graph, Node, Tensor


def fixture(extra=(), source="memory"):
    ports = {
        "memory": Tensor(1, (1, "seq", 8)),
        "k_cross": Tensor(1, (2, 1, 2, "seq", 4)),
        "v_cross": Tensor(1, (2, 1, 2, "seq", 4)),
    }
    weights = {
        "matrix": Tensor(1, (8, 8)), "bias": Tensor(1, (8,)),
        "target": Tensor(7, (4,), (1, -1, 2, 4)), "axes": Tensor(7, (1,), (0,)),
        "scalar": Tensor(1, ()), "zero": Tensor(2, ()),
    }
    nodes = [
        Node(1, "MatMul", (source, "matrix"), ("projected",)),
        Node(2, "Add", ("projected", "bias"), ("linear",)),
        Node(3, "Reshape", ("linear", "target"), ("heads",)),
        Node(4, "Transpose", ("heads",), ("packed",), {"perm": (0, 2, 1, 3)}),
        Node(5, "Unsqueeze", ("packed", "axes"), ("layer",)),
        Node(6, "Concat", ("layer", "layer"), ("k_cross",), {"axis": 0}),
        Node(7, "Identity", ("k_cross",), ("v_cross",)),
    ]
    return Graph(ports, weights, tuple(nodes) + tuple(extra))


def change(graph, index, **edits):
    return replace(graph, nodes=tuple(replace(n, **edits) if n.index == index else n for n in graph.nodes))


def dynamic(src="memory"):
    return Node(10, "DynamicQuantizeLinear", (src,), ("q", "s", "z"), version=11)


def dynamic_graph():
    return fixture([dynamic(), Node(11, "DequantizeLinear", ("q", "s", "z"), ("decoded",))], "decoded")


class Invariance(unittest.TestCase):
    def test_time_preserving_projection(self):
        outcome = assess(fixture())
        self.assertEqual(outcome["decision"], "structural_pass")
        self.assertEqual(outcome["axis"], [1, 3])
        self.assertEqual(outcome["kv_output_bytes_per_row"], 128)
        self.assertIsNone(outcome["runtime_byte_parity"])
        self.assertFalse(outcome["promotion"])

    def test_dynamic_range_counterexample(self):
        def first_projection(x):
            scale = (max(0, *x) - min(0, *x)) / 255
            return round(x[0] / scale) * scale

        self.assertEqual(first_projection([1]), 1)
        self.assertEqual(first_projection([1, 1000]), 0)

    def test_dynamic_scale_taints_both_outputs(self):
        result = assess(dynamic_graph())
        self.assertEqual(result["decision"], "veto_quantization")
        self.assertEqual(result["quantization"]["whole_tensor"], [1, 1])
        self.assertIsNone(result["runtime_byte_parity"])

    def test_value_only_hazard(self):
        graph = fixture([dynamic("k_cross"), Node(11, "DequantizeLinear", ("q", "s", "z"), ("v_cross",))])
        graph = replace(graph, nodes=tuple(n for n in graph.nodes if n.index != 7))
        self.assertEqual(assess(graph)["quantization"]["whole_tensor"], [0, 1])

    def test_fused_activation_not_assumed_global(self):
        fused = Node(10, "DynamicQuantizeMatMul", ("memory", "matrix", "scalar"), ("mixed",),
                     domain="com.microsoft", version=1)
        graph = fixture([fused], "mixed")
        graph = replace(graph, constants=graph.constants | {"matrix": Tensor(2, (8, 8))})
        result = assess(graph)
        self.assertEqual(result["decision"], "veto_quantization")
        self.assertEqual(result["quantization"]["fused_unproven"], [1, 1])
        self.assertEqual(result["quantization"]["whole_tensor"], [0, 0])

    def test_dead_dynamic_and_constant_quantization_not_called_live_memory(self):
        graph = fixture([dynamic(), replace(dynamic("matrix"), index=11, outputs=("b", "c", "d"))])
        self.assertEqual(assess(graph)["decision"], "structural_pass")
        self.assertEqual(assess(graph)["dead_nodes"], 2)
        graph = change(graph, 2, inputs=("projected", "c"))
        self.assertEqual(assess(graph)["decision"], "veto_unresolved")
        self.assertEqual(assess(graph)["quantization"]["whole_tensor"], [0, 0])

    def test_quantization_before_shape_only_is_not_a_data_witness(self):
        graph = fixture([dynamic(), Node(11, "Shape", ("q",), ("dims",))])
        graph = change(graph, 3, inputs=("linear", "dims"))
        self.assertEqual(assess(graph)["quantization"]["whole_tensor"], [0, 0])
        self.assertNotEqual(assess(graph)["decision"], "structural_pass")

    def test_constant_scale_qdq_can_be_rowwise(self):
        graph = fixture([Node(10, "QuantizeLinear", ("memory", "scalar", "zero"), ("q",)),
                         Node(11, "DequantizeLinear", ("q", "scalar", "zero"), ("decoded",))], "decoded")
        self.assertEqual(assess(graph)["decision"], "structural_pass")
        self.assertEqual(assess(change(graph, 10, inputs=("memory", "bias", "zero")))["decision"],
                         "veto_unresolved")
        self.assertEqual(assess(change(graph, 10, inputs=("memory", "memory", "zero")))["decision"],
                         "veto_quantization")

    def test_integer_projection_rejects_activation_scale_from_a_reduction(self):
        graph = fixture([Node(10, "QuantizeLinear", ("memory", "scalar", "zero"), ("q",)),
                         Node(11, "MatMulInteger", ("q", "bytes"), ("product",), version=10),
                         Node(12, "Cast", ("product",), ("float",), {"to": 1}),
                         Node(13, "Mul", ("scalar", "float"), ("result",))], "result")
        graph = replace(graph, constants=graph.constants | {"bytes": Tensor(3, (8, 8))})
        self.assertEqual(assess(graph)["decision"], "structural_pass")
        reduce = Node(14, "ReduceMax", ("memory",), ("limit",))
        graph = replace(graph, nodes=graph.nodes + (reduce,))
        outcome = assess(change(graph, 10, inputs=("memory", "limit", "zero")))
        self.assertEqual(outcome["quantization"]["derived_params"], [1, 1])
        self.assertEqual(outcome["decision"], "veto_quantization")

    def test_unknown_time_scope_is_not_labeled_global(self):
        graph = dynamic_graph()
        graph = replace(graph, nodes=graph.nodes + (Node(15, "Slice", ("memory",), ("portion",)),))
        result = assess(change(graph, 10, inputs=("portion",)))
        self.assertEqual(result["quantization"]["whole_tensor"], [0, 0])
        self.assertEqual(result["quantization"]["unknown_scope"], [1, 1])
        self.assertIsNone(result["kv_output_bytes_per_row"])

    def test_cannot_use_length_as_feature(self):
        graph = fixture([Node(10, "Shape", ("memory",), ("sizes",)),
                         Node(11, "Cast", ("sizes",), ("floating",), {"to": 1})])
        self.assertEqual(assess(change(graph, 2, inputs=("projected", "floating")))["decision"], "veto_unresolved")

    def test_shape_driven_reshape(self):
        graph = fixture([Node(10, "Shape", ("memory",), ("sizes",)),
                         Node(11, "Gather", ("sizes", "idx"), ("length",), {"axis": 0}),
                         Node(12, "Concat", ("one", "length", "tail"), ("layout",), {"axis": -1})])
        constants = graph.constants | {"idx": Tensor(7, (1,), (1,)), "one": Tensor(7, (1,), (1,)),
                                       "tail": Tensor(7, (2,), (2, 4))}
        graph = change(replace(graph, constants=constants), 3, inputs=("linear", "layout"))
        self.assertEqual(assess(graph)["decision"], "structural_pass")

    def test_flatten_through_time_is_not_safe(self):
        graph = fixture()
        for layout in ((2, -1, 1, 4), (1, 2, -1, 4), (-1, -1, 2, 4), (1, -1, 2, 3)):
            with self.subTest(layout=layout):
                broken = replace(graph, constants=graph.constants | {"target": Tensor(7, (4,), layout)})
                self.assertEqual(assess(broken)["decision"], "veto_unresolved")

    def test_time_reductions_reordering_and_unknowns_fail_closed(self):
        graph = fixture()
        for i, edits in [(6, {"attrs": {"axis": 3}}), (4, {"attrs": {"perm": (0, 1, 1, 3)}}),
                         (1, {"inputs": ("matrix", "memory")}), (1, {"domain": "custom"}),
                         (2, {"op": "ReduceMax"}), (1, {"version": 200}), (7, {"primitive": False}),
                         (3, {"attrs": {"allowzero": 1}}), (7, {"attrs": {"unrecorded": 1}})]:
            with self.subTest(i=i, edits=edits):
                self.assertEqual(assess(change(graph, i, **edits))["decision"], "veto_unresolved")

    def test_ports_and_runtime_optimizations(self):
        graph = fixture()
        for x in (replace(graph, rewrite=True),
                  replace(graph, ports=graph.ports | {"memory": Tensor(1, (1, 100, 8))}),
                  replace(graph, ports=graph.ports | {"k_cross": Tensor(1, (2, 1, 2, 4, "seq"))}),
                  replace(graph, ports=graph.ports | {"v_cross": Tensor(10, (2, 1, 2, "seq", 4))})):
            self.assertEqual(assess(x)["decision"], "veto_unresolved")

    def test_duplicate_missing_cycle_and_input_alias_are_errors(self):
        graph = fixture()
        for x in (change(graph, 7, outputs=("k_cross",)), change(graph, 1, inputs=("memory", "missing")),
                  change(graph, 2, inputs=("linear", "bias")),
                  replace(graph, nodes=graph.nodes + (Node(1, "Identity", ("memory",), ("more",)),)),
                  replace(graph, constants=graph.constants | {"memory": Tensor(1, (1, 1, 8))})):
            with self.assertRaises(ValueError):
                assess(x)


class Identity(unittest.TestCase):
    def test_fixed_hash_no_links_mutation_or_path_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            file = root / "source"
            file.write_bytes(b"fixed")
            link = root / "second"
            link.symlink_to(file)
            pin = hashlib.sha256(b"fixed").hexdigest()
            self.assertEqual(audit.checked(file, pin, 32, lambda f: f.read()), b"fixed")
            with self.assertRaises(ValueError):
                audit.checked(link, pin, 32, lambda f: self.fail())
            with self.assertRaises(ValueError):
                audit.checked(file, "a" * 64, 32, lambda f: self.fail())
            with self.assertRaises(ValueError):
                audit.checked(file, pin, 4, lambda f: self.fail())
            with self.assertRaises(ValueError):
                audit.checked(file, pin, 32, lambda f: file.write_bytes(b"wrong"))
            file.write_bytes(b"fixed")

            def replace_file(handle):
                file.rename(root / "moved")
                file.write_bytes(b"fixed")

            with self.assertRaises(ValueError):
                audit.checked(file, pin, 32, replace_file)

    def test_receipt_does_not_export_graph_names_or_raw_constants(self):
        graph = fixture()
        graph = change(graph, 1, outputs=("private_node",))
        graph = change(graph, 2, inputs=("private_node", "bias"))
        observed = json.dumps(assess(graph), allow_nan=False)
        for word in ("private_node", "matrix", "target"):
            self.assertNotIn(word, observed)
