from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts import decode_d50 as run
from scripts import decode_d50_graph as audit
from scripts import decode_d50_guard as guard
from scripts import decode_d50_native as native
from scripts import decode_d50_results as results
from scripts import decode_d50_seal as seal
from scripts.reasoning_audio_repair.common import encoded, pin, sha
from tests import test_decode_d49 as earlier


class Node:
    def __init__(self, op="", inputs=(), output="", domain=""):
        self.name, self.domain, self.op_type = output, domain, op
        self.input, self.output, self.attribute = list(inputs), [output], []

    def CopyFrom(self, other):
        vars(self).update(deepcopy(vars(other)))

    def SerializeToString(self):
        return encoded(vars(self))


def graphs():
    before = [
        Node("Div", ("center", "std"), "features"),
        Node("Add", ("gamma", "one"), "scale"),
        Node("Mul", ("scale", "features"), "product"),
        Node("Add", ("product", "shift"), "adjusted"),
        Node("SpeechSnake", ("adjusted", "a", "inverse"), "snake", "adaptive.speech"),
        Node("SpeechConv", ("snake", "w", "b"), "pcm", "adaptive.speech"),
    ]
    fused = Node("SpeechAffineSnake", ("features", "scale", "shift", "a", "inverse"), "snake", "adaptive.fast")
    return before, deepcopy([before[0], before[1], fused, before[5]])


class GraphProof(unittest.TestCase):
    def test_replaces_only_the_target_chain(self):
        before, after = graphs()
        raw = [n.SerializeToString() for n in before]
        proof = audit.compare_nodes(before, after, ["pcm"], 1)
        self.assertEqual((proof["fused"], proof["removed"], proof["preserved"]), (1, 2, 3))
        self.assertEqual([n.SerializeToString() for n in before], raw)

    def test_rejects_changed_normalization_and_convolution(self):
        for i, field, value in ((0, "op_type", "Mul"), (1, "input", ["gamma", "two"]),
                                (3, "attribute", [1]), (3, "output", ["different"])):
            before, after = graphs()
            setattr(after[i], field, value)
            with self.subTest(i=i, field=field), self.assertRaisesRegex(ValueError, "ordered_graph"):
                audit.compare_nodes(before, after, ["pcm"], 1)

    def test_rejects_swapped_affine_and_sine_arguments(self):
        for i in range(4):
            before, after = graphs()
            values = after[2].input
            values[i], values[i + 1] = values[i + 1], values[i]
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, "ordered_graph"):
                audit.compare_nodes(before, after, ["pcm"], 1)

    def test_rejects_reordering_even_independent_nodes(self):
        before, after = graphs()
        after[:2] = reversed(after[:2])
        with self.assertRaisesRegex(ValueError, "ordered_graph"):
            audit.compare_nodes(before, after, ["pcm"], 1)

    def test_rejects_observable_intermediates(self):
        for label in ("adjusted", "product"):
            before, after = graphs()
            with self.assertRaisesRegex(ValueError, "affine_boundary"):
                audit.compare_nodes(before, after, ["pcm", label], 1)
            before.append(Node("Identity", [label], "other"))
            after.append(deepcopy(before[-1]))
            with self.assertRaisesRegex(ValueError, "affine_boundary"):
                audit.compare_nodes(before, after, ["pcm"], 1)

    def test_rejects_unexpected_domains_and_counts(self):
        before, after = graphs()
        with self.assertRaisesRegex(ValueError, "affine_count"):
            audit.compare_nodes(before, after, ["pcm"], 48)
        before[2].domain = "custom"
        with self.assertRaisesRegex(ValueError, "affine_boundary"):
            audit.compare_nodes(before, after, ["pcm"], 1)

    def test_rejects_changed_initializers_or_top_level_fields(self):
        proto = Mock()
        proto.return_value.SerializeToString.return_value = b"opset"
        original = SimpleNamespace(outer=[b"model"], non_nodes="a", outputs=["voice"])
        for outer, non_nodes in (([b"model", b"opset"], "b"), ([b"alternate", b"opset"], "a")):
            changed = SimpleNamespace(outer=outer, non_nodes=non_nodes, outputs=["voice"])
            with patch.object(audit, "describe", side_effect=[original, changed]), self.assertRaisesRegex(
                ValueError, "graph_envelope"
            ):
                audit.compare(None, None, proto)


class Native(unittest.TestCase):
    def test_shared_ast_and_byte_identical_compiled_bodies(self):
        self.assertEqual(len(seal.shared_ast()), 4)
        header = seal.frozen_header()
        raw = seal.read(seal.tiles.SOURCE)
        self.assertTrue(header.startswith(raw.split(b"Ort::Status rows(")[0]))
        self.assertIn(b"int D49Drain(", header)
        self.assertNotIn(b"RegisterCustomOps(", header)
        self.assertNotIn(b"SpeechSnake", header)
        start = header.index(b"struct AffineRows {")
        self.assertEqual(sha(header[start:header.index(b"\n};\n", start) + 4]), seal.ROWS_SHA)

    def test_one_isolated_build_with_ordered_floating_point(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            report = {"control_sha256": seal.CONTROL_SHA}

            def compiler(argv, **kwargs):
                self.assertEqual(argv[0], "clang++")
                self.assertLess(argv.index("-fno-fast-math"), argv.index("-ffp-contract=off"))
                self.assertNotIn("-Ofast", argv)
                code = Path(argv[-3])
                self.assertEqual(code.read_bytes(), seal.read(seal.SOURCE))
                self.assertEqual(code.with_name("d50_frozen.h").read_bytes(), seal.frozen_header())
                self.assertEqual(code.parent.parent, root)
                Path(argv[-1]).write_bytes(b"d50")

            with patch.object(seal, "BUILD", root), patch.object(native, "stage_headers") as headers, patch.object(
                native.subprocess, "run", side_effect=compiler
            ) as compile_once:
                native.build(report)
            self.assertEqual(headers.call_args.args[1], native.tiles.OFFLINE)
            self.assertEqual(compile_once.call_count, 1)
            self.assertEqual(report["dylib_sha256"], sha(b"d50"))
            self.assertEqual(report["frozen_header_sha256"], sha(seal.frozen_header()))

    def test_build_cannot_launch_with_unset_precision(self):
        with patch.dict(os.environ, {"MLX_ENABLE_TF32": "1"}), patch.object(native, "build") as build:
            with self.assertRaisesRegex(ValueError, "fresh_precision"):
                native.main(["build"])
            build.assert_not_called()

    def test_signed_zero_difference_keeps_both_output_digests(self):
        first = np.zeros((1, 128, 1), dtype="f")
        changed = first.copy()
        changed[0, 1, 0] = -0.0
        meter = Mock()
        meter.read.side_effect = [[], earlier.records(frames=1)]
        case = {"shape": [128, 3, 1, 1]}
        with patch.object(native, "graph_bytes", side_effect=[b"a", b"b"]), patch.object(
            native.tiles, "evaluate", side_effect=[[first, first], [first, changed]]
        ), self.assertRaisesRegex(ValueError, "fixture_difference"):
            native.fixture_case(None, np.random.default_rng(7), meter, case)
        self.assertFalse(case["byte_equal"])
        self.assertNotEqual(case["control"], case["tiles"])
        self.assertEqual(meter.read.call_count, 2)

    def test_contraction_sensitive_input_and_first_failure_stop(self):
        def evaluate(graph, inputs, folder):
            x = inputs["x"][0, 0, 0]
            scale = inputs["scale"][0, 0, 0]
            shift = inputs["shift"][0, 0, 0]
            self.assertEqual(x * scale + shift, 0)
            contracted = float(x) * float(scale) + float(shift)
            self.assertNotEqual(contracted, 0)
            y = np.full_like(inputs["x"], contracted)
            return [y, y]

        case = {"shape": [128, 3, 1, 1]}
        meter = Mock()
        meter.read.return_value = []
        with patch.object(native, "graph_bytes", return_value=b"a"), patch.object(
            native.tiles, "evaluate", side_effect=evaluate
        ) as mocked, self.assertRaisesRegex(ValueError, "fixture_integrity"):
            native.fixture_case(None, np.random.default_rng(9), meter, case)
        self.assertFalse(case["rounded_zero"])
        self.assertEqual(mocked.call_count, 1)

    def test_refuses_stale_graph_or_incomplete_parity(self):
        cases = earlier.cases()
        for i, case in enumerate(cases):
            case.update(rounded_zero=True, inputs_unchanged=True,
                        control_graph=pin([i, "a"]), tiles_graph=pin([i, "b"]))
        data = dict(seed=49001, dylib_sha256="lib", build_sha256="build", cases=cases)
        with patch.object(seal, "completed", return_value=(data, "digest")):
            self.assertEqual(seal.fixtures("plan", {"dylib_sha256": "lib"}, "build")[1], "digest")
            for key, bad in (("rounded_zero", False), ("inputs_unchanged", False),
                             ("tiles_graph", cases[9]["control_graph"]), ("tiles_graph", cases[7]["tiles_graph"])):
                original = cases[9][key]
                cases[9][key] = bad
                with self.assertRaises(ValueError):
                    seal.fixtures("plan", {"dylib_sha256": "lib"}, "build")
                cases[9][key] = original

    def test_graph_setup_time_retained_if_transform_stops(self):
        report = {}
        with self.assertRaisesRegex(ValueError, "halt"):
            native.timed(report, "transform", Mock(side_effect=ValueError("halt")))
        self.assertGreaterEqual(report["transform_ns"], 0)
        self.assertGreaterEqual(report["transform_cpu_ns"], 0)

    def test_guard_rejects_prior_outputs_before_registration(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "previous").touch()
            with patch.object(guard, "HERE", root), patch.object(guard, "committed") as committed:
                with self.assertRaisesRegex(ValueError, "fresh"):
                    guard.admit()
                committed.assert_not_called()


class Route(unittest.TestCase):
    def voice(self, variant, bundle, action):
        class Base:
            def _create_model(self):
                return action(self.model_path)

        trace = {"variant": variant}
        voice = run.measured_voice(Base, None, trace)()
        voice.cpu_bundle = bundle
        voice.model_path = seal.CONTROL / seal.GRAPH
        return voice, trace

    def test_one_model_per_cycle_and_correct_graph_in_both_arms(self):
        for variant, bundle in (("control", seal.CONTROL), ("tiles", seal.BUILD)):
            action = Mock(return_value=object())
            voice, trace = self.voice(variant, bundle, action)
            self.assertIs(voice._create_model(), action.return_value)
            self.assertEqual(trace["graph_sha256"], seal.GRAPHS[variant])
            self.assertIn("session_cpu_ns", trace)
            self.assertIn("session_ns", trace)
            with self.assertRaisesRegex(ValueError, "session_route"):
                voice._create_model()
            action.assert_called_once_with(bundle / seal.GRAPH)

    def test_crossed_library_rejected_before_load(self):
        action = Mock()
        voice, _ = self.voice("tiles", seal.CONTROL, action)
        with self.assertRaisesRegex(ValueError, "session_route"):
            voice._create_model()
        action.assert_not_called()

    def test_no_fallback_on_setup_failure(self):
        action = Mock(side_effect=RuntimeError("incompatible"))
        voice, trace = self.voice("tiles", seal.BUILD, action)
        with self.assertRaisesRegex(RuntimeError, "incompatible"):
            voice._create_model()
        self.assertIn("session_ns", trace)
        action.assert_called_once_with(seal.BUILD / seal.GRAPH)

    def test_worker_restores_frozen_bindings_after_failure(self):
        cycle, turn = run.tiles.cycle, run.tiles.lane.turn

        def execute(*args):
            self.assertIs(run.tiles.measured_voice, run.measured_voice)
            self.assertIs(run.tiles.seal, seal)
            self.assertIs(run.tiles.Meter, native.Meter)
            self.assertIs(run.tiles.cycle, cycle)
            self.assertIs(run.tiles.lane.turn, turn)
            raise ValueError("stopped")

        with patch.object(run.tiles, "run", side_effect=execute), self.assertRaisesRegex(ValueError, "stopped"):
            run.run(None, None, {}, 0)
        self.assertIs(run.tiles.measured_voice, run.instrument)
        self.assertIs(run.tiles.seal, seal.tiles)
        self.assertIs(run.tiles.Meter, native.tiles.Meter)


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.contract = earlier.contract()
        digest = seal.tiles.operations(earlier.operators("tiles"))["dimensions_sha256"]
        self.contract.dimensions = [digest] * (1 + len(self.contract.segments))
        self.contract.graph_setup = {"wall_ns": 999}
        self.enterContext(patch.object(seal, "OUTPUT", self.root))
        self.enterContext(patch.object(seal, "registration", return_value=self.contract))
        self.enterContext(patch.object(results, "RESULT", self.root / "result.json"))
        self.folder = self.root / "pace/replies"
        self.folder.mkdir(parents=True)
        for i in range(9):
            (self.folder / f"{i}-preview.wav").write_bytes(earlier.prior.fake.wav())
        self.model = earlier.model() | {
            "study": "D50", "protocol_sha256": seal.PROTOCOL_SHA, "MLX_ENABLE_TF32": "0",
            "d49_sha256": seal.CONTEXT_SHA, "graph_validation_ns": 10, "graph_validation_cpu_ns": 10,
            "graph_recheck_ns": 15, "graph_recheck_cpu_ns": 12,
        }
        for trace in self.model["runs"]:
            trace.update(graph_sha256=seal.GRAPHS[trace["variant"]], session_ns=100, session_cpu_ns=40)
        self.save(self.model)

    def save(self, model, **changes):
        earlier.Evidence.save(self, model, **changes)

    def rejects(self, mutations):
        for path, value in mutations:
            with self.subTest(path=path):
                changed = deepcopy(self.model)
                parent = changed
                for key in path[:-1]:
                    parent = parent[key]
                parent[path[-1]] = value
                self.save(changed)
                with self.assertRaises(ValueError):
                    results.collect()

    def test_complete_negative_is_replayable_and_session_costs_are_separate(self):
        with redirect_stdout(io.StringIO()):
            results.main(["--write"])
            results.main(["--verify"])
        public = seal.parse(results.RESULT.read_bytes())
        self.assertTrue(public["matched"])
        self.assertFalse(public["summary"]["timing_screen"])
        self.assertEqual(public["summary"]["warm_total_ns"]["tiles"]["session"], 400)
        self.assertEqual(public["offline_graph_setup"], {"wall_ns": 999})
        self.assertEqual(public["startup_ns"]["graph_validation"], 10)
        self.assertEqual(public["post_release_ns"]["graph_recheck"], 15)
        self.assertFalse(public["d49_pooled"] or public["d48_pooled"])
        self.assertNotIn(b"DO_NOT_EXPORT", results.RESULT.read_bytes())

    def test_partition_accounts_for_all_lane_work_once(self):
        item = results.collect()
        voice = item["evidence"][2]["voice"]
        ops = voice["jobs"][0]["ops"]
        self.assertEqual(ops["counts"]["peak_affine_scratch_bytes"], 769 * 8)
        self.assertEqual(ops["by_operator"]["affine"]["calls"], 48)
        self.assertEqual(ops["by_operator"]["conv"]["cells"], 48 * 128 * 769)
        ns = item["summary"]["warm"][1]["ns"]
        for key in ("helper_cpu", "operator_wall", "outside_lanes"):
            self.assertEqual(ns[key], ns["affine_" + key] + ns["conv_" + key])
            self.assertGreater(ns[key], 0)
        self.assertEqual(ns["session"] + ns["warm_excluding_session"], ns["voice_warm"])
        self.assertEqual(ns["session_cpu"] + ns["warm_cpu_excluding_session"], ns["voice_cpu"])

    def test_rejects_unpaired_graph_or_lost_context(self):
        self.rejects([
            (("runs", 1, "graph_sha256"), seal.GRAPHS["tiles"]),
            (("runs", 2, "graph_sha256"), seal.GRAPHS["control"]),
            (("runs", 3, "library_sha256"), seal.CONTROL_SHA),
            (("d49_sha256",), sha(b"changed")), (("MLX_ENABLE_TF32",), "1"),
            (("runs", 2, "warm_ops"), []), (("runs", 1, "jobs", 1, "ops"), earlier.operators("tiles")),
        ])

    def test_session_cannot_hide_setup_or_overlap_warm_work(self):
        self.rejects([
            (("runs", 2, "session_ns"), 300), (("runs", 2, "session_cpu_ns"), 201),
            (("runs", 1, "session_ns"), 0), (("runs", 1, "session_cpu_ns"), -1),
            (("graph_validation_ns",), 30000), (("graph_validation_cpu_ns",), 40_000),
        ])

    def test_rejects_even_consistent_operator_drift_across_all_repeats(self):
        self.contract.dimensions[1] = pin(["other"])
        with self.assertRaisesRegex(ValueError, "d49_shapes"):
            results.collect()

    def test_retains_publication_and_deadline_requirements(self):
        self.rejects([
            (("runs", 2, "delivery", "work", 0, "discard_ns"), 999),
            (("runs", 2, "delivery", "audio", "release_ns", 0), 20),
            (("runs", 5, "jobs", 0, "aborted"), True), (("runs", 6, "lane", "completed"), 62),
        ])

    def test_different_sample_rejected_independently_of_file_digest(self):
        path = self.folder / "8-preview.wav"
        raw = bytearray(path.read_bytes())
        raw[-3] ^= 1
        path.write_bytes(raw)
        self.model["runs"][8]["wave_sha256"] = sha(raw)
        self.save(self.model)
        with self.assertRaises(ValueError):
            results.collect()

    def test_guard_keeps_original_memory_and_elapsed_limits(self):
        for change in (dict(empty_group=False), dict(combined=6144 * 2**20 + 1), dict(elapsed=247.0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.save(self.model, **change)
                results.collect()

    def test_prior_cpu_and_latency_thresholds_are_unchanged(self):
        self.assertIs(results.summary, earlier.results.summary)
        summary = results.collect()["summary"]
        rows = [summary["first"], *summary["warm"]]
        for row in rows:
            tiled = row["variant"] == "tiles"
            row["ns"].update(end_to_ready=2_000_000_000 - 150_000_000 * tiled,
                             request_cpu=125 if tiled else 100, turn_cpu=1100 if tiled else 1000)
        self.assertFalse(results.summary(rows)["timing_screen"])
        for _, b in seal.tiles.PAIRS:
            rows[b]["ns"]["end_to_ready"] -= 1
        self.assertTrue(results.summary(rows)["timing_screen"])
        rows[2]["ns"]["request_cpu"] += 1
        rows[3]["ns"]["turn_cpu"] += 1
        gates = results.summary(rows)["gates"]
        self.assertFalse(gates["request_cpu"])
        self.assertFalse(gates["turn_cpu"])
