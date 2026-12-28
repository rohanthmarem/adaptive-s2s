from __future__ import annotations

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.build_synthesis_cpu import model_class, stage_headers
from scripts.synthesis_fast.bundle import HEADERS
from scripts.synthesis_fourier_groups import graph, score
from scripts.synthesis_fourier_groups.__main__ import limits
from scripts.synthesis_fourier_groups.study import (
    ARMS, CASES, DISRUPTION, PILOT, ROOT, checksum, jobs, persist, seal,
)


@unittest.skipUnless((HEADERS / "onnx.proto").is_file(), "Local pinned ONNX schema required")
class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            stage_headers(stage, HEADERS)
            cls.proto = model_class(stage)

    def model(self):
        model = self.proto()
        net = model.graph
        net.input.add(name="source")
        spectral = 0
        for branch, channels, taps in [
            ("noise_res.0", 256, 7), ("noise_res.1", 128, 11),
            ("resblocks.0", 256, 3), ("resblocks.1", 256, 7), ("resblocks.2", 256, 11),
            ("resblocks.3", 128, 3), ("resblocks.4", 128, 7), ("resblocks.5", 128, 11),
        ]:
            signal = "source"
            for layer, dilation in zip(graph.LAYERS, (1, 1, 3, 1, 5, 1), strict=True):
                prefix = f"/decoder/decoder/generator/{branch}/{layer}/"
                net.node.add(name=prefix + "norm", domain="adaptive.margin", op_type="SpeechContext",
                             input=[signal], output=[prefix + "normed"])
                net.initializer.add(name=prefix + "filter", dims=[channels, channels, taps], data_type=1)
                net.initializer.add(name=prefix + "bias", dims=[channels], data_type=1)
                hot = channels == 128 and taps == 11
                domain, op = graph.SPECTRAL if hot else graph.DIRECT
                signal = prefix + "result"
                node = net.node.add(name=prefix + "Conv", domain=domain, op_type=op, output=[signal],
                                    input=[prefix + x for x in ("normed", "filter", "bias")])
                node.attribute.add(name="group", type=2, i=1)
                for key, values in dict(dilations=[dilation], pads=[dilation * (taps // 2)] * 2,
                                        strides=[1], kernel_shape=[taps]).items():
                    node.attribute.add(name=key, type=7, ints=values)
                if hot:
                    node.attribute.add(name="fourier_minimum", type=2, i=1921)
                    node.attribute.add(name="fourier_layer", type=2, i=spectral)
                    spectral += 1
            net.node.add(name=branch, op_type="Add", input=[signal, "source"], output=[branch + "out"])
        return model

    def test_merge_keeps_original_outputs_and_adds(self):
        model = self.model()
        adds = {node.name: node.SerializeToString() for node in model.graph.node if node.op_type == "Add"}
        record = graph.rewrite(model)
        groups = [node for node in model.graph.node if node.domain == graph.DOMAIN]
        self.assertEqual(record["grouped"], 42)
        self.assertEqual(sorted(len(node.output) for node in groups), [3] * 6 + [4] * 6)
        self.assertEqual(sum(n.op_type == "SpeechConv" for n in model.graph.node), 6)
        self.assertEqual(adds, {n.name: n.SerializeToString() for n in model.graph.node if n.op_type == "Add"})
        for node in groups:
            self.assertEqual(len(node.input), 3 * len(node.output))
            expected = "noise_res.1" if node.op_type == "Lower" else "resblocks.5"
            self.assertIn("/" + expected + "/", node.input[1])
        with self.assertRaisesRegex(ValueError, "Already grouped"):
            graph.rewrite(model)

    def test_indirect_dependency_is_rejected_before_rewrite(self):
        model = self.model()
        first = next(n for n in model.graph.node if "resblocks.0/convs1.0/Conv" in n.name)
        other = next(n for n in model.graph.node if "resblocks.1/convs1.0/norm" in n.name)
        other.input[0] = first.output[0]
        before = model.SerializeToString()
        with self.assertRaisesRegex(ValueError, "Dependent sibling"):
            graph.rewrite(model)
        self.assertEqual(model.SerializeToString(), before)

    def test_wrong_dilation_and_changed_route_are_rejected(self):
        for key in ("dilations", "fourier_minimum"):
            model = self.model()
            operator = next(n for n in model.graph.node if n.op_type == "SpeechFourier")
            param = next(a for a in operator.attribute if a.name == key)
            if key == "dilations":
                param.ints[0] = 5
            else:
                param.i = 1920
            with self.assertRaisesRegex(ValueError, "Unexpected generator"):
                graph.rewrite(model)


class DesignTests(unittest.TestCase):
    def test_interleaved_balanced_timing_blocks(self):
        runs = [job for _, job in jobs() if job["kind"] == "timing"]
        orders = [tuple(row["arm"] for row in runs[i:i + 3]) for i in range(0, len(runs), 3)]
        self.assertCountEqual(orders, list(itertools.permutations(ARMS)))
        for arm in ARMS:
            subset = [row for row in runs if row["arm"] == arm]
            self.assertEqual([row["cold"] for row in subset], list(range(6)))
            for case, row in enumerate(subset):
                self.assertEqual(row["positions"], [(case + j + 1) % 6 for j in range(6)])
        self.assertEqual(DISRUPTION["modes"], PILOT["cancellation"]["modes"])
        self.assertEqual(DISRUPTION["delays_ms"], PILOT["cancellation"]["delays_from_native_entry_ms"])

    def test_seal_changes_on_result_replacement_and_rejects_changed_request(self):
        with tempfile.TemporaryDirectory() as temp:
            panel = Path(temp)
            for name, job in jobs():
                folder = panel / name
                folder.mkdir()
                persist(folder / "job.json", job | dict(identity="id"))
                persist(folder / "record.json", {})
            original = seal(panel, "id")
            (panel / "1-C/record.json").write_text('{"changed": true}')
            self.assertNotEqual(seal(panel, "id"), original)
            (panel / "1-C/job.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Changed reservation"):
                seal(panel, "id")

    def test_strict_limits(self):
        from scripts.synthesis_fourier.guard import reason

        old = json.loads((ROOT / "experiments/synthesis/fourier/protocol.json").read_text())["resource"]
        self.assertEqual(limits(old), old | dict(preflight_s=10))
        with self.assertRaises(ValueError):
            limits(old | dict(combined_cap_mib=960))
        sample = dict(pressure=1, swapouts=45, swap_used_mib=17, swap_free_mib=1100, available_gib=10)
        self.assertIsNone(reason(SimpleNamespace(**sample), 45, 17, 899, True, 5.4))
        for field, value in dict(pressure=2, swapouts=46, swap_used_mib=17.001, swap_free_mib=799, available_gib=9.5).items():
            self.assertIsNotNone(reason(SimpleNamespace(**(sample | {field: value})), 45, 17, 100, True, 5.4))
        self.assertIsNotNone(reason(SimpleNamespace(**sample), 45, 17, 900, False, 5.4))


def fake_records():
    def sample(case, arm):
        speaker, target, phrase = CASES[case]
        audit = dict(voice=speaker, target=target, phrase=phrase, inputs=checksum(phrase), raw="raw",
                     published="published", returned="published", published_n=200, raw_n=300, token_count=4)
        latency = 80 if arm == "C" else 100
        times = dict(first_ms=latency, full_ms=latency, cpu_ms=100, first_cpu_ms=90, onset_ms=latency + 40,
                     cold_ms=latency + 500, cold_cpu_ms=600)
        return dict(case=case, audit=audit, timing=times)

    result = {}
    for name, job in jobs():
        arm = job["arm"]
        if job["kind"] in ("timing", "trace"):
            counters = []
            if job["kind"] == "trace" and arm != "A":
                counters = [dict(calls=6, elapsed_ns=180 if arm == "B" else 100, peak=1 if arm == "B" else 3,
                                 transformed=5, pooled=6 if arm == "C" else 0) for _ in range(12)]
            result[name] = dict(arm=arm, cold=sample(job["cold"], arm) if "cold" in job else None,
                                warm=[sample(case, arm) for case in job["positions"]], counters=counters,
                                backend="fourier" if arm == "A" else "grouped")
        else:
            cases = itertools.product(DISRUPTION["modes"], DISRUPTION["delays_ms"])
            if job["kind"] == "inflight":
                cases = [("direct_cancel", None)]
            events = [dict(mode=mode, delay_ms=delay, stage="vocoder", idle_ms=1, release_ms=1, calls=1, recovered=True,
                           stale_return_lengths=[0], stale_publication_lengths=[], queued_stale_starts=0,
                           group_epoch=[3, 3] if delay is None else None) for mode, delay in cases]
            result[name] = dict(arm=arm, expected="recovery", events=events)
    return result


class ReadoutTests(unittest.TestCase):
    def test_complete_ledger(self):
        records = fake_records()
        rows = score.summarize(records)
        self.assertEqual(rows["summary"]["first_ms"]["n"], 36)
        self.assertEqual(rows["summary"]["cold_ms"]["n"], 6)
        self.assertTrue(all(score.decide(rows, score.groups(records), score.safety(records)).values()))

    def test_tail_and_paired_penalty_are_distinct(self):
        rows = [dict(A=100, B=100, C=80), dict(A=25, B=25, C=40)]
        result = score.timing(rows)
        self.assertEqual(result["C_p95_over_A"], 0.8)
        self.assertEqual(result["paired_p95_delta_ms"], 15)
        self.assertEqual(score.p95(list(range(1, 21))), 19)

    def test_a_missing_case_corrupt_audio_or_high_cpu_cannot_win(self):
        records = fake_records()
        records["1-C"]["warm"][0]["audit"]["raw"] = "changed"
        records["1-C"]["warm"][0]["timing"]["cpu_ms"] = 400
        outcome = score.decide(score.summarize(records), score.groups(records), score.safety(records))
        self.assertFalse(outcome["equality"])
        self.assertFalse(outcome["warm_cpu"])
        records["0-C"]["warm"].pop()
        with self.assertRaises(ValueError):
            score.summarize(records)

    def test_safety_requires_actual_overlap_and_no_stale_output(self):
        for field, value in dict(stage=None, calls=0, recovered=False, stale_return_lengths=[1], queued_stale_starts=1,
                                 stale_publication_lengths=[0], group_epoch=[1, 2], idle_ms=51).items():
            records = fake_records()
            records["inflight-C"]["events"][0][field] = value
            self.assertTrue(score.safety(records)["failures"], field)
        records = fake_records()
        records["interrupt-C"]["events"][1]["idle_ms"] = 18
        self.assertTrue(score.safety(records)["failures"])

    def test_trace_requires_all_convolutions_and_the_same_dispatch(self):
        for field, value in dict(calls=5, peak=5, pooled=0, transformed=6, elapsed_ns=0).items():
            records = fake_records()
            records["trace-C"]["counters"][3][field] = value
            with self.assertRaises(ValueError):
                score.groups(records)
