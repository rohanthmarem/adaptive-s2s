import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import decode_d48 as run
from scripts import decode_d48_metrics as worker
from scripts import decode_d48_results as results
from scripts.reasoning_audio_repair.common import encoded, sha
from tests import test_decode_d47_results as prior
from tests.test_decode_d48 import observe, trace_for


CONTRACT = SimpleNamespace(**(vars(prior.CONTRACT) | {"plan": results.PLAN_SHA}))


def receipt():
    model = prior.receipt()
    runs = [trace_for(i) for i in range(9)]
    report = worker.summary([observe(trace)[0] for trace in runs])
    return model | {
        "study": "D48", "plan_sha256": CONTRACT.plan, "protocol_sha256": run.PROTOCOL_SHA,
        "d47_sha256": run.PRIOR_SHA, "quality_claim": False, "runs": runs, "summary": report,
        "first_admitted_to_ready_ns": 500 + report["first"]["ns"]["capture_to_ready"], "wall_ns": 48_000_000_000,
    }


class TestEvidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(patch.object(run, "OUTPUT", self.root))
        self.enterContext(patch.object(run, "registration", return_value=CONTRACT))
        self.enterContext(patch.object(results, "RESULT", self.root / "result.json"))
        guard = self.root / "guard.py"
        guard.write_bytes(b"synthetic")
        self.enterContext(patch.object(results, "GUARD", guard))
        self.enterContext(patch.object(results, "GUARD_SHA", sha(guard.read_bytes())))
        self.waves = self.root / "pace/replies"
        self.waves.mkdir(parents=True)
        for i in range(9):
            (self.waves / f"{i}-preview.wav").write_bytes(prior.fake.wav())
        self.model = receipt()
        self.save(self.model)

    def save(self, model, **overrides):
        raw = encoded(model) + b"\n"
        (self.root / "pace/model.json").write_bytes(raw)
        guard = prior.fake.proof("pace", sha(raw)) | {"elapsed": 51.0, "concurrent": 1} | overrides
        (self.root / "pace_guard.json").write_bytes(encoded(guard))

    def reject(self, changes):
        for path, value in changes:
            with self.subTest(path=path):
                model = deepcopy(self.model)
                item = model
                for key in path[:-1]:
                    item = item[key]
                item[path[-1]] = value
                self.save(model)
                with self.assertRaises(ValueError):
                    results.collect()

    def test_rebuild_without_worker_metrics_or_private_values(self):
        with patch.object(worker, "summary", side_effect=AssertionError("trusted summary")), \
                patch.object(worker, "observation", side_effect=AssertionError("trusted timing")), \
                redirect_stdout(io.StringIO()):
            results.main(["--write"])
            results.main(["--verify"])
            results.main(["--write"])
        raw = results.RESULT.read_bytes()
        self.assertNotIn(b"DO_NOT_EXPORT", raw)
        self.assertNotIn(str(prior.fake.BASE).encode(), raw)
        self.assertNotIn(str(self.root).encode(), raw)
        self.assertNotIn(b"token_sha256", raw)
        output = results.parse(raw)
        self.assertTrue(output["matched"] and output["summary"]["foreground_screen"])
        self.assertEqual(output["failed_gates"], [])
        self.assertEqual(output["d47_sha256"], run.PRIOR_SHA)
        self.assertFalse(output["d47_pooled"])
        self.assertEqual((output["d47_turns"], output["turns"], output["warm_pushes"]), (7, 9, 504))
        self.assertEqual(output["warm_by_arm"]["worker"]["next_deadlines"], 248)
        self.assertEqual(output["warm_by_arm"]["worker"]["both_missed_next"], 12)
        self.assertEqual(output["warm_by_arm"]["worker"]["asr_call_over_80ms"], 4)
        self.assertEqual(output["warm_by_arm"]["worker"]["asr_completion_over_80ms"], 8)
        self.assertEqual(output["evidence"][2]["queue"]["missed_next"]["both"], [12, 13, 61])
        self.assertTrue(all(t["audio"]["wave_sha256"] == sha(prior.fake.wav()) for t in output["evidence"]))
        results.RESULT.write_bytes(raw + b" ")
        with self.assertRaisesRegex(ValueError, "aggregate_mismatch"):
            results.main(["--verify"])
        with self.assertRaisesRegex(ValueError, "immutable_output"):
            results.main(["--write"])

    def test_failed_timing_gate_is_a_valid_negative(self):
        self.model["runs"][3]["turn_cpu_ns"] += 201
        self.model["summary"] = worker.summary([observe(t)[0] for t in self.model["runs"]])
        self.save(self.model)
        output = results.collect()
        self.assertTrue(output["matched"])
        self.assertFalse(output["summary"]["foreground_screen"])
        self.assertEqual(output["failed_gates"], ["cpu"])
        self.assertEqual(output["summary"]["warm_total_ns"]["worker"]["turn_cpu"], 2201)
        self.assertEqual(len(output["evidence"]), 9)

    def test_rejects_forged_pair_medians_gates_or_completion_metrics(self):
        self.reject([
            (("summary", "warm", 1, "ns", "asr_completion_max"), 2),
            (("summary", "paired", 1, "indices"), [3, 4]),
            (("summary", "gates", "cpu"), False),
            (("summary", "warm_median_ns", "worker", "end_to_ready"), 2),
            (("summary", "first", "counts", "both_missed_next"), 0),
            (("summary", "warm_total_ns", "worker", "turn_wall"), 0),
        ])

    def test_rejects_early_input_overlap_and_undrained_tail(self):
        self.reject([
            (("runs", 2, "blocks", 0, 0), 79_999_999),
            (("runs", 3, "lane", "calls", 1, 0), 159_999_999),
            (("runs", 2, "lane", "calls", 13, 1), 1_120_000_001),
            (("runs", 5, "lane", "calls", -1, 2), 5_100_000_000),
            (("runs", 8, "lane", "calls", 1, 3), True),
            (("runs", 8, "lane", "stages", "begin", 0), -30),
            (("runs", 7, "lane", "drain_begin_ns"), 0),
            (("runs", 5, "lane", "joined"), False),
            (("runs", 5, "lane", "released"), False),
            (("runs", 6, "lane", "separate_thread"), True),
            (("runs", 6, "lane", "peak_reserved"), 2),
        ])

    def test_occupied_capacity_is_recomputed_independently(self):
        lane = self.model["runs"][2]["lane"]
        lane["peak_reserved"] = 4
        calls = lane["calls"]
        calls[12][2] += 160_000_000
        for i in range(13, 17):
            calls[i][1] = calls[i - 1][2]
            calls[i][2] = calls[i][1] + 1_000_000
        self.save(self.model)
        with self.assertRaisesRegex(ValueError, "inflight_or_drain"):
            results.collect()

    def test_rejects_wrong_d47_or_changed_delivery_and_clock(self):
        self.reject([
            (("d47_sha256",), sha(b"other")),
            (("protocol_sha256",), sha(b"altered")),
            (("signature_sha256",), sha(b"other")),
            (("runs", 8, "arm"), "serial"),
            (("runs", 5, "lane", "words_sha256"), sha(b"different")),
            (("runs", 1, "lane", "pcm_sha256"), sha(b"different")),
            (("runs", 1, "cue", "asr_sha256"), sha(b"different")),
            (("runs", 2, "decoder", "token_sha256"), sha(b"different")),
            (("runs", 3, "released_streams"), 3),
            (("runs", 4, "turn_wall_ns"), 1),
            (("runs", 5, "admitted_to_capture_ns"), 500),
            (("runs", 7, "memory", "after_turn", "cleared", "cache_bytes"), 1),
            (("process_cpu_ns",), 1),
        ])

    def test_each_file_needs_exact_pcm_and_separate_identity(self):
        first = self.waves / "0-preview.wav"
        last = self.waves / "8-preview.wav"
        bad = prior.fake.wav()[:-4] + bytes(4)
        last.write_bytes(bad)
        self.model["runs"][-1]["wave_sha256"] = sha(bad)
        self.save(self.model)
        with self.assertRaises(ValueError):
            results.collect()
        last.unlink()
        last.hardlink_to(first)
        with self.assertRaisesRegex(ValueError, "wave_set"):
            results.collect()

    def test_guard_provenance_and_pressure_limits(self):
        for changes in (
            {"receipt": sha(b"stale")}, {"combined": 6144 * 1024**2 + 1}, {"empty_group": False},
            {"elapsed": 247.0}, {"swap_after": [101, 900, 1]}, {"swap_after": [90, 914, 2]},
        ):
            with self.subTest(changes=changes):
                self.save(self.model, **changes)
                with self.assertRaises(ValueError):
                    results.collect()
        self.save(self.model)
        results.GUARD.write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "d48_seal"):
            results.collect()
