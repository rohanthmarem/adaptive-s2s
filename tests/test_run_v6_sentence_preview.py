import io
import json
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from scripts import run_v6_sentence_preview as cli
from scripts import v6_sentence_preview as study
from scripts import v6_sentence_preview_m5 as mac
from scripts import v6_sentence_preview_native as native
from scripts import v6_sentence_preview_record as record
from scripts import v6_sentence_preview_t4 as t4
from scripts.decode_d18_pilot_guard import Sample
from test_v6_sentence_preview import GOOD, PROMPTS, REPEAT, Generator, Vocabulary, Voice


STATUS = {"accounts": {"mac": "BUSY", "vm": "FREE"}, "status_sha": "c" * 64, "checked_ns": 1}


def protocol():
    return record.read(cli.PLAN)


class LaunchTests(unittest.TestCase):
    def test_pool_status_retains_busy_slot_count_and_rejects_partial_tables(self):
        free = b"  mac    | \x1b[32mFREE\x1b[0m             | unneeded\n"
        busy = b"  vm     | BUSY (1 active)  | unneeded\n"
        with patch.object(cli.subprocess, "check_output", return_value=free + busy):
            self.assertEqual(cli.pool_status()["accounts"], {"mac": "FREE", "vm": "BUSY"})
        for text in (free, free + busy + busy, free + free, free + busy.replace(b"1 active", b"unknown"),
                     free + busy.replace(b"BUSY", b"FREE")):
            with patch.object(cli.subprocess, "check_output", return_value=text), self.assertRaises(ValueError):
                cli.pool_status()

    def test_sealed_scope(self):
        plan = protocol()
        self.assertEqual(record.sha(cli.PLAN), cli.PROTOCOL)
        self.assertEqual(plan["inputs"], {"dev_tone.npz": native.DEV, "context.pt": native.CONTEXT})
        self.assertEqual(plan["sources"][str(cli.P40)], native.P40)
        self.assertEqual(plan["tokenizer"], native.TOKENIZER)
        self.assertEqual(plan["m5"]["kokoro"], native.ACCELERATE)
        self.assertEqual(plan["t4"]["kokoro"], {"kokoro-v1.0.onnx": native.ONNX, "voices-v1.0.bin": native.VOICE})
        self.assertEqual(plan["order"], list(study.ORDER))
        self.assertEqual(plan["rows"], list(study.ROWS))
        self.assertTrue(all(k.endswith(".py") for k in plan["uploads"].values()))
        self.assertNotEqual(plan["m5"]["result"], plan["t4"]["result"])
        for path, expected in plan["sources"].items():
            self.assertEqual(record.sha(Path(path)), expected, path)

    def test_preview_does_not_allocate_or_stage(self):
        plan = protocol()
        with TemporaryDirectory() as temp, patch.object(cli, "ROOT", Path(temp).resolve()), \
                patch.object(cli, "registered", return_value=plan), patch.object(cli, "pool_status") as status, \
                patch.object(cli, "launch") as launch, patch("sys.stdout", new_callable=io.StringIO) as output, \
                patch("sys.argv", ["run", "--preview", "--device", "t4"]):
            cli.main()
            status.assert_not_called()
            launch.assert_not_called()
            summary = json.loads(output.getvalue())
            self.assertIn("dev_tone.npz", summary["uploads"])
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_stages_only_sealed_subset_and_releases(self):
        plan = protocol()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            target, stage = root / "out", root / "staging"
            stage.mkdir()
            fixture = root / "synthetic.npz"
            fixture.write_bytes(b"synthetic")
            inputs = dict.fromkeys(cli.INPUTS, fixture)
            plan["inputs"] = dict.fromkeys(inputs, record.sha(fixture))
            header = cli.signature(plan, "t4", "a" * 32, STATUS)
            with patch.object(cli, "INPUTS", inputs):
                cmd = cli.remote_command(stage, target, plan, header)
            self.assertEqual(cmd[:6], ["colab-pool", "run", "--account", "auto", "--gpu", "T4"])
            self.assertNotIn("--keep", cmd)
            self.assertIn("--download-on-fail", cmd)
            self.assertEqual(cmd[-1], record.sha(target / "source.json"))
            staged = {str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()}
            self.assertEqual(staged, set(header["files"]) | {"source.json", "colab_entry.py"})
            self.assertTrue(all(record.sha(stage / k) == v for k, v in header["files"].items()))

    def test_no_reroll_after_incomplete_run(self):
        with TemporaryDirectory() as temp, patch.object(cli, "pool_status") as status:
            with self.assertRaisesRegex(ValueError, "already exists"):
                cli.launch("t4", protocol(), Path(temp))
            status.assert_not_called()

    def test_pool_and_asset_refusals(self):
        with patch.object(cli.subprocess, "check_output", return_value=b"  mac | BUSY | 0\n  vm | FREE | 0\n"):
            self.assertEqual(cli.pool_status()["accounts"], STATUS["accounts"])
        for accounts in ({"mac": "BUSY"}, {"mac": "UNKNOWN", "vm": "FREE"}, dict.fromkeys(("mac", "vm"), "BUSY")):
            with self.assertRaises(ValueError):
                cli.signature(protocol(), "t4", "a" * 32, STATUS | {"accounts": accounts})
        block = io.BytesIO(b"wrong")
        block.geturl = lambda: "https://example.invalid/"
        with TemporaryDirectory() as temp, patch.object(t4.urllib.request, "urlopen", return_value=block) as download:
            with self.assertRaisesRegex(ValueError, "Changed D39 asset"):
                t4.download(Path(temp), block.geturl(), {"file": "a" * 64}, perf_counter_ns() + 10**9)
            download.assert_called_once()

    def test_guard_refuses_pressure_headroom_and_swap(self):
        limits = protocol()["m5"]["limits"]
        sample = Sample(11, 6, 900, 10, 500, 1, 64 * 2**20)
        for field, value, active in (
            ("free_inactive_gib", 10.4, False), ("file_backed_gib", 5.2, False),
            ("free_inactive_gib", 6.4, True), ("file_backed_gib", 2.9, True),
            ("pressure", 2, True), ("swapouts", 501, True), ("free_swap_mib", 799, True),
            ("swap_used_mib", 10.01, True), ("rss_bytes", 7168 * 2**20, True),
        ):
            with self.subTest(field=field, active=active), patch("scripts.decode_d18_supervision.Kernel"):
                guard = mac.Guard(limits)
                guard.observe(sample, False)
                lower = replace(sample, swap_used_mib=9)
                guard.observe(lower, True)
                with self.assertRaises(ValueError):
                    guard.observe(replace(lower, **{field: value}), active)

    def test_m5_receipt_requires_stability_precision_and_live_samples(self):
        plan = protocol()
        with patch("scripts.decode_d18_supervision.Kernel"):
            budget = mac.Guard(plan["m5"]["limits"])
        ample = Sample(11, 6, 900, 10, 500, 1, 64 * 2**20)
        budget.observe(ample, False)
        budget.log["stable_s"] = 10.1
        budget.log["admission"] = budget.log.copy()
        budget.observe(replace(ample, free_inactive_gib=8, file_backed_gib=4), True)
        guard = budget.log | {"worker_threads": 5, "hardware": "Apple M5", "completed": True, "wall_s": 3}
        report = {
            "result": {"packages": {"onnxruntime": "1.32.0", "kokoro-onnx": "0.6.1", "numpy": "2.5.5"}},
            "guards": 41, "elapsed_ns": 10**9,
            "resources": {
                "hardware": "Apple M5", "MLX_ENABLE_TF32": "0",
                "packages": {"torch": "2.16.0", "mlx": "0.33.0", "mlx-lm": "0.32.2", "transformers": "5.27.1"},
            },
        }
        cli.validate_resources("m5", plan, report, guard)
        for broken in ({"samples": 1}, {"completed": False}, {"stable_s": 9}, {"worker_threads": 0}):
            with self.assertRaises(ValueError):
                cli.validate_resources("m5", plan, report, guard | broken)
        report["resources"]["MLX_ENABLE_TF32"] = "1"
        with self.assertRaises(ValueError):
            cli.validate_resources("m5", plan, report, guard)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = self.root / "t4"
        self.folder.mkdir()
        self.plan = protocol()
        self.path = self.folder / "requests.jsonl"
        self.complete = self.folder / "complete.json"

    def make(self, ids=GOOD, mutate=None):
        header = cli.signature(self.plan, "t4", "e" * 32, STATUS)
        record.write(self.folder / "source.json", header)
        source = record.sha(self.folder / "source.json")
        start = perf_counter_ns()
        journal = record.Journal(self.folder, start, 60)
        journal.guard()
        begin = perf_counter_ns()
        panel = study.collect(Generator(ids), Vocabulary(), Voice(), PROMPTS, guard=journal.guard, emit=journal.emit)
        duration = perf_counter_ns() - begin
        rows = panel["rows"]
        if mutate:
            mutate(rows)
            entries = [json.loads(line) for line in self.path.read_bytes().splitlines()]
            self.path.write_bytes(b"".join(record.encode(e | {"trial": r}, line=True)
                                          for e, r in zip(entries, rows, strict=True)))
        result = {
            "study": "D39", "device": "t4_singleton_preloaded", "scope": "P40_exposed_development_context",
            "p40": native.P40, "checkpoint": native.CONTEXT, "inputs": native.DEV, "backbone": native.BACKBONE,
            "voice": native.VOICE, "kokoro": native.ONNX, "sample_rate": 24000, "gap": 4320,
            "cap": 192, "stops": [248046, 248044], "timing_evidence": True, "origin": "fresh_stream_start",
            "packages": {"onnxruntime": "1.32.0", "kokoro-onnx": "0.6.1", "numpy": "2.0.2"},
            "setup_ns": 1, "warm_ns": panel["warm_ns"], "panel_ns": duration, "rows": rows,
            "summary": study._report(rows),
        }
        resources = {
            "hardware": "Tesla T4", "runtime": "5.27.1", "torch": "2.14.1+cu130", "cuda": "13.0",
            "before": native.BACKBONE, "after": native.BACKBONE, "fetch_ns": 1, "load_ns": 1,
            "peak_bytes": 1, "reserved_bytes": 2, "threads": 1, "interop": 1,
        }
        journal.finish(source, resources, result)
        record.write(self.folder / "exit.json", {
            "source": source, "success": True, "controller_ns": perf_counter_ns() - start,
        })
        return rows

    def verified(self, prompts=PROMPTS):
        with patch.object(cli, "DEV", self.folder / "source.json"), patch.object(native, "_prompts", return_value=prompts):
            return cli.verify("t4", self.plan, self.folder)

    def test_replay_cold_and_warm_same_device_only(self):
        self.make()
        summary = self.verified()
        self.assertEqual(summary["first_decoder_request"]["n"], 1)
        self.assertEqual(summary["subsequent_requests"]["n"], 35)
        self.assertEqual(len(summary["attempts"]), 36)
        result = summary["worker"]["result"]["summary"]
        self.assertEqual(result["paired"]["without_first_triple"]["preview"]["first_nonzero_ms"]["n"], 11)
        self.assertFalse(result["observed_playback"] or result["promote"])
        with self.assertRaisesRegex(ValueError, "Changed issued prompt"):
            self.verified(PROMPTS | {0: [123]})
        with self.assertRaises(ValueError):
            cli.verify("m5", self.plan, self.folder)

    def test_rejected_trials_are_not_removed(self):
        self.make(REPEAT)
        summary = self.verified()["worker"]["result"]["summary"]
        self.assertIsNone(summary["paired"])
        self.assertEqual(summary["status"]["preview"], {"repeated_trigram": 12})
        self.assertEqual(summary["cost_all_attempts"]["preview"]["n"], 12)

    def test_path_and_pcm_mismatch_are_retained(self):
        def mismatch(rows):
            rows[1]["tokens"] = "d" * 64
            rows[3]["audio"]["pcm"] = "a" * 64

        self.make(mutate=mismatch)
        result = self.verified()["worker"]["result"]["summary"]
        self.assertIsNone(result["paired"])
        self.assertEqual([x["index"] for x in result["failures"]], [0, 1])

    def test_rehashing_incomplete_or_changed_events_is_not_enough(self):
        self.make()
        original = [json.loads(line) for line in self.path.read_bytes().splitlines()]
        for failure in ("missing", "duplicate", "status", "counter", "clock", "stall", "extra", "wrong_order"):
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                rows = deepcopy(original)
                row = rows[0]["trial"]
                if failure == "missing":
                    rows.pop()
                elif failure == "duplicate":
                    rows.append(rows[0])
                elif failure == "counter":
                    row["work"][0]["thread_cpu_ns"] = -1
                elif failure == "clock":
                    rows[1]["end_ns"] = rows[0]["end_ns"]
                elif failure == "stall":
                    row["audio"]["projected_stall_ns"] += 1
                elif failure == "extra":
                    row["sentence"] = "forbidden"
                elif failure == "wrong_order":
                    rows[1], rows[2] = rows[2], rows[1]
                else:
                    row["status"] = "blocked"
                self.path.write_bytes(b"".join(record.encode(r, line=True) for r in rows))
                record.replay(self.path, record.read(self.complete) | {"journal": record.sha(self.path)})

    def test_forged_summary_and_guard_count_fail(self):
        self.make()
        proof = record.read(self.complete)
        for key in ("guards", "requests"):
            self.complete.write_bytes(record.encode(proof | {key: proof[key] - 1}))
            with self.assertRaises(ValueError):
                self.verified()
        proof["result"]["summary"]["status"] = {}
        self.complete.write_bytes(record.encode(proof))
        with self.assertRaises(ValueError):
            self.verified()

    def test_error_row_is_durable_without_completion(self):
        journal = record.Journal(self.folder, perf_counter_ns(), 60)
        journal.emit({"status": "error", "error": "RuntimeError", "wall_ns": 32})
        self.assertEqual(json.loads(self.path.read_bytes())["trial"]["status"], "error")
        with self.assertRaises(FileExistsError):
            record.Journal(self.folder, perf_counter_ns(), 60)
        self.assertFalse(self.complete.exists())
