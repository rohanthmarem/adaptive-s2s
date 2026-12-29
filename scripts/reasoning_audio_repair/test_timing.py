import json
import unittest
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import audio_only, measure_asr, recognition
from .common import PLAN, SOURCE, Rejected, encoded, pin, rank, seal
from .cost import answer_cost, audio_cost, estimate_remaining, generation_cost, times, workload
from .pcm import RATES, inventory
from .timing_checks import check_pilot


def timing(first=0.1, total=0.5, tokens=5):
    return {"output": {"tokens": list(range(tokens)), "reason": "stop", "prompt_tokens": 10,
                       "first_s": first, "elapsed_s": total}}


def overflow():
    return {"output": {"reason": "overflow", "prompt_tokens": 8200, "tokens": [], "first_s": None,
                       "elapsed_s": 0.0}}


def clip(n, rate):
    return {"sha256": rank("test", n), "frames": rate // 2, "rate": rate,
            "pcm_sha256": rank("pcm", n), "riff_short_bytes": 4}


def conversations(count=8):
    records = {}
    for i in range(count):
        size = i % 6 + 3
        clips = [clip([i, turn], RATES[(turn + i) % len(RATES)]) for turn in range(size)]
        task = {"reference": ['hidden text ],"prior":[ \\\\ \n'], "prior": ["hidden reply"] * (size - 1),
                "audio": clips}
        task["reference"] *= size
        if i == 0:
            task["absent_prior"] = size - 1
            task["prior"][-1] = None
        records[rank("task", i)] = task
    decoy = {rank("task", count + 1): {"audio": clips, "prior": ["hidden reply"]}}
    task["reference"][-1] += encoded(decoy).decode()
    return records


def prepared(folder, tasks):
    path = folder / "prepared.json"
    body = {"tasks": tasks, "bounds": pin("bounds"), "index": pin("index"), "presence": pin("presence")}
    key = seal(path, "prepared", body)
    stats = inventory(tasks)
    return path, {"pin": key, **stats, "tasks": len(tasks), "user_turns": stats["turns"]}


@contextmanager
def synthetic_run():
    tasks = conversations()
    seen = []

    def transcribe(signal, **options):
        if options != PLAN["asr"]["options"]:
            raise AssertionError("options")
        seen.append(signal["sha256"])

        def segments():
            yield SimpleNamespace(text=" syn ")
            yield SimpleNamespace(text=" thetic ")

        return segments(), None

    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        path, summary = prepared(root, tasks)
        with (patch.dict(SOURCE, target_rows=len(tasks)),
              patch.object(recognition, "version", return_value="synthetic"),
              patch.object(recognition, "WORK", root),
              patch.object(recognition, "PREPARED", path),
              patch.object(measure_asr, "PREPARED", path),
              patch.object(recognition, "speech16", side_effect=lambda record: record),
              patch.object(recognition, "recognizer", return_value=SimpleNamespace(transcribe=transcribe))):
            yield tasks, summary, seen


class ProjectionTest(unittest.TestCase):
    def test_only_audio_deserialized(self):
        tasks = conversations(117)
        with TemporaryDirectory() as temp:
            path, summary = prepared(Path(temp), tasks)
            parse = json.loads

            def checked(raw):
                self.assertIs(type(raw), bytes)
                for secret in (b"hidden", b"reference", b"prior", b"absent_prior"):
                    self.assertNotIn(secret, raw)
                return parse(raw)

            with patch.object(audio_only.json, "loads", side_effect=checked) as loads:
                records = audio_only.read_audio(path, summary["pin"])
            self.assertEqual(loads.call_count, 117)
            self.assertEqual(records, {k: {"audio": value["audio"]} for k, value in tasks.items()})

    def test_full_digest_including_ignored_text_before_projection(self):
        with TemporaryDirectory() as temp:
            path, summary = prepared(Path(temp), conversations(117))
            raw = path.read_bytes()
            with patch.object(audio_only.json, "loads", side_effect=AssertionError):
                with self.assertRaisesRegex(Rejected, "preparation_bytes"):
                    audio_only.audio_projection(raw.replace(b"hidden", b"masked", 1), summary["pin"])
                with self.assertRaisesRegex(Rejected, "preparation_footer"):
                    audio_only.audio_projection(raw, pin("other"))
                with self.assertRaisesRegex(Rejected, "preparation_footer"):
                    audio_only.audio_projection(raw + b" ", summary["pin"])

    def test_shape_gate(self):
        for field, value in (("rate", 16000), ("frames", 0), ("frames", True), ("riff_short_bytes", 3),
                             ("sha256", "invalid"), ("extra", "bad")):
            with TemporaryDirectory() as temp, self.assertRaises(Rejected):
                tasks = conversations(117)
                next(iter(tasks.values()))["audio"][0][field] = value
                path, summary = prepared(Path(temp), tasks)
                audio_only.read_audio(path, summary["pin"])


class ExecutionTest(unittest.TestCase):
    def test_six_pilot_records_reused_without_recognizing_again(self):
        with synthetic_run() as (tasks, summary, seen):
            pilot = measure_asr.measure(summary)
            check_pilot(pilot, summary)
            self.assertFalse(any(secret in str(pilot) for secret in ("syn thetic", "hidden", *tasks)))
            keys = recognition.keys_for(tasks, True)
            self.assertEqual(len(keys), 6)
            self.assertEqual(seen, list(recognition.speech_refs(tasks, keys)))
            first = recognition.read_asr(tasks, summary["pin"], pilot["pin"], True)
            self.assertTrue(all(row["text"] == "syn thetic" for row in first["entries"].values()))
            previous = recognition.recognition_path(True).read_bytes()
            with self.assertRaisesRegex(Rejected, "unexpected_cache"):
                measure_asr.measure(summary)
            full = measure_asr.measure(summary, pilot["pin"])
            self.assertEqual(full["cached_clips"], len(first["entries"]))
            combined = recognition.read_asr(tasks, summary["pin"], full["pin"], False)
            self.assertEqual(recognition.recognition_path(True).read_bytes(), previous)
            self.assertEqual(len(seen), summary["unique"])
            self.assertEqual(set(seen), set(combined["entries"]))
            self.assertTrue(all(combined["entries"][k] == v for k, v in first["entries"].items()))

    def test_changed_pilot_cache_blocks_before_more_calls(self):
        with synthetic_run() as (tasks, summary, seen):
            pilot = measure_asr.measure(summary)
            first = recognition.read_asr(tasks, summary["pin"], pilot["pin"], True)
            path = recognition.WORK / "asr" / pin(first["engine"]) / (seen[0] + ".json")
            original = path.read_bytes()
            path.write_bytes(original.replace(b"syn thetic", b"overwritten"))
            count = len(seen)
            with self.assertRaisesRegex(Rejected, "broken_seal"):
                measure_asr.measure(summary, pilot["pin"])
            self.assertEqual(len(seen), count)

    def test_cpu_contract_no_network_or_fallback(self):
        runtime = SimpleNamespace(device="cpu", compute_type="int8_float32", num_workers=1)
        model = SimpleNamespace(model=runtime)
        config = dict(PLAN["asr"], files={})
        loader = Mock(return_value=model)
        with (TemporaryDirectory() as temporary,
              patch.object(recognition, "snapshot", return_value=Path(temporary)),
              patch.dict("sys.modules", faster_whisper=SimpleNamespace(WhisperModel=loader))):
            self.assertIs(recognition.recognizer(config), model)
            loader.assert_called_once_with(temporary, device="cpu", compute_type="int8", cpu_threads=1,
                                                 num_workers=1, local_files_only=True)
            for field, value in (("device", "cuda"), ("compute_type", "float32"), ("num_workers", 2)):
                with patch.object(runtime, field, value), self.assertRaisesRegex(Rejected, "unexpected_asr_backend"):
                    recognition.recognizer(config)

    def test_prior_mismatch_before_first_call(self):
        with synthetic_run() as (_, summary, seen):
            with self.assertRaisesRegex(Rejected, "asr_inputs"):
                measure_asr.measure(dict(summary, frames=summary["frames"] + 1))
            self.assertEqual(seen, [])

    def test_invalid_clock_and_cost_summary(self):
        with synthetic_run() as (_, summary, _):
            measured = measure_asr.measure(summary)
            for field, value in (("cached_clips", 1), ("computed_ns", 0), ("total_ns", 1), ("extra", "str")):
                with self.assertRaises(Rejected):
                    check_pilot(dict(measured, **{field: value}), summary)
            changed = deepcopy(measured)
            changed["forecast"]["work"]["unique"] += 1
            with self.assertRaisesRegex(Rejected, "work_totals"):
                check_pilot(changed, summary)

    def test_rate_accounting_partial_window_and_unseen_rate(self):
        clips = [clip(k, rate) for k, rate in enumerate((24000, 48000, 24000, 96000))]
        clips[2]["frames"] = 30 * clips[2]["rate"] + 1
        tasks = {i: {"audio": [row]} for i, row in enumerate(clips)}
        entries = {row["sha256"]: {"clip": row, "input_ns": 1_000_000, "recognition_ns": 100_000_000}
                   for row in clips[:2]}
        result = estimate_remaining(tasks, [0, 1], entries, 500_000_000, 100_000_000)
        self.assertEqual(result["remaining_dialogues"], 2)
        self.assertEqual(result["unseen_rate_clips"], 1)
        self.assertEqual(result["work"]["nominal_30s_windows"], 3)
        self.assertAlmostEqual(result["estimated_input_s"], 0.001 * clips[2]["frames"] / 12000
                               + 0.002 * clips[3]["frames"] / 36000)
        self.assertAlmostEqual(result["estimated_work_s"]["unique"], 0.202)
        self.assertAlmostEqual(result["estimated_work_s"]["nominal_30s_windows"], 0.303)
        self.assertGreater(result["reserved_s"], max(result["estimated_work_s"].values()))
        clips[2]["frames"] -= 1
        self.assertEqual(workload({0: clips[2]})["nominal_30s_windows"], 1)


class TimingTest(unittest.TestCase):
    def test_quantiles(self):
        values = times(list(range(100)))
        self.assertEqual(values["p95"], 94)
        self.assertEqual(values["p50"], 49.5)
        self.assertEqual(times([]), {"count": 0})
        self.assertEqual(times([-1, 1], signed=True)["mean"], 0)
        for value in (-1, float("inf"), float("nan"), True, "1"):
            with self.assertRaises(Rejected):
                times([value])

    def test_source_rate_and_cache_deduplication(self):
        left, right = clip(1, 24000), clip(2, 192000)
        tasks = {"a": {"audio": [left, right]}, "b": {"audio": [right]}}
        entries = {row["sha256"]: {"elapsed_ns": 100_000_000, "clip": row, "input_ns": 10_000_000,
                                    "recognition_ns": 90_000_000} for row in (left, right)}
        with patch.dict(SOURCE, target_rows=2):
            result = audio_cost(tasks, {"entries": entries}, False)
            self.assertEqual(result["work"]["unique"], 2)
            self.assertEqual(result["turns"], 3)
            self.assertEqual(result["work"]["seconds"], 1)
            self.assertAlmostEqual(result["real_time_factor"], 0.2)
            self.assertEqual(result["final_clip_ms"]["count"], 2)
            self.assertEqual(result["phase_by_rate"]["24000"]["input_ns"], 10_000_000)
            self.assertEqual(result["phase_by_rate"]["192000"]["recognition_ns"], 90_000_000)
            entries[right["sha256"]]["clip"] = left
            with self.assertRaisesRegex(Rejected, "duration_join"):
                audio_cost(tasks, {"entries": entries}, False)
            del entries[left["sha256"]]
            with self.assertRaisesRegex(Rejected, "timing_join"):
                audio_cost(tasks, {"entries": entries}, False)

    def test_overflow_has_no_fake_latency(self):
        values = answer_cost([timing()["output"], overflow()["output"]])
        self.assertEqual(values["requests"], 2)
        self.assertEqual(values["timed"], 1)
        self.assertEqual(values["engine_first_ms"]["mean"], 100)
        self.assertEqual(values["prompt_tokens"]["max"], 8200)
        self.assertAlmostEqual(values["subsequent_tokens_s"], 10)
        self.assertIsNone(answer_cost([overflow()["output"]])["subsequent_tokens_s"])
        with self.assertRaises(Rejected):
            answer_cost([timing(0.8)["output"]])

    def test_only_full_run_exposes_arm_timing(self):
        batches = {str(k): {name: timing() for name in PLAN["arms"]} for k in range(2)}
        batches["0"]["asr_current"] = timing(first=0.2)
        batches["1"]["asr_history"] = overflow()
        self.assertEqual(set(generation_cost({"tasks": batches, "pilot": True})), {"all"})
        result = generation_cost({"tasks": batches, "pilot": False})
        pair = result["asr_paired_ms"]
        self.assertEqual((pair["total"], pair["timed"]), (2, 1))
        self.assertEqual(pair["first"]["mean"], -100)
        self.assertEqual(result["reference_paired_ms"]["timed"], 2)


if __name__ == "__main__":
    unittest.main()
