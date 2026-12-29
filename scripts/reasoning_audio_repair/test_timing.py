import json
import unittest
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import archive, audio_only, measure_asr, recognition, stages
from .common import PLAN, SOURCE, Rejected, encoded, pin, rank, seal, sha, subset
from .cost import answer_cost, audio_cost, estimate_remaining, generation_cost, times, workload
from .pcm import RATES, inventory
from .timing_checks import check_complete, check_pilot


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
def synthetic_run(tasks=None):
    tasks = conversations() if tasks is None else tasks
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


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.lines = ["51 42 51 Ss 0.0 /bin/zsh -c python -m scripts.run_v6_mock --launch",
                      "52 51 51 S 0.0 python -m scripts.run_v6_mock --launch",
                      "53 52 51 I 0.0 python /bin/colab-pool run --gpu T4 --session mock",
                      "54 53 51 S+ 0.0 python /bin/colab exec -s mock -f source"]
        self.chain = []
        for line in self.lines:
            pid, parent, group, _, _, body = line.split(None, 5)
            self.chain.append({"pid": int(pid), "parent": int(parent), "group": int(group),
                               "bytes": len(body.encode()), "sha256": sha(body.encode())})

    def check(self, lines):
        return stages.check_controllers(lines, self.chain, idle_or_absent=True)

    def test_absence_or_intact_idle_group(self):
        unrelated = "71 1 71 R 7.8 unrelated"
        self.assertEqual(self.check([unrelated]), 0)
        self.assertEqual(self.check([*self.lines, unrelated]), 4)
        with self.assertRaises(Rejected):
            stages.check_controllers([unrelated.replace("7.8 ", "")], self.chain)
        for lines in (self.lines[1:], self.lines[:-1], [*self.lines, self.lines[0]], ["51 42"],
                      ["55 1 51 R 0.1 /bin/zsh"], ["56 52 56 S 0.0 child"],
                      ["57 1 57 S 0.0 python /bin/colab-pool run --gpu T4"]):
            with self.assertRaises(Rejected):
                self.check(lines)

    def test_reject_any_nonzero_cpu_state_or_command_drift(self):
        for index, line in enumerate(self.lines):
            for replacement in ("0.1", "10.0", "-", "", "NaN"):
                changed = self.lines.copy()
                changed[index] = line.replace("0.0", replacement)
                with self.assertRaises(Rejected):
                    self.check(changed)
        for altered in (self.lines[-1].replace(" S+", " R+"), self.lines[-1] + " --unknown",
                        self.lines[-1].replace("54 53 51", "54 51 51")):
            with self.assertRaises(Rejected):
                self.check([*self.lines[:-1], altered])

    def test_preflight_uses_full_commands_and_reported_cpu(self):
        raw = SimpleNamespace(stdout=("\n".join(self.lines) + "\n").encode())
        with patch.object(stages.subprocess, "run", return_value=raw) as read:
            self.assertEqual(stages.inspect_controllers(self.chain, idle_or_absent=True), 4)
        self.assertEqual(read.call_args.args[0], ["/bin/ps", "-axww", "-o", "pid=,ppid=,pgid=,stat=,pcpu=,command="])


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
            check_complete(full, summary, pilot)
            self.assertEqual(full["cached_clips"], len(first["entries"]))
            combined = recognition.read_asr(tasks, summary["pin"], full["pin"], False)
            self.assertEqual(recognition.recognition_path(True).read_bytes(), previous)
            self.assertEqual(len(seen), summary["unique"])
            self.assertEqual(set(seen), set(combined["entries"]))
            self.assertTrue(all(combined["entries"][k] == v for k, v in first["entries"].items()))

    def test_complete_stage_checks_carried_clocks_and_fields(self):
        with synthetic_run() as (_, summary, _):
            pilot = measure_asr.measure(summary)
            full = measure_asr.measure(summary, pilot["pin"])
            for changes in ({"cached_clips": 0}, {"computed_ns": full["asr_ns"]}, {"pin": pilot["pin"]},
                            {"extra": "forbidden"}, {"forecast": pilot["forecast"]}):
                with self.assertRaises(Rejected):
                    check_complete({**full, **changes}, summary, pilot)
            changed = deepcopy(full)
            workload = changed["cost"]["work"]
            workload["nominal_30s_windows"] += 1
            next(iter(workload["rates"].values()))["windows"] += 1
            with self.assertRaisesRegex(Rejected, "changed_duration"):
                check_complete(changed, summary, pilot)

    def test_pilot_binding_requires_same_audio_model_and_observations(self):
        with synthetic_run() as (_, summary, _):
            pilot = measure_asr.measure(summary)
            folder = recognition.WORK
            slot = folder / "pilot_asr_slot.json"
            filename = "scripts/reasoning_audio_repair/recognition.py"
            spec = {"files": {filename: "frozen"}, "preparation": {"receipt": "original"},
                    "prepared": summary["pin"], "tests_receipt": pin("timing")}
            slot.write_bytes(encoded(spec))
            entry = {"pin": stages.git_blob(slot), "asr": pilot["pin"], "receipt": pin("first")}
            proof = {"report": pilot, "previous": spec["tests_receipt"]}
            full = {**spec, "pilot": entry, "worker_seconds": pilot["forecast"]["reserved_s"],
                    "status": {"ready": True}, "retained_clips": pilot["unique_clips"],
                    "remaining_clips": pilot["forecast"]["work"]["unique"]}
            with (patch.object(stages, "CONFIG", folder / "protocol.json"),
                  patch.object(stages, "guard_receipt", return_value=proof) as read):
                self.assertEqual(stages.pilot_binding(full, summary), pilot)
                read.assert_called_once_with("pilot-asr", entry["pin"], entry["receipt"])
                for changed in ({"files": {filename: "different"}}, {"prepared": pin("other")},
                                {"pilot": {**entry, "asr": pin("changed")}}, {"preparation": {}},
                                {"remaining_clips": 0}, {"retained_clips": 0}, {"worker_seconds": 0},
                                {"status": {"ready": False}}):
                    with self.assertRaises(Rejected):
                        stages.pilot_binding({**full, **changed}, summary)
                slot.write_bytes(encoded({**spec, "extra": "unregistered"}))
                with self.assertRaisesRegex(Rejected, "pilot_registry"):
                    stages.pilot_binding(full, summary)

    def test_missing_pilot_cache_never_redoes_a_clip(self):
        with synthetic_run() as (tasks, summary, seen):
            pilot = measure_asr.measure(summary)
            first = recognition.read_asr(tasks, summary["pin"], pilot["pin"], True)
            path = recognition.WORK / "asr" / pin(first["engine"]) / (seen[0] + ".json")
            completed = list(seen)
            path.unlink()
            with self.assertRaisesRegex(Rejected, "unexpected_cache"):
                measure_asr.measure(summary, pilot["pin"])
            self.assertEqual(seen, completed)

    def test_changed_engine_blocks_before_submission(self):
        with synthetic_run() as (_, summary, seen):
            pilot = measure_asr.measure(summary)
            completed = list(seen)
            with patch.object(recognition, "version", return_value="changed"):
                with self.assertRaisesRegex(Rejected, "asr_engine_changed"):
                    measure_asr.measure(summary, pilot["pin"])
            self.assertEqual(seen, completed)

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


class CompletionTest(unittest.TestCase):
    def test_complete_invocation_and_aggregate_receipt(self):
        with synthetic_run() as (tasks, summary, seen):
            pilot = measure_asr.measure(summary)
            receipts = {"prepare-history": summary, "pilot-asr": pilot}
            record = {"stage": "complete-asr",
                      "preparation": {"pin": "a" * 40, "receipt": pin("prepared")},
                      "pilot": {"pin": "b" * 40, "receipt": pin("pilot")}}
            command = stages.arguments(record)
            self.assertEqual(command[:2], ["-m", "scripts.reasoning_audio_repair.measure_asr"])

            def read(name, registry, digest):
                key = "preparation" if name == "prepare-history" else "pilot"
                self.assertEqual(record[key], {"pin": registry, "receipt": digest})
                return {"report": receipts[name]}

            with (patch.object(stages, "guard_receipt", side_effect=read),
                  patch.object(stages, "pilot_binding", return_value=pilot),
                  patch.object(measure_asr, "show") as output,
                  patch("sys.argv", command[1:]), patch.dict("os.environ")):
                measure_asr.main()
                output.assert_called_once()
                receipt = output.call_args.args[0]
                path = recognition.WORK / "report"
                path.write_bytes(encoded(receipt))
                self.assertEqual(stages.aggregate(record, path), receipt)
                self.assertFalse(any(secret in str(receipt) for secret in ("syn thetic", "hidden", *tasks, *seen)))
                path.write_bytes(encoded({**receipt, "unexpected": "text"}))
                with self.assertRaisesRegex(Rejected, "timing_fields"):
                    stages.aggregate(record, path)
                with self.assertRaisesRegex(Rejected, "unexpected_cache"):
                    measure_asr.measure(summary, pilot["pin"])

    def test_unseen_sample_rates_and_exact_window_tails(self):
        tasks = conversations()
        early = subset(tasks, "pilot")
        later = []
        for key, row in tasks.items():
            if key in early:
                for wave in row["audio"]:
                    wave.update(rate=48000, frames=48000)
            else:
                later.extend(row["audio"])
        for i, wave in enumerate(later):
            rate = RATES[i % len(RATES)]
            wave.update(rate=rate, frames=30 * rate + (i % 3 - 1))
        with synthetic_run(tasks) as (_, summary, seen):
            pilot = measure_asr.measure(summary)
            check_pilot(pilot, summary)
            reserve = pilot["forecast"]
            self.assertEqual(set(pilot["cost"]["work"]["rates"]), {"48000"})
            self.assertEqual(set(reserve["work"]["rates"]), {str(rate) for rate in RATES})
            self.assertEqual(reserve["unseen_rate_clips"], sum(w["rate"] != 48000 for w in later))
            self.assertEqual(reserve["work"]["nominal_30s_windows"], len(later) + len(later) // 3)
            full = measure_asr.measure(summary, pilot["pin"])
            check_complete(full, summary, pilot)
            self.assertEqual(full["coverage"]["new"]["frames"], sum(w["frames"] for w in later))
            self.assertEqual(len(set(seen)), len(seen))
            self.assertEqual(len(seen), summary["turns"])
            changed = deepcopy(full)
            changed["coverage"]["new"]["frames"] += 1
            with self.assertRaisesRegex(Rejected, "partition_counts"):
                check_complete(changed, summary, pilot)

    def test_duplicate_raw_id_and_split_collisions(self):
        rows = [(0, i, "raw", SOURCE["axis"]) for i in range(2)]
        with self.assertRaisesRegex(Rejected, "duplicate_task"):
            archive.select(rows, 2, 2)
        left, right = rank("task", 1), rank("task", 2)
        wave = clip(1, 48000)
        items = {left: {"audio": [wave]}, right: {"audio": [dict(wave)]}}
        for first, second in (([left], [left]), ([right], []), ([left, left], [right])):
            with self.assertRaisesRegex(Rejected, "task_overlap"):
                measure_asr.partition(items, first, second)
        with self.assertRaisesRegex(Rejected, "waveform_overlap"):
            measure_asr.partition(items, [left], [right])
        other = items[right]["audio"][0]
        other.update(sha256=rank("test", 2), riff_short_bytes=0)
        coverage = measure_asr.partition(items, [left], [right])
        self.assertEqual(coverage["shared_pcm"], 1)
        self.assertEqual(coverage["shared_pcm_frames"], wave["frames"])
        self.assertEqual(coverage["unique_pcm"], 1)
        self.assertEqual(coverage["reused"]["clips"] + coverage["new"]["clips"], 2)
        other["frames"] += 1
        with self.assertRaisesRegex(Rejected, "pcm_frames"):
            measure_asr.partition(items, [left], [right])

    def test_worker_budget_cannot_extend_or_overrun(self):
        watch = SimpleNamespace(log={}, stop=2500.0)
        with self.assertRaisesRegex(Rejected, "worker_window"):
            stages.bound_worker(watch, 2385, 115.1)
        stages.bound_worker(watch, 2385, 100.0)
        self.assertEqual(watch.stop, 2485.0)
        stages.bound_worker(watch, 2385, 100.1)
        self.assertEqual(watch.stop, 2485.0)
        with self.assertRaisesRegex(Rejected, "changed_worker_limit"):
            stages.bound_worker(watch, 2386, 100.2)

    @contextmanager
    def reject_modified_cache(self, cause):
        with synthetic_run() as (tasks, summary, seen):
            pilot = measure_asr.measure(summary)
            original = recognition.read_asr(tasks, summary["pin"], pilot["pin"], True)
            directory = recognition.WORK / "asr" / pin(original["engine"])
            files = [directory / (key + ".json") for key in seen]
            completed = list(seen)
            recognition.recognizer.reset_mock()
            yield files
            with self.assertRaisesRegex(Rejected, cause):
                measure_asr.measure(summary, pilot["pin"])
            recognition.recognizer.assert_not_called()
            self.assertEqual(seen, completed)
            self.assertFalse(recognition.recognition_path(False).exists())

    def test_swapped_and_extraneous_cache_records(self):
        with self.reject_modified_cache("broken_seal") as files:
            left, right = (p.read_bytes() for p in files[:2])
            files[0].write_bytes(right)
            files[1].write_bytes(left)
        with self.reject_modified_cache("unexpected_cache") as files:
            files[0].with_name(pin("extra") + ".json").write_bytes(files[0].read_bytes())

    def test_semantically_equal_reordered_bytes_are_rejected(self):
        for manifest in (False, True):
            with self.reject_modified_cache("broken_seal") as files:
                path = recognition.recognition_path(True) if manifest else files[0]
                fields = json.loads(path.read_bytes())
                reordered = dict(reversed(list(fields.items())))
                self.assertEqual(fields, reordered)
                path.write_text(json.dumps(reordered, separators=(",", ":")) + "\n")

    def test_redirects_and_hardlinks_cannot_supply_identical_bytes(self):
        with self.reject_modified_cache("cache_redirect") as files:
            copy = recognition.WORK / "alias"
            files[0].rename(copy)
            files[0].symlink_to(copy)
        with self.reject_modified_cache("cache_redirect") as files:
            (recognition.WORK / "alias").hardlink_to(files[0])
        with self.reject_modified_cache("cache_redirect") as files:
            directory = files[0].parent
            moved = recognition.WORK / "alias"
            directory.rename(moved)
            directory.symlink_to(moved, target_is_directory=True)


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
