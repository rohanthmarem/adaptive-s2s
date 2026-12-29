import json
import unittest
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import prefix, recognition, resume, stages
from .audio_only import read_audio
from .common import Rejected, checkpoint, encoded, load, pin
from .measure_asr import checked_cache
from .test_prefix import alter, interrupted


@contextmanager
def ready(count=2):
    with interrupted(count) as (prepared, pilot, paths, seen):
        tasks = read_audio(recognition.PREPARED, prepared["pin"])
        frozen = prefix.inspect(prepared, pilot)
        yield tasks, prepared, pilot, frozen, paths, seen


class ResumeTest(unittest.TestCase):
    def test_uninterrupted_manifest_shape_no_cached_text_decoding(self):
        with ready() as (tasks, prepared, pilot, frozen, paths, seen):
            staged = recognition.recognition_path(True)
            records = [staged, recognition.PREPARED, *paths[0].parent.iterdir()]
            originals = {p: p.read_bytes() for p in records}
            selected = recognition.keys_for(tasks, True)
            entire = recognition.speech_refs(tasks, recognition.keys_for(tasks, False))
            completed = set(recognition.speech_refs(tasks, selected))
            completed.update(p.stem for p in paths[:2])
            expected = [key for key in entire if key not in completed]
            parse = json.loads

            def observed(raw):
                self.assertIs(type(raw), bytes)
                for token in (b"hidden", b"opaque", b"reference", b"prior", b'"text"', b"syn thetic"):
                    self.assertNotIn(token, raw)
                return parse(raw)

            with (patch.object(json, "loads", side_effect=observed) as reads,
                  patch.object(recognition, "read_asr", side_effect=AssertionError),
                  patch.object(recognition, "run", side_effect=AssertionError)):
                result = resume.resume(prepared, pilot, frozen)
            self.assertEqual(reads.call_count, 2 * len(tasks))
            self.assertEqual(seen[pilot["unique_clips"]:], expected)
            self.assertEqual(recognition.recognizer.call_count, 2)
            self.assertEqual({p: p.read_bytes() for p in records}, originals)
            self.assertEqual(result["cached_clips"], len(completed))
            self.assertEqual(result["unique_clips"], len(entire))
            self.assertEqual(result["new"]["work"], frozen["pending"])
            self.assertNotIn(b"opaque", encoded(result))
            self.assertNotIn(b"syn thetic", encoded(result))
            self.assertFalse(set(entire) & set(encoded(result).decode().split('"')))
            previous = load(staged, "asr", pilot["pin"])
            full = checked_cache(tasks, prepared["pin"], result["pin"], False)
            self.assertEqual(previous["engine"], full["engine"])
            self.assertEqual(set(full["entries"]), set(entire))
            for key in entire:
                self.assertEqual(full["entries"][key], load(paths[0].parent / (key + ".json"), "recognized"))
            self.assertEqual(full["entries"][paths[0].stem]["text"], "")
            self.assertIn("耳", full["entries"][paths[1].stem]["text"])
            self.assertEqual(sum(full["entries"][k]["elapsed_ns"] for k in expected), result["computed_ns"])
            self.assertEqual(sum(row["elapsed_ns"] for row in full["entries"].values()), result["asr_ns"])

    def test_resume_last_clip_only(self):
        with ready(-1) as (_, prepared, pilot, frozen, paths, seen):
            initial = list(seen)
            result = resume.resume(prepared, pilot, frozen)
            self.assertEqual(seen, initial + [paths[-1].stem])
            self.assertEqual(result["cached_clips"], result["unique_clips"] - 1)

    def test_no_duplicate_on_repeat(self):
        with ready() as (_, prepared, pilot, frozen, _, seen):
            first = resume.resume(prepared, pilot, frozen)
            original = list(seen)
            with self.assertRaisesRegex(Rejected, "existing_full_result"):
                resume.resume(prepared, pilot, frozen)
            self.assertEqual(original, seen)
            self.assertIsNotNone(load(recognition.recognition_path(False), "asr", first["pin"]))

    def test_pending_order_tied_to_original_salt(self):
        with ready() as (tasks, prepared, pilot, frozen, paths, seen):
            carried, pending = resume.split(tasks, frozen)
            self.assertEqual([path.stem for path in paths[2:]], list(pending))
            self.assertEqual(seen + [path.stem for path in paths[:2]], carried)
            changed = list(reversed(recognition.keys_for(tasks, False)))
            with patch.object(recognition, "ordered", return_value=changed):
                with self.assertRaises(Rejected):
                    resume.resume(prepared, pilot, frozen)
            self.assertEqual(recognition.recognizer.call_count, 1)

    def test_reject_altered_prefix_before_model_load(self):
        for shift in ("seal", "clocks", "summary", "path", "engine"):
            with ready() as (_, prepared, pilot, frozen, paths, _):
                if shift == "seal":
                    alter(paths[1], text="reauthored")
                elif shift == "clocks":
                    frozen["partial"]["input_ns"] += 1
                elif shift == "summary":
                    frozen["pin"] = pin("different")
                elif shift == "path":
                    paths[2].symlink_to(paths[0])
                else:
                    recognition.version.return_value = "unexpected"
                with self.assertRaises(Rejected):
                    resume.resume(prepared, pilot, frozen)
                self.assertEqual(recognition.recognizer.call_count, 1)
                self.assertFalse(recognition.recognition_path(False).exists())

    def test_guard_preexisting_entry_after_model_load(self):
        with ready() as (_, prepared, pilot, frozen, paths, seen):
            model = recognition.recognizer.return_value
            previous = list(seen)

            def changed(config):
                paths[2].write_bytes(paths[0].read_bytes())
                return model

            recognition.recognizer.side_effect = changed
            with self.assertRaisesRegex(Rejected, "unexpected_entry"):
                resume.resume(prepared, pilot, frozen)
            self.assertEqual(previous, seen)
            self.assertFalse(recognition.recognition_path(False).exists())

    def test_prevent_mid_run_carried_or_new_mutation(self):
        for slot, reason in ((1, "changed_carried_entries"), (2, "broken_seal")):
            with ready() as (_, prepared, pilot, frozen, paths, _):
                capture = resume.append_one

                def mutate(path, model, clip, digest):
                    receipt = capture(path, model, clip, digest)
                    if path == paths[2]:
                        alter(paths[slot], text="drift")
                    return receipt

                with patch.object(resume, "append_one", side_effect=mutate):
                    with self.assertRaisesRegex(Rejected, reason):
                        resume.resume(prepared, pilot, frozen)
                self.assertFalse(recognition.recognition_path(False).exists())

    def test_fail_fast_keeps_only_new_contiguous_prefix(self):
        with ready() as (_, prepared, pilot, frozen, paths, seen):
            count = len(seen)
            old = {p: checkpoint(p) for p in paths[0].parent.iterdir()}

            def process(clip):
                if clip["sha256"] == paths[3].stem:
                    raise RuntimeError("halt")
                return clip

            recognition.speech16.side_effect = process
            with self.assertRaisesRegex(RuntimeError, "halt"):
                resume.resume(prepared, pilot, frozen)
            self.assertEqual(seen[count:], [paths[2].stem])
            self.assertFalse(recognition.recognition_path(False).exists())
            self.assertEqual(old, {p: checkpoint(p) for p in old})
            current = prefix.inspect(prepared, pilot)
            self.assertEqual(current["partial"]["work"]["unique"], 3)
            with self.assertRaisesRegex(Rejected, "prefix_changed"):
                resume.resume(prepared, pilot, frozen)
            self.assertEqual(seen[count:], [paths[2].stem])

    def test_timing_and_identity_tamper(self):
        with ready() as (_, prepared, pilot, frozen, _, _):
            result = resume.resume(prepared, pilot, frozen)
            for name in ("prefix", "computed_ns", "asr_ns", "total_ns", "model_load_ns", "frames", "cached_clips"):
                with self.assertRaises(Rejected):
                    resume.check_result({**result, name: 0}, prepared, pilot, frozen)
            for field in ("recognition_ns", "input_ns"):
                altered = deepcopy(result)
                altered["new"][field] += 1
                with self.assertRaises(Rejected):
                    resume.check_result(altered, prepared, pilot, frozen)
            altered = deepcopy(result)
            altered["new"]["input_ns"] += 1
            altered["new"]["recognition_ns"] -= 1
            with self.assertRaisesRegex(Rejected, "resume_phases"):
                resume.check_result(altered, prepared, pilot, frozen)

    def test_incomplete_assembly(self):
        with ready() as (tasks, prepared, pilot, frozen, _, _):
            engine = resume.verified_engine(prepared["pin"], pilot["pin"])
            arguments = (tasks, prepared["pin"], pilot["pin"], engine, frozen)
            _, pending = resume.split(tasks, frozen)
            with self.assertRaisesRegex(Rejected, "wrong_order"):
                resume.assemble(*arguments, dict.fromkeys(reversed(pending)))
            with self.assertRaisesRegex(Rejected, "incomplete_cache"):
                resume.assemble(*arguments, dict.fromkeys(pending))


@contextmanager
def linked():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        registry = root / "prefix_slot.json"
        code = "scripts/reasoning_audio_repair/"
        original = {"files": {code + "recognition.py": "original", code + "stages.py": "old"},
                    "previous": {"pin": "a" * 40}, "tests_receipt": pin("tests"),
                    "preparation": {"pin": "b" * 40, "receipt": pin("preparation")}, "pilot": {}, "stopped": {},
                    "prepared": pin("prepared")}
        registry.write_bytes(encoded(original))
        files = {**original["files"], code + "stages.py": "new", code + "resume.py": "worker",
                 code + "test_resume.py": "fixtures"}
        entry = {"pin": stages.git_blob(registry), "receipt": pin("prefix"), "commitment": pin("proof")}
        status = {"ready": True, "exit_code": 0, "allocation": False,
                  "host": {"pressure": 1, "minimum_gib": 10, "new_swapouts": 0, "swap_change_mib": -0.5}}
        record = {**original, "files": files, "prefix": entry, "pilot_clips": 19, "partial_clips": 160,
                  "pending_clips": 421, "charged_seconds": 368, "worker_seconds": 1800, "status": status}
        frozen = {"pin": entry["commitment"], "pilot": {"work": {"unique": 19}},
                  "partial": {"work": {"unique": 160}}, "pending": {"unique": 421}}
        audit = {"report": frozen, "previous": pin("tests"), "freeze": pin("lock")}
        evidence = {"report": {"tests": 19}, "freeze": pin("lock")}
        values = {"prefix": audit, "check-prefix": evidence, "prepare-history": {"report": {"pin": pin("prepared")}}}
        pilot = {"forecast": {"reserved_s": 2385}}
        with (patch.object(stages, "CONFIG", root / "protocol.json"),
              patch.object(stages, "guard_receipt", side_effect=lambda stage, key, digest: values[stage]),
              patch.object(stages, "prefix_binding", return_value=pilot),
              patch.object(prefix, "check_prefix")):
            yield record, frozen, evidence


class ResumeProofTest(unittest.TestCase):
    def test_stage_commands_and_limits(self):
        names = ("preparation", "pilot", "prefix")
        record = {role: {"pin": str(i) * 40, "receipt": pin(role)} for i, role in enumerate(names)}
        record["stage"] = "resume-asr"
        command = ["-m", stages.MODULE + "resume"]
        for role in names:
            command.extend(["--" + role + "-registry", record[role]["pin"], "--" + role + "-receipt", pin(role)])
        self.assertEqual(stages.arguments(record), command)
        self.assertEqual(stages.PREVIOUS["resume-asr"], "check-resume")
        self.assertEqual(stages.STEPS["check-resume"], 150)
        self.assertEqual(stages.STEPS["resume-asr"], 1850)

    def test_proof_and_unchanged_recognizer(self):
        with linked() as (record, frozen, evidence):
            self.assertIs(stages.resume_binding(record)[2], frozen)
            for key in ("prefix", "pilot", "prepared", "stopped"):
                wrong = deepcopy(record)
                wrong[key] = {"pin": "e" * 40}
                with self.assertRaises(Rejected):
                    stages.resume_binding(wrong)
            changed = deepcopy(record)
            changed["files"]["scripts/reasoning_audio_repair/recognition.py"] = "different"
            with self.assertRaisesRegex(Rejected, "resume_drift"):
                stages.resume_binding(changed)
            evidence["freeze"] = pin("unrelated")
            with self.assertRaisesRegex(Rejected, "prefix_evidence"):
                stages.resume_binding(record)

    def test_caps_counts_and_status(self):
        with linked() as (record, _, _):
            for field in ("pilot_clips", "partial_clips", "pending_clips", "charged_seconds", "worker_seconds"):
                with self.assertRaises(Rejected):
                    stages.resume_binding({**record, field: record[field] + 1})
            for key, value in (("pressure", 2), ("minimum_gib", 8.9), ("new_swapouts", 1), ("swap_change_mib", 0.1)):
                changed = deepcopy(record)
                changed["status"]["host"][key] = value
                with self.assertRaisesRegex(Rejected, "resume_status"):
                    stages.resume_binding(changed)
            for key, value in (("ready", False), ("allocation", True), ("exit_code", 1)):
                changed = deepcopy(record)
                changed["status"][key] = value
                with self.assertRaisesRegex(Rejected, "resume_status"):
                    stages.resume_binding(changed)

    def test_swap_rise_after_fall_still_fails(self):
        for stage in ("check-resume", "resume-asr"):
            clean = {"growth_mib": 0, "new_swapouts": 0}
            stages.check_swap(stage, 90, 70, clean)
            for field in clean:
                with self.assertRaisesRegex(Rejected, "swap_increased"):
                    stages.check_swap(stage, 90, 70, {**clean, field: 1})
