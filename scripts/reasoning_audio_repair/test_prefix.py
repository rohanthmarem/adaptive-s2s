import json
import os
import unittest
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import measure_asr, prefix, recognition, stages
from .common import Rejected, encoded, load, pin, seal, sha
from .test_timing import synthetic_run


@contextmanager
def interrupted(count=2):
    with synthetic_run() as (tasks, summary, seen):
        pilot = measure_asr.measure(summary)
        first = recognition.keys_for(tasks, True)
        remaining = [k for k in recognition.keys_for(tasks, False) if k not in first]
        clips = recognition.speech_refs(tasks, remaining)
        digest = pin(load(recognition.recognition_path(True), "asr")["engine"])
        folder = recognition.WORK / "asr" / digest
        paths = [folder / (key + ".json") for key in clips]
        for i, key in enumerate(list(clips)[:count]):
            seal(paths[i], "recognized", {"clip": clips[key], "engine": digest, "elapsed_ns": i + 5,
                                          "input_ns": 2, "recognition_ns": i + 3,
                                          "text": 'opaque "token"\\ \u0007, \n", "entries":{耳' if i else ""})
        yield summary, pilot, paths, seen


def alter(path, **edits):
    body = load(path, "recognized")
    path.unlink()
    seal(path, "recognized", {**body, **edits})


class PrefixTest(unittest.TestCase):
    def test_private_values_never_deserialized(self):
        with interrupted() as (summary, pilot, paths, seen):
            parse = json.loads
            original = {p: p.read_bytes() for p in paths if p.exists()}

            def checked(raw):
                self.assertIs(type(raw), bytes)
                for value in (b"hidden", b"reference", b"prior", b"opaque", b"syn thetic", b'"text"'):
                    self.assertNotIn(value, raw)
                return parse(raw)

            with (patch.object(recognition, "run", side_effect=AssertionError),
                  patch.object(recognition, "recognizer", side_effect=AssertionError),
                  patch.object(recognition, "speech16", side_effect=AssertionError),
                  patch.object(json, "loads", side_effect=checked) as calls):
                report = prefix.inspect(summary, pilot)
                prefix.check_prefix(report, pilot)
            self.assertEqual(calls.call_count, summary["tasks"])
            self.assertEqual(len(seen), pilot["unique_clips"])
            self.assertEqual(report["partial"]["work"]["unique"], 2)
            self.assertEqual(report["partial"]["input_ns"], 4)
            self.assertEqual(report["partial"]["recognition_ns"], 7)
            self.assertEqual(report["pending"]["unique"], len(paths) - 2)
            self.assertEqual(original, {p: p.read_bytes() for p in paths if p.exists()})
            self.assertNotIn(b"opaque", encoded(report))
            self.assertEqual(report, prefix.inspect(summary, pilot))

    def test_empty_and_one_remaining(self):
        for count in (0, -1):
            with interrupted(count) as (summary, pilot, paths, _):
                report = prefix.inspect(summary, pilot)
                prefix.check_prefix(report, pilot)
                self.assertEqual(report["pending"]["unique"], 1 if count else len(paths))

    def test_missing_middle_entry(self):
        with interrupted() as (summary, pilot, paths, _):
            paths[0].unlink()
            with self.assertRaisesRegex(Rejected, "noncontiguous_prefix"):
                prefix.inspect(summary, pilot)

    def test_unexpected_temp_file(self):
        with interrupted() as (summary, pilot, paths, _):
            paths[0].with_name("tmp123").touch()
            with self.assertRaisesRegex(Rejected, "noncontiguous_prefix"):
                prefix.inspect(summary, pilot)

    def test_full_cache_or_result_forbidden(self):
        with interrupted(None) as (summary, pilot, _, _):
            with self.assertRaisesRegex(Rejected, "prefix_size"):
                prefix.inspect(summary, pilot)
        with interrupted() as (summary, pilot, _, _):
            recognition.recognition_path(False).touch()
            with self.assertRaisesRegex(Rejected, "existing_full_result"):
                prefix.inspect(summary, pilot)

    def test_damaged_bytes(self):
        with interrupted() as (summary, pilot, paths, _):
            raw = paths[1].read_bytes()
            paths[1].write_bytes(raw.replace(b"opaque", b"changed"))
            with self.assertRaisesRegex(Rejected, "broken_seal"):
                prefix.inspect(summary, pilot)
            paths[1].write_bytes(raw + b"\n")
            with self.assertRaisesRegex(Rejected, "record_footer"):
                prefix.inspect(summary, pilot)

    def test_resealed_partial_alters_commitment(self):
        with interrupted() as (summary, pilot, paths, _):
            original = prefix.inspect(summary, pilot)
            alter(paths[0], text="replacement")
            changed = prefix.inspect(summary, pilot)
            self.assertNotEqual(changed.pop("pin"), original.pop("pin"))
            self.assertEqual(original, changed)

    def test_pilot_entry_bound_to_sealed_manifest(self):
        with interrupted() as (summary, pilot, paths, _):
            path = next(p for p in paths[0].parent.iterdir() if p not in paths)
            alter(path, text="changed")
            with self.assertRaisesRegex(Rejected, "pilot_changed"):
                prefix.inspect(summary, pilot)
            with self.assertRaisesRegex(Rejected, "broken_seal"):
                prefix.inspect(summary, {**pilot, "pin": pin("wrong")})

    def test_reassigned_clip_and_engine(self):
        with interrupted() as (summary, pilot, paths, _):
            paths[0].write_bytes(paths[1].read_bytes())
            with self.assertRaisesRegex(Rejected, "clip_assignment"):
                prefix.inspect(summary, pilot)
        with interrupted() as (summary, pilot, paths, _):
            alter(paths[0], engine=pin("invalid"))
            with self.assertRaisesRegex(Rejected, "cache_record"):
                prefix.inspect(summary, pilot)

    def test_invalid_clocks_or_text(self):
        for changes in ({"elapsed_ns": 7}, {"input_ns": True}, {"text": ["invalid"]}, {"unexpected": 1}):
            with interrupted() as (summary, pilot, paths, _):
                alter(paths[0], **changes)
                with self.assertRaises(Rejected):
                    prefix.inspect(summary, pilot)

    def test_disallowed_links(self):
        for link in (os.symlink, os.link):
            with interrupted() as (summary, pilot, paths, _):
                dest = recognition.WORK / "external"
                paths[0].rename(dest)
                link(dest, paths[0])
                with self.assertRaisesRegex(Rejected, "cache_redirect"):
                    prefix.inspect(summary, pilot)

    def test_pilot_phase_tampering_keeps_total(self):
        with interrupted() as (summary, pilot, _, _):
            report = prefix.inspect(summary, pilot)
            report["pilot"]["input_ns"] += 1
            report["pilot"]["recognition_ns"] -= 1
            with self.assertRaisesRegex(Rejected, "pilot_phase_mismatch"):
                prefix.check_prefix(report, pilot)

    def test_report_accounting(self):
        with interrupted() as (summary, pilot, _, _):
            report = prefix.inspect(summary, pilot)
            for arm, key in (("partial", "input_ns"), ("pilot", "recognition_ns"), ("pending", "frames"),
                             ("coverage", "shared_pcm"), ("coverage", "unique_pcm")):
                bad = deepcopy(report)
                bad[arm][key] = 0 if key != "shared_pcm" else 10000
                with self.assertRaises(Rejected):
                    prefix.check_prefix(bad, pilot)


class GuardTest(unittest.TestCase):
    def test_zero_growth_from_running_minimum(self):
        clean = {"growth_mib": 0, "new_swapouts": 0}
        for stage in ("check-prefix", "prefix"):
            stages.check_swap(stage, 20, 20, clean)
            stages.check_swap(stage, 20, 15, clean)
            for key in clean:
                with self.assertRaisesRegex(Rejected, "swap_increased"):
                    stages.check_swap(stage, 20, 15, {**clean, key: 1})
        with self.assertRaisesRegex(Rejected, "swap_changed"):
            stages.check_swap("complete-asr", 20, 15, clean)

    def test_commands_exclude_model_and_outputs(self):
        record = {"stage": "prefix", "pilot": {"pin": "a" * 40, "receipt": sha(b"pilot")},
                  "preparation": {"pin": "b" * 40, "receipt": sha(b"preparation")}}
        self.assertEqual(stages.arguments(record), ["-S", "-m", stages.MODULE + "prefix",
                         "--preparation-registry", "b" * 40, "--preparation-receipt", sha(b"preparation"),
                         "--pilot-registry", "a" * 40, "--pilot-receipt", sha(b"pilot")])
        self.assertEqual(stages.STEPS["prefix"], stages.STEPS["check-prefix"])
        self.assertEqual(stages.PREVIOUS["prefix"], "check-prefix")

    def test_prefix_reads_only_pinned_stop_with_matching_worker(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            worker = "scripts/reasoning_audio_repair/"
            origin = {"preparation": {"pin": "c" * 40, "receipt": pin(8), "template_receipt": pin(1)},
                      "pilot": {"asr": pin(2)}, "prepared": pin(3),
                      "files": {worker + "stages.py": "old", worker + "recognition.py": "unchanged"},
                      "previous": {"pin": "d" * 40}, "tests_receipt": pin(4)}
            source = root / "complete_asr_slot.json"
            source.write_bytes(encoded(origin))
            stopped = {"pin": stages.git_blob(source), "receipt": pin(5)}
            files = {**origin["files"], worker + "prefix.py": "new", worker + "test_prefix.py": "tests",
                     worker + "stages.py": "changed"}
            record = {**origin, "stopped": stopped, "files": files}
            receipt = {"stage": "complete-asr", "pin": stopped["pin"], "ok": False, "previous": pin(4),
                       "stop": "swap_changed", "growth_mib": 0, "new_swapouts": 0,
                       "output_sha256": sha(b""), "freeze": pin(6)}
            checks = {"report": {"tests": 27}, "freeze": pin(6)}
            prepared = {"report": {"pin": pin(3)}, "previous": pin(1)}
            with (patch.object(stages, "WORK", root), patch.object(stages, "CONFIG", root / "protocol.json"),
                  patch.object(stages, "load", return_value=receipt) as read,
                  patch.object(stages, "guard_receipt", side_effect=[checks, prepared]),
                  patch.object(stages, "pilot_binding", return_value="pilot")):
                self.assertEqual(stages.prefix_binding(record), "pilot")
                read.assert_called_once_with(root / "checks" / stopped["pin"] / "complete-asr" / "receipt.json",
                                             "guard", stopped["receipt"])
                for field, bad in (("ok", True), ("stop", "memory"), ("previous", pin(9)),
                                   ("growth_mib", 1), ("new_swapouts", 1), ("output_sha256", sha(b"data"))):
                    read.return_value = {**receipt, field: bad}
                    with self.assertRaisesRegex(Rejected, "unexpected_stop"):
                        stages.prefix_binding(record)
                for key in ("recognition.py", "extra.py"):
                    altered = {**record, "files": {**files, worker + key: "altered"}}
                    with self.assertRaisesRegex(Rejected, "prefix_drift"):
                        stages.prefix_binding(altered)


class ControllerGroupsTest(unittest.TestCase):
    def setUp(self):
        self.first = ["10 9 10 Ss+ 0.0 python /bin/colab-pool run --account mac",
                      "11 10 10 S+ 0.0 python coordinator"]
        self.second = ["21 20 21 Ss 0.0 /bin/zsh -c python -m scripts.run_v6_toy --launch",
                       "22 21 21 S 0.0 python -m scripts.run_v6_toy --launch",
                       "23 22 21 S 0.0 python /bin/colab-pool run --account vm",
                       "24 23 21 S 0.0 python /bin/colab exec --session synthetic"]
        self.chain = []
        for line in self.first + self.second:
            pid, parent, group, _, _, body = line.split(None, 5)
            self.chain.append({"pid": int(pid), "parent": int(parent), "group": int(group),
                               "bytes": len(body.encode()), "sha256": sha(body.encode())})

    def check(self, lines):
        return stages.check_controllers(lines, self.chain, idle_or_absent=True, independent=True)

    def test_each_complete_idle_group_may_exit(self):
        unrelated = ["95 1 95 R 12.5 editor"]
        for group in ([], self.first, self.second, self.first + self.second):
            self.assertEqual(self.check(group + unrelated), len(group))
        with self.assertRaisesRegex(Rejected, "missing_controller"):
            stages.check_controllers(self.first, self.chain, idle_or_absent=True)
        with self.assertRaisesRegex(Rejected, "controller_policy"):
            stages.check_controllers(self.first, self.chain, independent=True)

    def test_every_incomplete_combination_rejected(self):
        lines = self.first + self.second
        for mask in range(1 << len(lines)):
            group = [row for index, row in enumerate(lines) if mask & (1 << index)]
            if group in ([], self.first, self.second, lines):
                continue
            with self.assertRaisesRegex(Rejected, "partial_controller"):
                self.check(group)

    def test_unknown_active_and_changed_processes_block(self):
        lines = self.first + self.second
        for index, row in enumerate(lines):
            for change in (row.replace("0.0", "0.1"), row.replace(" S", " R"), row + " changed"):
                with self.assertRaises(Rejected):
                    self.check([*lines[:index], change, *lines[index + 1:]])
        for unknown in ("91 9 91 S 0.0 python /bin/colab-pool run --account auto",
                        "92 9 92 S 0.0 python /bin/colab exec --session different",
                        "93 9 21 S 0.0 unknown", "94 11 94 S 0.0 unknown"):
            with self.assertRaisesRegex(Rejected, "unknown_controller"):
                self.check([unknown])
