import struct
from copy import deepcopy
from unittest import TestCase

from scripts.decode_d61.contract import STAGES, protocol, verify_stop
from scripts.decode_d61.guard import admitted, validate
from scripts.decode_d61.inputs import approve, check_tokens, digest_ids, unpack
from scripts.reasoning_audio_repair.common import sha


class Prompt(TestCase):
    def setUp(self):
        self.prompt = list(range(44))
        self.emitted = [*range(68), 248046]
        self.raw = struct.pack("<44q", *self.prompt)
        self.expected = dict(prompt_tokens=44, prompt_sha256=sha(self.raw), code=2, generated_count=69,
                             token_sha256=sha(struct.pack("<69q", *self.emitted)), asr_sha256=sha(b" same "))

    def test_handoff_is_exact_352_bytes_in_original_order(self):
        self.assertEqual(unpack(self.raw, self.expected), self.prompt)
        self.assertEqual(digest_ids(self.prompt), self.expected["prompt_sha256"])
        for payload in (self.raw[:-1], self.raw + b"0", self.raw[::-1], self.raw[:80] + b"x" + self.raw[81:]):
            with self.assertRaises(ValueError):
                unpack(payload, self.expected)

    def test_invalid_ids_fail_even_with_corresponding_digest(self):
        for value in (-1, 248320):
            payload = struct.pack("<44q", value, *self.prompt[1:])
            with self.assertRaises(ValueError):
                unpack(payload, self.expected | {"prompt_sha256": sha(payload)})
        for value in (False, 2.0, "3"):
            with self.assertRaises(ValueError):
                digest_ids([value])

    def test_input_approval_includes_unstripped_recognition_and_frozen_cue(self):
        self.assertEqual(approve(" same ", self.prompt, 2, self.expected), self.raw)
        for args in (("same", self.prompt, 2), (" same ", self.prompt, 3), (" same ", self.prompt, 2.0),
                     (" same ", self.prompt[:-1], 2), (" same ", self.prompt[::-1], 2)):
            with self.assertRaises(ValueError):
                approve(*args, self.expected)

    def test_sequence_digest_covers_stop_and_entire_tail(self):
        check_tokens(self.emitted, self.expected)
        for ids in (self.emitted[:-1], self.emitted + [4], self.emitted[:-1] + [248044],
                    self.emitted[:62] + [111] + self.emitted[63:]):
            with self.assertRaises(ValueError):
                check_tokens(ids, self.expected)

    def test_spurious_terminal_and_unterminated_sequences_fail_even_with_matching_digest(self):
        for ids in ([248044] + self.emitted[1:], self.emitted[:-1] + [17], self.emitted[1:]):
            with self.assertRaises(ValueError):
                check_tokens(ids, self.expected | {"generated_count": len(ids), "token_sha256": digest_ids(ids)})


class Authority(TestCase):
    def setUp(self):
        self.stop = dict(plan_sha256="c" * 64, admission_sha256="1" * 64, elapsed_s=19.385076,
                         peak_combined_bytes=5435588608, pressure=1, new_swapouts=0, error="Rejected",
                         failure_suffix=[["decode_d47_clock.py", 35], ["decode_d48_lane.py", 103], ["common.py", 24]])
        stamp = dict(study="D58", mode="screen", plan=self.stop["plan_sha256"], previous="d" * 64,
                     grant_ns=101, pid=789, limit=6144, deadline=246)
        self.launch = stamp | dict(status="admitted")
        self.proof = stamp | dict(status="stopped", elapsed=19.3850761, combined=5435588608, return_code=1,
                                  initial={"out": 33}, after={"out": 33}, swap_initial=[11, 1234, 1],
                                  swap_after=[11, 1234, 1])
        self.record = dict(study="D58", phase="screen", status="stopped", plan_sha256="c" * 64,
                           admission="1" * 64, error="Rejected", failure_lines=[["main.py", 1]] + self.stop["failure_suffix"])

    def test_stop_classification_requires_all_three_artifacts(self):
        verify_stop(self.launch, self.proof, self.record, self.stop, "d" * 64)
        for place, changes in ((0, {"previous": "e" * 64}), (1, {"status": "pass"}),
                               (1, {"combined": 10}), (1, {"elapsed": 19.38}), (1, {"after": {"out": 34}}),
                               (1, {"swap_after": [11, 1234, 2]}), (2, {"failure_lines": [["common.py", 24]]}),
                               (2, {"admission": "f" * 64}), (2, {"error": "ValueError"}), (2, {"experiment": {}})):
            args = deepcopy([self.launch, self.proof, self.record])
            args[place].update(changes)
            with self.assertRaises(ValueError):
                verify_stop(*args, self.stop, "d" * 64)

    def test_stages_exclude_live_work_and_separate_model_loading(self):
        spec = protocol()
        self.assertEqual(list(STAGES), ["synthetic", "extract", "diagnostic", "export", "verify"])
        self.assertEqual(spec["guard"]["gpu"], ["diagnostic"])
        self.assertEqual(spec["guard"]["preflight"], ["extract", "diagnostic"])
        self.assertFalse(any(spec[k] for k in ("live_path", "publish", "production_changed", "promotion")))
        self.assertFalse(any(spec["extract"][k] for k in ("listener", "queue", "synthesis", "text_saved")))
        self.assertEqual(spec["attempts"]["retry"], 0)

    def test_all_stages_retain_ram_backing_pressure_and_swap_guards(self):
        proof = {"initial": {"out": 5}, "swap_initial": [16, 840, 1]}
        for cap, _ in protocol()["limits"].values():
            for initial, ram, backing in ((True, cap + 3250, cap + 250), (False, 3750, 2580)):
                sample = dict(ram=ram, diskpages=backing, out=5)
                self.assertTrue(admitted(proof, initial, cap, sample, [16, 810, 1]))
                for key in sample:
                    changed = sample | {key: sample[key] - 1}
                    self.assertFalse(admitted(proof, initial, cap, changed, [16, 810, 1]))
                for swap in ([16, 809, 1], [16, 810, 2], [17, 810, 1]):
                    self.assertFalse(admitted(proof, initial, cap, sample, swap))

    def test_extract_and_diagnostic_require_preflight_and_process_evidence(self):
        for stage in ("extract", "diagnostic"):
            cap, deadline = protocol()["limits"][stage]
            sample = dict(ram=cap + 3250, diskpages=cap + 250, out=3)
            launch = dict(study="D61", mode=stage, plan="1" * 64, pid=11, grant_ns=40, limit=cap, deadline=deadline,
                          previous="c" * 64, initial=sample, after=sample, swap_initial=[20, 840, 1],
                          swap_after=[20, 840, 1], status="admitted", preflight_ns=1)
            proof = launch | dict(status="pass", elapsed=3.6, empty_group=True, return_code=0, samples=4, concurrent=1,
                                  combined=200, rss=100, physical=185, receipt="a" * 64)
            validate(launch, proof, stage, launch["plan"], launch["previous"])
            for changes in ({"preflight_ns": 0}, {"combined": (cap << 20) + 1}, {"samples": 0},
                            {"empty_group": False}, {"previous": None}, {"elapsed": deadline + .01}):
                with self.assertRaises(ValueError):
                    validate(launch, proof | changes, stage, launch["plan"], launch["previous"])
