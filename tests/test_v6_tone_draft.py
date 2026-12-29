import hashlib
import json
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace

from scripts import v6_tone_draft as draft


class Stream:
    _handle = 678

    def add_listener(self, listener):
        self.listener = listener

    def emit(self, kind, text="private fixture", line_id=81, handle=678):
        event = type(kind, (), {})()
        event.stream_handle = handle
        event.line = SimpleNamespace(line_id=line_id, text=text)
        self.listener(event)
        event.line.text = "mutated"


START = 117
VOICE = START + 5120
STOP = VOICE + 9728
PCM = bytes(range(256)) * ((STOP - START) // 64)
FINAL = draft.Evidence(
    "ok", START, STOP, VOICE, PCM, "private fixture",
    (("private", 0.0, 0.1), ("fixture", 0.1, 0.3)), bytes(range(32)), 2, (11, 20),
)


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.stream = Stream()
        self.watch = draft.Observer()
        self.watch.attach(self.stream)

    def pushed(self, n=6144, code=2, pcm=PCM):
        self.watch.committed(n, hashlib.sha256(pcm[:4 * n]).digest(), code)

    def offer(self, silence=2560, now=100):
        self.watch.frame(START, VOICE, VOICE + silence, now)

    def seed(self):
        self.stream.emit("LineStarted")
        self.pushed()
        self.offer()

    def grade(self, final=FINAL, render=lambda _: FINAL.prompt, now=500):
        self.watch.seal(now)
        return self.watch.grade(final, int, render)

    def test_stop_only_text_cannot_retroactively_offer(self):
        self.pushed()
        self.offer()
        self.watch.seal(500)
        self.stream.emit("LineStarted")
        self.stream.emit("LineCompleted")
        self.assertEqual(self.watch.grade(FINAL, int, lambda _: FINAL.prompt), ("no_offer", None))

    def test_event_error_cannot_get_swallowed_by_library(self):
        for bad in ("Error", "LineCompleted", "LineUpdated", "LineTextChanged", "unknown"):
            watch = draft.Observer()
            watch.attach(self.stream)
            self.stream.emit(bad)
            with self.assertRaises(ValueError):
                watch.seal(0)

    def test_old_handle_never_supplies_partial(self):
        self.stream.emit("LineStarted", handle=456)
        with self.assertRaises(ValueError):
            self.pushed()

    def test_concurrent_or_late_callback_fails_closed(self):
        self.seed()
        worker = threading.Thread(target=self.stream.emit, args=("LineCompleted",))
        worker.start()
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        with self.assertRaises(ValueError):
            self.grade()

    def test_malformed_line_or_disordered_lifecycle_is_fatal(self):
        for events in (
            [("LineStarted", 2), ("LineStarted", 2)],
            [("LineStarted", 2), ("LineTextChanged", 3)],
            [("LineStarted", 2), ("LineCompleted", 2), ("LineUpdated", 2)],
            [("LineStarted", 2), ("LineCompleted", 2), ("LineStarted", 2)],
            [("LineStarted", True)],
        ):
            watch = draft.Observer()
            watch.attach(self.stream)
            for kind, line_id in events:
                self.stream.emit(kind, line_id=line_id)
            with self.assertRaises(ValueError):
                watch.seal(30)

    def test_missing_listener_api_or_duplicate_capture_is_fatal(self):
        with self.assertRaises(ValueError):
            draft.Observer().attach(object())
        with self.assertRaises(ValueError):
            self.watch.attach(Stream())

    def test_accepted_turn_cannot_skip_observation(self):
        watch = draft.Observer()
        watch.seal(400)
        with self.assertRaises(ValueError):
            watch.grade(FINAL, int, lambda _: FINAL.prompt)

    def test_interim_revision_that_reverts_is_never_reused(self):
        self.seed()
        self.stream.emit("LineTextChanged", "revised")
        self.stream.emit("LineTextChanged")
        self.pushed(7168)
        self.offer(5120)
        self.assertEqual(self.grade()[0], "revision")

    def test_provisional_update_is_not_a_completed_push(self):
        self.stream.emit("LineStarted", "")
        self.pushed()
        self.stream.emit("LineTextChanged")
        self.offer()
        self.assertEqual(self.grade()[0], "no_offer")

    def test_old_partial_is_ineligible_during_an_uncommitted_edit(self):
        self.stream.emit("LineStarted")
        self.pushed()
        self.stream.emit("LineUpdated", "revised")
        self.offer()
        self.assertEqual(self.grade()[0], "no_offer")

    def test_revoicing_invalidates_offer_without_second_attempt(self):
        self.seed()
        self.watch.frame(START, VOICE + 3072, VOICE + 3072, 200)
        self.pushed(9216)
        self.watch.frame(START, VOICE + 3072, VOICE + 5632, 300)
        resumed = replace(FINAL, last_voice=VOICE + 3072, stop=STOP + 3072, pcm=PCM + bytes(12288))
        self.assertEqual(self.grade(resumed)[0], "resumed")

    def test_uncommitted_voice_or_no_complete_tick_is_not_an_offer(self):
        self.stream.emit("LineStarted")
        self.pushed(4608)
        self.offer()
        self.assertEqual(self.grade()[0], "no_offer")

    def test_missing_score_does_not_issue_an_offer(self):
        self.stream.emit("LineStarted")
        self.pushed(code=None)
        self.offer()
        self.assertEqual(self.grade()[0], "no_offer")

    def test_capture_prefix_must_be_identical_even_with_unchanged_cue(self):
        self.seed()
        with self.assertRaises(ValueError):
            self.grade(replace(FINAL, pcm=b"x" + PCM[1:]))

    def test_nonmonotone_or_future_capture_is_rejected(self):
        self.pushed()
        with self.assertRaises(ValueError):
            self.pushed(5632)
        watch = draft.Observer()
        watch.attach(self.stream)
        self.stream.emit("LineStarted")
        watch.committed(8192, bytes(32), 2)
        with self.assertRaises(ValueError):
            watch.frame(START, VOICE, VOICE + 2560, 100)

    def test_shifted_capture_with_identical_samples_is_rejected(self):
        self.seed()
        with self.assertRaises(ValueError):
            self.grade(replace(FINAL, start=START + 1, stop=STOP + 1))

    def test_prompt_render_drift_is_fatal(self):
        self.seed()
        with self.assertRaises(ValueError):
            self.grade(render=lambda _: (11, 19))

    def test_no_credit_for_late_result_or_lack_of_approval(self):
        self.seed()
        self.assertEqual(self.grade(now=100)[0], "no_lead")
        self.setUp()
        self.seed()
        self.assertEqual(self.grade(replace(FINAL, status="no_path"))[0], "declined")

    def test_unusable_prompt_and_different_final_text_or_route_are_misses(self):
        for row, reason in (
            (replace(FINAL, text="private fixture."), "text"),
            (replace(FINAL, code=0), "code"),
            (replace(FINAL, prompt=()), "prompt"),
        ):
            self.setUp()
            self.seed()
            self.assertEqual(self.grade(row)[0], reason)

    def test_only_first_valid_frame_in_closed_interval_gets_credit(self):
        for silence, expected in ((2048, False), (2560, True), (5632, True), (6144, False)):
            self.setUp()
            self.stream.emit("LineStarted")
            self.pushed()
            self.offer(silence)
            self.assertEqual(self.grade()[0], "opportunity" if expected else "no_offer")

    def test_observation_is_single_use_and_requires_seal(self):
        self.seed()
        with self.assertRaises(ValueError):
            self.watch.grade(FINAL, int, lambda _: FINAL.prompt)
        self.grade()
        with self.assertRaises(ValueError):
            self.watch.grade(FINAL, int, lambda _: FINAL.prompt)

    def test_ordered_passive_lines_frozen_at_first_trigger(self):
        self.stream.emit("LineStarted", "private   ")
        self.stream.emit("LineCompleted", "private")
        self.stream.emit("LineStarted", "fixture", line_id=95)
        self.pushed()
        self.offer()
        self.stream.emit("LineTextChanged", " fixture ", line_id=95)
        self.pushed(7168, code=3)
        self.offer(3072, now=200)
        self.assertEqual(self.grade(), ("opportunity", 400))


class PairTests(unittest.TestCase):
    def pair(self, index, hit=True):
        verdict = ("opportunity", 400) if hit else ("no_offer", None)
        return tuple(
            draft.Pass(arm, FINAL, None if arm == "A" else verdict, 7, 21, 4096, 200, 900)
            for arm in draft.order(index)
        )

    def test_mismatch_in_any_final_field_halts_before_counting(self):
        for key, value in {
            "start": 0, "stop": STOP - 1, "last_voice": VOICE + 512, "pcm": b"",
            "status": "decline", "text": "different", "words": (), "code": 1,
            "score_bytes": bytes(32), "prompt": (3, 4),
        }.items():
            a, b = self.pair(0)
            with self.assertRaises(ValueError):
                draft.Totals().pair(a, replace(b, proof=replace(FINAL, **{key: value})))

    def test_substituting_a_label_or_arm_is_rejected(self):
        a, b = self.pair(0)
        for pair in ((b, a), (a, a), (a, replace(b, verdict=("private fixture", None)))):
            with self.assertRaises(ValueError):
                draft.Totals().pair(*pair)

    def test_partial_study_never_passes_even_with_all_successes(self):
        totals = draft.Totals()
        for i in range(49):
            totals.pair(*self.pair(i))
        with self.assertRaises(ValueError):
            totals.summary()

    def test_interrupted_pair_cannot_be_replayed(self):
        totals = draft.Totals()

        def interrupted(arm):
            if arm == "B":
                raise RuntimeError("interrupted")
            return self.pair(0)[0]

        with self.assertRaises(RuntimeError):
            totals.collect(0, interrupted)
        self.assertEqual((totals.attempted, totals.completed, totals.pairs), (2, 1, 0))
        with self.assertRaises(ValueError):
            totals.collect(0, interrupted)

    def test_normal_declines_are_counted_in_the_fixed_denominator(self):
        totals = draft.Totals()
        for i in range(50):
            a, b = self.pair(i)
            if i >= 16:
                empty = draft.Evidence("no_endpoint", 0, 0, 0, b"")
                a, b = [
                    replace(row, proof=empty, verdict=None if row.arm == "A" else ("declined", None))
                    for row in (a, b)
                ]
            rows = {a.arm: a, b.arm: b}
            totals.collect(i, rows.__getitem__)
        summary = totals.summary()
        self.assertEqual(summary["outcomes"], {"opportunity": 16, "declined": 34})
        self.assertFalse(summary["gate_passed"])
        self.assertEqual(totals.attempted, totals.completed)

    def test_fixed_order_and_denominator_no_individual_labels(self):
        self.assertEqual([draft.order(i) for i in range(4)], ["AB", "BA", "AB", "BA"])
        for opportunities in (16, 17):
            totals = draft.Totals()
            for i in range(50):
                totals.pair(*self.pair(i, i < opportunities))
            report = totals.summary()
            self.assertEqual(report["opportunities"], opportunities)
            self.assertEqual(report["pairs"], 50)
            self.assertEqual(report["passes"], 100)
            self.assertEqual(report["gate_passed"], opportunities == 17)
            self.assertIs(report["promotion"], False)
            self.assertEqual(report["arms"]["A"]["peak_pending_samples"]["max"], 4096)
            self.assertNotIn("private fixture", json.dumps(report))
            self.assertNotIn("eligible", json.dumps(report))
            self.assertNotIn("rows", report)
