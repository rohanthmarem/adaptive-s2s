from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.interruption import ClipKey
from inkling_duplex.synthesis_head import trim_leading_quiet
from scripts.synthesis_first_audio_v6.speaker import Speaker


FIRST = "Lift the handle with both hands."
SECOND = "Turn the wheel."
TEXT = FIRST + " " + SECOND
HEAD = np.full(40001, 0.125, np.float32)
HEAD[:800] = 0
GAP = np.zeros(4320, np.float32)
TAIL = np.full(22000, -0.25, np.float32)
WHOLE = np.concatenate((HEAD, GAP, TAIL))
KEY = ClipKey(1, 0, 0, 0)
NEXT = ClipKey(2, 1, 0, 0)
STYLE = SimpleNamespace(speed=1.05)


class Voice:
    voice = "af_heart"
    speed = 1.0

    def __init__(self):
        self.signals = {FIRST: HEAD, SECOND: TAIL, TEXT: WHOLE}
        self.calls = []
        self.block = self.throw = None
        self.entered = Event()
        self.resume = Event()
        self.cancels = 0
        self.during_cancel = None

    def synthesize(self, text, style=None):
        self.calls.append((text, style))
        if text == self.block:
            self.entered.set()
            if not self.resume.wait(3):
                raise TimeoutError("Blocked synthesis was never released")
        if text == self.throw:
            raise RuntimeError("Lost suffix")
        return self.signals.get(text, TAIL).copy()

    def cancel(self):
        self.cancels += 1
        self.resume.set()
        if self.during_cancel:
            self.during_cancel()


class SpeakerTests(TestCase):
    def setUp(self):
        self.voice = Voice()
        self.tts = ThreadPoolExecutor(1)
        self.reply = ThreadPoolExecutor(1)
        self.addCleanup(self.tts.shutdown)
        self.addCleanup(self.reply.shutdown)
        self.addCleanup(self.voice.resume.set)
        self.speaker = Speaker(self.voice, self.tts, early=True)

    def pull(self, size=768):
        audio = np.full(size, np.nan, np.float32)
        n = self.speaker.transfer(audio)
        self.assertTrue(np.isfinite(audio).all())
        self.assertFalse(audio[n:].any())
        return audio, n

    def begin_blocked(self, at, *, allow=True):
        self.voice.block = at
        turn = self.speaker.start(KEY, style=STYLE)
        if allow:
            self.assertTrue(turn.authorize())
        task = self.reply.submit(turn.confirm, TEXT)
        self.assertTrue(self.voice.entered.wait(2))
        return turn, task

    def test_endpoint_requires_confirmation_and_separate_permission_to_play(self):
        source = EndpointAudio.capture(np.ones(1600, np.float32), "How?", ())
        turn = self.speaker.start(KEY, style=STYLE)
        turn.deliver(source, lambda request, current: TEXT if current() else None)
        self.assertEqual(self.voice.calls, [(FIRST, STYLE), (SECOND, STYLE)])
        self.assertTrue(turn.early)
        self.assertTrue(turn.done)
        self.assertEqual(self.pull()[1], 0)
        self.assertTrue(turn.authorize())
        audio, n = self.pull(len(WHOLE) + 1)
        self.assertEqual(n, len(WHOLE))
        self.assertEqual(audio[:-1].tobytes(), WHOLE.tobytes())
        self.assertEqual(turn.cancel(), TEXT)
        self.assertEqual(turn.handed, len(WHOLE))
        self.assertEqual(self.pull()[1], 0)

    def test_abstention_cannot_publish_and_duplicate_submission_is_rejected(self):
        turn = self.speaker.start(KEY)
        turn.authorize()
        turn.deliver(EndpointAudio.capture(HEAD, "How?", ()), lambda request, current: None)
        self.assertFalse(self.voice.calls)
        self.assertEqual(self.pull()[1], 0)
        fresh = self.speaker.start(NEXT)
        fresh.confirm(TEXT)
        with self.assertRaises(RuntimeError):
            fresh.confirm(TEXT)
        self.assertEqual(len(self.voice.calls), 2)

    def test_blocking_default_keeps_one_voice_call_and_unchanged_trim(self):
        speaker = Speaker(self.voice, self.tts)
        turn = speaker.start(KEY, style=STYLE, trim=True)
        turn.authorize()
        turn.confirm(TEXT)
        expected = trim_leading_quiet(TEXT, WHOLE)
        self.assertEqual(self.voice.calls, [(TEXT, STYLE)])
        self.assertFalse(turn.early)
        block = np.empty(len(expected), np.float32)
        self.assertEqual(speaker.transfer(block), len(expected))
        self.assertEqual(block.tobytes(), expected.tobytes())

    def test_existing_sentence_cut_preserves_trim_pause_and_crossing_block_exactly(self):
        turn = self.speaker.start(KEY, trim=True)
        turn.authorize()
        turn.confirm(TEXT)
        blocks = []
        while True:
            block, n = self.pull()
            if not n:
                break
            blocks.append(block[:n])
        self.assertEqual(np.concatenate(blocks).tobytes(), trim_leading_quiet(TEXT, WHOLE).tobytes())
        self.assertEqual(turn.stalls, 0)
        self.assertEqual(turn.cancel(), TEXT)

    def test_short_ambiguous_and_single_replies_stay_whole(self):
        for i, text in enumerate((
            "Wait. Open the gate.", "I can ask Dr. Quinn to join.",
            "Take the second exit after the bridge.", "Got it. Turn the wheel.",
            "Fold it. Wrap it. Tie it.",
        )):
            turn = self.speaker.start(ClipKey(i, i, 0, 0), style=STYLE)
            turn.authorize()
            turn.confirm(text)
            self.assertEqual(self.voice.calls[-1], (text, STYLE))
            self.assertFalse(turn.early)
            self.assertEqual(self.pull()[1], 768)
            turn.cancel()
        self.assertEqual(len(self.voice.calls), 5)

    def test_short_render_falls_back_without_repeating_inference(self):
        self.voice.signals[FIRST] = HEAD[:35000]
        turn = self.speaker.start(KEY)
        turn.authorize()
        turn.confirm(TEXT)
        self.assertFalse(turn.early)
        expected = np.concatenate((HEAD[:35000], GAP, TAIL))
        self.assertEqual(self.pull(len(expected))[0].tobytes(), expected.tobytes())
        self.assertEqual(len(self.voice.calls), 2)

    def test_speech_resumption_before_publication_requires_fresh_floor_approval(self):
        turn, task = self.begin_blocked(FIRST)
        epoch = turn.hold()
        self.voice.resume.set()
        task.result(timeout=2)
        self.assertFalse(turn.authorize())
        self.assertEqual(self.pull()[1], 0)
        self.assertTrue(turn.authorize(epoch))
        self.assertEqual(self.pull(2048)[0].tobytes(), HEAD[:2048].tobytes())
        self.assertEqual(turn.stalls, 0)

    def test_takeover_after_queue_before_first_pull_revokes_before_engine_cancel(self):
        turn, task = self.begin_blocked(SECOND)
        self.assertTrue(turn.ready.is_set())
        observed = []
        self.voice.during_cancel = lambda: observed.append(self.pull()[1])
        turn.hold()
        self.assertEqual(turn.cancel(), "")
        task.result(timeout=2)
        self.assertEqual(observed, [0])
        self.assertFalse(turn.authorize())
        self.assertEqual(turn.handed, 0)
        self.assertEqual(self.pull()[1], 0)

    def test_revoked_first_call_cannot_publish_even_if_native_returns_audio(self):
        turn, task = self.begin_blocked(FIRST)
        self.assertEqual(turn.cancel(), "")
        task.result(timeout=2)
        self.assertEqual(self.voice.calls, [(FIRST, STYLE)])
        self.assertFalse(turn.ready.is_set())
        self.assertEqual(self.pull()[1], 0)

    def test_partial_suffix_turn_keeps_only_completed_calls_and_never_replays(self):
        turn, task = self.begin_blocked(SECOND)
        block, n = self.pull(len(HEAD) + 103)
        self.assertEqual(n, len(block))
        self.assertEqual(block.tobytes(), WHOLE[:n].tobytes())
        self.voice.resume.set()
        task.result(timeout=2)
        size = len(GAP) - 103 + len(TAIL) - 1
        self.assertEqual(self.pull(size)[0].tobytes(), WHOLE[n:-1].tobytes())
        self.assertEqual(turn.cancel(), FIRST)
        self.assertEqual(turn.handed, len(WHOLE) - 1)
        self.assertEqual(self.pull()[1], 0)

    def test_discard_one_sample_short_of_last_word_is_conservative(self):
        turn, task = self.begin_blocked(SECOND)
        self.pull(len(HEAD) - 1)
        self.assertEqual(turn.cancel(), "")
        task.result(timeout=2)
        self.assertIsNone(turn.cancel())
        self.assertEqual(self.pull()[1], 0)

    def test_post_commit_failure_stops_without_replaying_prefix(self):
        self.voice.throw = SECOND
        turn, task = self.begin_blocked(SECOND)
        self.assertEqual(self.pull(2048)[1], 2048)
        self.voice.resume.set()
        with self.assertRaisesRegex(RuntimeError, "Lost suffix"):
            task.result(timeout=2)
        self.assertTrue(turn.failed)
        self.assertEqual(turn.handed, 2048)
        self.assertEqual(self.pull()[1], 0)
        self.assertEqual(len(self.voice.calls), 2)

    def test_delayed_suffix_marks_stall_and_release_never_duplicates_audio(self):
        turn, task = self.begin_blocked(SECOND)
        self.pull(len(HEAD) + len(GAP))
        self.assertEqual(self.pull()[1], 0)
        self.assertEqual(turn.stalls, 1)
        self.voice.resume.set()
        task.result(timeout=2)
        self.assertEqual(self.pull(len(TAIL))[0].tobytes(), TAIL.tobytes())
        self.assertEqual(turn.cancel(), TEXT)

    def test_revision_rejects_stale_cancel_publish_and_release_for_identical_text(self):
        old, task = self.begin_blocked(SECOND)
        fresh = self.speaker.start(NEXT)
        task.result(timeout=2)
        self.assertFalse(old.authorize())
        self.assertIsNone(old.cancel())
        self.assertFalse(old.confirm(TEXT))
        self.assertEqual(self.pull()[1], 0)
        fresh.authorize()
        fresh.confirm(TEXT)
        self.assertEqual(self.voice.cancels, 1)
        self.assertEqual(self.pull(len(WHOLE))[0].tobytes(), WHOLE.tobytes())
        with self.assertRaises(ValueError):
            self.speaker.start(KEY)

    def test_nonfinite_suffix_cannot_leave_unpulled_samples_in_the_player(self):
        self.voice.signals[SECOND] = np.array([0.5, np.nan], np.float32)
        turn = self.speaker.start(KEY)
        turn.authorize()
        with self.assertRaises(ValueError):
            turn.confirm(TEXT)
        self.assertTrue(turn.failed)
        self.assertEqual(self.pull()[1], 0)

    def test_only_latest_floor_decision_can_unblock_an_already_queued_turn(self):
        turn = self.speaker.start(KEY)
        turn.confirm(TEXT)
        old = turn.hold()
        new = turn.hold()
        self.assertFalse(turn.authorize(old))
        self.assertEqual(self.pull()[1], 0)
        self.assertTrue(turn.authorize(new))
        self.assertEqual(self.pull()[1], 768)
        self.assertEqual(turn.handed, 768)

    def test_neither_clock_can_move_back_on_a_revised_reply(self):
        turn = self.speaker.start(NEXT)
        for key in (ClipKey(1, 2, 0, 0), ClipKey(3, 0, 0, 0)):
            with self.assertRaises(ValueError):
                self.speaker.start(key)
        self.assertTrue(turn.authorize())
        self.assertTrue(turn.confirm(TEXT))
        self.assertEqual(self.pull()[1], 768)

    def test_inflight_decoder_return_after_abstention_or_takeover_is_ignored(self):
        entered, resume = Event(), Event()
        self.addCleanup(resume.set)

        def reply(request, current):
            entered.set()
            self.assertTrue(resume.wait(2))
            self.assertFalse(current())
            return TEXT

        turn = self.speaker.start(KEY)
        turn.authorize()
        job = self.reply.submit(turn.deliver, EndpointAudio.capture(HEAD, "How?", ()), reply)
        self.assertTrue(entered.wait(2))
        self.assertEqual(turn.cancel(), "")
        resume.set()
        job.result(timeout=2)
        self.assertFalse(self.voice.calls)
        self.assertEqual(self.pull()[1], 0)

    def test_guarded_output_rejects_incompatible_block_without_moving_cursor(self):
        turn = self.speaker.start(KEY)
        turn.authorize()
        turn.confirm(TEXT)
        for bad in (np.empty(0, np.float32), np.empty(768, np.int16), np.empty((768, 2), np.float32)):
            with self.assertRaises(ValueError):
                self.speaker.transfer(bad)
        self.assertEqual(turn.handed, 0)
        self.assertEqual(self.pull(2048)[0].tobytes(), HEAD[:2048].tobytes())

    def test_callback_copy_and_revoke_have_one_order_even_when_copy_blocks(self):
        copying, resume, requested = Event(), Event(), Event()
        self.addCleanup(resume.set)

        class PausedBuffer(np.ndarray):
            def __setitem__(self, key, value):
                copying.set()
                if not resume.wait(2):
                    raise TimeoutError("Callback copy blocked")
                super().__setitem__(key, value)

        def revoke():
            requested.set()
            return turn.cancel()

        turn = self.speaker.start(KEY)
        turn.authorize()
        turn.confirm(TEXT)
        buffer = np.empty(2048, np.float32).view(PausedBuffer)
        transfer = self.reply.submit(self.speaker.transfer, buffer)
        self.assertTrue(copying.wait(2))
        cut = self.tts.submit(revoke)
        self.assertTrue(requested.wait(2))
        self.assertFalse(cut.done())
        resume.set()
        self.assertEqual(transfer.result(timeout=2), 2048)
        self.assertEqual(cut.result(timeout=2), "")
        self.assertEqual(buffer.tobytes(), HEAD[:2048].tobytes())
        self.assertEqual(turn.handed, 2048)
        self.assertEqual(self.pull()[1], 0)

    def test_paced_measurement_waits_for_nonquiet_audio_and_drains_exactly(self):
        from scripts.synthesis_first_audio_v6.render import exercise, wave_hash
        from scripts.synthesis_first_audio_v6.study import PLAN, schedule

        row = next(r for r in schedule() if r["case"] == 4 and r["arm"] == "D" and r["repeat"] == 1)
        _, _, _, text = PLAN["fixtures"][row["case"]]
        first, second = text.split(". ")
        self.voice.signals = {first + ".": HEAD, second: TAIL}
        self.voice.tts = SimpleNamespace(engine_speed=lambda speed, name: speed)
        request = EndpointAudio.capture(HEAD, "How?", ())
        measured = exercise(self.voice, self.tts, self.reply, request, row)
        self.assertTrue(measured["early"])
        self.assertLessEqual(measured["first_ready_ms"], measured["first_transfer_ms"])
        self.assertLess(measured["first_transfer_ms"], measured["first_nonquiet_ms"])
        self.assertEqual(measured["sha256"], wave_hash(WHOLE))
        self.assertEqual(measured["samples"], len(WHOLE))
        self.assertEqual(measured["stalls"], 0)

    def test_failed_callback_copy_stops_suffix_and_cannot_claim_a_completed_packet(self):
        class BrokenBuffer(np.ndarray):
            def __setitem__(self, key, value):
                raise OSError("Speaker disconnected")

        turn, task = self.begin_blocked(SECOND)
        buffer = np.empty_like(HEAD).view(BrokenBuffer)
        with self.assertRaisesRegex(OSError, "Speaker disconnected"):
            self.speaker.transfer(buffer)
        task.result(timeout=2)
        self.assertTrue(turn.failed)
        self.assertEqual(self.voice.cancels, 1)
        self.assertEqual(turn.handed, 0)
        self.assertFalse(turn.authorize())
        self.assertIsNone(turn.cancel())
        self.assertEqual(self.pull()[1], 0)


class ReadoutTests(TestCase):
    def test_shortening_or_substituting_silence_fails_even_with_matching_onset(self):
        from scripts.synthesis_first_audio_v6.score import compare_audio

        self.assertTrue(compare_audio(WHOLE, WHOLE)["pass"])
        self.assertFalse(compare_audio(WHOLE, WHOLE[:-1])["pass"])
        self.assertFalse(compare_audio(WHOLE, np.zeros_like(WHOLE))["pass"])
        self.assertFalse(compare_audio(WHOLE, np.roll(WHOLE, 25))["pass"])
        clipped = WHOLE.copy()
        clipped[1000] = np.inf
        self.assertFalse(compare_audio(WHOLE, clipped)["pass"])

    def test_all_arms_per_case_and_repeat_are_required_and_abstentions_stay_in_scope(self):
        from scripts.synthesis_first_audio_v6.study import schedule

        rows = list(schedule())
        self.assertEqual(len(rows), 192)
        self.assertEqual(len({(r["case"], r["repeat"], r["arm"]) for r in rows}), 192)
        for index in range(12):
            case = [r for r in rows if r["case"] == index]
            self.assertEqual(len(case), 16)
            for repeat in range(4):
                current = [r for r in case if r["repeat"] == repeat]
                self.assertEqual({r["arm"] for r in current}, set("ABCD"))
                self.assertEqual({r["phase_ms"] for r in current}, {8 * repeat})
            for a, b in (("A", "B"), ("C", "D")):
                self.assertEqual([r["arm"] for r in case if r["arm"] in (a, b)][::2].count(a), 2)


class ReportingTests(TestCase):
    def test_a_missing_row_or_missed_prefix_cannot_pass_the_combined_comparison(self):
        from scripts.synthesis_first_audio_v6.score import readout, verified_index
        from scripts.synthesis_first_audio_v6.study import PLAN, schedule

        rows = []
        for job in schedule():
            arm, i = job["arm"], job["case"]
            kind, voice, speed, _ = PLAN["fixtures"][i]
            early = kind == "multi" and arm in "BD"
            latency = (400 if arm in "AB" else 300) - 100 * early
            rows.append(job | dict(
                kind=kind, voice=voice, style_speed=speed, engine_speed=speed, early=early, sha256=str(i),
                first_ready_ms=latency - 40, first_transfer_ms=latency - 32, first_nonquiet_ms=latency,
                render_ms=450, cpu_ms=700, max_late_ms=1, stalls=0, missed_ticks=0,
            ))
        evidence = [
            dict(backend=backend, id=arm, repeat=repeat, fallback=None, cold_ms=100,
                 interruptions=[] if repeat else [dict(mode=m, verified=True) for m in PLAN["cancellation"]["probes"]])
            for repeat in range(4) for arm, backend in (("A", "accelerate"), ("C", "fourier"))
        ]
        waves = [{"case": i, "pass": True} for i in range(len(PLAN["fixtures"]))]
        with self.assertRaises(ValueError):
            verified_index(rows[:-1])
        index = verified_index(rows)
        self.assertTrue(readout(index, evidence, waves)["combined_passed"])
        index[4, 1, "D"]["early"] = False
        result = readout(index, evidence, waves)
        self.assertFalse(result["combined_passed"])
        self.assertTrue(result["backend_passed"])
        self.assertEqual(result["arms"]["D"]["unexpected"], 1)

    def test_first_block_uncertainty_keeps_whole_utterances_and_constant_ratio(self):
        from scripts.synthesis_first_audio_v6.score import PRIMARY, TIMES, contrast
        from scripts.synthesis_first_audio_v6.study import PLAN, schedule

        index = {}
        for job in schedule():
            i, repeat, arm = job["case"], job["repeat"], job["arm"]
            number = (i + 1) * (repeat + 1) * (1 if arm == "D" else 2)
            metrics = dict.fromkeys(TIMES, number)
            index[i, repeat, arm] = job | metrics | {"kind": PLAN["fixtures"][i][0]}
        summary = contrast(index, "D", "A")
        first = summary["overall"][PRIMARY]
        self.assertEqual(first["ratio_95"], [0.5, 0.5])
        self.assertEqual(first["faster"], 48)
        self.assertEqual(first["p95_ratio"], 0.5)
        self.assertTrue(all(summary["gates"].values()))
        self.assertFalse(contrast(index, "B", "A")["gates"]["point"])

    def test_untimed_imports_and_registration_are_self_contained(self):
        from scripts.synthesis_first_audio_v6.render import style_for
        from scripts.synthesis_first_audio_v6.study import sources

        self.assertIsNone(style_for(None))
        self.assertEqual(style_for(1.15).speed, 1.15)
        names = sources()
        self.assertIn("scripts/v6_audio_call.py", names)
        self.assertIn("src/adaptive_s2s/tts.py", names)
        self.assertIn("scripts/synthesis_first_audio_v6/render.py", names)
        self.assertTrue(all(len(value) == 64 for value in names.values()))
