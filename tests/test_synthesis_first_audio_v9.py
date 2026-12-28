from __future__ import annotations

import unittest
from concurrent.futures import ThreadPoolExecutor
from queue import Empty
from threading import Event, get_native_id
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from decode_wake_live import Delayed, Session
from inkling_duplex import live
from inkling_duplex.handoff import MIN_SAMPLES, FrameInbox, Publications
from inkling_duplex.synthesis_continuation import ContinuationPublications, wake_continuations
from scripts.synthesis_first_audio_v7.loop import BLOCK
from scripts.synthesis_first_audio_v8.render import prepare
from scripts.synthesis_first_audio_v8.score import signal
from scripts.synthesis_first_audio_v8.traces import Trace
from scripts.synthesis_first_audio_v9.stream import ObservedLoop, Tick, boundaries


def head(count=17920):
    return 1, 0, np.ones(count, dtype=np.float32), "Move the meeting."


def tail(count=BLOCK):
    return 1, 0, np.full(count, 0.25, dtype=np.float32), "Tell them now."


END = (1, 0, None, "")


def transfer(port, player):
    try:
        port.frames.get(0)
    except Empty:
        return
    while not port.empty():
        _, _, pcm, text = port.get()
        if pcm is not None:
            player.enqueue(pcm, text)


def at_boundary(queue, *, late=False, backlogged=False):
    port = queue(FrameInbox())
    player = live.Player()
    player.start_turn()
    port.put(head())
    port.frames.put(1)
    transfer(port, player)
    player.pull(23 * BLOCK)
    if backlogged:
        port.frames.put(2)
        port.frames.put(3)
    if not late:
        port.put(tail())
    transfer(port, player)
    block = player.pull(BLOCK)
    if late:
        port.put(tail())
    port.frames.put(4)
    while port.frames.pending:
        transfer(port, player)
    rest = player.pull(BLOCK)
    return block, np.concatenate([block[block != 0], rest[rest != 0]])


class ContinuationTests(unittest.TestCase):
    def test_early_tail_fills_exact_512_missing_samples_and_keeps_pcm(self):
        control, control_pcm = at_boundary(Publications)
        trial, trial_pcm = at_boundary(ContinuationPublications)
        self.assertEqual(np.count_nonzero(control == 0), 512)
        self.assertEqual(np.count_nonzero(trial == 0), 0)
        np.testing.assert_array_equal(control_pcm, trial_pcm)
        np.testing.assert_array_equal(trial_pcm, np.r_[head()[2][-256:], tail()[2]])

    def test_missing_production_and_input_priority_defeat_both_queues(self):
        for queue in (Publications, ContinuationPublications):
            for cause in ("late", "backlogged"):
                block, delivered = at_boundary(queue, **{cause: True})
                self.assertEqual(np.count_nonzero(block == 0), 512)
                np.testing.assert_array_equal(delivered, np.r_[head()[2][-256:], tail()[2]])

    def test_long_tail_cannot_wake_unclaimed_head(self):
        ready = ContinuationPublications(FrameInbox())
        items = [head(MIN_SAMPLES - 1), tail(MIN_SAMPLES + 1), END]
        for item in items:
            ready.put(item)
            with self.assertRaises(Empty):
                ready.frames.get(0)
        for item in items:
            self.assertIs(ready.get(), item)

    def test_threshold_and_disabled_controls(self):
        for enabled in (True, False):
            for count in (MIN_SAMPLES - 1, MIN_SAMPLES):
                ready = ContinuationPublications(FrameInbox(), wake=enabled)
                ready.put(head(count))
                if enabled and count == MIN_SAMPLES:
                    self.assertIs(ready.frames.get(0), False)
                else:
                    with self.assertRaises(Empty):
                        ready.frames.get(0)
                ready.get()
                ready.put(tail())
                if enabled:
                    self.assertIs(ready.frames.get(0), False)
                else:
                    with self.assertRaises(Empty):
                        ready.frames.get(0)

    def test_suspended_consumer_is_notified_after_claim(self):
        port = ContinuationPublications(FrameInbox())
        port.put(head())
        port.get()
        waiting = Event()

        def wait():
            with port.frames.changed:
                waiting.set()
                return port.frames.get(1)

        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(wait)
            self.assertTrue(waiting.wait(1))
            port.put(tail())
            self.assertIs(result.result(timeout=2), False)

    def test_empty_marker_and_late_tail_do_not_notify(self):
        ready = ContinuationPublications(FrameInbox())
        for item in (head(0), head(), tail(0), END, tail()):
            ready.put(item)
            with self.assertRaises(Empty):
                ready.frames.get(0)
            self.assertIs(ready.get(), item)

    def test_new_reply_and_new_revision_invalidate_older_claims(self):
        for identity in ((2, 0), (1, 1)):
            ready = ContinuationPublications(FrameInbox())
            ready.put(head())
            ready.get()
            newer = identity + head()[2:]
            ready.put(newer)
            ready.put(tail())
            with self.assertRaises(Empty):
                ready.frames.get(0)
            self.assertIs(ready.get(), newer)
            ready.get()
            ready.put(tail())
            with self.assertRaises(Empty):
                ready.frames.get(0)
            ready.put(identity + tail()[2:])
            self.assertIs(ready.frames.get(0), False)

    def test_frame_and_shutdown_precede_signaled_continuation(self):
        port = ContinuationPublications(FrameInbox())
        port.put(head())
        port.get()
        port.put(tail())
        port.frames.put(1)
        port.frames.put(None)
        self.assertTrue(port.empty())
        self.assertEqual(port.frames.get(0), 1)
        self.assertTrue(port.empty())
        self.assertIsNone(port.frames.get(0))

    def test_only_fresh_mic_is_accepted_and_default_is_unchanged(self):
        source = live.MicSource()
        self.assertIs(type(live.wake_on_audio(source)), Publications)
        with self.assertRaises(ValueError):
            wake_continuations(source)
        source = live.MicSource()
        source.frames.put(1)
        with self.assertRaises(ValueError):
            wake_continuations(source)
        self.assertEqual(source.frames.get(0), 1)
        with self.assertRaises(ValueError):
            wake_continuations(object())


class Conversation(Session):
    def __init__(self, patience=0.0):
        clips = [(item[3], item[2]) for item in (head(), tail())]
        super().__init__([clips[0][0], " " + clips[1][0]], clips, wake=True, patience=patience)
        self.head_claimed = Event()
        self.complete = Event()

    def _owner(self):
        enqueue = self.player.enqueue

        def play(pcm, text):
            enqueue(pcm, text)
            self.enqueued.set()

        def handoff(source):
            self.ready = wake_continuations(source)
            self.delay = Delayed(self.ready)

            def claim():
                item = self.ready.get()
                if item[2] is None:
                    self.complete.set()
                else:
                    self.head_claimed.set()
                return item

            self.delay.get = claim
            return self.delay

        self.player.enqueue = play
        with patch.object(live, "Player", return_value=self.player), patch.object(live, "print", create=True):
            return live.converse(self.source, self.settings, "", components=self.components, audio_handoff=handoff)


class ConversationTests(unittest.TestCase):
    def test_resuming_input_invalidates_held_audio_and_a_late_body(self):
        with Conversation(patience=0.105) as session:
            session.release(0)
            session.source.feed()
            self.assertTrue(session.head_claimed.wait(1))
            session.source.feed(1.0)
            self.assertTrue(session.voice.cancelling.wait(1))
            session.release(1)
            self.assertTrue(session.complete.wait(1))
            self.assertFalse(session.enqueued.is_set())
            self.assertFalse(session.source.pull(BLOCK).any())
        self.assertFalse(session.result.result()["history"])

    def test_held_continuation_cannot_start_speech_before_authorization(self):
        with Conversation(patience=0.105) as session:
            session.release(0)
            session.source.feed()
            self.assertTrue(session.head_claimed.wait(1))
            session.release(1)
            self.assertTrue(session.complete.wait(1))
            self.assertFalse(session.enqueued.is_set())
            self.assertFalse(session.source.pull(BLOCK).any())
            for _ in range(3):
                session.source.feed()
            self.assertTrue(session.enqueued.wait(1))
            self.assertTrue(session.source.pull(BLOCK).any())
        self.assertEqual([e["type"] for e in session.result.result()["events"]], ["candidate", "endpoint"])

    def test_concurrent_barge_in_beats_continuation_even_during_slow_cancel(self):
        with Conversation() as session:
            session.release(0)
            session.source.feed()
            self.assertTrue(session.enqueued.wait(1))
            self.assertTrue(session.source.pull(BLOCK).any())
            session.voice.proceed.clear()
            with session.source.frames.changed:
                session.release(1)
                session.source.feed(1.0)
            self.assertTrue(session.voice.cancelling.wait(1))
            self.assertFalse(session.source.pull(BLOCK).any())
            session.voice.proceed.set()
            self.assertTrue(session.complete.wait(1))
            self.assertFalse(session.source.pull(BLOCK).any())
        self.assertEqual([e["type"] for e in session.result.result()["events"]], ["endpoint", "barge_in"])


def entry(samples, **overrides):
    return dict(samples=samples, confirm_ms=0, start_ms=1, end_ms=2, put_start_ms=3, put_ms=4,
                claim_ms=5, ready_ms=6) | overrides


class DemandTests(unittest.TestCase):
    def test_identifies_first_unfinished_stage_at_actual_pull(self):
        first = entry(17920)
        for stage, unfinished in (
            ("authorization", "confirm_ms"), ("scheduler", "start_ms"), ("synthesis", "end_ms"),
            ("post_render", "put_start_ms"), ("publication", "put_ms"), ("consumer_wait", "claim_ms"),
            ("player_enqueue", "ready_ms"), ("input_backlog", "claim_ms"),
        ):
            keys = list(first)[list(first).index(unfinished):]
            later = entry(920, **{key: 52 + i for i, key in enumerate(keys)})
            tick = Tick(49, 50, 51, 17664, 256, 256, int(stage == "input_backlog"), 0)
            boundary, = boundaries([first, later], [tick])
            self.assertEqual(boundary["stage"], stage)
            self.assertEqual(boundary["gap_samples"], 512)
            self.assertEqual(boundary["producer_shortfall"], 512 if later["end_ms"] > 50 else 0)
            self.assertEqual(boundary["demand"]["cut_ms"], 50)

    def test_new_mic_tick_cannot_explain_wait_that_started_before_it(self):
        packets = [entry(17920), entry(1000, claim_ms=55, ready_ms=56)]
        tick = Tick(49, 50, 51, 17664, 256, 256, 1, 1, 49.99)
        edge, = boundaries(packets, [tick])
        self.assertEqual(edge["stage"], "consumer_wait")
        self.assertEqual(edge["demand"]["input_waiting"], 1)

    def test_exact_boundary_is_charged_to_next_callback_including_repeated_silence(self):
        packets = [entry(BLOCK), entry(1700, claim_ms=120, ready_ms=121)]
        ticks = [Tick(32, 32, 33, 0, BLOCK, BLOCK, 0, 0), Tick(64, 64, 65, BLOCK, 0, 0, 0, 1),
                 Tick(96, 96, 97, BLOCK, 0, 0, 0, 1), Tick(128, 128, 129, BLOCK, 1700, BLOCK, 0, 0)]
        boundary, = boundaries(packets, ticks)
        self.assertEqual(boundary["demand"]["due_ms"], 64)
        self.assertEqual((boundary["gap_samples"], len(boundary["misses"])), (1536, 2))
        self.assertEqual(boundary["producer_shortfall"], 0)
        self.assertEqual(boundary["published_buffer"], 1700)

    def test_skipped_due_time_and_unobserved_offline_boundary_cannot_invent_gaps(self):
        packets = [entry(170), entry(1400, end_ms=34, put_start_ms=35, put_ms=36, claim_ms=37, ready_ms=38),
                   entry(1600, end_ms=49, put_start_ms=50, put_ms=51, claim_ms=52, ready_ms=53)]
        tick = Tick(32, 40, 41, 0, 1570, BLOCK, 0, 0)
        seen, offline = boundaries(packets, [tick])
        self.assertEqual(seen["stage"], "available")
        self.assertLess(seen["scheduled_render_slack_ms"], 0)
        self.assertGreater(seen["render_slack_ms"], 0)
        self.assertEqual(offline["stage"], "offline_drain")
        self.assertIsNone(offline["demand"])
        self.assertEqual(seen["gap_samples"] + offline["gap_samples"], 0)


class RegistrationTests(unittest.TestCase):
    def test_balance_complete_schedule_and_separate_phase_challenge(self):
        from scripts.synthesis_first_audio_v9.study import schedule, starts, validate_order

        jobs, workers = schedule(), list(starts())
        self.assertEqual((len(jobs), len(workers)), (372, 93))
        for arm in "LIW":
            for position in range(4):
                part = [r for r in jobs if r["arm"] == arm and r["position"] == position]
                self.assertEqual(sorted(x["case"] for x in part), list(range(31)))
                self.assertEqual(set(r["mic_lead_ms"] for r in part), {8, 16, 24} if position == 3 else {0})
        for i in range(31):
            part = [(x["case"], x["phase_ms"], x["mic_lead_ms"]) for x in jobs if x["pair"] == i]
            self.assertEqual(part[:4], part[4:8])
            self.assertEqual(part[:4], part[8:])
            self.assertEqual(part[0][0], part[-1][0])
        validate_order(jobs, workers)
        for changed in (jobs[:-1], jobs[:2] + jobs[1:-1], jobs[::-1]):
            with self.assertRaises(ValueError):
                validate_order(changed, workers)

    def test_no_opportunity_is_inconclusive_and_delay_gates_cannot_be_pooled_away(self):
        from scripts.synthesis_first_audio_v9.score import head_delays, wake_effect

        def row(samples, delay):
            return dict(pair=1, position=0, first_handoff_ms=delay, phrases=[dict(samples=samples)], boundaries=[])

        pairs = [(row(17000, 21), row(17000, 11)), (row(23000, 1), row(23000, 11))]
        self.assertFalse(head_delays(pairs)["passed"])
        probe = wake_effect(pairs)
        self.assertFalse(probe["passed"])
        self.assertIsNone(probe["wait_ms"])
        self.assertEqual(probe["matched"], 0)
        self.assertFalse(probe["natural_rescue_observed"])

    def test_faster_claims_need_natural_wait_gaps_to_support_gap_recovery(self):
        from scripts.synthesis_first_audio_v9.score import wake_effect

        def row(wait, stage, gap):
            return dict(pair=3, position=2,
                        phrases=[dict(samples=17920), dict(wait_ms=wait, enqueue_ms=1, opportunity=True)],
                        boundaries=[dict(index=1, stage=stage, gap_samples=gap)])

        candidate = row(1, "available", 0)
        earlier = wake_effect([(candidate, row(28, "synthesis", 512))])
        self.assertTrue(earlier["passed"])
        self.assertFalse(earlier["natural_rescue_observed"])
        waited = wake_effect([(candidate, row(28, "consumer_wait", 512))])
        self.assertTrue(waited["natural_rescue_observed"])
        self.assertEqual(waited["rescues"][0]["difference"], -512)

    def test_replay_all_three_paths_with_real_scheduler_and_no_model(self):
        class Recorder:
            voice = "af_heart"
            tts = SimpleNamespace(engine_speed=lambda speed, voice: speed)
            _ready = False

            def warm(self):
                if not self._ready:
                    self.synthesize("Ready.")

            def synthesize(self, text, style=None):
                self.entered_ns = perf_counter_ns()
                self.call_thread = get_native_id()
                self.last_style = style
                self._ready = True
                return np.ones(32, np.float32)

            def cancel(self):
                pass

        case = dict(id="public", group="train", pieces=["Got it.", " The", " train."], token_times=[0.001, 0.002, 0.003],
                    total_s=0.004, first_token_s=0.001, speed=0.94)
        trace = Trace(case, ("Got it.", "The train."), (0.002, 0.004), 1)
        signals = []
        for arm in "LIW":
            raw = Recorder()
            with prepare(raw, "I" if arm == "W" else arm) as (voice, pool, _, _):
                with ObservedLoop(voice, pool, raw, arm) as loop:
                    row = loop.run(dict(position=0, phase_ms=8, mic_lead_ms=0), trace)
                    signals.append(signal(row))
                    self.assertEqual(len(row["boundaries"]), 1)
                    self.assertEqual(row["notifications_failed"], 0)
                    self.assertEqual(sum(b["gap_samples"] for b in row["boundaries"]), row["gap_samples"])
                    self.assertTrue(all(p["end_ms"] <= p["put_ms"] <= p["claim_ms"] <= p["ready_ms"]
                                        for p in row["phrases"]))
        self.assertEqual(signals, [signals[0]] * 3)
