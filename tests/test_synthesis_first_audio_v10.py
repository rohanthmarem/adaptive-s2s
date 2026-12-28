import json
import unittest
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch

from scripts.synthesis_first_audio_v10.eligibility import Opportunity, Snapshot
from scripts.synthesis_first_audio_v10.observe import instrument, redact
from scripts.synthesis_first_audio_v10.score import pair, summarize, validate
from scripts.synthesis_first_audio_v10.study import mask


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now

    def at(self, ms):
        self.now = ms * 1_000_000
        return self.now


def state(text="Nine.", words=()):
    return Snapshot(text, words)


def opening(clock, partial=None):
    turn = Opportunity(clock)
    for frame in range(1, 5):
        clock.at(frame * 32)
        turn.frame(frame * 512, 0)
    if partial is not None:
        clock.at(152)
        turn.partial(partial, 2048)
    clock.at(160)
    turn.frame(2560, 1)
    return turn


def snapshot(partial=None, final=None):
    clock = Clock()
    turn = opening(clock, partial)
    clock.at(192)
    turn.frame(3072, 2)
    turn.finish(final or state(), clock.at(792))
    return turn.receipt()


def panel():
    stock, tap = [], []
    for i in range(36):
        n = 0 if i < 2 else 3 if i < 4 else 2 if i < 12 else 1
        obs = [snapshot(state(), state()) for _ in range(n)]
        if not n:
            clock = Clock()
            turn = opening(clock, state())
            turn.finish(None, clock.at(180))
            obs.append(turn.receipt())
        row = dict(
            window=str(i), parity=str(i), partial_parity=str(i), frames=135 + (i < 19),
            endpoints=[dict(endpoint=100, last_word=710)] * n, abandoned=int(not n),
            unfinished=not n, observations=obs, partials=len(obs), partial_counts=[1] * len(obs),
            revisions=0, cpu_ms=10, wall_ms=5000, callbacks_max_ms=1, arrival_max_ms=2, threads=1, unconsumed=0,
        )
        row["samples"] = row["frames"] * 512
        tap.append(row)
        stock.append(row | {"observations": []})
    return stock, tap


class TestEligibility(unittest.TestCase):
    def test_physically_late_result_gets_no_credit(self):
        clock = Clock()
        turn = opening(clock)
        clock.at(200)
        turn.frame(3072, 2)
        clock.at(201)
        turn.partial(state(), 2048)
        clock.at(224)
        turn.frame(3584, 3)
        turn.finish(state(), clock.at(820))
        result = turn.receipt()
        self.assertEqual(result["reason"], "no_partial")
        self.assertIsNone(result["dispatch_ms"])
        self.assertEqual(result["at_risk_ms"], 0)

    def test_delayed_vad_and_true_publication(self):
        clock = Clock()
        turn = opening(clock)
        clock.at(241)
        turn.partial(state(), 2048)
        clock.at(261)
        turn.frame(3072, 2)
        turn.finish(state(), clock.at(800))
        row = turn.receipt()
        self.assertEqual(row["at_risk_ms"], 539)
        self.assertEqual(row["availability_ms"], 209)
        self.assertEqual(row["dispatch_ms"], 229)
        validate(row, 1)

    def test_resume_including_no_reissue(self):
        clock = Clock()
        turn = opening(clock, state())
        for i, quiet in enumerate([2, 0, 1, 2], 6):
            clock.at(i * 32)
            turn.frame(i * 512, quiet)
        turn.finish(state(), clock.at(800))
        row = turn.receipt()
        self.assertEqual((row["reason"], row["at_risk_ms"]), ("resumed", 32))
        self.assertEqual(row["trigger_sample"], 3072)

    def test_temporary_revision_invalidates(self):
        clock = Clock()
        turn = opening(clock, state())
        clock.at(192)
        turn.frame(3072, 2)
        for count, at, text in [(4096, 300, "Not nine."), (6144, 481, "Nine.")]:
            clock.at(at)
            turn.partial(state(text), count)
        turn.finish(state(), clock.at(790))
        row = turn.receipt()
        self.assertEqual((row["reason"], row["at_risk_ms"]), ("revised", 108))
        validate(row, 3)

    def test_minor_surface_differences_reject(self):
        for final in ("nine.", "Nine?", "No.", "Nineteen.", "Nine. Actually ten."):
            self.assertEqual(snapshot(state(), state(final))["reason"], "final_changed")
        self.assertEqual(snapshot(state(""))["reason"], "no_partial")

    def test_adjacent_frames_required(self):
        for sample, quiet in ((3584, 2), (3072, 3), (3072, 1)):
            with self.assertRaises(ValueError):
                opening(Clock(), state()).frame(sample, quiet)

    def test_insufficient_voicing(self):
        clock = Clock()
        turn = Opportunity(clock)
        for i, quiet in enumerate([0, 0, 0, 1, 2], 1):
            clock.at(i * 32)
            turn.frame(i * 512, quiet)
        turn.finish(None, clock.at(310))
        self.assertEqual(turn.receipt()["reason"], "no_gate")

    def test_word_state_and_missing_clock(self):
        line = NS(text=" Nine.  ", words=[NS(word="Nine.", start=0.0, end=0.1)])
        partial = Snapshot.partial([line])
        final = NS(text="Nine.", words=(("Nine.", 0.0, 0.1),), joined=None, segment=None)
        self.assertTrue(snapshot(partial, Snapshot.endpoint(final))["strict_match"])
        final.words = (("Nine.", 0.0, 0.2),)
        self.assertFalse(snapshot(partial, Snapshot.endpoint(final))["strict_match"])
        self.assertFalse(snapshot(state(), Snapshot.endpoint(final))["strict_available"])
        self.assertFalse(snapshot(partial, Snapshot("Nine.", partial.words, "Nine.", "Nine."))["strict_match"])

    def test_inverted_dispatch_and_phantom_work(self):
        good = snapshot(state(), state())
        for changes in ({"dispatch_ms": 0}, {"at_risk_ms": 601}, {"selected": 2}, {"availability_ms": 199}):
            with self.assertRaises(ValueError):
                validate(good | changes, 1)
        with self.assertRaises(ValueError):
            validate(snapshot() | {"at_risk_ms": 9}, 0)


class TestAccounting(unittest.TestCase):
    def test_exact_denominator_and_rejections(self):
        stock, tap = panel()
        result = summarize(stock, tap)
        self.assertEqual(result["decision"], "consider_active_test")
        self.assertEqual(result["opportunity_ms"]["mean"], 400)
        self.assertEqual(result["rejected"], 22)
        self.assertEqual(result["rejected_at_risk_ms"], 13200)
        self.assertEqual(result["strict_observed_ms"], {"n": 0})
        self.assertEqual(result["strict_missing_zero_ms"]["mean"], 0)

    def test_zero_denominators_and_threshold(self):
        stock, tap = panel()
        for i in range(12, 24):
            tap[i]["observations"] = [snapshot(state("Wrong."))]
        self.assertTrue(summarize(stock, tap)["gates"]["gross_ge_200"])
        tap[24]["observations"] = [snapshot(state("Wrong."))]
        self.assertEqual(summarize(stock, tap)["decision"], "stop")
        with self.assertRaises(ValueError):
            summarize(stock[:-1], tap[:-1])

    def test_full_identity_and_delayed_return(self):
        stock, tap = panel()
        tab = deepcopy(tap[-1])
        tab["endpoints"][0]["endpoint"] = 145
        p = pair(stock[-1], tab)
        self.assertEqual(p["stock_capped_ms"], 555)
        for field in ("parity", "partial_parity"):
            changed = [*tap[:-1], tap[-1] | {field: "changed"}]
            self.assertEqual(summarize(stock, changed)["decision"], "stop")
        with self.assertRaises(ValueError):
            summarize(stock, list(reversed(tap)))

    def test_keyed_redaction_and_bad_terminals(self):
        key = b"a" * 32
        row = dict(
            id="private", pcm="abc", silero="xyz", counts={}, positions={}, unfinished=True,
            text_sha256="nine", timing_sha256="timing", calls=0, cache=0, invalid_words=0,
            endpoints=[], abandoned=[], samples=512, arrival=[0.1], callback=[0.1], wall=32, cpu=0.3, threads=1,
        )
        result = redact(row, key)
        self.assertEqual(result["window"], mask(key, row["id"]))
        self.assertNotEqual(result["window"], mask(b"b" * 32, row["id"]))
        for word in ("private", "nine", "xyz", "timing"):
            self.assertNotIn(word, json.dumps(result))
        with self.assertRaises(ValueError):
            redact(row | {"calls": 1}, key)


class TestPassiveTap(unittest.TestCase):
    def test_native_updates_observed_only_after_push_without_extra_refresh(self):
        clock, decoder = Clock(), NS(current=None)
        calls = []

        class Record:
            stopping = False

            def create_stream(self):
                def update():
                    calls.append(self.stopping)
                    return NS(lines=[NS(text="Yes.", words=None)])

                return NS(update_transcription=update)

            def publish(self, stop, taker, t):
                self.quiet = taker

            def receipt(self, audio, trace):
                return {"partials": 1}

        class Turn:
            def __init__(self, record):
                self.record = record
                self.stream = record.create_stream()

            def push(self, audio):
                self.stream.update_transcription()
                clock.at(179)

        class ASR:
            def recognition(self):
                decoder.current.stopping = True
                native.stream.update_transcription()
                clock.at(850)
                return state("Yes.")

        worker = NS(SharedASR=ASR, Record=Record, MeasuredTurn=Turn)
        with instrument(worker, decoder), patch("scripts.synthesis_first_audio_v10.observe.monotonic_ns", clock):
            decoder.current = record = worker.Record()
            record.observation.clock = clock
            native = worker.MeasuredTurn(record)
            for i in range(1, 6):
                clock.at(i * 32)
                record.publish(i * 512, int(i == 5), None)
            native.push(range(2048))
            clock.at(192)
            record.publish(3072, 2, None)
            self.assertEqual(worker.SharedASR().recognition(), state("Yes."))
            found = record.receipt(None, {"consumed": 2048})["observation"]
        self.assertEqual(calls, [False, True])
        self.assertEqual(found["availability_ms"], 147)
        self.assertEqual(found["at_risk_ms"], 658)
        self.assertIs(worker.Record, Record)
