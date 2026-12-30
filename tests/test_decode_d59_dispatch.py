from __future__ import annotations

import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from inkling_duplex.sentence_preview import GAP, STOPS, _Call, _Work
from inkling_duplex.tone_reply import ToneReplies
from scripts.decode_d59.dispatch import ClauseRequest, Delivery, inspect_prefix


PARTS = ("We can", " discuss this after lunch,", " then", " decide together.", " Tomorrow", " works.")
PIECES = ("We can discuss this after lunch,", "then decide together.", "Tomorrow works.")


class Tokens:
    all_special_ids = (*STOPS, 233)

    def __init__(self, parts=PARTS, revision=None):
        self.parts = parts
        self.revision = revision
        self.calls = []

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if skip_special_tokens or clean_up_tokenization_spaces or any(i in self.all_special_ids for i in ids):
            raise AssertionError("tokenizer options")
        self.calls.append(tuple(ids))
        text = "".join(self.parts[i] for i in ids)
        return self.revision(len(ids), text) if self.revision else text


class Stream:
    def __init__(self, ids, check=None):
        self.ids = ids
        self.check = check
        self.closed = False

    @contextmanager
    def stream(self, prompt, code, stops, cap):
        if self.closed or tuple(stops) != STOPS or cap != 192:
            raise AssertionError("stream reuse")
        try:
            yield self.events()
        finally:
            self.closed = True

    def events(self):
        for i, token in enumerate(self.ids):
            if self.check:
                self.check(i)
            stop = token in STOPS
            yield SimpleNamespace(index=i, token_id=token, is_stop=stop,
                                  finish_reason="stop" if stop else "length" if i == 191 else None)


class Inline:
    def submit(self, fn, work):
        result = Future()
        result.set_result(fn(work))
        return result


class Audio:
    def __init__(self):
        self.created = []

    def render(self, work):
        self.created.append(work.text)
        work.start = perf_counter_ns()
        work.samples = np.full(256, len(self.created) * 0.01, dtype=np.float32)
        work.end = perf_counter_ns()
        work.calls.append(_Call(work.text, work.start, work.end, work.samples))

    def cancel(self):
        raise AssertionError("already finished")


def request(parts=PARTS, *, ids=None, check=None, revision=None, delivery=None, pool=None, audio=None):
    vocab = Tokens(parts, revision)
    generator = Stream([*range(len(parts)), STOPS[0]] if ids is None else ids, check)
    agent = ToneReplies(None, None, generator, None, vocab, STOPS, None, control="text")
    session = SimpleNamespace(agent=agent, voice=audio or Audio(), pool=pool or Inline())
    return ClauseRequest(session, "preview", delivery or Delivery())


class DispatchTests(unittest.TestCase):
    def test_one_private_job_before_natural_head_and_no_publication_until_stop(self):
        def check(i):
            self.assertEqual(len(trial.queue), 0)
            self.assertEqual(len(trial.works), int(i >= 3))
            self.assertTrue(all(len(ids) <= i for ids in trial.session.agent.vocab.calls))

        trial = request(check=check)
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "accepted")
        self.assertEqual(row["offer_after"], 3)
        self.assertEqual(trial.note()["natural_after"], 5)
        self.assertEqual(trial.session.voice.created, list(PIECES))
        self.assertEqual(row["audio"]["frames"], 3 * 256 + 2 * GAP)
        self.assertTrue(all(t >= row["decision_ns"] for t in row["audio"]["release_ns"]))
        self.assertEqual(trial.observed, [*range(len(PARTS)), STOPS[0]])
        self.assertEqual(trial.text, "".join(PARTS))
        self.assertTrue(trial.session.agent.generator.closed)
        self.assertEqual(trial.note()["reason"], "clause")

    def test_screen_matches_live_selection(self):
        trial = request()
        row = trial.run([1], 0)
        result = inspect_prefix(Tokens(), trial.observed, trial.text)
        self.assertEqual(result.pieces, PIECES)
        self.assertEqual(result.note(), trial.note())
        self.assertEqual(result.note()["prefix_after"], row["offer_after"])
        self.assertNotIn(PIECES[0], str(result.note()))

    def test_tie_at_natural_offer_uses_stock(self):
        trial = request(("We can discuss this after lunch,", " then decide together. Tomorrow works."))
        row = trial.run([1], 0)
        self.assertEqual(row["offer_after"], 2)
        self.assertIsNone(trial.note()["prefix_after"])
        self.assertEqual(trial.session.voice.created, [" ".join(PIECES[:2]), PIECES[2]])

    def test_missing_clause_uses_original_natural_preview(self):
        trial = request(("Rain is falling.", " We can", " wait."))
        row = trial.run([1], 0)
        self.assertEqual(row["offer_after"], 2)
        self.assertTrue(row["work"][0]["preview"])
        self.assertEqual(trial.session.voice.created, ["Rain is falling.", "We can wait."])
        self.assertEqual(trial.note()["route"], "natural")

    def test_forced_word_deadline_cannot_become_a_speculation(self):
        trial = request((" ".join(["and"] * 18), " we continue.", " Good."))
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "accepted")
        self.assertEqual(trial.note()["reason"], "forced")
        self.assertEqual(len(trial.works), 2)

    def test_balanced_nonterminal_fourteen_word_release(self):
        trial = request((" ".join(["blue"] * 14), " still", " blue.", " Next."))
        self.assertEqual(trial.run([1], 0)["offer_after"], 2)
        self.assertEqual(trial.note()["route"], "clause")

    def test_missing_valid_following_word_never_starts_voice(self):
        trial = request(("We can discuss this after lunch,",))
        row = trial.run([1], 0)
        self.assertIsNone(row["offer_after"])
        self.assertFalse(row["work"][0]["preview"])

    def test_natural_preview_oracle_requires_natural_stop(self):
        for ids in ([1], [0, 233, STOPS[0]], [STOPS[0], STOPS[1]], [0, 1, 2, 0, 1, 2, STOPS[0]]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                inspect_prefix(Tokens(), ids, "".join(PARTS))

    def test_truncated_utf8_and_markup_are_not_spoken(self):
        for bad in ("\ufffd", "<think>", "\x00"):
            trial = request((*PARTS[:3], bad))
            row = trial.run([1], 0)
            self.assertEqual(row["status"], "blocked")
            self.assertIsNone(row["audio"])
            self.assertEqual(len(trial.works), 1)
            self.assertTrue(trial.works[0].aborted.is_set())

    def test_revised_clause_is_discarded_before_fresh_approved_synthesis(self):
        trial = request(revision=lambda n, s: s.replace("after", "before") if n >= 4 else s)
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "accepted")
        self.assertEqual(trial.note()["route"], "natural")
        self.assertEqual(trial.note()["reason"], "changed")
        self.assertEqual(len(row["work"]), 3)
        self.assertEqual(trial.session.voice.created[1:], ["We can discuss this before lunch, then decide together.",
                                                            "Tomorrow works."])
        self.assertFalse(row["work"][0]["released"])
        self.assertIsNotNone(row["work"][0]["discard_ns"])
        self.assertGreaterEqual(row["work"][1]["issued_ns"], row["decision_ns"])
        self.assertEqual(row["audio"]["frames"], 512 + GAP)
        self.assertAlmostEqual(float(trial.queue[0][0]), 0.02)

    def test_revision_that_reverts_stays_disqualified(self):
        trial = request(revision=lambda n, s: s.replace("after", "before") if n == 4 else s)
        row = trial.run([1], 0)
        self.assertEqual(trial.note()["route"], "natural")
        self.assertIsNone(row["offer_after"])
        self.assertFalse(row["work"][0]["released"])

    def test_unchanged_native_veto_survives_revision_after_offer(self):
        trial = request(revision=lambda n, s: s.replace("after", "before") if n == 6 else s)
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "changed_head")
        self.assertIsNone(row["audio"])
        self.assertTrue(trial.works[0].aborted.is_set())

    def test_one_sentence_requires_fresh_whole_reply_after_private_clause(self):
        trial = request(PARTS[:4])
        row = trial.run([1], 0)
        self.assertEqual(trial.note()["reason"], "no_natural")
        self.assertEqual(len(row["work"]), 2)
        self.assertFalse(row["work"][0]["released"])
        self.assertEqual(trial.session.voice.created[1], " ".join(PIECES[:2]))

    def test_repeated_trigram_after_private_launch_is_silent(self):
        trial = request(ids=[0, 1, 2, 0, 1, 2, STOPS[1]])
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "repeated_trigram")
        self.assertEqual(row["first_repeat_at"], 6)
        self.assertIsNone(row["audio"])

    def test_length_cap_drains_private_voice(self):
        trial = request((*PARTS, *([" word"] * 186)), ids=list(range(192)))
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "incomplete")
        self.assertEqual(row["generated"], 192)
        self.assertIsNone(row["audio"])
        self.assertIsNone(trial.turn._pending)

    def test_special_after_issue_blocks_all_audio(self):
        trial = request(ids=[0, 1, 2, 233])
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "blocked")
        self.assertIsNone(row["audio"])

    def test_pre_cancelled_turn_and_turn_reuse(self):
        trial = request()
        trial.turn.cancel()
        self.assertEqual(trial.run([1], 0)["status"], "cancelled")
        self.assertFalse(trial.works)
        with self.assertRaises(ValueError):
            trial.run([1], 0)

    def test_barge_in_never_schedules_a_following_piece(self):
        class Interrupt(Delivery):
            def _release(inner, work, chunk, queue):
                accepted = super()._release(work, chunk, queue)
                inner.cancel()
                return accepted

        trial = request(delivery=Interrupt())
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "cancelled")
        self.assertEqual(len(trial.works), 1)
        self.assertEqual(len(trial.queue), 1)
        self.assertFalse(trial.turn._release(trial.works[0], trial.queue[0], trial.queue))

    def test_cancel_after_drain_before_first_release(self):
        class Interrupt(Delivery):
            def _release(inner, work, chunk, queue):
                inner.cancel()
                return super()._release(work, chunk, queue)

        trial = request(delivery=Interrupt())
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "cancelled")
        self.assertFalse(trial.queue)
        self.assertIsNotNone(trial.works[0].discard)

    def test_cancel_while_private_job_is_running(self):
        entered, stop = Event(), Event()

        class Pending(Audio):
            def render(inner, work):
                work.start = perf_counter_ns()
                entered.set()
                if not stop.wait(2):
                    raise AssertionError("missing cancellation")
                work.end = perf_counter_ns()

            def cancel(inner):
                stop.set()

        def check(i):
            if i == 3:
                self.assertTrue(entered.wait(2))
                trial.turn.cancel()

        with ThreadPoolExecutor(max_workers=1) as pool:
            trial = request(audio=Pending(), pool=pool, check=check)
            row = trial.run([1], 0)
        self.assertTrue(stop.is_set())
        self.assertEqual(row["status"], "cancelled")
        self.assertIsNone(row["audio"])
        self.assertIsNone(trial.turn._pending)
        self.assertTrue(trial.session.agent.generator.closed)

    def test_revoked_queued_job_never_runs(self):
        class Queued:
            def submit(inner, fn, work):
                inner.job = Future()
                return inner.job

        pool = Queued()
        trial = request(pool=pool, check=lambda i: trial.turn.cancel() if i == 3 else None)
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "cancelled")
        self.assertTrue(pool.job.cancelled())
        self.assertEqual(row["work"][0]["creates"], 0)
        self.assertEqual(row["work"][0]["wall_ns"], 0)
        self.assertIsNone(trial.turn._pending)
        self.assertFalse(trial.session.voice.created)
        self.assertFalse(trial.queue)

    def test_queued_revision_leaves_nothing_to_reuse(self):
        class Delayed(Inline):
            def submit(inner, fn, work):
                if work.preview:
                    inner.stale = Future()
                    return inner.stale
                if not inner.stale.cancelled():
                    raise AssertionError("stale future")
                return super().submit(fn, work)

        trial = request(pool=Delayed(), revision=lambda n, s: s.replace("after", "before") if n >= 4 else s)
        row = trial.run([1], 0)
        self.assertEqual(row["status"], "accepted")
        self.assertEqual(row["work"][0]["generated_frames"], 0)
        self.assertEqual(len(trial.queue), 2)
        self.assertEqual(trial.session.voice.created, ["We can discuss this before lunch, then decide together.",
                                                       "Tomorrow works."])

    def test_incomplete_utf8_cannot_be_the_first_private_boundary(self):
        trial = request(revision=lambda n, s: s + "\ufffd" if n == 3 else s)
        row = trial.run([1], 0)
        self.assertEqual(row["offer_after"], 5)
        self.assertEqual(trial.note()["reason"], "partial_utf8")
        self.assertEqual(trial.note()["route"], "natural")

    def test_nonordinary_id_cannot_reach_synthesis(self):
        trial = request(ids=[0, 1, 2, 248320])
        with self.assertRaises(ValueError):
            trial.run([1], 0)
        self.assertFalse(trial.queue)
        self.assertTrue(trial.works[0].aborted.is_set())
        self.assertIsNone(trial.turn._pending)

    def test_release_without_authority_or_twice_fails_closed(self):
        trial = request()
        with self.assertRaises(ValueError):
            trial.turn._release(_Work("early", True), np.ones(8, np.float32), trial.queue)
        trial.run([1], 0)
        with self.assertRaises(ValueError):
            trial.turn._release(trial.works[0], trial.queue[0], trial.queue)
        self.assertEqual(len(trial.queue), 3)
        with self.assertRaises(ValueError):
            trial.turn.authorize(PIECES)
