from contextlib import contextmanager
from unittest import TestCase

from scripts.decode_d55 import Shadow
from scripts.decode_d55.capture import Mailbox, partial_text


MS = 1_000_000


class Clock:
    def __init__(self):
        self.time = MS
        self.syncs = 0
        self.open = 0
        self.closed = 0
        self.ids = list(range(21, 41))
        self.step = 8 * MS
        self.spend = 0

    def now(self):
        return self.time

    def sync(self):
        self.syncs += 1
        self.time += MS

    def render(self, text):
        self.time += self.spend
        return tuple(map(ord, text.strip()))

    @contextmanager
    def stream(self, prompt, code):
        if self.open:
            raise AssertionError("overlap")
        self.open += 1
        try:
            def generate():
                for token in self.ids:
                    self.time += self.step
                    yield token
            yield generate()
        finally:
            self.open -= 1
            self.closed += 1

    def instance(self):
        return Shadow(7, self.render, int, self.stream, self.sync, now=self.now, special={42},
                      invalid=("<marker>",))


class DraftTests(TestCase):
    def setUp(self):
        self.clock = Clock()
        self.shadow = self.clock.instance()

    def post(self, seq=3, text="one", code=1, samples=None):
        self.shadow.observe(7, samples or seq * 1280, text, code, self.clock.now(), sequence=seq)

    def tick(self, slack=80, ended=lambda: False):
        start = self.clock.now()
        self.shadow.advance(start, start + slack * MS, ended=ended)

    def seal(self, **kwargs):
        return self.shadow.seal(self.clock.now(), **kwargs)

    def test_no_lead_no_draft(self):
        for seq in (1, 2, 7):
            self.post(seq)
        self.tick()
        sealed = self.seal()
        self.assertEqual(sealed.ids, ())
        self.assertEqual(sealed.log["work"], [])
        self.assertIsNone(sealed.log["winner"])

    def test_refresh_and_same_prompt(self):
        self.post()
        self.tick()
        self.post(4, " one ")
        self.tick()
        result = self.seal()
        self.assertEqual(result.ids, (21, 22, 23, 24))
        self.assertEqual(result.log["winner"], 3)
        self.assertEqual(result.log["watermark"], [5120, 4])
        self.assertEqual(self.clock.closed, 1)
        self.assertEqual(self.clock.open, 0)
        self.assertGreaterEqual(self.clock.syncs, 4)
        self.assertNotIn("'one'", str(result.log))

    def test_tick_cap_cannot_be_bypassed(self):
        self.post()
        self.tick()
        self.shadow.advance(self.clock.now(), 81 * MS)
        self.assertEqual(self.seal().ids, (21, 22))

    def test_draft_cap_and_one_context(self):
        self.post()
        for i in range(11):
            self.clock.time = (1 + 80 * i) * MS
            self.tick()
        result = self.seal()
        self.assertEqual(result.ids, tuple(self.clock.ids[:16]))
        self.assertEqual(self.clock.closed, 1)
        self.assertEqual(result.log["streams"][0]["status"], "cap")

    def test_changed_cue_and_text_revoke(self):
        self.post()
        self.tick()
        self.post(4, code=2)
        self.tick()
        self.post(5, text="two", code=2)
        self.tick()
        self.post(6, text="three", code=2)
        self.tick()
        result = self.seal()
        self.assertEqual(result.ids, (21, 22))
        self.assertEqual(result.log["winner"], 6)
        self.assertEqual(self.clock.closed, 4)
        self.assertEqual([r["status"] for r in result.log["streams"]], ["revised"] * 3 + ["sealed"])

    def test_out_of_order_ignored_even_if_later_clock(self):
        self.post(5, "new")
        self.tick()
        self.post(4, "old")
        self.tick()
        result = self.seal()
        self.assertEqual(result.log["winner"], 5)
        self.assertEqual(result.log["skipped"]["stale"], 1)
        self.assertEqual(len(result.ids), 4)

    def test_missing_replacement_no_fallback(self):
        self.post()
        self.tick()
        self.clock.time += 80 * MS
        self.post(4, "changed")
        self.tick(49)
        self.assertEqual(self.seal().ids, ())
        self.assertEqual(self.clock.closed, 1)

    def test_pending_before_E_no_retroactive_eligibility(self):
        self.post()
        self.tick()
        result = self.seal(latest=(5120, 4))
        self.assertEqual(result.ids, ())
        self.assertEqual(result.log["skipped"]["pending"], 1)

    def test_blank_and_forbidden_invalidate(self):
        self.post()
        self.tick()
        for seq, text in enumerate(("  ", "<marker>", "a" * 225), 4):
            self.post(seq, text)
            self.tick()
        self.assertEqual(self.seal().ids, ())
        self.assertEqual(self.clock.closed, 1)

    def test_exact_slack_boundaries(self):
        self.post()
        self.tick(49)
        self.assertEqual(self.clock.open, 0)
        self.clock.time += 80 * MS
        self.clock.step = 25 * MS
        self.tick(50)
        self.clock.time += 80 * MS
        self.tick(24)
        self.clock.time += 80 * MS
        self.tick(25)
        self.assertEqual(self.seal().ids, (21, 22))

    def test_first_synchronized_completion_is_cutoff(self):
        self.post()
        self.tick()
        result = self.shadow.seal(10 * MS)
        self.assertEqual(result.ids, (21,))
        self.assertEqual(result.log["late_steps"], 1)

    def test_sync_end_after_cutoff(self):
        self.post()
        self.tick()
        result = self.shadow.seal(10 * MS - 1)
        self.assertEqual(result.ids, ())
        self.assertEqual(result.log["late_steps"], 2)

    def test_no_second_step_after_residual_arrives(self):
        self.post()
        self.tick(ended=lambda: self.clock.now() >= 6 * MS)
        result = self.shadow.seal(6 * MS)
        self.assertEqual(result.log["late_steps"], 1)
        self.assertEqual(result.ids, ())

    def test_render_overrun_counts(self):
        self.clock.spend = 55 * MS
        self.post()
        self.shadow.advance(self.clock.now(), 81 * MS)
        result = self.seal()
        self.assertEqual(result.ids, ())
        self.assertEqual(result.log["work"][0]["end"], 56 * MS)

    def test_ordinary_prefix_only(self):
        self.clock.ids = [5, 248044]
        self.post()
        self.tick()
        result = self.seal()
        self.assertEqual(result.ids, (5,))
        self.assertEqual(result.log["streams"][0]["status"], "stop")

    def test_invalid_special_disqualifies(self):
        self.clock.ids = [1, 42]
        self.post()
        self.tick()
        self.assertEqual(self.seal().ids, ())
        self.assertEqual(self.clock.open, 0)

    def test_late_special_cannot_change_earlier_complete_prefix(self):
        self.clock.ids = [5, 42]
        self.post()
        self.tick()
        result = self.shadow.seal(10 * MS)
        self.assertEqual(result.ids, (5,))
        self.assertEqual(result.log["late_steps"], 1)

    def test_cancel_and_cross_turn(self):
        with self.assertRaises(ValueError):
            self.shadow.observe(8, 3840, "foreign", 0, self.clock.now(), sequence=3)
        self.post()
        self.tick()
        self.shadow.cancel()
        self.shadow.cancel()
        self.assertEqual(self.clock.open, 0)
        self.assertEqual(self.clock.closed, 1)
        with self.assertRaises(ValueError):
            self.seal()
        with self.assertRaises(ValueError):
            self.tick()

    def test_future_watermark_or_clock_rejected(self):
        with self.assertRaises(ValueError):
            self.shadow.observe(7, 3840, "future", 0, self.clock.now() + 1, sequence=3)
        with self.assertRaises(ValueError):
            self.shadow.seal(self.clock.now() + 1)

    def test_bad_step_releases_lease(self):
        self.clock.ids = [-2]
        self.post()
        with self.assertRaises(ValueError):
            self.tick()
        self.assertEqual(self.clock.open, 0)


class CallbackTests(TestCase):
    def test_only_matching_watermark_at_or_before_cut(self):
        clock = Clock()
        box = Mailbox(clock.now)
        box.score(3840, 2, MS)
        box.post(3, 3840, "first", MS, MS)
        clock.time += MS
        box.post(4, 5120, "second", MS, MS)
        self.assertEqual(box.latest(clock.now()), (3840, 3))
        box.score(5120, 3, clock.now())
        self.assertEqual(box.latest(MS), (3840, 3))
        self.assertEqual(box.latest(clock.now()), (5120, 4))
        self.assertEqual(box.drain(), [(3, 3840, "first", 2, MS), (4, 5120, "second", 3, 2 * MS)])
        self.assertEqual(box.drain(), [])

    def test_post_before_score_and_stale_result(self):
        clock = Clock()
        box = Mailbox(clock.now)
        box.post(4, 5120, "late", MS, MS)
        box.post(3, 3840, "old", MS, MS)
        clock.time += MS
        box.score(5120, 3, clock.now())
        self.assertEqual(box.latest(MS), None)
        self.assertEqual(box.drain(), [(4, 5120, "late", 3, 2 * MS)])
        box.score(3840, 1, clock.now())
        self.assertEqual(box.latest(clock.now()), (5120, 4))
        self.assertNotIn("late", str(box.report()))

    def test_no_late_refresh_credit(self):
        clock = Clock()
        box = Mailbox(clock.now)
        for seq in (2, 7):
            box.post(seq, seq * 1280, "ineligible", MS, MS)
            box.score(seq * 1280, 1, MS)
        self.assertEqual(box.latest(clock.now()), None)
        self.assertEqual(box.drain(), [])

    def test_line_order_and_whitespace(self):
        from types import SimpleNamespace
        out = SimpleNamespace(lines=[SimpleNamespace(text="  first    "), SimpleNamespace(text="second  ")])
        self.assertEqual(partial_text(out), "first second")
