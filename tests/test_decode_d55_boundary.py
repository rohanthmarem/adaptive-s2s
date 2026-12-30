from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts.decode_d55 import PERIOD, TICK, pin
from scripts.decode_d55.audit import draft_trace, final_trace
from scripts.decode_d55.capture import Declined, Mailbox, observed_lane
from scripts.decode_d55.delivery import chain
from scripts.decode_d55.score import prefix_length
from scripts.decode_d55.shadow import empty


class Stream:
    _update_interval = 1.0

    def update_transcription(self, flags=0):
        return SimpleNamespace(lines=[SimpleNamespace(text=f"synthetic-{flags}")])


class Lane:
    def _begin(self):
        self.stream = Stream()
        self._turn = SimpleNamespace(decoder=SimpleNamespace(_stream=self.stream))

    def _deliver(self, index, block, record):
        self.stream.update_transcription(index)
        record.extend((103, 104, 0))

    def _finish(self):
        self.stream.update_transcription(900)
        return self.final

    def _release(self):
        self.drained = True


class BindingTests(TestCase):
    def test_post_only_after_delivery_and_detach_before_stop(self):
        clock = lambda: 104
        box = Mailbox(clock)
        owner = observed_lane(Lane, box)()
        owner._begin()
        with patch("scripts.decode_d55.capture.now", clock):
            for i in range(3):
                owner._deliver(i, range(TICK), [102])
            box.score(3 * TICK, 1, 104)
            self.assertEqual(box.drain(), [(3, 3 * TICK, "synthetic-2", 1, 104)])
            owner.final = SimpleNamespace(status="ok")
            self.assertIs(owner._finish(), owner.final)
            self.assertEqual(len(box.report()), 3)
        owner._release()
        self.assertTrue(owner.drained)
        self.assertNotIn("update_transcription", vars(owner.stream))

    def test_expected_decline_has_no_flush_refresh(self):
        box = Mailbox()
        owner = observed_lane(Lane, box)()
        owner._begin()
        owner.final = SimpleNamespace(status="no_path", speech=SimpleNamespace(words=()))
        with self.assertRaises(Declined):
            owner._finish()
        self.assertEqual(box.report(), [])
        owner._release()

    def test_cancel_removes_callback(self):
        owner = observed_lane(Lane, Mailbox())()
        owner._begin()
        self.assertIn("update_transcription", vars(owner.stream))
        owner._release()
        self.assertNotIn("update_transcription", vars(owner.stream))

    def test_keyed_prefix_only_no_shared_suffix_credit(self):
        a, b = chain(b"a", [9, 5, 3]), chain(b"a", [9, 8, 3])
        self.assertEqual(prefix_length(a, b), 1)
        self.assertEqual(prefix_length(a, chain(b"b", [9, 5, 3])), 0)
        self.assertEqual(len(chain(b"c", list(range(22)))), 16)


def events():
    offsets = [i * PERIOD for i in range(1, 5)]
    packets = [[x + j for j in (1, 2, 3, 10, 7, 20)] for x in offsets]
    updates = [dict(sequence=i + 1, samples=(i + 1) * TICK, start=x + 4, end=x + 8, published=x + 11,
                    score=x + 9 if i != 3 else None, drained=x + 12 if i == 2 else None)
               for i, x in enumerate(offsets)]
    x = offsets[2]
    log = empty()
    log.update(winner=3, watermark=[3 * TICK, 3], prefix=["1" * 64],
               streams=[dict(stream=3, status="sealed", superseded=False)],
               observations=[dict(sequence=3, samples=3 * TICK, ready=x + 11, observed=x + 13,
                                  rendered=x + 14, applied=x + 15, changed=True, valid=True)],
               work=[dict(kind="render", stream=3, ordinal=0, start=x + 13, end=x + 14, deadline=x + PERIOD),
                     dict(kind="step", stream=3, ordinal=1, start=x + 16, end=x + 19, deadline=x + PERIOD)])
    return dict(origin=0, samples=4 * TICK, arm="shadow", closed=offsets[-1] + 60, sealed=offsets[-1] + 1,
                finish_begin=offsets[-1] + 21, packets=packets, updates=updates, draft=log)


class AuditTests(TestCase):
    def test_authority_is_the_later_lane(self):
        row = events()
        draft_trace(row)
        row["updates"][2]["score"] += 3
        with self.assertRaises(ValueError):
            draft_trace(row)

    def test_ineligible_pending_and_reversed_arrival(self):
        row = events()
        row["updates"].reverse()
        draft_trace(row)
        row["draft"]["streams"][0]["superseded"] = True
        with self.assertRaises(ValueError):
            draft_trace(row)

    def test_terminal_score_and_overbudget_rejected(self):
        row = events()
        row["updates"][-1]["score"] = 4 * PERIOD + 9
        with self.assertRaises(ValueError):
            draft_trace(row)
        row = events()
        step = row["draft"]["work"][-1]
        step["start"] = step["end"] = 4 * PERIOD - 49_999_999
        with self.assertRaises(ValueError):
            draft_trace(row)

    def test_rejected_decision_without_split(self):
        route = dict(split=None, accepted=[])
        row = dict(leases=1, closed=0, end=100, draft=empty(), identity=dict(route=pin(route), status="blocked"),
                   reply=dict(request=1, decision=50, steps=[[10, 40]], wall=60, prompt_size=24, work=[], route=route))
        final_trace(row)
        row["leases"] += 1
        with self.assertRaises(ValueError):
            final_trace(row)
