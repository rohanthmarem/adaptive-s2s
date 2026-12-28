from __future__ import annotations

import unittest

from .gate import GRACE_NS, Observation, classify, frontend_chunks


MS = 1_000_000
CUT = 32 * 512


def frame(offset, quiet, *, voiced=6, closed=False, sample=None):
    return Observation(
        CUT + offset * 16 if sample is None else sample, voiced, quiet, closed,
        offset * MS - 1, offset * MS,
    )


class GateTest(unittest.TestCase):
    def test_two_quiet_callbacks_then_close(self):
        history = [frame(0, 17), frame(32, 18), frame(64, 19, closed=True)]
        result = classify(history, CUT, 0)
        self.assertEqual((result.action, result.at_ns, result.sample), ("coalesce", GRACE_NS, CUT + 1024))

    def test_expiry_and_resume_preserve_the_cut(self):
        early = frame(0, 17)
        self.assertEqual(classify([early], CUT, 0).action, "expired")
        late = [early, frame(32, 18), frame(65, 19, closed=True)]
        self.assertEqual(classify(late, CUT, 0).action, "expired")
        resumed = [early, frame(32, 0, voiced=7), frame(64, 19, closed=True)]
        self.assertEqual(classify(resumed, CUT, 0).action, "resume")
        missed = [frame(0, 18), frame(32, 19), frame(64, 20, closed=True)]
        self.assertEqual(classify(missed, CUT, 0).action, "missed_close")

    def test_no_use_of_future_quiet_or_unpublished_audio(self):
        for observed in (frame(0, 16), frame(0, 17, voiced=3), frame(0, 19)):
            result = classify([observed, frame(32, 19, closed=True)], CUT, 0)
            self.assertEqual(result.action, "immediate")
        with self.assertRaises(ValueError):
            classify([frame(1, 17)], CUT, 0)
        with self.assertRaises(ValueError):
            classify([frame(0, 18, sample=CUT - 1)], CUT, 0)
        frames = [frame(0, 18), frame(32, 19, closed=True)]
        self.assertEqual(classify(frames, CUT, 32 * MS - 1).action, "publication_race")
        self.assertEqual(classify(frames, CUT, 32 * MS).action, "closed")

    def test_new_chunk_requires_a_native_hop(self):
        self.assertEqual(frontend_chunks(CUT), 12)
        self.assertEqual(frontend_chunks(CUT + 511), 12)
        self.assertEqual(frontend_chunks(CUT + 512), 13)
