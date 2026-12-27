import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from decode_release_boundary import STALL_S, Stream
from decode_release_cases import CASES, check, splits
from decode_release_replay import Job, Profile, Proxy, launch, phrases, publication, requests, simulate

from inkling_duplex.llm import END, TEXT, THINKING


def trace(pieces, mode="lead"):
    stream = Stream(mode)
    result = []
    for i, piece in enumerate(pieces):
        result.extend(stream.feed(piece, i * 0.04))
    result.extend(stream.finish(len(pieces) * 0.04))
    return result


class BoundaryTests(unittest.TestCase):
    def test_all_cuts_fall_on_allowed_marks(self):
        for mode in ("lead", "guarded"):
            for family, cases in CASES.items():
                for i, case in enumerate(cases):
                    with self.subTest(mode=mode, family=family, item=i):
                        self.assertEqual(check(case, mode), set())

    def test_activated_only_after_evidence(self):
        pieces = ["Oh", ",", " that", "'", "s", " great", "!", " How", " so", "?"]
        jobs = requests(trace(pieces))
        self.assertEqual(jobs[0], Job("Oh,", 0.08, 0.2))
        self.assertEqual([j.text for j in jobs if j.commit is not None], ["Oh,", "that's great!", "How so?"])
        for i in range(5):
            s = Stream()
            self.assertFalse(any(e.op == "confirm" for e in s.feed("".join(pieces[: i + 1]), 0.0)))

    def test_prefix_causality(self):
        prefixes = ["Oh, that", "Oh, that's ", "Oh, that's n", "Oh, that's gr"]
        for prefix in prefixes:
            first = trace([prefix, "ot a bad start."])
            other = trace([prefix, "eat to hear!"])
            self.assertEqual([e for e in first if e.at == 0], [e for e in other if e.at == 0])

    def test_unsafe_tail_cancels_private_audio(self):
        jobs = requests(trace(["Oh, that", "'s", " not", " right", "."]))
        self.assertEqual(jobs[0], Job("Oh,", 0, None, 0.08))
        self.assertEqual([j.text for j in jobs if j.commit is not None], ["Oh, that's not right."])

    def test_stall_does_not_flush_or_repeat(self):
        s = Stream()
        self.assertEqual(s.feed("Oh, that", 0)[0].text, "Oh,")
        held = s.stall(STALL_S)
        self.assertEqual([(e.op, e.text) for e in held], [("preview", None)])
        self.assertFalse(s.stall(2))
        self.assertFalse(s.feed("'s great.", 3))
        self.assertEqual([e.text for e in s.finish(4) if e.op == "confirm"], ["Oh, that's great."])

    def test_aborted_prefix_never_commits_late(self):
        for candidate in ["Oh, that", "A discount of $4.", "I saw Dr.", "You must never", "Got it,"]:
            s = Stream()
            seq = s.feed(candidate, 0) + s.abort(0.15) + s.feed(" let's go.", 0.3) + s.finish(0.5)
            self.assertTrue(s.aborted)
            self.assertEqual(seq[-1].op, "abort")
            self.assertFalse(any(e.op == "confirm" for e in seq))

    def test_unfinished_or_malformed_fails_closed(self):
        for text in [
            "~",
            "#",
            "I think <|cont",
            "My text\x00",
            "A **broken",
            "A [url](https://example.org)",
            "Check https://example.org",
            "x\ufffd",
            "<|unknown|>hidden",
            THINKING + "internal only",
        ]:
            seq = trace(list(text))
            self.assertEqual(seq[-1].op, "abort")
            self.assertFalse(any(e.op == "confirm" for e in seq))
            self.assertFalse(any(e.text and not any(c.isalnum() for c in e.text) for e in seq))

    def test_private_marker_boundaries_and_end(self):
        text = THINKING + "redacted." + TEXT + "Okay, let's go." + END + "after"
        for pieces in splits(text):
            seq = trace(pieces)
            self.assertEqual(" ".join(e.text for e in seq if e.op == "confirm"), "Okay, let's go.")
            self.assertFalse(any(e.text and ("redacted" in e.text or "after" in e.text) for e in seq))

    def test_lookahead_never_uses_future_cadence(self):
        observed = [0.2, 0.25, 0.30, 0.35, 0.40]
        a = launch(0.363, 0.35, 0.9, observed + [0.8, 0.9], 0.65, "lead")
        b = launch(0.363, 0.35, 0.55, observed + [0.41, 0.55], 0.65, "lead")
        self.assertEqual(a, 0.363)
        self.assertEqual(a, b)
        self.assertGreaterEqual(launch(0.363, 0.35, 0.55, observed, 0.24, "lead"), 0.55)

    def test_bad_timestamp(self):
        s = Stream()
        s.feed("Hello", 1)
        with self.assertRaises(ValueError):
            s.feed(" again", 0)

    def test_callback_rechecks_the_turn_after_render(self):
        job = Job("Oh,", 0.12, 0.28)
        self.assertEqual(publication(job, 0.2), 0.28)
        self.assertIsNone(publication(job, 0.2, valid_until=0.27))
        self.assertIsNone(publication(job, 0.5, valid_until=0.4))
        self.assertIsNone(publication(job, 0.5, current=False))
        self.assertIsNone(publication(Job("Oh,", 0.12, None, 0.2), 0.2))

    def test_duration_gate_charges_the_wasted_render(self):
        pieces = ["Oh", ",", " that", "'", "s", " great", "!", " How", " so", "?"]
        row = {"text": "".join(pieces), "pieces": pieces, "token_times": [t / 20 for t in range(10)], "total_s": 0.5}
        proxy = Proxy((0.3, 0.050), (0.10, 0.05), 0.025)
        ref = proxy.reference(row, 1)
        baseline = simulate(row, 1, ref, proxy, "current")
        denied = simulate(row, 1, ref, proxy, "bounded", Profile(service=0.35))
        self.assertTrue(denied.declined)
        self.assertEqual(phrases(denied.jobs), phrases(baseline.jobs))
        self.assertAlmostEqual(denied.service, baseline.service + 0.35)
        self.assertGreater(denied.blocks[0].time, baseline.blocks[0].time)
        approved = simulate(row, 1, ref, proxy, "bounded", Profile(duration=0.42))
        self.assertFalse(approved.declined)
        self.assertTrue(approved.detached)
        self.assertLess(approved.blocks[0].time, baseline.blocks[0].time)

    def test_no_cache_reuse_across_speeds_or_changed_punctuation(self):
        pieces = ["Got", " it", ",", " Friday", " works", "."]
        row = {"text": "".join(pieces), "pieces": pieces, "token_times": [t / 20 for t in range(6)], "total_s": 0.3}
        proxy = Proxy((0.3, 0.050), (0.10, 0.05), 0.025)
        ref = proxy.reference(row, 1)
        for key in [("Got it.", 1), ("Got it,", 1.05), ("Got it,", 1)]:
            result = simulate(row, 1, ref, proxy, "bank", bank={key: ref.costs[0]})
            self.assertEqual(result.hit, key == ("Got it,", 1))
            self.assertGreaterEqual(result.blocks[0].time, result.commit)
            self.assertEqual(phrases(result.jobs), phrases(ref.jobs))


if __name__ == "__main__":
    unittest.main()
