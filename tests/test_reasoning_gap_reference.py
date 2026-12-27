import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_data import ACTIONS, CLOCK
from reasoning_gap_reference import (
    BACKCHANNEL,
    HANDOVER,
    OTHER,
    RESUME,
    Word,
    channel,
    reference,
    timeline,
    union,
)
from reasoning_gap_replay import gap_coverage, measure, schedule, targets


def word(a, b, speaker="A", code=4, act="a", filler=False):
    return Word(a * CLOCK, b * CLOCK, speaker, act, code, filler)


def scene(*words, vocals=()):
    return timeline(words, list(vocals), Counter())


def panels(stops, limits, delay):
    return np.array(stops), np.array(limits), np.full((len(stops), 1), delay)


class ReferenceTests(unittest.TestCase):
    def test_sustained_handover_requires_duration_and_no_prompt_return(self):
        full = scene(word(0, 10), word(45, 61, "B"))
        short = scene(word(0, 10), word(45, 55, "B"))
        interrupted = scene(word(0, 10), word(45, 66, "B"), word(53, 60))
        for ref in (full, short, interrupted):
            self.assertEqual(ref.role[0], HANDOVER)
        self.assertTrue(full.sustained[0])
        self.assertFalse(short.sustained[0])
        self.assertFalse(interrupted.sustained[0])

    def test_inputs_past_reference_offset_do_not_get_strict_credit(self):
        ref = scene(word(0, 10), word(45, 61, "B"))
        out = measure(ref, *panels([14], [15], 7))
        self.assertGreater(out["gain_us"].item(), 0)
        self.assertEqual(out["gain_preoffset_us"].item(), 0)
        self.assertEqual(out["gain_sustained_us"].item(), out["gain_us"].item())

    def test_sealed(self):
        with self.assertRaisesRegex(ValueError, "No test references"):
            reference(None, SimpleNamespace(split="test"))

    def test_lexical_union_empty_touching_overlapping(self):
        spans = union([(40, 60), (1, 3), (7, 8), (3, 7), (45, 47)])
        values = np.array([-1, 0, 1, 7, 8, 40, 53, 61])
        self.assertEqual(spans.start.tolist(), [1, 40])
        self.assertEqual(spans.end.tolist(), [8, 60])
        self.assertEqual(
            spans.lookup(values)[1].tolist(),
            [False, False, True, True, False, True, True, False],
        )
        self.assertEqual(
            spans.durations_to(values).tolist(), [0, 0, 0, 6, 7, 7, 20, 27]
        )
        self.assertFalse(union([]).lookup(values)[1].any())
        self.assertFalse(union([]).durations_to(values).any())

    def test_role_ties_ambiguity_and_cross_speaker_overlap(self):
        ref = scene(
            word(0, 8),
            word(12, 25),
            word(24, 25, "B", 1),
            word(32, 50, "B", 4, "b"),
            word(58, 68, "A", 1),
            word(79, 81, "A"),
            word(85, 95, "B", 4, "b"),
            word(90, 93, "C"),
            word(106, 125, "A"),
            word(131, 140, "B", 4, "c"),
        )
        self.assertEqual(
            ref.role.tolist(),
            [RESUME, OTHER, BACKCHANNEL, RESUME, HANDOVER, OTHER, HANDOVER],
        )
        self.assertTrue(ref.same_act[0])
        self.assertEqual(ref.audit["speech_components"], 8)

    def test_mixed_acts_and_timing(self):
        symbols = ElementTree.fromstring(
            '<root xmlns:n="http://nite.sourceforge.net/">'
            '<w n:id="x" starttime="0.000" endtime="0.31">um</w>'
            '<w n:id="p" punc="true">,</w>'
            '<w n:id="y" starttime="1.25" endtime="1.45">good</w>'
            '<w n:id="z" starttime="1.50" endtime="1.99">point</w>'
            '<vocalsound n:id="t" starttime="0.5" endtime="0.7" type="laugh"/>'
            '<w n:id="u" endtime="1.89">lost</w></root>'
        )
        acts = ElementTree.fromstring(
            '<root xmlns:n="http://nite.sourceforge.net/">'
            '<act n:id="a"><n:pointer role="da-aspect" href="a#id(ami_da_2)"/>'
            '<n:child href="w#id(x)..id(y)"/></act>'
            '<act n:id="b"><n:pointer role="da-aspect" href="a#id(ami_da_4)"/>'
            '<n:child href="w#id(y)..id(z)"/></act></root>'
        )
        counts = Counter()
        words, vocal = channel(symbols, acts, "C", 1_900_000, counts)
        self.assertEqual([w.code for w in words], [2, 0, 4])
        self.assertEqual(vocal, [(500000, 700000)])
        self.assertEqual(words[-1].end, 1_900_000)
        self.assertTrue(words[0].filler)
        self.assertEqual(counts["ambiguous_memberships"], 1)
        self.assertEqual(counts["omitted_w"], 1)
        self.assertEqual(counts["clipped_or_outside"], 1)

    def test_cue_target_counts_union_without_lookahead(self):
        ref = scene(word(5, 8, filler=True), word(6, 8, "B", filler=True), word(11, 18))
        self.assertEqual(
            ref.cue_target(np.array([0, 7, 8, 20, 21]) * CLOCK).tolist(),
            [False, False, True, True, False],
        )

    def test_cancellation_and_unreachable_handovers(self):
        ref = scene(word(0, 10), word(18, 30, "B", act="b"), word(34, 80))
        stops, limits, waits = panels([10], [7], 7)
        cover = gap_coverage(ref, stops, limits)
        self.assertEqual(cover["handover"]["gaps"], 2)
        self.assertEqual(cover["handover"]["no_trigger"], 1)
        self.assertEqual(cover["handover"]["not_reachable"], 1)
        result = measure(ref, stops, limits, waits)
        self.assertEqual(result["gain_us"][0], 1_376_000)
        self.assertEqual(result["harm_near_onset"][0], 1)
        y = targets(ref, stops, limits)
        self.assertAlmostEqual(y[0, len(ACTIONS)], 1 - 224 / 1600)
        self.assertFalse(y[0, len(ACTIONS) + 1 :].any())
        self.assertEqual(schedule(stops, limits, waits + 4).item(), -1)

    def test_all_errors_count_and_no_duplicate_credit(self):
        ref = scene(
            word(30, 60),
            word(90, 110),
            word(161, 190, "B", 4, "b"),
            word(220, 230, "A", 1),
            vocals=[(207 * CLOCK, 210 * CLOCK)],
        )
        args = panels([4, 34, 60, 73, 110, 125, 148, 200, 235], [7] * 9, 7)
        out = measure(ref, *args)
        expected = {
            "sent": 9,
            "speech": 1,
            "edge": 2,
            "all_gap": 6,
            "hold": 2,
            "hold_same_act": 2,
            "handover_hits": 1,
            "backchannel": 1,
            "vocal": 1,
            "harm": 7,
            "harm_bc": 8,
            "duplicate": 3,
            "unsupported": 3,
            "gain_us": 1_376_000,
        }
        for k, v in expected.items():
            self.assertEqual(out[k].item(), v, k)

    def test_same_clock_at_next_onset_is_lexical_overlap(self):
        ref = scene(word(0, 10), word(17, 30, "B", act="b"))
        out = measure(ref, *panels([10], [7], 7))
        self.assertEqual(out["speech"].item(), 1)
        self.assertEqual(out["gain_us"].item(), 0)
        self.assertEqual(out["harm"].item(), 1)
