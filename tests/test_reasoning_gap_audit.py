import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_audit import endpoints, independent_gaps, independent_path, recount
from reasoning_gap_data import ACTIONS, CLOCK
from reasoning_gap_model import ARMS, WEIGHTS
from reasoning_gap_reference import Word, timeline
from reasoning_gap_replay import gap_coverage, measure
from reasoning_gap_score import Group, summarize
from reasoning_gap_trigger import track


class AuditTests(unittest.TestCase):
    def test_independent_randomized_reconstruction(self):
        rng = np.random.default_rng(873)
        words = []
        for i in range(1000):
            start = int(rng.integers(0, 34000))
            end = start + int(rng.integers(1, 29))
            channel = str(rng.integers(4))
            code = int(rng.choice([1, 2, 4, 5, 9, 16]))
            words.append((start * CLOCK, end * CLOCK, channel, code, str(i)))
        ref = timeline(
            [Word(a, b, c, key, code) for a, b, c, code, key in words], [], Counter()
        )
        gaps, first, last = independent_gaps(words)
        self.assertEqual(sorted(gaps), ref.gaps.start.tolist())
        self.assertEqual(sum(g[3] for g in gaps.values()), int((ref.role == 2).sum()))
        p = []
        for _ in range(850):
            p.extend([0.6] * int(rng.integers(1, 15)))
            p.extend(rng.choice([0.3, 0.35, 0.5], size=3).tolist())
            p.extend([0.2] * int(rng.integers(3, 90)))
        windows = independent_path(p)
        events, limits, _ = track(p)
        stops = np.array([e.stop for e in events])
        self.assertEqual(
            windows,
            [(e.stop, e.stop + limit) for e, limit in zip(events, limits, strict=True)],
        )
        waits = rng.choice(ACTIONS, size=(len(events), 5))
        scores = measure(ref, stops, np.asarray(limits), waits)
        for column in range(5):
            alt = recount(gaps, first, last, endpoints(windows, waits[:, column]))
            for metric, value in alt.items():
                self.assertEqual(scores[metric][column], value, metric)

    def test_full_meeting_without_candidates(self):
        words = [Word(20, 600000, "A", "x", 4), Word(1600000, 2300000, "B", "y", 5)]
        ref = timeline(words, [], Counter())
        stops = np.empty(0, dtype=np.int64)
        counts = gap_coverage(ref, stops, stops)
        self.assertEqual(counts["handover"]["not_reachable"], 1)
        group = Group()
        panel = {
            key: np.empty(
                (0, len(ACTIONS if key == "fixed" else WEIGHTS)), dtype=np.int16
            )
            for key in ARMS
        }
        group.add(SimpleNamespace(length=4000000), ref, stops, stops, panel)
        self.assertEqual(group.curve("small_cue")[0].tolist(), [0, 1600])

    def test_no_selection_in_readout_and_missing_delay_is_charged(self):
        words = [
            Word(0, 10 * CLOCK, "A", "a", 4),
            Word(40 * CLOCK, 50 * CLOCK, "B", "b", 6),
            Word(52 * CLOCK, 66 * CLOCK, "A", "c", 5),
        ]
        ref = timeline(words, [], Counter())
        panel = {
            k: np.array(ACTIONS, dtype=np.int16)[None]
            if k == "fixed"
            else np.full((1, len(WEIGHTS)), 7)
            for k in ARMS
        }
        groups = {i: Group() for i in range(5)}
        for group in groups.values():
            for _ in range(4):
                group.add(
                    SimpleNamespace(length=90 * CLOCK),
                    ref,
                    np.array([10]),
                    np.array([30]),
                    panel,
                )
        selected = {
            name: {"harm_per_hour": ["fixed", 3], "delay_ms": [name, 1]}
            for name in ARMS[1:]
        }
        with patch("reasoning_gap_score.dev_points", side_effect=AssertionError):
            report = summarize(groups, selected)
        self.assertEqual(report["coverage"]["handover"]["gaps"], 40)
        self.assertEqual(report["coverage"]["handover"]["no_trigger"], 20)
        self.assertAlmostEqual(report["macro"]["fixed"][0][1], (224 + 1600) / 2)
        self.assertEqual(report["pooled"]["fixed_608"]["handover_misses"], 20)
        self.assertFalse(report["criterion"]["all_pass"])
        json.dumps(report, allow_nan=False)
