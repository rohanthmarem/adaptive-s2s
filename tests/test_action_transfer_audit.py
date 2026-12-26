import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import action_transfer_audit as audit
import action_transfer_guard as guard


class AuditTest(unittest.TestCase):
    def test_lexical_contrasts_require_matching_track_actor_clip_and_duration(self):
        x = {"word": 12, "clip": "a", "track": 1, "actor": 4, "duration": 230}
        cases = [
            x,
            x | {"duration": 240},
            x | {"clip": "b"},
            x | {"track": 0},
            x | {"actor": 1},
            x | {"word": 0},
            x | {"word": 0},
            x | {"duration": 220},
        ]
        safe = np.array([1, 0, 0, 0, 0, 1, 0, 0], bool)
        self.assertEqual(audit.pair_indices(cases, safe).tolist(), [[0, 7]])
        self.assertEqual(audit.pair_indices(cases, safe, duration=False).tolist(), [[0, 1]])
        result = audit.pairs_summary(cases, safe, {"tie": np.ones(8), "good": safe.astype(float)}, True, True)
        self.assertEqual(result["ranking"], {"good": 1.0, "tie": 0.5})

    def test_same_channel_other_talker_and_cross_track_overlap(self):
        data = {
            "samples": 48000 * 3,
            "channels": 3,
            "spans": [
                [800, 1024, 0, 0, "complete", 2],
                [1456, 1824, 0, 1, "incomplete", 1],
                [1240, 1440, 1, 2, "backchannel", 3],
                [1300, 1580, 2, 3, "unlabeled", 0],
            ],
        }
        rows, summary = audit.feature_cases(data, [[0, 1248]], 0)
        self.assertTrue(rows[0]["safe"])
        self.assertTrue(rows[0]["other_ongoing"])
        self.assertTrue(rows[0]["other_return"])
        self.assertEqual(summary["tracks"], {0: 1, 1: 1, 2: 1})
        self.assertEqual(summary["observed_same_anchor"], {"complete": 1})
        self.assertTrue(audit.masks(rows)["multiple_annotated_speakers"][0])
        with self.assertRaises(ValueError):
            audit.feature_cases(data, [[0, 1248], [0, 1280]], 0)

    def test_guard_pages_stability_and_headroom(self):
        for available, pages, growth, free, level, ok in [
            (6.3, 2.7, 0, 1100, 2, True),
            (6.8, 3.5, 0, 1100, 1, True),
            (6.7, 2.69, 0, 1111, 1, False),
            (6.8, 2.49, 0, 1111, 1, False),
            (7.0, 4.0, 1, 1300, 1, False),
            (7.0, 4.0, 0, 1099, 1, False),
            (7.0, 4.0, 0, 1111, 4, False),
        ]:
            with (
                patch.object(guard, "snapshot", side_effect=[(4, 7), (pages, 7 + growth)]),
                patch.object(guard, "sleep"),
                patch.object(guard.limits, "preflight", return_value=(200.0, available)) as launch,
                patch.object(guard.limits, "swap", return_value=(200.0, free)),
                patch.object(guard, "pressure", return_value=level),
                patch("builtins.print"),
            ):
                if ok:
                    self.assertEqual(guard.stable_preflight()[1], available)
                else:
                    with self.assertRaises(SystemExit):
                        guard.stable_preflight()
                launch.assert_called_once_with(6.3)
