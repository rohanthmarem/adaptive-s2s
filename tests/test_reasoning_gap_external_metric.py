import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_external_metric import (
    ARMS,
    Reference,
    Span,
    auc,
    observe,
    paired,
    summarize,
)
from reasoning_gap_external_score import (
    Trace,
    discrimination,
    duplicate_audit,
    livekit_reference,
    locked_predictions,
    panel,
    wait_mix,
)


def example():
    return Reference(
        "livekit",
        "general",
        2_000_000,
        (Span(100_000, 800_000),),
        Span(1_000_000, 2_000_000),
    )


class EndpointMetrics(unittest.TestCase):
    def test_interval_ledger_against_independent_event_counts(self):
        rng = random.Random(31108)
        duration = 109 * 32000
        for i in range(4500):
            cuts = sorted(rng.sample(range(1, 105), 7))
            end = Span(cuts[6] * 32000, duration) if i % 3 else None
            holds = tuple(Span(cuts[j] * 32000, cuts[j + 1] * 32000) for j in (0, 2, 4))
            ref = Reference("livekit", "test", duration, holds, end)
            alarms = sorted(j * 32000 for j in rng.sample(range(1, 181), i % 18))
            padded = i % 2 == 0
            observed = observe(ref, alarms, [], padded)
            premature = [j for j in alarms if (j < end.start if end else j <= duration)]
            correct = [
                j
                for j in alarms
                if end and end.start <= j <= duration + 4096000 * padded
            ]
            failed = [s for s in holds if any(s.start <= t < s.stop for t in premature)]
            outside = [
                t for t in premature if not any(s.start <= t < s.stop for s in holds)
            ]
            self.assertEqual(observed.false, len(failed))
            self.assertEqual(observed.outside, len(outside))
            self.assertEqual(observed.before, bool(premature))
            self.assertEqual(
                observed.delay, correct[0] - end.start if correct else None
            )

    def test_excludes_resume_but_includes_final_sample(self):
        ref = example()
        out = observe(ref, [100_000, 700_000, 800_000, 999_999, 2_000_000], [], False)
        self.assertEqual(
            (out.false, out.outside, out.delay, out.extra_end), (1, 2, 1_000_000, 0)
        )
        self.assertTrue(out.absent)
        self.assertFalse(out.clean)
        end = observe(ref, [1_000_000, 1_120_000], [1_000_000], False)
        self.assertEqual(
            (end.delay, end.extra_end, end.before, end.absent), (0, 1, False, False)
        )
        self.assertTrue(end.clean)

    def test_truncation_does_not_become_an_opportunity_to_respond(self):
        ref = Reference(
            "livekit", "short_turns", 1_000_000, (Span(500_000, 1_000_000),), None
        )
        item = observe(ref, [1_000_001], [], True)
        self.assertTrue(item.clean)
        self.assertFalse(item.end)
        self.assertIsNone(item.delay)
        self.assertEqual(summarize([item])["missed_ends"], 0)
        self.assertEqual(observe(ref, [1_000_000], [], True).false, 1)

    def test_late_and_unobserved_pay_capped_time(self):
        ref = example()
        trip = [
            observe(ref, [1_200_000], [], False),
            observe(ref, [3_000_000], [], True),
            observe(ref, [], [], False),
        ]
        summary = summarize(trip)
        self.assertEqual(summary["missed_ends"], 1)
        self.assertEqual(summary["mean_capped_ms"], 3400 / 3)
        self.assertEqual(summary["time_to_first_end_release_ms"]["mean"], 1100)
        self.assertEqual(summary["clean_by_1600"], 1)
        self.assertEqual(summary["end_hits_by_ms"]["600"], 1)
        self.assertEqual(paired(trip, trip)["capped_ms"]["ci95_rows"], [0, 0])

    def test_postroll_is_a_distinct_clock(self):
        ref = Reference(
            "fdb",
            "synthetic",
            1_020_000,
            (Span(100_000, 600_000),),
            Span(1_000_000, 1_020_000),
        )
        original = observe(ref, [1_608_000], [1_224_000], False)
        padded = observe(ref, [1_608_000], [1_224_000], True)
        self.assertIsNone(original.delay)
        self.assertEqual(padded.delay, 608_000)
        self.assertEqual(padded.actual, 0)
        self.assertFalse(padded.absent)

    def test_pre_end_early_window_is_sensitivity_only(self):
        ref = example()
        strict = observe(ref, [872_000], [], False)
        relaxed = observe(ref, [872_000], [], False, early=128000)
        self.assertTrue(strict.before)
        self.assertIsNone(strict.delay)
        self.assertTrue(relaxed.clean)
        self.assertEqual(relaxed.delay, 0)

    def test_auc_ties_and_one_sided_support(self):
        self.assertEqual(auc([0, 1], [0, 1]), 0.5)
        self.assertEqual(auc([1, 2], [0, 1]), 0.875)
        self.assertIsNone(auc([2], []))

    def test_empirical_wait_mix_cannot_choose_the_best_delay_from_labels(self):
        ref = example()
        fast = summarize([observe(ref, [500_000, 1_200_000], [], False)])
        slow = summarize([observe(ref, [1_800_000], [], False)])
        actual = summarize([observe(ref, [1_200_000], [], False)])
        mix = wait_mix(
            {"fixed_224": fast, "fixed_608": slow, "gamma_18": actual},
            "gamma_18",
            {224: 1, 608: 3},
        )
        self.assertEqual(mix["timing_only"]["mean_capped_ms"], 650)
        self.assertEqual(
            mix["observed_minus_timing_only"]["failed_hold_fraction"], -0.25
        )
        self.assertEqual(mix["observed_minus_timing_only"]["mean_capped_ms"], -450)

    def test_coverage_is_counted_before_conditioning_on_a_decision(self):
        trace = Trace(
            {a: (1_400_000,) for a in ARMS},
            {a: [19, 7] for a in ARMS if a != "smart"},
            (400_000, 1_100_000),
            (400_000,),
            [0.8, 0.8],
        )
        items = [(example(), trace)]
        checks = discrimination(items, 200_000)
        self.assertEqual(checks["hold"]["eligible"], 1)
        self.assertEqual(checks["hold"]["shared_checked"], 0)
        self.assertEqual(checks["end"]["shared_checked"], 1)
        self.assertEqual(checks["end"]["smart_checked"], 0)
        self.assertEqual(checks["conditional_auc"], {})
        report = panel(items, True)
        both = report["coverage_and_ranking"]["at_500ms"]
        self.assertEqual(both["conditional_auc"]["gamma_18"], 1.0)
        self.assertEqual(both["conditional_auc"]["smart_probability"], 0.5)
        self.assertEqual(report["policies"]["gamma_19"]["clean_by_1600"], 1)
        self.assertEqual(report["hold_lengths"]["608_991"]["n"], 1)
        self.assertEqual(report["policies"]["smart"]["no_end_check"], 1)

    def test_nonmonotonic_or_overlapping_spans_are_rejected(self):
        with self.assertRaises(ValueError):
            Reference(
                "livekit",
                "general",
                2_000_000,
                (Span(0, 1_001_000),),
                Span(1_000_000, 2_000_000),
            )
        with self.assertRaises(ValueError):
            Span(400, 400)

    def test_duplicate_waveforms_keep_both_labels(self):
        clip = SimpleNamespace(us=2_000_000, key="demo")
        row = {
            "language": "en",
            "duration": 2.000001,
            "cohort": "short_turns",
            "silence_spans": [{"label": "hold", "start": 1.2, "end": 2.000001}],
        }
        ref = livekit_reference(clip, row)
        self.assertEqual(ref.holds[-1].stop, 2_000_000)
        report = duplicate_audit({"same": [(ref, None), (example(), None)]})
        self.assertEqual(report["different_spans"], 1)
        self.assertEqual(report["end_vs_truncated_conflict"], 1)

    def test_uncommitted_lock_blocks_reference_access(self):
        with (
            patch(
                "reasoning_gap_external_score.committed",
                side_effect=ValueError("uncommitted"),
            ),
            self.assertRaisesRegex(ValueError, "uncommitted"),
        ):
            locked_predictions([])
