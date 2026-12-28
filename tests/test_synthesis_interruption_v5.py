from dataclasses import replace
from datetime import timedelta
from itertools import combinations
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from inkling_duplex.interruption import CallSpan, ClipKey
from scripts.synthesis_first_audio_v5.align import (
    Phase, Token, assess_prefix, center, constraints, forced, greedy, measure, support, unique_matches,
)
from scripts.synthesis_first_audio_v5.clock import (
    ARMS, RATE, STEP, Estimate, calls_for, estimate, match_area, region, spelling, thresholds,
)
from scripts.synthesis_first_audio_v5.protocol import digest, gaps, replay_player
from scripts.synthesis_first_audio_v5.run import BEGIN, END, Guard, SETTINGS
from scripts.synthesis_first_audio_v5.score import RULE, SCOPE, count_cut, evaluate, evidence, interval, summary
from scripts.synthesis_fast.guard import Sample


KEY = ClipKey(1, 2, 3, 4)


def witnessed(text, start, end):
    return dict(text=text, start=start, end=end)


def fixture():
    text = "Wait. Open the gate."
    calls = calls_for(text, 48000, [(16000, 20320)])
    words = [
        witnessed("Wait", 600, 15000), witnessed("Open", 21000, 33000),
        witnessed("the", 34000, 37200), witnessed("gate", 38000, 46200),
    ]
    predictions, status = estimate(calls, words)
    return Estimate(text, 48000, KEY, calls, predictions, status)


def phase(a=3000, b=6000):
    words = [Token("wait", 1000, a), Token("wait", b, b + 2000)]
    return Phase(words, {0: 0, 1: 1}, words)


class ControlTests(TestCase):
    def test_all_strict_clocks_up_to_five_words_match_duration_total_credit_and_order(self):
        for n in range(1, 6):
            for edges in combinations(range(8, 19), n):
                control = match_area(7, edges)
                self.assertEqual(sum(control), sum(edges))
                self.assertEqual(control[-1], edges[-1])
                self.assertEqual(tuple(sorted(set(control))), control)
                self.assertGreater(control[0], 7)
                self.assertEqual(
                    sum(t <= p for p in range(7, 19) for t in edges),
                    sum(t <= p for p in range(7, 19) for t in control),
                )

    def test_duration_controls_remove_order_without_audio_or_reference_labels(self):
        call = CallSpan("red red blue", 0, 24000)
        words = [witnessed("red", 480, 1200), witnessed("red", 1500, 20160), witnessed("blue", 20500, 22080)]
        ends = thresholds(call, words)
        self.assertEqual(ends["call_floor"], (8000, 16000, 24000))
        self.assertEqual(ends["estimate"], (1200, 20160, 22080))
        self.assertEqual(ends["reversed"], (2400, 21360, 22080))
        self.assertEqual(ends["uniform"], (7680, 14880, 22080))
        self.assertEqual(sum(ends["area_matched"]), sum(ends["estimate"]))
        self.assertNotEqual(ends["area_matched"], ends["estimate"])

    def test_strict_original_occurrences_and_no_promotion_to_verified(self):
        trial = fixture()
        self.assertEqual(trial.status, "timed")
        self.assertIsNone(trial.timing.verified)
        self.assertEqual(trial.credits(14999)["estimate"], 0)
        self.assertEqual(trial.credits(15000)["estimate"], 1)
        self.assertEqual(trial.credits(33000)["estimate"], 2)
        for p in (16000, 16896, 20320):
            self.assertEqual(trial.credits(p), dict.fromkeys(ARMS, 1))
        restored = Estimate.restore(trial.serialize())
        self.assertEqual(restored, trial)
        self.assertGreater(trial.audit(), len(range(STEP, trial.samples, STEP)))

    def test_unknown_join_or_batch_never_receives_fabricated_word_times(self):
        text = "Move. Look."
        for runs in ([], [(4950, 9271)], [(500, 4820), (6000, 10320)]):
            self.assertFalse(calls_for(text, 16000, runs))
        signal = np.ones(16000, np.float32)
        signal[5000:9320] = 0
        self.assertEqual(gaps(signal), [(5000, 9320)])
        signal[9320] = 0
        self.assertFalse(calls_for(text, 16000, gaps(signal)))
        trial = Estimate(text, 16000, KEY, (), {}, "ambiguous_call_geometry")
        self.assertEqual(trial.credits(9600), dict.fromkeys(ARMS, 1))
        self.assertEqual(trial.bounds(9600), (0, 2))
        self.assertEqual(trial.shared_prefix(), (7680, False))

    def test_reject_compensating_count_errors_invalid_clocks_numbers_and_expansions(self):
        calls = (CallSpan("Say it", 0, 10000),)
        for entries in (
            [], [witnessed("Say", 0, 6000)],
            [witnessed("say", -1, 2000), witnessed("it", 3000, 5000)],
            [witnessed("it", 0, 2000), witnessed("say", 3000, 5000)],
            [witnessed("Say", 0, 4000), witnessed("it", 3000, 5000)],
            [witnessed("Say", 0, 2000), witnessed("it", 3000, 10001)],
        ):
            self.assertEqual(estimate(calls, entries)[0], {})
        self.assertEqual(spelling("“I'll,”"), "i'll")
        self.assertEqual(spelling("I’ll"), "i'll")
        for word in ("7:30", "half-hour", "ETA", "$30", "A.B.", "a/b", "—"):
            with self.assertRaises(ValueError):
                spelling(word)

    def test_prefix_cursor_selection_ignores_asr_and_breaks_ties_earlier(self):
        trial = fixture()
        with patch.object(Estimate, "credits", lambda self, p: {
            "v4": 0, "estimate": int(p // STEP in (5, 6, 7, 8, 11, 12, 13, 14))
        }):
            self.assertEqual(trial.shared_prefix(), (STEP * 6, True))
        self.assertEqual([region(p, 48000) for p in (15999, 16000, 31999, 32000)],
                         ["early", "middle", "middle", "late"])


class AcousticTests(TestCase):
    def test_repeats_require_unique_ordered_occurrences_on_every_shortest_path(self):
        original = ["go", "go", "now"]
        self.assertEqual(unique_matches(original, original), {0: 0, 1: 1, 2: 2})
        self.assertEqual(unique_matches(original, ["go", "now"]), {2: 1})
        self.assertEqual(unique_matches(original, ["go", "go", "go", "now"]), {2: 3})
        self.assertEqual(unique_matches(original, ["you", "go", "now"]), {1: 1, 2: 2})
        self.assertEqual(unique_matches(original, []), {})

    def test_ctc_repeats_and_fixed_16k_receptive_field_centers(self):
        labels = [0, 1, 1, 0, 1, 2, 3, 0]
        symbols = {1: "A", 2: "|", 3: "B"}
        reference = [Token("aa", 780, 2220), Token("b", 3180, 3180)]
        self.assertEqual(greedy(labels, symbols, 0), reference)
        self.assertEqual(center(0, 160), 60)
        self.assertEqual(center(1, 160), 540)
        scores = np.eye(4, dtype=np.float32)[labels]
        vocab = {v: k for k, v in symbols.items()}
        self.assertEqual(forced(scores, ["aa", "b"], vocab, 0), reference)
        self.assertIsNone(forced(scores[:4], ["aa", "b"], vocab, 0))

    def test_full_ctc_envelopes_require_ordered_greedy_neighbors_and_both_offsets(self):
        call = CallSpan("wait wait", 0, RATE)
        good = support([phase(), phase(3960, 6300)], 0, call)
        self.assertEqual((good["reason"], good["earliest"], good["latest"]), ("supported", 3000, 6300))
        failures = [phase(3961, 6300), phase(6200, 6000), Phase([], {}, None), Phase([], {}, [])]
        for other in failures:
            self.assertNotEqual(support([phase(), other], 0, call)["reason"], "supported")

    def test_acoustic_interval_leaves_partial_word_unresolved_and_flags_both_directions(self):
        trial = Estimate("wait wait", RATE, KEY, (CallSpan("wait wait", 0, RATE),), {}, "no_clock")
        boundaries = constraints(trial, [phase(), phase()])
        self.assertEqual(boundaries[1]["reason"], "call_final")
        for p, expected in ((1079, (0, 0)), (1080, (0, 2)), (7919, (0, 2)), (7920, (1, 2))):
            self.assertEqual(interval(boundaries, p, 0, 2, 1920), expected)
        early = count_cut((0, 2), (0, 0), dict.fromkeys(ARMS, 1))
        late = count_cut((0, 2), (1, 2), dict.fromkeys(ARMS, 0))
        self.assertEqual((early["estimate_early"], late["estimate_late"]), (1, 1))
        self.assertIsNone(summary(count_cut((0, 2), (0, 2), dict.fromkeys(ARMS, 0)))["arms"]["v4"]["rate"])

    def test_prefix_is_cut_in_delivered_pcm_before_resampling(self):
        trial = fixture()
        row = trial.serialize() | dict(id="sample", pair="synthetic")
        observed = []

        class Reader:
            def observe(self, samples, expected=None):
                if expected is None:
                    observed.append(samples.copy())
                    return [["wait"], ["wait"]]
                return [Phase([], {}, None), Phase([], {}, None)]

        for future in (-1, 1):
            samples = np.ones(trial.samples, np.float32)
            samples[row["prefix"]:] = future
            with patch("scripts.synthesis_first_audio_v5.align.wave", return_value=samples):
                proof = replay_player(samples, trial, row["prefix"])
                result = measure(row | proof | dict(pcm_sha256=digest(samples.tobytes())), Reader())
                self.assertEqual(result["prefix"]["stable_words"], 1)
        self.assertEqual(len(observed[0]), row["prefix"])
        self.assertTrue(np.array_equal(*observed))

    def test_recognition_uncertainty_is_not_a_verified_end(self):
        expected = ["wait", "wait", "now"]
        self.assertIsNone(assess_prefix(expected, [["wait"], ["wait", "wait"]])["stable_words"])
        self.assertIsNone(assess_prefix(expected, [["way"], ["way"]])["stable_words"])
        self.assertEqual(assess_prefix(expected, [["wait"], ["wait"]])["stable_words"], 1)


class ReadoutTests(TestCase):
    def panel(self, observed):
        trial = Estimate("wait wait", RATE, KEY, (CallSpan("wait wait", 0, RATE),), {}, "missing_word_mapping")
        for voice in SCOPE["voices"]:
            identity = dict(id=voice, pair=voice, pcm_sha256="synthetic")
            row = trial.serialize() | identity | dict(sentence="example", voice=voice, speed=1.0,
                                                       suite="repeated", touching=[])
            phases = [phase(), phase()] if observed else [Phase([], {}, None), Phase([], {}, None)]
            obs = identity | dict(prefix_samples=row["prefix"], cells=constraints(trial, phases),
                                  prefix=assess_prefix(["wait", "wait"], [["wait"], []]))
            yield row, obs

    def test_unsupported_cells_are_retained_as_unknown_not_perfect_scores(self):
        with patch.dict(SCOPE, sentences=1), patch.dict(RULE["bootstrap"], repetitions=10):
            report, cells, cases = evaluate(list(self.panel(False)), 80)
        self.assertEqual(len(cases), 2)
        self.assertEqual(report["totals"]["fallback"], 2)
        self.assertEqual(report["totals"]["informative"], 0)
        self.assertEqual(report["totals"]["unresolved"], 62)
        self.assertEqual(report["contrasts"]["v4"]["interval95"], [None, None])
        self.assertIsNone(report["totals"]["arms"]["estimate"]["rate"])
        self.assertFalse(evidence(report, cells)["supported_cells"])

    def test_voice_and_time_totals_partition_a_single_callback_clock(self):
        with patch.dict(SCOPE, sentences=1), patch.dict(RULE["bootstrap"], repetitions=10):
            report, cells, _ = evaluate(list(self.panel(True)), 80)
        self.assertEqual(report["contrasts"]["v4"]["n_sentences"], 1)
        self.assertEqual(report["contrasts"]["v4"]["interval95"], [0, 0])
        self.assertEqual(report["prefixes"]["all"]["unresolved"], 2)
        parts = [c for k, c in cells.items() if k.startswith("voice_region/")]
        self.assertEqual(len(parts), 6)
        for k in ("callbacks", "informative", "supported_in_time", "word_slots", "supported", "unresolved"):
            self.assertEqual(sum(c[k] for c in parts), report["totals"][k])
        self.assertEqual(report["totals"]["supported"], 2)
        self.assertEqual(report["totals"]["callbacks"], 62)


class GuardTests(TestCase):
    def test_reject_launch_before_or_after_the_window(self):
        for now in (BEGIN - timedelta(microseconds=1), END):
            with patch("scripts.synthesis_first_audio_v5.run.utc", return_value=now), self.assertRaises(SystemExit):
                Guard()

    def test_headroom_pressure_swapout_and_growth_since_minimum_are_fail_closed(self):
        baseline = Sample(10.0, 1024, 500, 2000, 1)
        low = replace(baseline, swap_used_mib=498)
        for risk in (
            replace(low, available_gib=8.99), replace(low, pressure=2),
            replace(low, swapouts=2001), replace(low, swap_used_mib=499),
        ):
            with patch("scripts.synthesis_first_audio_v5.run.utc", return_value=BEGIN), \
                    patch("scripts.synthesis_first_audio_v5.run.Darwin") as device:
                device.return_value.sample.side_effect = [baseline, low, risk]
                guard = Guard()
                guard.check()
                with self.assertRaises(SystemExit):
                    guard.check()

    def test_guard_stops_on_elapsed_time_even_when_utc_window_has_room(self):
        with patch("scripts.synthesis_first_audio_v5.run.utc", return_value=BEGIN), \
                patch("scripts.synthesis_first_audio_v5.run.Darwin") as device, \
                patch("scripts.synthesis_first_audio_v5.run.monotonic", side_effect=[0, SETTINGS["seconds"]]):
            device.return_value.sample.return_value = Sample(10.0, 1024, 500, 2000, 1)
            guard = Guard()
            with self.assertRaisesRegex(SystemExit, "Deadline"):
                guard.check()
