from __future__ import annotations

import math
import sys
import unittest
from array import array
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from decode_opening_clock import Block, Trial, time_blocks
from decode_release_cases import CASES, splits
from decode_word_audio import FLOOR, HEAD, MARGIN, TAIL, Quiet, quiet_regions
from decode_word_clock import (
    MS,
    Plan,
    after_opening,
    compare,
    dispatch,
    forecast,
    guess,
    player,
)
from decode_word_study import PRIMARY, TRIM, intervals
from synthesis_schedule import anchor, schedule

PIECES = ("Got", " it", ",", " Friday", " for", " the", " architecture", " review", ".")


def fixture(pieces=PIECES, first=0.32, step=0.048, service=0.19, duration=0.75):
    text = "".join(pieces)
    row = {
        "pieces": pieces,
        "text": text,
        "first_token_s": first,
        "token_times": [first + i * step for i in range(len(pieces))],
        "total_s": first + len(pieces) * step,
    }
    plan = schedule(row)
    confirmations = []
    renders = []
    blocks = []
    previous = 0
    for i, phrase in enumerate(plan):
        stamp = max(previous, phrase["preview_s"])
        previous = stamp + service
        confirms = phrase["confirmed_s"]
        confirmations.append((confirms, phrase["text"]))
        renders.append({"text": phrase["text"], "start_s": stamp, "finish_s": previous, "hit": False})
        blocks.append(Block(max(previous, confirms), int((1.3 if i else duration) * 24000)))
    observed = {"confirmations": confirmations, "schedule": plan, "renders": renders, "blocks": blocks}
    index = int(anchor(text) >= len(plan[0]["text"].split()))
    starts, _, _ = time_blocks(blocks)
    metrics = {"content_word_ms": starts[index] / MS + 80, "onset_ms": starts[0] / MS + 30}
    return Trial("k", "g", "s", None, row, observed, metrics, index, tuple(blocks))


class ForecastTests(unittest.TestCase):
    def test_equal_prefix_then_exact_or_miss(self):
        events = [("Got", 0.35), (" it", 0.39)]
        (hit,) = forecast(events + [(",", 0.43)], 0.48)
        (miss,) = forecast(events + [(".", 0.43)], 0.48)
        self.assertEqual(hit, replace(miss, exact=True))
        self.assertTrue(hit.exact)
        self.assertFalse(miss.exact)

    def test_short_malformed_private_or_ambiguous(self):
        for chars in (
            "",
            "Oh, that's $3.14",
            "Oh, that's Dr",
            "Oh, that's X",
            "Got it:",
            "<x>",
            "**Got",
            "Oh, that's not",
        ):
            self.assertIsNone(guess(chars))
        for suffix in ("<", ">", "\x00", "<|content_thinking|>"):
            (event,) = forecast([("Got", 0.3), (suffix, 0.35), (" it,", 0.4)], 0.45)
            self.assertFalse(event.exact)

    def test_stall_loses_private_work_and_no_implicit_eos(self):
        (original,) = forecast([("Got", 0.35), (" it,", 0.80)], 0.89)
        self.assertFalse(original.exact)
        self.assertAlmostEqual(original.stop, 0.59)
        (stopped,) = forecast([("Got", 0.35)], 0.37)
        self.assertFalse(stopped.exact)
        self.assertEqual(stopped.stop, 0.37)

    def test_incomplete_forecasts_do_not_span_boundaries(self):
        row = fixture()
        following = list(after_opening(row.events))
        self.assertEqual("".join(w for w, _ in following), "Friday for the architecture review.")
        self.assertFalse(list(after_opening([("The answer. More", 0.2)])))

    def test_drafts_never_rewrite_any_of_the_276_original_streams(self):
        streams = 0
        for items in CASES.values():
            for spec in items:
                text = spec.replace("¦", " ")
                for chunks in splits(text):
                    row = fixture(chunks, step=0.012)
                    old = [(p["text"], p["confirmed_s"]) for p in row.observed["schedule"]]
                    route = dispatch(row, PRIMARY)
                    self.assertEqual(old, [(p["text"], p["confirmed_s"]) for p in row.observed["schedule"]])
                    for b, prior, (_, confirmed) in zip(route.blocks, row.blocks, old, strict=True):
                        self.assertEqual(b.samples, prior.samples)
                        self.assertGreaterEqual(b.time, confirmed)
                    streams += 1
        self.assertEqual(streams, 276)

    def test_nonfinite_and_reversed_clock(self):
        for at in (math.nan, math.inf, -1, 0.1):
            with self.assertRaises(ValueError):
                forecast([("Got", 0.3), (" it", at)], 0.7)

    def test_slow_and_stalled_gates(self):
        self.assertFalse(forecast([("Got", 1), (" it,", 1.14)], 1.3))
        (cancelled,) = forecast([("Got", 0.25), (" it", 0.39), (",", 0.52)], 0.8)
        self.assertFalse(cancelled.exact)


class SchedulerTests(unittest.TestCase):
    def test_reference_roundtrip_for_all_callback_phases(self):
        trial = fixture()
        for phase in range(32):
            p = Plan()
            result = compare(trial, dispatch(trial, p), p, Quiet(), phase)
            for field in ("onset", "word", "phrase", "final"):
                self.assertEqual(result[field], 0)
            self.assertEqual(result["gap"], result["old_gap"])

    def test_forecast_advance_is_bounded_and_confirmed(self):
        trial = fixture()
        route = dispatch(trial, PRIMARY)
        self.assertTrue(route.accepted)
        self.assertEqual(route.blocks[1:], trial.blocks[1:])
        for phase in range(32):
            result = compare(trial, route, PRIMARY, Quiet(), phase)
            self.assertLessEqual(result["onset"], 32)
            self.assertGreater(result["word"], 0)
            self.assertGreaterEqual(route.blocks[0].time, trial.observed["confirmations"][0][0])

    def test_content_waits_for_second_block_even_when_opener_advanced(self):
        trial = fixture(duration=0.11)
        result = compare(trial, dispatch(trial, PRIMARY), PRIMARY, Quiet())
        self.assertGreater(result["onset"], 0)
        self.assertEqual(result["word"], 0)

    def test_wrong_prediction_cannot_move_any_later_block_earlier(self):
        trial = fixture(("Got", " it", ".", " Rest", " now", "."))
        route = dispatch(trial, replace(PRIMARY, drain_ms=51))
        self.assertEqual(route.attempts, 1)
        self.assertFalse(route.accepted)
        self.assertAlmostEqual(route.debit_ms, 51)
        for new, old in zip(route.blocks, trial.blocks, strict=True):
            self.assertAlmostEqual(new.time - old.time, 0.051)

    def test_cache_cannot_be_double_counted(self):
        trial = fixture()
        trial.observed["renders"][0]["hit"] = True
        self.assertEqual(dispatch(trial, PRIMARY).blocks, trial.blocks)

    def test_canceled_preview_is_not_a_hit(self):
        trial = fixture()
        trial.observed["renders"][0]["text"] = "Got it."
        self.assertFalse(dispatch(trial, PRIMARY).accepted)

    def test_slow_second_render_can_only_be_advanced_after_the_first(self):
        trial = fixture(first=1.1, step=0.17, service=0.30)
        route = dispatch(trial, PRIMARY)
        self.assertTrue(route.accepted)
        self.assertEqual(route.target, 1)
        self.assertEqual(route.blocks[0], trial.blocks[0])
        self.assertGreaterEqual(route.blocks[1].time, trial.observed["confirmations"][1][0])
        result = compare(trial, route, PRIMARY, Quiet())
        self.assertEqual(result["onset"], 0)
        self.assertGreater(result["word"], 0)
        self.assertLess(result["gap"], result["old_gap"])

    def test_slow_wrong_continuation_delays_only_the_body(self):
        trial = fixture(first=1.1, step=0.17, service=0.3)
        route = dispatch(trial, replace(PRIMARY, force_miss=True))
        self.assertEqual(route.blocks[0], trial.blocks[0])
        self.assertGreater(route.blocks[1].time, trial.blocks[1].time)
        self.assertFalse(route.accepted)

    def test_reject_audio_before_confirmation_or_with_missing_samples(self):
        trial = fixture()
        route = dispatch(trial, PRIMARY)
        for b in (replace(route.blocks[0], time=0), replace(route.blocks[0], samples=17)):
            with self.assertRaises(ValueError):
                player(trial, replace(route, blocks=(b, *route.blocks[1:])), PRIMARY, Quiet())

    def test_invalid_cost_or_step(self):
        for p in (Plan(launch_ms=-1), Plan(drain_ms=-1), Plan(tick_ms=1), Plan(hold_ms=-1)):
            with self.assertRaises(ValueError):
                dispatch(fixture(), p)


class PlaybackTests(unittest.TestCase):
    def test_trim_cannot_modify_voiced_samples_or_remove_entire_pause(self):
        start = array("f", [0.0]) * (HEAD + MARGIN)
        voiced = array("f", [0.05]) * 14000
        end = array("f", [0.0]) * (TAIL + FLOOR)
        first = start + voiced + end
        q = quiet_regions(first, voiced, "Got it,")
        self.assertEqual((q.head, q.tail), (HEAD, TAIL))
        self.assertGreaterEqual(q.pause_samples - q.tail, FLOOR)
        cut = len(first) - MARGIN
        retained = first[q.head : cut - q.tail] + first[cut:]
        self.assertEqual(retained[MARGIN : MARGIN + len(voiced)].tobytes(), voiced.tobytes())
        self.assertEqual(q.jump, 0)
        self.assertEqual(q.removed_peak, 0)
        self.assertFalse(quiet_regions(first, voiced, "A longer claim.").tail)

    def test_silence_weak_padding_and_seams_decline(self):
        silence = array("f", [0.0]) * 24000
        a = array("f", [0.0002]) * 4000 + array("f", [0.05]) * 20000
        b = array("f", [0.0009]) * 80 + array("f", [0.05]) * 12000
        for pcm in (silence, a, b):
            self.assertEqual(quiet_regions(pcm, None, "Got it,").head, 0)

    def test_no_tail_skip_until_entire_turn_and_callback_confirmed(self):
        q = Quiet(tail=65 * MS)
        row = fixture()
        self.assertEqual(player(row, dispatch(row, TRIM), TRIM, q).tail, q.tail)
        row.tokens["total_s"] += 2
        self.assertEqual(player(row, dispatch(row, TRIM), TRIM, q).tail, 0)

    def test_unobserved_anchor_is_never_imputed(self):
        row = fixture()
        for clock in (None, 0, 1e5):
            row.metrics["content_word_ms"] = clock
            values = compare(row, dispatch(row, PRIMARY), PRIMARY, Quiet())
            self.assertIsNone(values["word"])
            self.assertIsNotNone(values["phrase"])

    def test_group_paired_bootstrap_keeps_intervention_direction(self):
        records = [("a", 500, 32), ("a", 800, 32), ("b", 400, 32)]
        self.assertEqual(intervals(records), {"groups": 2, "mean_ci95": [32, 32], "p95_ci95": [32, 32]})


if __name__ == "__main__":
    unittest.main()
