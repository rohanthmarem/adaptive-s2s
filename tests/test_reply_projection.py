import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "src")]

from inkling_duplex.reply_projection import Counts, Lookup, screen
from scripts import v6_reply_projection as trial


EOS = 248046
PAD = 248044
BAND = [248070] + [248076] * 8 + [248071]
PROMPT = [71, EOS, *BAND, 1, 2, 3]


def lookup(prompt, answer):
    table = Lookup(prompt)
    for token in answer:
        table.observe(token)
    return table.propose()


def scan(prompt, answer):
    for n in (3, 2):
        suffix = answer[-n:]
        if len(suffix) < n or max(suffix) >= PAD:
            continue
        for source in (answer, prompt):
            for j in range(len(source) - 1, n - 1, -1):
                if source[j] < PAD and source[j - n : j] == suffix:
                    return source[j]
    return None


class CausalLookup(unittest.TestCase):
    def test_longest_then_latest_including_id_zero(self):
        self.assertEqual(lookup([1, 2, 3, 4, 2, 3, 5], [1, 2, 3]), 4)
        self.assertEqual(lookup([1, 2, 3, 1, 2, 0], [1, 2]), 0)
        self.assertEqual(lookup([1, 2, 3], [1, 2, 7, 1, 2]), 7)

    def test_control_and_slot_boundaries(self):
        for marker in (EOS, PAD, 248045, 248070, 248076, 248071, 248319):
            self.assertIsNone(lookup([1, marker, 2, 3], [1, 2]))
            self.assertIsNone(lookup([1, 2, marker], [1, 2]))
            self.assertIsNone(lookup([1, 2, 3], [1, marker, 2]))
        self.assertIsNone(lookup([1, *BAND, 2, 3], [1, 2]))

    def test_prompt_and_answer_never_form_a_single_ngram(self):
        self.assertIsNone(lookup([1, 2, 3, 1], [2]))
        self.assertIsNone(lookup([1, 2], [4, 1, 2]))
        self.assertIsNone(lookup([1, 2, 3, 1, 2], []))

    def test_visible_suffix_against_reverse_search(self):
        prompt = [1, 0, 0, *BAND, 1, 1, 0, 1]
        for size in range(6):
            for ids in product((0, 1, 248045), repeat=size):
                seen = list(ids)
                self.assertEqual(lookup(prompt, seen), scan(prompt, seen), seen)


class DraftAccounting(unittest.TestCase):
    def test_prefill_has_no_draft_and_can_stop(self):
        for stop in (PAD, EOS):
            counts = screen(PROMPT, [stop], limited=False)
            self.assertEqual(counts, (0, 0, 0, 0, 0))
            self.assertIsNone(counts.saved_fraction(1))
            self.assertIsNone(counts.report()["break_even_ratio"])

    def test_match_consumes_both_tokens_without_overlapping_credit(self):
        prompt = [*PROMPT, 4, 5, 6, 7]
        counts = screen(prompt, [1, 2, 3, 4, 5, 6, 7, EOS], limited=False)
        self.assertEqual(counts, (7, 3, 3, 0, 1))
        self.assertEqual(counts.report()["single_calls"], 1)

    def test_imminent_eos_is_not_known_before_verification(self):
        for stop in (PAD, EOS):
            counts = screen(PROMPT, [1, 2, stop], limited=False)
            self.assertEqual(counts, (2, 1, 0, 1, 0))
            self.assertEqual(counts.saved_fraction(1.5), -0.25)
            self.assertEqual(counts.report()["extra_head_rows"], 1)

    def test_rejection_advances_only_the_true_row(self):
        counts = screen([*PROMPT, 2, 6, 5], [1, 2, 6, 5, EOS], limited=False)
        self.assertEqual(counts, (4, 2, 1, 0, 1))
        self.assertEqual(counts.report()["break_even_ratio"], 1.5)
        self.assertEqual(counts.saved_fraction(1.25), 0.125)
        self.assertEqual(counts.saved_fraction(1.5), 0)

    def test_only_seen_answer_can_supply_a_follower(self):
        counts = screen(BAND, [1, 2, 1, 2, 1, EOS], limited=False)
        self.assertEqual(counts, (5, 1, 1, 0, 1))

    def test_cap_leaves_room_for_exactly_one_more_row(self):
        for token in (3, EOS):
            ids = [*range(100, 137), 1, 2, token]
            self.assertEqual(screen(PROMPT, ids, limited=token == 3), (39, 0, 0, 0, 0))

    def test_bonus_can_reach_the_cap(self):
        ids = [*range(100, 136), 1, 2, 3, 4]
        self.assertEqual(screen(PROMPT, ids, limited=True), (39, 1, 1, 0, 0))

    def test_partial_or_padded_audio_rejected(self):
        for prompt in (
            [], [1, 2], [*BAND, PAD], BAND[:-1], [*BAND, *BAND], [*BAND, 248076],
            [*BAND[:3], 1, *BAND[3:]], [*BAND, -1], [*BAND, True], [*BAND, 248320],
        ):
            with self.assertRaises(ValueError):
                screen(prompt, [EOS], limited=False)

    def test_invalid_generation_is_not_dropped(self):
        for ids, limited in (
            ([], False), ([False, EOS], False), ([1.0, EOS], False), ([248320, EOS], False),
            ([-1, EOS], False), ([EOS, 1, PAD], False), ([1, PAD, EOS], False),
            ([1], True), ([1], False), ([EOS], 0), ([EOS], True), ([2] * 40, False),
            ([1] * 40 + [EOS], False),
        ):
            with self.assertRaises(ValueError):
                screen(PROMPT, ids, limited=limited)


def panel():
    rows = [
        {
            "audio_sha256": hashlib.sha256(bytes([i])).hexdigest(),
            "slots_sha256": "a" * 64,
            "prompt_ids": PROMPT.copy(),
            "tokens": [1, 2, 3, EOS],
            "limited": False,
        }
        for i in range(16)
    ]
    return {
        "schema": "d22.lookup.v1",
        "split": "public_development",
        "model": "Qwen/Qwen3.5-0.8B",
        "method": "mlx_float16_greedy",
        "max_new_tokens": 40,
        "stops": [EOS, PAD],
        "source_sha256": "b" * 64,
        "rows": rows,
    }


def roster(rows):
    hashes = b"".join(bytes.fromhex(r["audio_sha256"]) for r in rows)
    return hashlib.sha256(hashes).hexdigest()


def evaluate(value, order=None):
    raw = value if isinstance(value, bytes) else json.dumps(value).encode()
    return trial.evaluate(raw, hashlib.sha256(raw).hexdigest(), order or roster(panel()["rows"]))


class ScreeningPanel(unittest.TestCase):
    def test_equal_requests_count_once_per_physical_recording(self):
        result = evaluate(panel())
        self.assertEqual(result["recordings"], 16)
        self.assertEqual(result["turns_with_bonus"], 16)
        self.assertEqual(result["total"], Counts(48, 16, 16, 0, 16).report())
        self.assertEqual(result["total"]["saved_fraction"]["1.25"], 0.25)
        self.assertEqual(len(result["per_recording"]), 16)

    def test_pooled_threshold_and_empty_denominator(self):
        doc = panel()
        for row in doc["rows"]:
            row["tokens"] = [EOS]
        self.assertFalse(evaluate(doc)["meets_optimistic_floor"])
        doc["rows"][0]["tokens"] = [1, 2, 3, EOS]
        doc["rows"][1]["tokens"] = [*range(10, 17), EOS]
        self.assertTrue(evaluate(doc)["meets_optimistic_floor"])
        doc["rows"][2]["tokens"] = [9, EOS]
        self.assertFalse(evaluate(doc)["meets_optimistic_floor"])

    def test_input_hash_size_and_roster_are_independent(self):
        doc = panel()
        raw = json.dumps(doc).encode()
        with self.assertRaises(ValueError):
            trial.evaluate(raw + b" ", hashlib.sha256(raw).hexdigest(), roster(doc["rows"]))
        with self.assertRaises(ValueError):
            evaluate(raw.ljust(trial.MAX_BYTES + 1))
        doc["rows"].reverse()
        with self.assertRaises(ValueError):
            evaluate(doc)
        doc["rows"][0] = doc["rows"][1]
        with self.assertRaises(ValueError):
            evaluate(doc, roster(doc["rows"]))

    def test_wrong_cohort_settings_or_extra_fields_fail_closed(self):
        for change in (
            {"split": "test"}, {"method": "sample"}, {"max_new_tokens": 39},
            {"model": "other"}, {"stops": [EOS]}, {"rows": panel()["rows"][:-1]},
            {"source_sha256": "short"}, {"answers": []},
        ):
            with self.assertRaises(ValueError):
                evaluate(panel() | change)
        for change in ({"slots_sha256": None}, {"target": [1]}, {"tokens": []}):
            doc = panel()
            doc["rows"][6].update(change)
            with self.assertRaises(ValueError):
                evaluate(doc)

    def test_duplicate_keys_and_float_ids_are_refused(self):
        valid = json.dumps(panel()).encode()
        for raw in (
            b'{"split":"test",' + valid[1:],
            valid.replace(b'"max_new_tokens": 40', b'"max_new_tokens": 40.0'),
            valid.replace(b'"limited": false', b'"limited": NaN'),
        ):
            with self.assertRaises(ValueError):
                evaluate(raw)

    def test_cli_emits_only_counts_and_provenance(self):
        doc = panel()
        raw = json.dumps(doc).encode()
        args = ["screen", "--input-sha256", hashlib.sha256(raw).hexdigest(),
                "--roster-sha256", roster(doc["rows"])]
        output = io.StringIO()
        with patch.object(sys, "argv", args), patch.object(
            sys, "stdin", SimpleNamespace(buffer=io.BytesIO(raw))
        ), redirect_stdout(output):
            trial.main()
        self.assertEqual(json.loads(output.getvalue()), evaluate(doc))
        for field in ("audio_sha256", "slots_sha256", "prompt_ids", "tokens"):
            self.assertNotIn(field, output.getvalue())


if __name__ == "__main__":
    unittest.main()
