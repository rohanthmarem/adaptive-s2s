import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import policy_replay_audit as audit
from scripts import policy_replay_mask as mask


def reading(key, code, **changes):
    item = audit.Trial(
        key=key,
        code=code,
        valid=True,
        played=code == "C",
        heard=code == "C",
        transcript="digest",
        words=("question",),
        reply=code,
        input_edits=0,
        input_words=1,
        spoken_edits=0,
        spoken_words=1,
        endpoints=1,
        users=1,
        replies=1,
        barge=False,
        error=False,
        complete=True,
    )
    return replace(item, **changes)


class MaskTests(unittest.TestCase):
    def test_mask_depends_on_question_and_exact_played_text_only(self):
        public = {
            "p": {"prompt": "First?", "reference": "A"},
            "q": {"prompt": "Second?", "reference": "A"},
        }
        items = [("p", "A"), ("q", "A"), ("p", "A."), ("p", "A")]
        view, frequencies = mask.anonymize(items, public)
        self.assertEqual(frequencies, Counter({1: 2, 2: 1}))
        self.assertEqual(view[mask.identity("p", "A")], ["First?", "A", "A"])
        self.assertEqual(list(view), sorted(view))
        self.assertEqual(mask.anonymize(reversed(items), public), (view, frequencies))

    def test_played_retains_internal_form_and_ignores_prompts_and_streams(self):
        result = {"played": ["  I", "read  it. "], "streams": [{"prompt": "Ignored"}]}
        self.assertEqual(mask.played({"result": result}), "I read  it.")
        self.assertEqual(mask.played({"error": "no result"}), "")
        with self.assertRaises(ValueError):
            mask.played({"result": {"played": "one word"}})

    def test_grading_rejects_unknown_and_missing_codes(self):
        for bad in ("", "W", "WX", "QQQ", "cw"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mask.seal_grades({"a": [], "b": []}, bad)
        codes = mask.seal_grades({"a": [], "b": []}, "Ww")
        self.assertEqual(codes["codes"], {"a": "W", "b": "w"})
        self.assertNotEqual(codes["codes_sha256"], mask.digest("wW"))

    def test_frozen_hash_and_output_reject_mutation(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "frozen.json"
            mask.freeze(path, {"before": 1})
            digest = mask.file_hash(path)
            mask.freeze(path, {"before": 1})
            with self.assertRaises(ValueError):
                mask.freeze(path, {"before": 2})
            path.write_text("{}")
            with self.assertRaises(ValueError):
                mask.checked(path, digest)


class AttributionTests(unittest.TestCase):
    def test_incomplete_pairs_are_rejected_and_insertion_order_is_irrelevant(self):
        first = reading("one/a", "W")
        second = reading("two/b", "R")
        rows = {first.key: first, second.key: second}
        with self.assertRaises(ValueError):
            audit.paired(rows, {second.key: second})
        self.assertEqual(
            audit.paired(rows, dict(reversed(rows.items()))),
            [(first, first), (second, second)],
        )

    def test_repeated_question_counts_include_three_recordings_and_one_cluster(self):
        pairs = [
            (reading(f"one/{i}", a), reading(f"one/{i}", b))
            for i, (a, b) in enumerate([("I", "C"), ("C", "W"), ("R", "C")])
        ]
        result = audit.cell(pairs, detailed=True)
        self.assertEqual((result["n"], result["questions"]), (3, 1))
        self.assertEqual(result["C"], {
            "gained": 2, "lost": 1, "gain_questions": 1, "loss_questions": 1,
            "net_positive_questions": 1, "net_negative_questions": 0,
        })
        self.assertEqual(
            audit.switched_codes(pairs, "played_first_hit"),
            {"gained": {"IC": 1, "RC": 1}, "lost": {"CW": 1}},
        )

    def test_invalid_turn_stays_in_denominator_without_credit(self):
        row = reading("q/a", "C", barge=True, valid=False, complete=False)
        out = audit.counts([row])
        self.assertEqual((out["n"], out["valid"], out["played_first_hit"]), (1, 0, 0))
        self.assertEqual((out["codes"]["C"], out["invalid_codes"]["C"]), (0, 1))
        self.assertEqual(audit.transitions([(row, row)])["joint_valid"], 0)
        self.assertEqual(audit.switched_codes([(row, replace(row, valid=True))], "C"), {})

    def test_necessary_conditions_must_saturate_frozen_validity(self):
        rows = [reading("q/a", "R")]
        hit = dict.fromkeys(audit.STRICT, 0)
        expected = dict(
            n=1, valid=1, input_exact=1, input_edits=0, input_words=1, spoken_edits=0,
            spoken_words=1, barge=0, error=0, complete=1, **hit
        )
        self.assertEqual(audit.arm_counts(rows, expected)["codes"]["R"], 1)
        with self.assertRaisesRegex(ValueError, "valid"):
            audit.arm_counts(rows, expected | {"valid": 0})

    def test_changed_wrong_answers_and_qualified_claims_are_distinct(self):
        pairs = [
            (reading(str(i), code), reading(str(i), "W", reply=reply))
            for i, (code, reply) in enumerate([
                ("W", "W"), ("W", "other"), ("w", "W"), ("Q", "W"), ("R", "W")
            ])
        ]
        result = audit.cell(pairs)
        self.assertEqual(result["W_to_W_same_reply"], 1)
        self.assertEqual(result["codes_baseline_to_candidate"], {"WW": 2, "wW": 1, "QW": 1, "RW": 1})
        self.assertEqual((result["W"]["gained"], result["Ww"]["gained"]), (3, 2))

    def test_retranscription_can_reverse_a_match_without_changing_blind_answer(self):
        a = reading("q/a", "A", played=False, heard=True)
        b = reading("q/a", "A", played=True, heard=False)
        out = audit.cell([(a, b)])
        self.assertEqual(out["strict_played_to_readback_changes"], {"gained_to_lost": 1})
        self.assertEqual(out["both_first_hit"], {"gained": 0, "lost": 0})
        self.assertEqual(out["C"], {"gained": 0, "lost": 0})

    def test_edit_strata_and_lexical_identity_are_independent_of_verbatim_identity(self):
        old = reading("q/a", "N")
        new = replace(old, transcript="punctuation")
        bad = reading("q/b", "N", input_edits=1, words=("misheard",), transcript="wrong")
        good = replace(old, key=bad.key)
        arms = {"base": {old.key: old, bad.key: bad}, "new": {new.key: new, good.key: good}}
        frozen = {
            "baseline": "base", "candidate": "new", "same_transcript": 0, "same_reply": 2,
            **{k: {"gained": 0, "lost": 0} for k in (*audit.STRICT, "valid")},
        }
        out = audit.compare(arms, frozen)
        self.assertEqual(out["by_change"]["same_words_only"]["n"], 1)
        self.assertEqual(out["by_change"]["different_words"]["n"], 1)
        self.assertEqual(out["by_input"]["exact_to_exact"]["n"], 1)
        self.assertEqual(out["by_input"]["edited_to_exact"]["n"], 1)
        with self.assertRaises(ValueError):
            audit.compare(arms, frozen | {"same_reply": 0})

    def test_factorial_comparison_uses_both_paths_in_order(self):
        arms = {
            arm: {"a": reading("a", c)}
            for arm, c in zip(audit.CELLS, "RCCW", strict=True)
        }
        x = audit.factorial(arms, "C")
        self.assertEqual(x["literal_minus_bundle_at_batch"], 1)
        self.assertEqual(x["literal_minus_bundle_at_stream"], -1)
        self.assertEqual(x["difference_in_differences"], -2)
        self.assertEqual(x["combined"], 0)
        self.assertEqual(audit.factorial(arms, "W")["combined"], 1)


if __name__ == "__main__":
    unittest.main()
