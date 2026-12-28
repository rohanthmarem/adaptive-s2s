import copy
import unittest

from scripts import v6_verb_diagnose as study


def scenario():
    sources = []
    outcomes = []
    for i, verbs in enumerate(
        [("answer", "offer"), ("offer", "answer"), ("answer", "answer"), ("stop", "stop")]
    ):
        for cue, verb in zip((-1, 1), verbs, strict=True):
            key = f"{i}_{cue}"
            truth = "answer" if cue == -1 else "offer"
            sources.append(
                {
                    "id": key,
                    "kind": "preference",
                    "group": str(i),
                    "history": str(i),
                    "cue": cue,
                    "expected": truth,
                }
            )
            for arm, word in (("C", verb), ("mute", "answer"), ("A", "offer")):
                outcomes.append({"id": key, "arm": arm, "verb": word})
    return sources, outcomes


class TestDiagnostic(unittest.TestCase):
    def test_all_pair_outcomes_and_no_double_count(self):
        x, y = scenario()
        result = study.conditional(x, list(reversed(y)))
        self.assertEqual(result["histories"], 4)
        self.assertEqual(
            result["pairs"], {"unchanged": 1, "correct": 1, "inverted": 1, "blocked": 1}
        )
        self.assertEqual(result["correct_actions"], 3)
        self.assertEqual(result["mute_disagreements"], 4)
        for transform in (lambda: y + [y[0]], lambda: y[1:], lambda: y[:-2]):
            with self.assertRaises(ValueError):
                study.conditional(x, transform())
        wrong = copy.deepcopy(x)
        wrong[1]["cue"] = -1
        with self.assertRaises(ValueError):
            study.conditional(wrong, y)

    def test_invalid_block_cannot_be_explained_as_a_preference(self):
        x, y = scenario()
        y[0]["verb"] = "stop"
        with self.assertRaises(ValueError):
            study.conditional(x, y)

    def test_ignoring_the_rule_across_both_speeds(self):
        x, y = scenario()
        x = x[:4]
        for row in x[2:]:
            row["history"] = "other rule"
            row["group"] = x[0]["group"]
            row["expected"] = "offer" if row["cue"] == -1 else "answer"
        a = study.same_pace(x, y[:12])
        self.assertEqual(
            a,
            {
                "worlds": 1,
                "fixed_cue_pairs": 2,
                "unchanged": 0,
                "both_correct": 2,
                "all_four_correct": 1,
            },
        )
        for l, r in zip(y[:6], y[6:12], strict=True):
            r["verb"] = l["verb"]
        self.assertEqual(study.same_pace(x, y[:12])["unchanged"], 2)
        self.assertEqual(study.same_pace(x, y[:12])["all_four_correct"], 0)
        with self.assertRaises(ValueError):
            study.same_pace(x[:3], y[:12])
