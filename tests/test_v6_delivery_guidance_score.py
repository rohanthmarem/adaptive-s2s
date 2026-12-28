import unittest

from scripts import v6_delivery_guidance_score as score


def row(index):
    return {"tokens": [index, 9]}


def language():
    return (
        [9],
        lambda ids: ["All right then", "Lovely news", "Other response"][ids[0]] if ids else "",
        {"Lovely news"},
        {7},
    )


class OutcomeTests(unittest.TestCase):
    def test_valid_and_invalid_pairs(self):
        a, b = row(0), row(1)
        refs = ["All right then", "Lovely news"]
        r = score.outcomes([a, b], refs, language())
        self.assertEqual(
            (r["words_both"], r["free"], r["changed"], r["finished"], r["training_reuse"]),
            (1, 1, 1, 2, 1),
        )
        swapped = score.outcomes([b, a], refs, language())
        self.assertEqual((swapped["free"], swapped["free_reverse"]), (0, 1))
        for bad in (
            {"failure": "interrupted"},
            {"tokens": [9]},
            {"tokens": [0] * 40},
            {"tokens": [7, 9]},
        ):
            pair = score.outcomes([bad, b], refs, language())
            self.assertFalse(pair["free"] or pair["complete"] or pair["free_reverse"])
        self.assertEqual(score.outcomes([a, b], [refs[0]] * 2, language())["free"], 0)

    def test_real_denominator_and_blocked_promotion(self):
        keys = [[f"id{x}" for x in range(5)], [f"q{x}" for x in range(5)]]
        sealed = {"steered": keys[0], "direct": keys[1], "text": keys[0][0]}
        choices = [dict.fromkeys(score.ARMS, x) for x in ("a", "b")] * 220
        names = score.probe.NAMES
        ids = dict(zip(names, "abcde", strict=True))
        panel = [
            (
                {"delivery": names[0], "family_id": i // 10, "teacher_response": "All right then"},
                {"delivery": names[1], "family_id": i // 10, "teacher_response": "Lovely news"},
            )
            for i in range(220)
        ]
        old = [dict.fromkeys(names, row(0))] * 440
        records = {k: row(i % 2) for ids_group in keys for i, k in enumerate(ids_group)}
        data = score.matched(
            [sealed] * 220, records, choices, old, [ids] * 440, [row(0)] * 440, panel
        )
        arm = score.metrics.summarize(
            [score.outcomes([row(0)] * 2, ["All right then", "Lovely news"], language())] * 220
        )
        baseline = {"text": arm, "oracle": arm}
        previous = dict.fromkeys(score.ARMS, arm)
        result = score.check(data, panel, language(), previous, baseline)
        self.assertEqual(result["effects"]["existing." + score.MAIN]["free"]["wins"], 220)
        self.assertTrue(result["pass"])
        self.assertFalse(result["promotion"])
        self.assertEqual(result["arms"]["steered.swapped"]["free_reverse"], 220)
        with self.assertRaises(ValueError):
            score.check(data, panel, language(), previous, baseline | {"oracle": arm | {"free": 2}})
        with self.assertRaises(ValueError):
            score.matched(
                [sealed] * 220, records, choices[:-1], old, [ids] * 440, [row(0)] * 440, panel
            )
        with self.assertRaises(ValueError):
            score.matched(
                [sealed] * 220, records, [{}] * 440, old, [ids] * 440, [row(0)] * 440, panel
            )

    def test_gate_prefers_complete_arms(self):
        value = {"free": {"delta": 0.05, "interval": [0.001, 0.10]}}
        old = "existing." + score.MAIN
        new = "steered." + score.MAIN
        effects = {old: value, "steered.swapped": value}
        summary = {old: {"limited": 0, "failed": 0}, new: {"limited": 1, "failed": 0}}
        self.assertFalse(all(score.assess(effects, summary).values()))
        summary[new]["limited"] = 0
        self.assertTrue(all(score.assess(effects, summary).values()))
        value["free"]["interval"][0] = 0.0
        self.assertFalse(all(score.assess(effects, summary).values()))
