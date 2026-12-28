import copy
import unittest
from unittest.mock import patch

from scripts import v6_assignment_report as grade


def example():
    speakers = grade.ps.SPEAKERS
    p = grade.PLAN
    counts = {"joint": 6, "base": 5, "shuffled": 2}
    cfg = p["measure"]
    effects = {
        k: {"global": {"ci": [0.05, 0.11]}, "words": {"delta": 0.037}}
        for k in cfg["required"] + cfg["secondary"]
    }
    readers = {
        s: {k: {"free": {"global": v, "mean_chrf": 0.42}} for k, v in counts.items()}
        for s in speakers
    }
    trials = {study: {"pooled": copy.deepcopy(readers[speakers[0]])} for study in p["studies"]}
    pooled = copy.deepcopy(readers[speakers[0]])
    return effects, pooled, readers, trials


class GateTest(unittest.TestCase):
    def test_joint_development_and_capacity_decisions_remain_distinct(self):
        effects, pooled, readers, trials = example()
        verdict = grade.gate(effects, pooled, readers, trials)
        self.assertTrue(verdict["passed"])
        self.assertTrue(verdict["capacity"])
        for key in ("permute", "continued", "pitch", "small"):
            with self.subTest(key=key):
                changed = copy.deepcopy(effects)
                changed["joint_minus_" + key]["global"]["ci"][0] = 0
                verdict = grade.gate(changed, pooled, readers, trials)
                self.assertTrue(verdict["passed"])
                self.assertFalse(verdict["capacity"])

    def test_equal_lexical_delta_or_lower_fails(self):
        for key in ("joint_minus_base", "joint_minus_shuffled"):
            for column in ("global", "words"):
                e, p, r, t = example()
                if column == "global":
                    e[key][column]["ci"][0] = 0
                else:
                    e[key][column]["delta"] = 0
                verdict = grade.gate(e, p, r, t)
                self.assertFalse(verdict["passed"])
                self.assertFalse(verdict["capacity"])

    def test_drop_allowed_only_up_to_one_point(self):
        e, p, r, t = example()
        p["joint"]["free"]["mean_chrf"] = 0.41
        self.assertTrue(grade.gate(e, p, r, t)["passed"])
        p["joint"]["free"]["mean_chrf"] = 0.409
        self.assertFalse(grade.gate(e, p, r, t)["passed"])

    def test_shuffled_win_needed_for_each_reader(self):
        e, p, r, t = example()
        r[grade.ps.SPEAKERS[-1]]["shuffled"]["free"]["global"] = 6
        self.assertFalse(grade.gate(e, p, r, t)["passed"])

    def test_two_positive_starts_must_beat_both_in_same_run(self):
        e, p, r, t = example()
        t["first"]["pooled"]["base"]["free"]["global"] = 6
        self.assertTrue(grade.gate(e, p, r, t)["passed"])
        t["second"]["pooled"]["shuffled"]["free"]["global"] = 7
        self.assertFalse(grade.gate(e, p, r, t)["passed"])
        del t["third"]
        with self.assertRaises(ValueError):
            grade.gate(e, p, r, t)

    def test_only_captured_runs_can_be_joined(self):
        with (
            patch.object(
                grade.runner,
                "sealed",
                side_effect=[{"job": "a"}, {"job": "b"}, ValueError("missing")],
            ),
            patch.object(grade, "verified") as verify,
        ):
            with self.assertRaisesRegex(ValueError, "missing"):
                grade.archives({})
            verify.assert_not_called()

    def test_seeds_do_not_expand_the_number_of_independent_predicates(self):
        def pair(i, hit):
            return {
                "predicate": i,
                "key": (2 * i, 2 * i + 1),
                "global": hit,
                "direction": 0,
                "likelihood": 0,
                "words": hit,
            }

        inputs = [pair(1, 1), pair(2, 1), pair(2, 0)]
        other = [pair(1, 0), pair(2, 0), pair(2, 1)]
        cluster = grade.metrics.compare(inputs, other, draws=50)
        paired = grade.metrics.compare(inputs * 3, other * 3, draws=50)
        self.assertEqual(paired["pairs"], 9)
        self.assertEqual(paired["predicates"], 2)
        self.assertEqual(paired["global"]["ci"], cluster["global"]["ci"])
        self.assertEqual(paired["global"]["delta"], cluster["global"]["delta"])
        with self.assertRaises(ValueError):
            grade.metrics.compare(inputs, list(reversed(other)), draws=20)

    def test_verify_selected_seed_amount_and_training_pairs(self):
        chosen = (2, 0.64)
        info = {
            "branch_rows": 3,
            "branch_tokens": 4,
            "targets": 5,
            "validation": 0.64,
            "parameters": 10,
            "epoch": 2,
            "loss": [0.78, 0.63, 0.59],
            "arm": "joint",
            "source": "a",
            "target": "b",
            "seed": 8441,
            "lambda": 0.25,
            "assignment_pairs": 3,
        }
        grade.check_fit(info, chosen, "joint", "a", "b", "first")
        for change in (
            {"seed": 9029},
            {"lambda": 0},
            {"assignment_pairs": 0},
            {"arm": "base"},
            {"epoch": 3},
            {"target": "a"},
        ):
            with self.assertRaises(ValueError):
                grade.check_fit(info | change, chosen, "joint", "a", "b", "first")


def test_join_three_starts_two_directions_and_one_historical_reference(monkeypatch):
    from types import SimpleNamespace

    speakers = grade.ps.SPEAKERS
    assignments = {s: (s, {}) for s in grade.STUDIES}
    history = {a: ("old", {}) for a in grade.HISTORICAL}
    records = []

    def synthetic(study, record, speaker, arm, rows, tokenizer, stamp, specials):
        records.append((study, speaker, arm))
        win = arm == "joint" and (speaker == speakers[0] or study != "third")
        decisions = [
            {
                "predicate": i,
                "key": (speaker, i),
                "global": win,
                "words": win,
                "direction": win,
                "likelihood": win,
            }
            for i in range(2)
        ]
        stats = {
            "rows": 4,
            "pairs": 2,
            "phrases": 2,
            "likelihood": {"global": 2 * win},
            "free": {
                "global": 2 * win,
                "shared_rows": 2 if speaker == speakers[0] else 3,
                "shared_recall": float(speaker == speakers[0]),
                "mean_chrf": 0.5,
            },
        }
        return stats, decisions

    summary = {
        s: {a: synthetic("old", {}, s, a, None, None, None, None)[0] for a in history}
        for s in speakers
    }
    records.clear()
    monkeypatch.setitem(grade.PLAN, "data", {"held_rows": 8, "held_pairs": 4, "held_predicates": 2})
    monkeypatch.setattr(grade.runner, "inputs", lambda: {"tokenizer": {}, "stops": [3]})
    monkeypatch.setattr(grade, "archives", lambda stamp: assignments)
    monkeypatch.setattr(grade.previous.data, "inputs", dict)
    monkeypatch.setattr(grade.previous, "archives", lambda stamp: history)
    monkeypatch.setattr(grade.previous.data, "sealed", lambda kind: {"speakers": summary})
    monkeypatch.setattr(grade.qd, "vocabulary_pins", dict)
    monkeypatch.setattr(grade.ps, "committed", lambda path: path.name)
    monkeypatch.setattr(grade, "ground_truth", lambda text: [(s, None) for s in speakers])
    monkeypatch.setattr(grade, "evaluate", synthetic)
    with patch(
        "transformers.AutoTokenizer.from_pretrained",
        return_value=SimpleNamespace(all_special_ids=[3]),
    ):
        result = grade.score()

    assert len(set(records)) == len(records) == 2 * (3 * len(grade.PLAN["arms"]) + len(history))
    assert result["pooled"]["joint"]["free"]["global"] == 10
    assert result["pooled"]["joint"]["free"]["shared_recall"] == 0.4
    assert result["studies"]["third"]["pooled"]["joint"]["free"]["global"] == 2
    assert [result["speakers"][s]["joint"]["free"]["global"] for s in speakers] == [6, 4]
    assert result["gate"]["capacity"]
    for effect in result["comparisons"].values():
        assert effect["predicates"] == 2
        assert effect["pairs"] == 12
        assert effect["global"]["delta"] == 10 / 12
    assert result["unique_pairs"] == 4
