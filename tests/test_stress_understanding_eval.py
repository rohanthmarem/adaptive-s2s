import unittest
from dataclasses import replace
from itertools import product

from scripts.stress_understanding_eval import (
    Input,
    align,
    calibration,
    interval,
    predictions,
    project,
    project_all,
    reliability,
    run,
    shuffled,
)
from scripts.stress_understanding_source import Question, encode


def pair():
    a = Question("a", "Green blue", ("Green", "Blue"), 0, (0,))
    b = replace(a, id="b", positions=(1,), options=a.options[::-1])
    return a, b


class ControlsTests(unittest.TestCase):
    def test_selective_uses_strict_top_two_margin_and_all_clips(self):
        rows = [
            {"id": "a", "words": [{"text": "green", "focus_id": 255}, {"text": "blue", "focus_id": 1}]},
            {"id": "b", "words": [{"text": "green", "focus_id": 2}, {"text": "blue", "focus_id": 255}]},
        ]
        inputs = predictions(encode(rows), pair())
        _, _, hits = project_all(pair(), inputs)
        result = run(pair(), inputs, None, hits, gap=253)["selective"]
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["admitted_both"], 0)
        self.assertEqual(result["conditional_accuracy"], 1)
        self.assertEqual(run(pair(), inputs, None, hits, gap=252)["selective"]["correct_both"], 1)
        self.assertIsNone(run(pair(), inputs, None, hits, gap=254)["selective"]["conditional_accuracy"])

    def test_partial_mapping_is_reported_outside_reliability(self):
        rows = [
            {"id": "a", "words": [{"text": "green", "focus_id": 255}, {"text": "gray", "focus_id": 1}]},
            {"id": "b", "words": [{"text": "green", "focus_id": 1}, {"text": "blue"}]},
        ]
        inputs = predictions(encode(rows), pair())
        _, _, hits = project_all(pair(), inputs)
        metrics = calibration(pair(), inputs, hits)
        self.assertEqual(metrics["scored_words"], 3)
        self.assertEqual(metrics["mapped_scored_words"], 2)
        self.assertEqual(metrics["gold_words"], 2)
        self.assertEqual(metrics["mapped_scored_gold_words"], 1)
        self.assertEqual(metrics["peak_reliability"]["count"], 1)
        self.assertEqual(metrics["mapped_word_reliability"]["brier"], 0)
        self.assertEqual(metrics["mapped_word_reliability"]["ece10"], 0)
        self.assertEqual(reliability([(1, 0), (0, 1)])["brier"], 1)
        self.assertEqual(reliability([(0.5, 0), (0.5, 1)])["ece10"], 0)

    def test_same_words_and_both_answer_orders(self):
        questions = pair()
        items = {q.id: Input.oracle(q) for q in questions}
        scores = run(questions, items, None)
        self.assertEqual(scores["same_input_pairs"], 1)
        for method in ("contrast", "centered_overlap", "word_overlap"):
            data = scores[method]
            self.assertEqual(data["no_cue"]["accuracy"], 0.5)
            self.assertEqual(data["no_cue"]["both_clips"], 0)
            self.assertEqual(data["no_cue"]["ties"], 2)
            self.assertEqual(data["cue"]["accuracy"], 1)
            self.assertEqual(data["cue"]["both_clips"], 1)
            self.assertEqual(data["other_recording"]["accuracy"], 0)
            self.assertEqual(data["shuffled"]["accuracy"], 0.5)
            self.assertEqual(data["shuffled"]["expected_both_clips"], 0.25)
            self.assertEqual(data["shuffled"]["expected_both_orders"], 1)
        self.assertEqual(scores["swap_coverage"], {"distinct": 2, "disjoint": 2, "mapped": 2})
        flipped = [replace(q, label=1 - q.label) for q in questions]
        self.assertEqual(run(flipped, items, None)["contrast"]["cue"]["accuracy"], 0)

    def test_no_acoustic_label_path(self):
        rows = [
            {
                "id": "b",
                "label": 999,
                "positions": [1],
                "words": [{"text": "GREEN", "focus_id": 180}, {"text": "blue", "focus_id": 10}],
            },
            {
                "id": "a",
                "label": -1,
                "positions": [0],
                "words": [{"text": "green", "focus_id": 180}, {"text": "blue", "focus_id": 10}],
            },
        ]
        data = predictions(encode(rows), pair())
        same = run(pair(), data, None)
        self.assertEqual(same["contrast"]["cue"]["accuracy"], 0.5)
        self.assertEqual(same["contrast"]["cue"]["both_clips"], 0)
        self.assertEqual(same["swap_coverage"]["distinct"], 0)
        self.assertEqual(same["swap_coverage"]["disjoint"], 0)

    def test_failed_recognition_and_unscored_words_stay_in_denominator(self):
        rows = [
            {"id": "a", "words": []},
            {"id": "b", "words": [{"text": "green"}, {"text": "blue", "focus_id": 42}]},
        ]
        data = predictions(encode(rows), pair())
        projected, report, hits = project_all(pair(), data)
        self.assertEqual(report["failures"], 1)
        self.assertEqual(report["top1_accuracy"], 0)
        self.assertEqual(report["word_error_rate"], 0.5)
        self.assertEqual(projected["b"].eligible, (1,))
        self.assertEqual(projected["b"].focus, ())
        scores = run(pair(), data, None, hits)
        self.assertEqual(scores["usable_cue"], 0)
        self.assertEqual(scores["contrast"]["cue"]["clips"], 2)
        self.assertEqual(scores["contrast"]["cue"], scores["contrast"]["no_cue"])

    def test_malformed_predictions_do_not_drop_rows(self):
        a = {"id": "a", "words": []}
        b = {"id": "b", "words": []}
        for rows in (
            [a],
            [a, a],
            [a, b, b],
            [a, b, {"id": "x", "words": []}],
            [a, b | {"words": [{"text": "two words"}]}],
            [a, b | {"words": [{"text": "bad", "focus_id": 0}]}],
        ):
            with self.assertRaises(ValueError):
                predictions(encode(rows), pair())

    def test_count_preserving_null(self):
        item = Input(("a", "b", "c", "d"), (0, 2), (0, 2, 3))
        self.assertEqual(list(shuffled(item)), [(0, 2), (0, 3), (2, 3)])
        self.assertEqual(list(shuffled(Input((), (), ()))), [()])
        with self.assertRaises(ValueError):
            Input(("a",), (0,), ())
        with self.assertRaises(ValueError):
            Input(("a",), (1,), (1,))

    def test_cluster_interval_repeated_text(self):
        q, r = pair()
        x = replace(q, id="x", text="green yellow")
        y = replace(r, id="y", text=x.text)
        result = interval([q, r, x, y], {"a": 1, "b": 1, "x": 0, "y": 0}, dict.fromkeys("abxy", 0))
        self.assertEqual(result["transcript_clusters"], 2)
        self.assertEqual(result["delta"], 0.5)
        self.assertAlmostEqual(result["ci95"][1], 1.48)


class AlignmentTests(unittest.TestCase):
    def test_unique_optimal_occurrences_only(self):
        self.assertEqual(
            align(("Went", "north", "north"), ("went", "north", "NORTH!")), ({0: 0, 1: 1, 2: 2}, 0, 3)
        )
        self.assertEqual(align(("go", "go", "now"), ("go", "now")), ({2: 1}, 1, 2))
        self.assertEqual(align(("go", "now"), ("go", "go", "now")), ({1: 2}, 1, 3))
        self.assertEqual(align(("I", "sell", "eggs"), ("I", "buy", "eggs")), ({0: 0, 2: 2}, 1, 3))
        self.assertEqual(align(("a", "b"), ("b", "a")), ({}, 2, 2))
        self.assertEqual(align(("its",), ("it's",)), ({}, 1, 1))

    def test_project_never_promotes_a_runner_up(self):
        item = Input(("new", "park"), (0,), (0, 1))
        moved, cost, n, matches = project(item, ("old", "park"))
        self.assertEqual((cost, n, matches), (1, 2, 1))
        self.assertEqual(moved, Input(("old", "park"), (), (1,)))

    def test_every_mapping_is_one_to_one_and_monotone(self):
        strings = [s for n in range(4) for s in product(("a", "b"), repeat=n)]
        for source, target in product(strings, repeat=2):
            mapping, cost, _ = align(source, target)
            self.assertEqual(list(mapping.values()), sorted(set(mapping.values())))
            self.assertTrue(all(source[i] == target[j] for i, j in mapping.items()))
            self.assertEqual(cost, align(target, source)[1])
            self.assertEqual({v: k for k, v in mapping.items()}, align(target, source)[0])
