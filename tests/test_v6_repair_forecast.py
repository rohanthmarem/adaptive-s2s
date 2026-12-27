import json
import unittest
from itertools import product

import numpy as np

from scripts.v6_repair_forecast import (
    ARMS,
    SPECS,
    TARGET,
    corpus,
    evaluate,
    following,
    join,
    predict,
    study,
    workspace,
)
from scripts.v6_turn_warning_data import hash_word, recognized
from scripts.v6_turn_warning_model import days, fit, scale, timed_predictions, weight


def example(call, turn, status, medium="voice", text="a stop"):
    row = ["0"] * 60
    row[0], row[47] = str(call), str(turn)
    row[1:4] = ["prompt", text, status]
    row[20], row[25], row[39] = "0.72", medium, str(turn)
    row[54] = f"day{call}/clip{turn}"
    return row


def rows_and_meta(rows):
    meta = sorted(
        [
            {
                "call": int(r[0]),
                "turn": int(r[47]),
                "file": r[54],
                "asr": hash_word(recognized(r)),
                "barge_in": 0,
                "low_asr_confidence": -0.72,
            }
            for r in rows
            if r[3] in ("complete", "no match")
        ],
        key=lambda m: (m["call"], m["turn"]),
    )
    return join(rows, meta, len(rows))


def toy():
    rng = np.random.default_rng(431)
    call = np.repeat(np.arange(21), 6)
    n = len(call)
    events = np.tile(list(TARGET) + ["complete"], 21)
    log = rng.standard_normal((n, 4))
    log[:, 0] = np.arange(n) % 2
    words = rng.standard_normal((n, 3))
    words /= np.linalg.norm(words, axis=1, keepdims=True)
    return corpus(
        call // 3, call, events, log, words, rng.standard_normal((n, 3))
    ), events


class HorizonTests(unittest.TestCase):
    def test_first_attempt_across_short_interleavings(self):
        states = [
            ("", False),
            ("no input", False),
            ("complete", True),
            ("no match", True),
            ("complete", False),
        ]
        for sequence in product(states, repeat=4):
            for hole in (False, True):
                turns = [
                    (i + int(hole and i >= 2), s, i if voice else None)
                    for i, (s, voice) in enumerate(sequence)
                ]
                expected = {}
                for i, (turn, _, key) in enumerate(turns):
                    if key is None:
                        continue
                    expected[key] = "call_end"
                    for offset, (t, status, _) in enumerate(turns[i + 1 :], 1):
                        if t != turn + offset:
                            expected[key] = "exchange_number_gap"
                            break
                        if status:
                            expected[key] = status
                            break
                self.assertEqual(following(turns), expected)

    def test_canonical_order_and_next_nonvoice_timeout_or_gap(self):
        rows = [
            example(2, 0, "complete"),
            example(2, 1, "no match"),
            example(2, 2, "complete", "dtmf"),
            example(1, 0, "complete"),
            example(1, 1, ""),
            example(1, 2, "no input", ""),
            example(1, 3, "complete"),
            example(1, 6, "complete"),
            example(1, 7, "complete", ""),
        ]
        ids, day, call, events, log, words, _ = rows_and_meta(rows)
        np.testing.assert_array_equal(ids, [0, 1, 2, 4, 5])
        np.testing.assert_array_equal(day, [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(call, day)
        np.testing.assert_array_equal(
            events,
            ["no input", "exchange_number_gap", "complete", "no match", "complete"],
        )
        self.assertEqual(log.shape, (5, 47))
        self.assertEqual(words.shape, (5, 384))
        self.assertEqual(log[1, 27], 1)
        with self.assertRaisesRegex(ValueError, "Duplicate clip"):
            rows_and_meta(rows + rows[:1])

    def test_future_changes_label_without_contaminating_anchor(self):
        a = example(1, 0, "complete")
        b = example(1, 1, "no input", "")
        b[7] = b[13] = "1"
        first = rows_and_meta([a, b])
        self.assertEqual(first[-1]["no input"]["timeouts_matching"], 1)
        self.assertEqual(first[-1]["no input"]["combined_matching"], 1)
        for j in [4, 5, 6, 7, 10, 13, 15, 21, 22, 52, 53, 55, 56, 57, 58, 59]:
            a[j] = "unavailable"
        second = rows_and_meta([a, example(1, 1, "complete", text="unseen words")])
        self.assertEqual((first[3][0], second[3][0]), ("no input", "complete"))
        for k in (4, 5):
            np.testing.assert_array_equal(first[k][0], second[k][0])

    def test_bad_status_or_order_aborts(self):
        for rows in (
            [(1, "foo", 0)],
            [(2, "complete", 0), (1, "complete", 1)],
            [(0, "no input", 0)],
        ):
            with self.assertRaises(ValueError):
                following(rows)


class ModelTests(unittest.TestCase):
    def test_shared_workspace_matches_independent_column_stacks(self):
        data, _ = toy()
        buffer = workspace(data.blocks)
        buffer.fill(np.nan)
        for train, held in days(data, False):
            labels = data.target[train]
            w = weight(data.call[train])
            ids = np.r_[train, held]
            rows, steps, _ = predict(
                data.blocks, train, held, labels, data.call[train], buffer
            )
            norm = {
                k: v[ids] if k == "words" else scale(v, w, ids)
                for k, v in data.blocks.items()
            }
            for name, keys in SPECS.items():
                x = np.column_stack([norm[k] for k in keys])
                beta, n = fit(x[: len(train)], labels, w)
                ref, _ = timed_predictions(x[len(train) :], beta)
                self.assertEqual(n, steps[name])
                np.testing.assert_array_equal(ref, rows[name])

    def test_controls_use_only_same_call_prefix(self):
        data, _ = toy()
        blocks = data.blocks
        np.testing.assert_array_equal(blocks["joint_past"][data.first], 0)
        np.testing.assert_array_equal(blocks["lag"][data.first], 0)
        np.testing.assert_array_equal(blocks["joint"][data.first, 4:], 0)
        np.testing.assert_array_equal(blocks["lag"][2, :4], blocks["joint"][1, :4])
        np.testing.assert_allclose(
            blocks["lag"][2, 4:],
            blocks["joint"][1, :4] - blocks["joint"][:2, :4].mean(axis=0),
        )

    def test_current_voice_perturbation_leaves_controls_and_other_rows_fixed(self):
        data, _ = toy()
        train, held = next(days(data, False))

        def invoke():
            return predict(
                data.blocks, train, held, data.target[train], data.call[train]
            )[:2]

        original, steps = invoke()
        data.blocks["joint"][held[0]] += 37
        data.target[held] = 0
        altered, changed = invoke()
        self.assertEqual(steps, changed)
        for k in ARMS:
            start = int(k == "joint")
            np.testing.assert_array_equal(original[k][start:], altered[k][start:])
        self.assertNotEqual(original["joint"][0], altered["joint"][0])

    def test_all_failures_and_competing_endings_count(self):
        data, events = toy()
        scores = {k: np.full(len(events), 0.5) for k in ARMS}
        scores["joint"] = np.where(data.target == 1, 0.8, 0.2)
        result = evaluate(data, events, scores, 64)
        self.assertEqual(
            result["censoring"]["excluded"], {"call_end": 21, "exchange_number_gap": 21}
        )
        table = result["panels"]["all"]
        self.assertEqual((table["scored"], table["positives"]), (84, 42))
        self.assertAlmostEqual(
            table["gains"]["joint_over_past"]["brier_reduction"]["estimate"], 0.21
        )
        self.assertEqual(table["arms"]["joint"]["pooled"]["fp"], 0)
        for event in ("no input", "no match"):
            self.assertEqual(result["components"][event]["alerts"]["joint"], 21)
            self.assertAlmostEqual(
                result["components"][event]["contribution_to_primary_brier_gain"],
                0.21 / 4,
            )
        self.assertIsNone(
            result["components"]["call_end"]["contribution_to_primary_brier_gain"]
        )
        scores["lag"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "Arm coverage"):
            evaluate(data, events, scores, 64)

    def test_replay_all_dates_including_first_and_last(self):
        data, events = toy()
        result = study(data, events, {}, 128)["results"]
        self.assertEqual(result, study(data, events, {}, 128)["results"])
        self.assertEqual(result["decision"]["common_day_parity"], len(ARMS))
        for mode, count in (("expanding", 15), ("transport", 9)):
            self.assertEqual(result[mode]["censoring"]["opportunities"], count * 6)
            self.assertEqual(result[mode]["panels"]["all"]["scored"], count * 4)
            self.assertEqual(result[mode]["panels"]["first_spoken"]["calls"], count)
        json.dumps(result, allow_nan=False)
