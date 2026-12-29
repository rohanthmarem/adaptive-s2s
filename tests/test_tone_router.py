import json
import unittest
from pathlib import Path

import numpy as np

from inkling_duplex.tone_mlx import LABELS, code_weights
from inkling_duplex.tone_router import AFFECT_LABELS, TONE_LABELS, route_tone


def plan(study):
    directory = Path(__file__).resolve().parents[1] / "experiments/encoder_v6"
    return json.loads((directory / f"{study}_plan.json").read_text())


class ToneRouterTests(unittest.TestCase):
    def test_source_and_destination_contracts_match_registered_plans(self):
        contract = plan("tone_router")
        self.assertEqual(contract["source"]["order"], plan("listener_growth")["sets"]["classes"])
        reference = plan("listener_reference")["training"]
        self.assertEqual(contract["source"]["seeds"], reference["seeds"])
        cache = contract["first_turn"]["cache"]
        self.assertEqual(cache["controls"], plan("wf_readout")["selection"]["names"])
        self.assertEqual(cache["controls"], plan("speaker_view")["training"]["names"])
        self.assertEqual(cache["controls"], plan("persian")["encoding"]["controls"])
        mandarin = plan("mandarin_speech")["predictions"]
        self.assertEqual(cache["controls"], mandarin["controls"])
        self.assertEqual(cache["axes"], mandarin["axes"])
        readout = plan("tone_readout")
        self.assertEqual(contract["projection"]["order"], readout["labels"])
        self.assertEqual(
            contract["readout"]["training_assignment_loss_temperature_only"],
            readout["training"]["temperature"],
        )

    def test_registered_axes_and_every_single_class(self):
        contract = plan("tone_router")
        self.assertEqual(
            AFFECT_LABELS,
            ("angry", "disgusted", "fearful", "happy", "neutral", "sad", "calm", "surprised"),
        )
        self.assertEqual(TONE_LABELS, ("neutral", "happy", "sad", "angry"))
        self.assertEqual(TONE_LABELS, LABELS)
        self.assertEqual(contract["source"]["order"], list(AFFECT_LABELS))
        self.assertEqual(contract["projection"]["order"], list(TONE_LABELS))
        expected = [3, 0, 0, 1, 0, 2, 0, 0]
        self.assertEqual(contract["projection"]["source_to_code"], expected)
        for dtype in (np.float16, np.float32, np.float64):
            route = route_tone(np.eye(8, dtype=dtype) * 1000)
            self.assertEqual(route.codes.dtype, np.int64)
            self.assertEqual(route.weights.dtype, np.float32)
            np.testing.assert_array_equal(route.codes, expected)
            np.testing.assert_array_equal(route.weights, code_weights(route.codes))
            np.testing.assert_array_equal(code_weights(route.weights), route.weights)

    def test_full_softmax_and_raw_winner_are_distinct_decisions(self):
        counts = np.array([[3, 2, 3, 10, 4, 1, 5, 6], [1, 2, 9, 7, 1, 3, 1, 1]])
        route = route_tone(np.log(counts))
        np.testing.assert_array_equal(route.codes, [1, 0])
        expected = np.array([[20, 10, 1, 3], [14, 7, 3, 1]]) / np.array([[34], [25]])
        np.testing.assert_array_equal(route.weights, expected.astype(np.float32))
        np.testing.assert_array_equal(route.weights.argmax(1), [0, 0])
        np.testing.assert_array_equal(code_weights(route.weights), route.weights)

    def test_ties_use_the_first_source_index_before_projection(self):
        rows = np.zeros((3, 8))
        rows[1, [1, 3]] = 3
        rows[2, [3, 4]] = 5
        route = route_tone(rows)
        np.testing.assert_array_equal(route.codes, [3, 0, 1])
        np.testing.assert_array_equal(route.weights[0], [0.625, 0.125, 0.125, 0.125])

    def test_no_downcast_before_argmax(self):
        row = np.ones((1, 8))
        row[0, 5] = np.nextafter(1.0, 2.0)
        np.testing.assert_array_equal(route_tone(row).codes, [2])

    def test_extreme_finite_logits_are_safe_with_strict_numpy_errors(self):
        limit = np.finfo(np.float64).max
        rows = np.full((2, 8), -limit)
        rows[0, [0, 5]] = limit
        rows[1, [3, 7]] = (0, -110)
        with np.errstate(all="raise"):
            route = route_tone(rows)
        np.testing.assert_array_equal(route.codes, [3, 1])
        np.testing.assert_array_equal(route.weights, [[0, 0, 0.5, 0.5], [0, 1, 0, 0]])

    def test_readonly_strided_rows_are_independent_of_batch_and_offset(self):
        rows = np.arange(48, dtype=np.float32).reshape(3, 16)[:, ::-2]
        rows[1, 5] = 100
        rows[2, 3] = 50
        saved = rows.copy()
        rows.setflags(write=False)
        route = route_tone(rows)
        np.testing.assert_array_equal(route.codes, [3, 2, 1])
        for i in (2, 0, 1):
            single = route_tone(rows[i : i + 1] - 1000)
            np.testing.assert_array_equal(single.codes, route.codes[i : i + 1])
            np.testing.assert_array_equal(single.weights, route.weights[i : i + 1])
        np.testing.assert_array_equal(rows, saved)
        np.testing.assert_allclose(route.weights.sum(1, dtype=np.float64), 1, atol=1e-7, rtol=0)

    def test_malformed_missing_or_masked_scores_fail_closed(self):
        for invalid in (
            None,
            [[0.0] * 8],
            np.zeros(8),
            np.zeros((0, 8)),
            np.zeros((1, 7)),
            np.zeros((2, 9)),
            np.zeros((1, 3, 8)),
            np.zeros((1, 8), dtype=bool),
            np.zeros((1, 8), dtype=int),
            np.zeros((1, 8), dtype=complex),
            np.zeros((1, 8), dtype=object),
            np.ma.array(np.ones((1, 8)), mask=[[False] * 7 + [True]]),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                route_tone(invalid)
        for invalid in (np.nan, np.inf, -np.inf):
            scores = np.zeros((2, 8))
            scores[1, 6] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                route_tone(scores)
