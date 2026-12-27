import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_gap_data import CLOCK
from reasoning_gap_external_metric import Reference, Span
from reasoning_gap_external_score import Trace
from reasoning_gap_fusion import (
    FITS,
    NEW,
    PRIMARY,
    SPEC,
    TRANSFER,
    WAITS,
    calibrated,
    features,
    partition,
    predict,
    ridge,
    scores,
)
from reasoning_gap_fusion_data import Evidence, Example


def synthetic(k):
    first = Evidence(0.01 + 0.03 * k, 9 + k, 11 + k, 39, 27)
    last = Evidence(0.99 - 0.02 * k, 48 + k, 51 + k, 23, 11)
    trace = Trace(
        {"fixed_608": (39 * CLOCK, 109 * CLOCK)},
        {"fixed_608": [19, 19]},
        (27 * CLOCK, 97 * CLOCK),
        (),
        [],
    )
    return Example(str(k), 154 * CLOCK, str(k), None, (first, last), (22, 64), trace, 3)


class NumericalTests(unittest.TestCase):
    def test_ridge_equivalent_to_augmented_least_squares(self):
        import numpy as np

        vectors = [x for k in range(10) for x in synthetic(k).features]
        rng = np.random.default_rng(701)
        y = rng.uniform(size=(len(vectors), len(WAITS) * 2))
        for name in FITS:
            x = np.asarray([features(name, v) for v in vectors])
            scale = x.std(axis=0)
            z = (x - x.mean(axis=0)) / np.where(scale < 1e-9, 1.0, scale)
            penalty = np.eye(z.shape[1]) * SPEC["fit"]["penalty"] ** 0.5
            reference = np.linalg.lstsq(
                np.vstack((z, penalty)),
                np.vstack((y - y.mean(axis=0), np.zeros((z.shape[1], y.shape[1])))),
                rcond=None,
            )[0]
            expected = np.clip(z @ reference + y.mean(axis=0), 0, 1)
            params = json.loads(json.dumps(ridge(name, vectors, y)))
            actual = np.asarray([scores(name, params, v) for v in vectors])
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)

    def test_crossfit_and_export_on_artificial_clocks(self):
        data = {str(i): synthetic(i) for i in range(11)}
        assignment = {k: [int(k) % 5, k, "general", []] for k in data}
        assignment["10"] = [TRANSFER, "10", "accented", []]
        train, test = partition(assignment, TRANSFER)
        refs = {
            k: Reference(
                "livekit",
                "general",
                154 * CLOCK,
                (Span(20 * CLOCK, 42 * CLOCK),),
                Span(90 * CLOCK, 154 * CLOCK),
            )
            for k in train
        }
        models = calibrated({k: data[k] for k in train}, refs, assignment, train)
        self.assertIsNotNone(models[PRIMARY])
        self.assertEqual(test, ["10"])
        exported = json.loads(json.dumps(models))
        result = predict(data["10"], exported)
        self.assertEqual(set(result), set(NEW))
        self.assertEqual(result, predict(data["10"], models))
        emitted = data["10"].schedule(result[PRIMARY])
        self.assertEqual(len(emitted), 1)
        self.assertLessEqual(emitted[0], 109 * CLOCK)
        self.assertGreaterEqual(emitted[0], 97 * CLOCK)


if __name__ == "__main__":
    unittest.main()
