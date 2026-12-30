import unittest
from unittest.mock import patch

import numpy as np

from scripts import policy_sina_readout as readout
from scripts import policy_sina_source as source


def panel():
    return [
        {"csif": ("train", "validation", "test")[i], "sicv": 3 - i, "speaker": str(i), "sentence": k}
        for i in range(3) for k in (1, 2, 1, 2)
    ]


def capsule(n):
    data = {
        "id": np.arange(n * 32, dtype=np.uint8).reshape(n, 32),
        "ticks": np.full(n, 2, dtype=np.int64),
        "samples": np.arange(1500, 1500 + n, dtype=np.int64),
        "prosody": np.full((n, 20), 0.16, np.float32),
    }
    for i, arm in enumerate(readout.LISTENERS):
        data[arm] = np.full((n, 5, 192), i + 1, np.float32)
        data[arm + "_logits"] = np.full((n, 3, 8), -i - 1, np.float32)
    return data


class ReadoutTests(unittest.TestCase):
    def test_exact_payload_alignment_and_no_identifier_predictors(self):
        rows = panel()
        data = capsule(len(rows))
        data["id"][:, 0] = np.arange(len(rows), dtype=np.uint8)
        manifest = [(uid.tobytes().hex(), int(n)) for uid, n in zip(data["id"], data["samples"], strict=True)]
        readout.validate(data, manifest)
        for key in ("id", "speaker", "ticks", "style", "partition", "samples"):
            with self.assertRaises(ValueError):
                readout.matrix(key, data, rows)
        for arm in readout.LISTENERS:
            self.assertEqual(readout.matrix(arm, data, rows).shape, (len(rows), 984))
            self.assertEqual(readout.matrix(arm + "_first", data, rows).shape, (len(rows), 192))
        for extra in (
            {"answers": []}, {"ticks": data["ticks"] + 1}, {"id": data["id"][::-1]},
            {"gated": data["gated"].astype(float)}, {"small_logits": data["small_logits"][:, :1]},
            {"late": np.full_like(data["late"], np.nan)},
        ):
            with self.assertRaises(ValueError):
                readout.validate({**data, **extra}, manifest)
        data["small"][0, 2, 0] = 9
        with self.assertRaises(ValueError):
            readout.validate(data, manifest)

    def test_author_folds_never_tune_on_the_held_speaker(self):
        rows = panel()
        seen = []
        for name in ("csif", "sicv1", "sicv2", "sicv3"):
            split = readout.split(rows, name)
            held = {rows[i]["speaker"] for i in split.held}
            self.assertEqual(len(held), 1)
            for train, validation in split.inner:
                a = {rows[j]["speaker"] for j in split.fit[train]}
                b = {rows[j]["speaker"] for j in split.fit[validation]}
                self.assertFalse(a & b or held & a or held & b)
                self.assertEqual(len(a | b | held), 3)
            if name == "csif":
                self.assertEqual(len(split.inner), 1)
                self.assertEqual(held, {"2"})
            else:
                self.assertEqual(len(split.inner), 2)
                seen.extend(split.held)
        self.assertEqual(sorted(seen), list(range(len(rows))))
        rows[-1]["speaker"] = "0"
        with self.assertRaises(ValueError):
            readout.split(rows, "sicv1")

    def test_training_statistics_only_and_precomputed_linear_kernel(self):
        fit = np.array([[-1, 9], [1, 9]], np.float32)
        kernel, test = readout.kernels(fit, np.array([[7, -14]], np.float32))
        np.testing.assert_array_equal(kernel, [[1, -1], [-1, 1]])
        np.testing.assert_array_equal(test, [[-7, 7]])
        np.testing.assert_array_equal(readout.balanced(np.array([-2, -1, 0, 1])), [0, 1, 2, 3, 3, 3])
        with self.assertRaises(ValueError):
            readout.balanced(np.array([0, -1, -2]))

    def test_constant_features_tie_at_smallest_c_without_evaluation_targets(self):
        x = np.ones((8, 1), np.float64)
        y = np.array([1, -1, 1, -1] * 2)
        split = readout.split(panel(), "sicv1")
        scores, decisions, choice = readout.calibrate(x, y, np.full((3, 1), 47), split.inner)
        self.assertEqual(choice, {"regression": 1e-7, "classification": 1e-7})
        self.assertEqual(scores.tolist(), [scores[0]] * 3)
        self.assertEqual(decisions.dtype, bool)
        self.assertEqual(tuple(source.spec()["readout"]["C"]), readout.GRID)
        with self.assertRaises(ValueError):
            readout.calibrate(x, np.r_[y, 1], np.ones((3, 1)), split.inner)

    def test_placebo_keeps_speaker_and_script_fixed_for_both_decisions(self):
        rows = panel()
        split = readout.split(rows, "csif")
        output = np.array([3.0, -2.0, -1.0, 8.0])
        with patch.object(readout, "calibrate", return_value=(output, output > 0, {})):
            estimates, decisions, _ = readout.forecast(capsule(len(rows)), rows, split, np.arange(8) - 3)
        self.assertEqual(tuple(estimates), readout.ARMS)
        self.assertEqual(estimates["text"].tolist(), [3.0, -2.0, 3.0, -2.0])
        self.assertEqual(decisions["text"].tolist(), [True, False, True, False])
        self.assertEqual(estimates["gated_shuffled"].tolist(), [-1.0, 8.0, 3.0, -2.0])
        self.assertEqual(decisions["gated_shuffled"].tolist(), [False, True, True, False])
        self.assertFalse(decisions["chance"].any())
