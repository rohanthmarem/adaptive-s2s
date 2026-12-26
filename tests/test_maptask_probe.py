from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.maptask_probe import (
    Row,
    design,
    fit,
    fit_predict,
    load_features,
    margins,
    objective,
    standardize,
)


class DesignTests(unittest.TestCase):
    def test_only_training_vocabulary_no_speaker_or_duration_in_words(self):
        a = Row("a", "g", 6000, "did it", 1)
        b = Row("b", "f", 9000, "did it", 0)
        c = Row("c", "f", 4200, "now", 0)
        words, learned = design([a, b], "text")
        self.assertTrue(np.array_equal(*words.toarray()))
        n = len(learned)
        held, _ = design([c], "text", learned)
        self.assertEqual(held.nnz, 0)
        self.assertEqual(len(learned), n)
        for mode in ("role", "duration", "text_duration_role"):
            matrix, _ = design([a, b], mode)
            self.assertFalse(np.array_equal(*matrix.toarray()))

    def test_feature_scaling_frozen_on_training_set(self):
        matrix = np.array([[1, 4], [3, 4]], dtype=np.float32)
        params = standardize(matrix)
        np.testing.assert_allclose(matrix, [[-(8**0.5), 0], [8**0.5, 0]])
        held = np.array([[2, 4], [13, 4]], dtype=np.float32)
        standardize(held, params)
        np.testing.assert_allclose(held, [[0, 0], [6 * 8**0.5, 0]])

    def test_sparse_and_dense_objective_gradient(self):
        rng = np.random.default_rng(23)
        rows = [Row(str(i), "f", 2000 + i, "ok", int(i % 2)) for i in range(18)]
        labels = np.array([r.label for r in rows])
        weights = rng.random(len(rows))
        sparse, _ = design(rows, "text_duration_role")
        matrix = rng.normal(size=(len(rows), 4)).astype(np.float32)
        coefs = rng.normal(size=sparse.shape[1] + matrix.shape[1] + 1)
        direction = rng.normal(size=len(coefs))
        args = sparse, matrix, labels, weights
        grad = objective(coefs, *args)[1]
        eps = 1e-3
        high = objective(coefs + eps * direction, *args)[0]
        low = objective(coefs - eps * direction, *args)[0]
        self.assertAlmostEqual((high - low) / (2 * eps), float(direction @ grad), delta=0.003)

    def test_fit_class_balance_intercept_and_acoustic_separation(self):
        rows = [Row(str(i), "g", 6000, "yes", int(i < 2)) for i in range(10)]
        labels = np.array([r.label for r in rows])
        sparse, _ = design(rows, "text")
        coef, _ = fit(sparse, None, labels)
        np.testing.assert_allclose(margins(coef, sparse, None), 0, atol=1e-7)
        dense = (2 * labels[:, None] - 1).astype(np.float32)
        coef, stats = fit(sparse, dense, labels)
        self.assertTrue(stats["success"])
        np.testing.assert_array_equal(margins(coef, sparse, dense) > 0, labels)
        with self.assertRaises(ValueError):
            fit(sparse, None, labels * 0)


class FileTests(unittest.TestCase):
    def test_npz_selected_rows_train_and_fail_closed_on_mismatch(self):
        rows = [Row(f"{i:03}", "f", 2600, "okay", None) for i in range(258)]
        arr = np.arange(len(rows) * 168, dtype=np.float32).reshape(len(rows), 168)
        keep = np.array([0, 127, 128, 252, 257])
        fields = {
            "ids": [r.id for r in rows],
            "features": arr,
            "length": np.ones(len(rows), dtype=np.int64),
            "manifest": "M",
            "encoder": "E",
            "frontend": "F",
            "schema": 1,
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frames.npz"
            np.savez_compressed(path, **fields)
            matrix, rev = load_features(path, "frames", rows, "M", keep)
            np.testing.assert_array_equal(matrix, arr[keep])
            self.assertEqual(rev, ("E", "F"))
            for name, value in (
                ("ids", fields["ids"][::-1]),
                ("length", fields["length"] + 1),
                ("manifest", "bad"),
                ("encoder", ""),
                ("schema", 0),
                ("features", arr.astype(np.float64)),
                ("features", arr.T),
                ("features", np.full_like(arr, np.nan)),
            ):
                with self.subTest(field=name), self.assertRaises(ValueError):
                    np.savez(path, **{**fields, name: value})
                    load_features(path, "frames", rows, "M", keep)

    def test_fit_and_predict_sealed_without_reading_test_labels(self):
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.maptask_probe.WORK", Path(tmp)):
            for part in ("train", "test"):
                folder = Path(tmp) / part
                folder.mkdir()
                info = {
                    "part": part,
                    "counts": {"moves": 8},
                    "sha256": {"manifest": part, "labels": "sealed"},
                }
                items = {
                    "metadata": [{"id": str(i), "role": "g", "frames": 6800} for i in range(8)],
                    "neutral": [{"id": str(i), "text": "right"} for i in range(8)],
                    "manifest": [{"id": str(i)} for i in range(8)],
                }
                if part == "train":
                    items["labels"] = [
                        {"id": str(i), "target": int(i % 2) if i < 6 else None} for i in range(8)
                    ]
                for key, table in items.items():
                    blob = "\n".join(map(json.dumps, table)).encode()
                    (folder / (key + ".jsonl")).write_bytes(blob)
                    info["sha256"][key] = hashlib.sha256(blob).hexdigest()
                (folder / "integrity.json").write_text(json.dumps(info))
                feats = Path(tmp) / "embeddings" / part
                feats.mkdir(parents=True)
                arr = np.zeros((8, 168), dtype=np.float32)
                arr[1::2, 0] = 1
                np.savez(
                    feats / "frames.npz",
                    ids=[str(i) for i in range(8)],
                    features=arr,
                    length=np.full(8, 4, dtype=np.int64),
                    manifest=info["sha256"]["manifest"],
                    encoder="shared",
                    frontend="F",
                    schema=1,
                )
            out, _ = fit_predict("test", "target", "frames")
            self.assertEqual(out["stats"]["train_n"], 6)
            self.assertEqual(out["stats"]["held_n"], 8)
            self.assertEqual([x > 0 for x in out["scores"].values()], [False, True] * 4)
            self.assertEqual(out, fit_predict("test", "target", "frames")[0])
            timed, metrics = fit_predict("test", "target", "frames", latency=True)
            self.assertEqual(timed, out)
            self.assertEqual(metrics["interactive"]["n"], 8)
            self.assertGreater(metrics["interactive"]["p50"], 0)
            self.assertGreaterEqual(metrics["interactive"]["p95"], metrics["interactive"]["p50"])
