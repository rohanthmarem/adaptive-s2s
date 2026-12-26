import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import action_transfer_contour as contour
import action_transfer_guard as guard


def clock(*widths):
    data = np.zeros((len(widths), 16), np.float32)
    data[:, 0] = np.log1p(np.array(widths) * 32)
    return data


class ContourTest(unittest.TestCase):
    def test_rhythm_unchanged_by_future_other_speaker_or_old_activity(self):
        trace = np.full((2, 400), 120, np.uint8)
        trace[0, 268:280] = 0
        trace[0, 290:293] = 0
        keys = np.array([[0, 307 * 32]])
        timing = clock(20)
        expected = contour.rhythm(trace, keys, timing)
        trace[0, :144] = 15
        trace[1] = 0
        trace[0, 300:] = 0
        np.testing.assert_array_equal(expected, contour.rhythm(trace, keys, timing))
        self.assertEqual(expected.shape, (1, 21))
        self.assertAlmostEqual(expected[0, 0], np.log1p(12), places=5)
        trace[0, 293:299] = 0
        self.assertFalse(np.array_equal(expected, contour.rhythm(trace, keys, timing)))
        with self.assertRaises(ValueError):
            contour.rhythm(trace, np.array([[0, 5 * 32]]), timing)

    def test_short_turn_and_missing_pitch(self):
        x = np.zeros((3, 120, 42), np.float32)
        x[:, :, 36] = -1.0
        x[:, :, 33:36] = 10
        t = clock(4, 8, 500)
        baseline = contour.edge(x, t)
        self.assertTrue(np.isfinite(baseline).all())
        x[:, :, 33:36] = -100
        np.testing.assert_array_equal(baseline, contour.edge(x, t))
        x[0, :110] = 999
        np.testing.assert_array_equal(baseline[0], contour.edge(x, t)[0])
        self.assertEqual(baseline.shape, (3, 112))

    def test_pitch_contour_sign_and_falling_energy(self):
        x = np.zeros((2, 120, 42), np.float32)
        x[:, :, 36] = 1.0
        x[0, :, 33] = np.arange(120) / 5
        x[1, :, 33] = -x[0, :, 33]
        x[:, :, 32] = -np.arange(120) / 20
        y = contour.edge(x, clock(50, 50))
        self.assertGreater(y[0, 15], 0)
        self.assertLess(y[1, 15], 0)
        self.assertLess(y[0, 14], 0)
        self.assertAlmostEqual(y[0, 71], 1.0, places=5)
        self.assertAlmostEqual(y[1, 71], -1.0, places=5)
        self.assertAlmostEqual(y[0, 85], y[1, 85], places=5)

    def test_source_partitions_stable_across_input_order(self):
        src = np.array([str(i // 3) for i in range(111)])
        folds = contour.split(src)
        np.testing.assert_array_equal(folds, contour.split(src[::-1])[::-1])
        self.assertEqual(set(folds), set(range(5)))
        for label in np.unique(src):
            self.assertEqual(len(set(folds[src == label])), 1)
        with self.assertRaises(ValueError):
            contour.split(src[:6])

    def test_conditional_target_and_empirical_priors(self):
        safe = np.array([True, True, False, False, False, False])
        complete = np.array([True, True, True, True, False, False])
        mask, conditional = contour.heads("factor", safe, complete)[1]
        np.testing.assert_array_equal(mask, complete)
        np.testing.assert_array_equal(conditional, safe[complete])
        data = {key: np.arange(6, dtype=np.float32)[:, None] for key in contour.ARCH["factor"]["blocks"]}

        def zero_head(x, target):
            norms = contour.ro.Transform.fit(x)
            return norms, np.zeros_like(norms.scale), 0.0, 2

        with patch.object(contour.ro, "fit_head", side_effect=zero_head):
            idx = np.arange(6)
            model = contour.train("factor", data, safe, complete, idx)
            scores = model.scores(contour.design("factor", data, idx))
            np.testing.assert_allclose(np.exp(scores), np.full(6, safe.mean()))
        with self.assertRaises(ValueError):
            contour.heads("factor", complete, safe)

    def test_pooling_preserves_linear_offset_and_stability(self):
        model = contour.Linear(np.eye(2), np.zeros(2), np.array([1, 1]))
        x = np.array([[1000.0, 1000.0], [-1000.0, 0.0], [0.0, 0.0]])
        values = model.scores([x])
        self.assertTrue(np.isfinite(values).all())
        self.assertAlmostEqual(values[0], 0.0)
        self.assertAlmostEqual(values[-1], -np.log(4))
        with self.assertRaises(ValueError):
            model.scores([x[:, :1]])

    def test_single_decision_matches_batched_during_long_and_short_bursts(self):
        rng = np.random.default_rng(521)
        levels = np.zeros((2, 280), np.uint8)
        levels[0, :15] = 180
        levels[1, 12:212] = rng.integers(108, 199, size=200)
        timings = clock(15, 200)
        keys = np.array([[0, 22 * 32], [1, 219 * 32]])
        x = rng.normal(size=(2, 120, 42)).astype(np.float32)
        fixtures = {
            "raw": contour.draft.pool(x, 4),
            "unit": rng.normal(size=(2, 1280)).astype(np.float32),
            "clock": timings,
            "rhythm": contour.rhythm(levels, keys, timings),
            "edge": contour.edge(x, timings),
        }
        table = SimpleNamespace(
            rows=[{"audio": "example"}], selections=[np.arange(2)], clip_ids=[keys], safe=[True, False]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(contour, "OUT", Path(tmp)),
            patch.object(contour.draft, "FEATURES", Path(tmp)),
        ):
            contour.draft.save(
                contour.draft.cache_path(table.rows[0], "raw"), "example", trace=levels, frames=x
            )
            for name in contour.ARCH:
                width = sum(fixtures[k].shape[1] for k in contour.ARCH[name]["blocks"])
                layers = 2 if contour.ARCH[name]["model"] == "two_stage" else 1
                fit = contour.Linear(
                    rng.normal(size=(layers, width)), np.zeros(layers), np.array([3] * layers)
                )
                saved = Path(tmp) / (name + ".npz")
                contour.draft.save(saved, "example", **fit.arrays())
                result = contour.benchmark(
                    name, table, fixtures, {"sha256": contour.digest(saved), "cut": 0.1}
                )
                self.assertEqual(result["calls"], 2)
                self.assertLess(result["max_abs_difference"], 1e-5)

    def test_refuses_invalid_pause_missing_pool_or_extra_channels(self):
        model = contour.Linear(np.zeros((1, 1597)), np.array([0.0]), np.array([3]))
        replay = contour.DraftReplay("unit_edge", model, None)
        good = bytes([121] * 10 + [0] * 7)
        inputs = {"frames": np.zeros((120, 42)), "timing": clock(10)[0], "levels": good}
        with self.assertRaisesRegex(ValueError, "tick pool"):
            replay.decide(**inputs)
        inputs["unit_pool"] = np.zeros(1280)
        self.assertEqual(replay.decide(**inputs), (0.0, False))
        with self.assertRaisesRegex(ValueError, "observed pause"):
            replay.decide(**(inputs | {"levels": good[:-1] + bytes([100])}))
        with self.assertRaisesRegex(ValueError, "one causal"):
            replay.decide(**(inputs | {"frames": np.zeros((2, 120, 42))}))

    def test_priority_is_low_error_coverage_and_controls_cannot_win(self):
        targets = np.array([True, True, False, False])
        perfect = contour.objective(targets, targets.astype(float))
        blank = contour.objective(targets, np.full(4, 0.5))
        self.assertEqual(perfect["mean_coverage"], 1.0)
        self.assertEqual(blank["mean_coverage"], 0.0)
        rows = dict.fromkeys(contour.ARCH, blank)
        rows["raw"] = perfect
        self.assertEqual(contour.select_name(rows), "edge")
        rows["unit_factor"] = perfect
        self.assertEqual(contour.select_name(rows), "unit_factor")

    def test_selection_is_train_only_and_model_mutation_fails(self):
        source = np.repeat([str(i) for i in range(10)], 4)
        safe = np.tile([True, False, True, False], 10)
        act = np.tile(["complete", "backchannel", "complete", "complete"], 10)
        table = SimpleNamespace(
            part="train", source=source, safe=safe, act=act, report={"decision_digest": "train_only"}
        )

        def fake_features(rows, control):
            self.assertIs(rows, table)
            array = np.arange(40, dtype=np.float32).reshape(40, 1)
            return dict.fromkeys(["clock", "raw", "edge", "rhythm", "unit"], array)

        def dummy(x, target):
            return contour.ro.Transform.fit(x), np.zeros(len(x)), 0.0, 3

        with ExitStack() as context:
            path = Path(context.enter_context(tempfile.TemporaryDirectory()))
            context.enter_context(patch.object(contour, "OUT", path))
            context.enter_context(patch.object(contour, "LOCK", path / "train.json"))
            context.enter_context(patch.dict(sys.modules, {"sklearn": SimpleNamespace(__version__="test")}))
            context.enter_context(patch.object(contour.ro, "fit_head", side_effect=dummy))
            context.enter_context(patch.object(contour, "blocks", side_effect=fake_features))
            context.enter_context(patch.object(contour, "benchmark", return_value={"calls": 1}))
            context.enter_context(patch("builtins.print"))
            decision = context.enter_context(patch.object(contour.ro, "decisions", return_value=table))
            contour.select()
            decision.assert_called_once_with("train")
            expected = contour.digest(contour.LOCK)
            with self.assertRaises(ValueError):
                contour.validate("wrong hash")
            record, models = contour.read_selection(expected)
            self.assertEqual(set(models), set(record["results"]))
            self.assertEqual(json.loads(contour.LOCK.read_text())["selected"], "edge")
            with self.assertRaises(ValueError):
                contour.select()
            (path / "edge.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                contour.validate(expected)
            decision.assert_called_once_with("train")

    def test_contour_guard_tracks_five_seconds_and_lower_cpu_cap(self):
        with (
            patch.object(guard, "snapshot", side_effect=[(2.7, 11), (2.71, 11)]),
            patch.object(guard, "sleep") as pause,
            patch.object(guard.limits, "preflight", return_value=(10.0, 6.2)) as check,
            patch.object(guard.limits, "swap", return_value=(10.0, 900)),
            patch.object(guard, "pressure", return_value=2),
            patch("builtins.print"),
        ):
            self.assertEqual(guard.stable_preflight(True)[0], 10.0)
            check.assert_called_once_with(6.2)
            self.assertGreater(pause.call_args.args[0], 4.7)
        with self.assertRaises(ValueError):
            guard.guard("action_transfer_contour.py", ["select"], 60, 541)

    def test_validation_uses_fixed_model_and_replays_independent_thresholds(self):
        safe = np.tile([True, True, False, False], 6)
        values = np.tile([0.6, 0.4, 0.2, 0.1], 6)
        dev = SimpleNamespace(
            safe=safe,
            source=np.repeat(np.arange(6), 4),
            act=np.tile(["complete", "complete", "incomplete", "complete"], 6),
            reentry=np.tile([False, False, False, True], 6),
            report={"decision_digest": "dev_q", "label_digest": "dev_a"},
        )
        train = {"decision_digest": "train_q", "label_digest": "train_a"}

        def data(table, shuffle):
            self.assertIs(table, dev)
            x = (values[::-1] if shuffle else values)[:, None]
            return dict.fromkeys(["clock", "raw", "edge", "unit", "rhythm"], x)

        models = {}
        for name in [*contour.ARCH, "edge_shuffled"]:
            n = len(contour.ARCH[name.removesuffix("_shuffled")]["blocks"])
            models[name] = contour.Linear(np.ones((1, n)) / n, np.zeros(1), np.ones(1))
        choice = {"selected": "edge", "data": train, "results": {k: {"cut": 0.5} for k in models}}
        with ExitStack() as context:
            folder = Path(context.enter_context(tempfile.TemporaryDirectory()))
            heads = folder / "heads"
            context.enter_context(patch.object(contour, "OUT", folder))
            context.enter_context(patch.object(contour, "HOLD", folder / "validation.json"))
            context.enter_context(patch.object(contour.ro, "HEADS", heads))
            context.enter_context(patch.object(contour, "PLAN", folder / "absent.json"))
            context.enter_context(patch.object(contour, "blocks", side_effect=data))
            context.enter_context(patch.object(contour, "read_selection", return_value=(choice, models)))
            decision = context.enter_context(patch.object(contour.ro, "decisions", return_value=dev))
            context.enter_context(patch("builtins.print"))
            baseline = heads / "development.npz"
            contour.draft.save(baseline, "dev_q", raw=values)
            reference = folder / "action_transfer_draft_dev.json"
            reference.write_text(
                json.dumps(
                    {
                        "development": {
                            "train": train,
                            "dev": dev.report,
                            "dev_scores_sha256": contour.digest(baseline),
                        }
                    }
                )
            )
            context.enter_context(
                patch.dict(contour.CONFIG, {"prior_development_report_sha256": contour.digest(reference)})
            )
            contour.validate("fixed")
            result = json.loads(contour.HOLD.read_text())
            self.assertEqual(result["selected"], "edge")
            self.assertEqual(result["frozen"]["metrics"]["edge"]["coverage"], 0.5)
            self.assertEqual(result["matched"]["metrics"]["edge"]["coverage"], 1.0)
            self.assertEqual(result["matched"]["paired"]["raw"]["coverage"]["delta"], 0.0)
            self.assertFalse(result["matched_coverage_gain_at_cap"])
            decision.assert_called_once_with("dev")
