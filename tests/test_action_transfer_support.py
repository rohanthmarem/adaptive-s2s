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
import action_transfer_guard as guard
import action_transfer_support as support


class SupportTest(unittest.TestCase):
    def test_control_is_exactly_current_burst_duration_mean_and_peak(self):
        clock = np.zeros((1, 16), np.float32)
        clock[0, 0] = np.log1p(128)
        ids = np.array([[0, 21 * 32]])
        trace = np.zeros((2, 41), np.uint8)
        trace[0, 10:14] = [100, 50, 100, 150]
        initial = support.trigger_strength(clock, trace, ids)
        np.testing.assert_allclose(initial, [[np.log1p(128), 0.5, 0.75]])
        trace[0, :10] = 200
        trace[0, 14:] = 200
        trace[1] = 200
        clock[:, 1:] = 4
        np.testing.assert_array_equal(initial, support.trigger_strength(clock, trace, ids))
        with self.assertRaises(ValueError):
            support.trigger_strength(clock, trace, np.array([[0, 32]]))

    def test_training_reuses_fold_for_scored_and_unscored_members(self):
        src = np.repeat(list("abcde"), 2)
        original = support.c.split(src)
        all_src = np.concatenate([src, np.array(list("ccffi"))])
        expanded = support.allocation(src, all_src, support.identifier(original.tolist()))
        np.testing.assert_array_equal(expanded[: len(src)], original)
        self.assertEqual(expanded[10], expanded[4])
        self.assertEqual(expanded[12], expanded[13])
        with self.assertRaises(ValueError):
            support.allocation(src, all_src, "different")

    def test_floor_preserves_training_true_positives_including_ties(self):
        scores = np.arange(83, dtype=float)
        keep = scores < 80
        self.assertEqual(support.retention_floor(scores, keep, 0.975), 2.0)
        self.assertEqual(support.retention_floor(scores, keep, 1.0), 0.0)
        scores[:3] = 0
        self.assertEqual(support.retention_floor(scores, keep, 0.975), 0.0)
        with self.assertRaises(ValueError):
            support.retention_floor(scores, ~np.ones(83, bool), 0.95)

    def test_wrong_slots_and_unverified_models_fail_closed(self):
        for part, base in (("evaluation", None), ("train", "model"), ("dev", None)):
            with self.assertRaisesRegex(ValueError, "Only validation"):
                support.collect(SimpleNamespace(part=part), base)
        with (
            patch.object(support.ro, "decisions") as loaded,
            self.assertRaisesRegex(ValueError, "Bad support lock"),
        ):
            support.validate("")
        loaded.assert_not_called()

    def test_unknown_gates_kept_out_of_safe_false_and_bounds(self):
        gates = SimpleNamespace(
            observed=np.array([True, False, True, False, False, True]),
            signals=[{}, {"manual_ongoing": True}, {}, {}, {"censored": True}, {}],
        )
        safe = np.array([True, False, True])
        original = np.ones(6, bool)
        accepted = np.array([True, False, False, True, True, True])
        groups = [np.array([0, 1, 2]), np.array([3, 4, 5])]
        weights = np.array([[1, 1], [2, 0], [0, 2]])
        result = support.summarize(original, accepted, gates, safe, groups, weights)
        self.assertEqual(result["retained_true"]["fraction"], 1.0)
        self.assertEqual(result["retained_known_false"]["fraction"], 0.0)
        self.assertAlmostEqual(result["retained_unscored"]["fraction"], 2 / 3)
        self.assertEqual(result["retained_unscored_ongoing"]["after"], 0)
        with self.assertRaisesRegex(ValueError, "expanded"):
            support.summarize(accepted, original, gates, safe, groups, weights)

    def test_fit_uses_only_observability_excludes_censored_and_preserves_sources(self):
        ids = np.repeat(list("abcde"), 5)
        fold = support.c.split(ids)
        observed = np.tile([True, True, False, False, False], 5)
        covered = np.tile([True, True, True, True, False], 5)
        gates = support.AllGates(
            {"strength": np.arange(25)[:, None].astype(np.float32)},
            ids,
            observed,
            covered,
            [],
            None,
            None,
            40,
            "demo",
        )
        seen = []

        def fake(blocks, labels):
            idx = blocks[0].ravel().astype(int)
            self.assertTrue(covered[idx].all())
            np.testing.assert_array_equal(labels, observed[idx])
            seen.append(len(set(ids[idx])))
            return support.ro.Transform.fit(blocks), np.array([1.0]), 0.1, 5

        with (
            tempfile.TemporaryDirectory() as location,
            patch.object(support, "FOLDER", Path(location)),
            patch.object(support.ro, "fit_head", side_effect=fake),
        ):
            outcome = support.estimate("duration_strength", gates, fold, np.ones(10, bool))
            self.assertEqual(seen, [4, 4, 4, 4, 4, 5])
            self.assertEqual(outcome["retained_true_launches"]["rate"], 1.0)
            with self.assertRaisesRegex(ValueError, "population"):
                support.fit(gates, "duration_strength", np.arange(25))

    def test_support_guard(self):
        with (
            patch.object(guard, "snapshot", side_effect=[(2.7, 1), (2.7, 1)]),
            patch.object(guard, "sleep") as pause,
            patch.object(guard, "pressure", return_value=2),
            patch.object(guard.limits, "preflight", return_value=(200, 6.1)) as check,
            patch.object(guard.limits, "swap", return_value=(200, 900)),
            patch("builtins.print"),
        ):
            guard.stable_preflight(True, True)
            check.assert_called_once_with(6.1)
            self.assertGreater(pause.call_args.args[0], 4.7)
        with self.assertRaises(ValueError):
            guard.guard("action_transfer_support.py", ["select"], 60, 545)

    def test_validated_control_only_removes_launches(self):
        root = np.repeat(list("abcde"), 4)
        seen = np.tile([True, True, False, False], 5)
        safe = np.tile([True, False], 5)
        original = np.tile([2.0, -1.0, 1.0, 2.0], 5)
        strength = np.tile([1.0, 1.0, 0.0, 1.0], 5)[:, None]
        edge = np.tile([1.0, 1.0, 0.0, 0.0], 5)[:, None]
        blocks = {"strength": strength, "raw": edge, "rhythm": strength, "edge": edge}
        observed = SimpleNamespace(safe=safe, report={"label_digest": "labels", "decision_digest": "keys"})
        gates = support.AllGates(
            blocks, root, seen, np.ones(20, bool), [{} for _ in range(20)], np.ones(10), original, 80, "all"
        )

        def model(n):
            return support.c.Linear(np.eye(1, n, n - 1), np.zeros(1), np.ones(1))

        heads = {"duration_strength": model(1), "acoustic": model(4)}
        floors = {"results": {key: {"floor": 0.5} for key in heads}}
        name = support.SPEC["base"]
        with ExitStack() as env:
            root_path = Path(env.enter_context(tempfile.TemporaryDirectory()))
            old_path = root_path / "previous.json"
            audit = root_path / "audit.json"
            previous_scores = root_path / "development.npz"
            support.draft.save(previous_scores, "keys", **{name: original[seen]})
            old_path.write_text(
                json.dumps({"data": observed.report, "scores_sha256": support.digest(previous_scores)})
            )
            counts = support.evaluate(observed, gates, None, original > 0.0)
            audit.write_text(json.dumps({"metrics": {name: {"frozen": counts}}}))
            env.enter_context(patch.object(support, "FOLDER", root_path))
            env.enter_context(patch.object(support, "RESULT", root_path / "validation.json"))
            env.enter_context(patch.object(support.c, "OUT", root_path))
            env.enter_context(patch.object(support.c, "HOLD", old_path))
            env.enter_context(patch.object(support.ex, "TARGET", audit))
            env.enter_context(
                patch.dict(
                    support.SPEC,
                    {"original_validation": support.digest(old_path), "exposure": support.digest(audit)},
                )
            )
            env.enter_context(patch.object(support, "load", return_value=(floors, heads)))
            env.enter_context(
                patch.object(
                    support.c,
                    "read_selection",
                    return_value=({"results": {name: {"cut": 0.0}}}, {name: True}),
                )
            )
            env.enter_context(patch.object(support.ro, "decisions", return_value=observed))
            env.enter_context(patch.object(support, "collect", return_value=gates))
            env.enter_context(patch("builtins.print"))
            support.validate("verified")
            result = json.loads(support.RESULT.read_text())
            self.assertEqual(result["tables"]["original"]["launched_unscored"], 10)
            self.assertEqual(result["tables"]["duration_strength"]["launched_unscored"], 5)
            self.assertEqual(result["tables"]["acoustic"]["launched_unscored"], 0)
            self.assertEqual(result["acoustic_minus_duration_strength"]["retained_unscored"]["delta"], -0.5)
