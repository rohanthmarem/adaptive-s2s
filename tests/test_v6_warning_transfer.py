import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import run_v6_warning_transfer as runner
from scripts.v6_turn_warning_data import CFG, Corpus, sha
from scripts.v6_turn_warning_model import SPECS, rolling, workspace
from scripts.v6_turn_warning_score import evaluate
from scripts.v6_warning_transfer import (
    SPEC,
    calibration,
    check_controls,
    compare,
    forecasts,
    replay,
    substitute,
    voice_indices,
)


def synthetic():
    rng = np.random.default_rng(327)
    day = np.repeat(np.arange(7), 12)
    call = np.repeat(np.arange(21), 4)
    target = np.tile([0, 0, 1, 1], 21)
    target[3::8] = -3
    blocks = {
        k: rng.normal(size=(len(day), 2)) for spec in SPECS.values() for k in spec
    }
    blocks["words"] /= np.linalg.norm(blocks["words"], axis=1, keepdims=True)
    data = Corpus(
        day,
        call,
        target,
        np.tile([0, 1, 0, -1], 21),
        day % 2 == 0,
        np.arange(len(day)) % 4 == 0,
        blocks,
    )
    values = rng.normal(size=(len(day), 3))
    return substitute(data, values), {
        "continued": values,
        "wide": rng.normal(size=values.shape),
    }


class LockTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.lock = {"index": SPEC["index"], "predictions": {}, "sources": {}}
        self.values = np.zeros(SPEC["schema"]["pred"])
        self.save("continued", self.values)
        self.save("wide", self.values + 1)

    def save(self, name, values, **changes):
        spec = SPEC["arms"][name]
        key = spec["checkpoint_key"]
        self.lock["sources"][key] = ("a" if name == "wide" else "b") * 64
        path = self.folder / spec["file"]
        fields = {
            "pred": values,
            "inputs": json.dumps(self.lock["sources"]),
            "index": SPEC["index"],
        }
        np.savez(path, **(fields | changes))
        self.lock["predictions"][name] = sha(path)

    def test_lock_precedes_labels_and_requires_both_checkpoint_digests(self):
        manifest = self.folder / "manifest.json"
        manifest.write_text(json.dumps(self.lock))
        with (
            patch("scripts.v6_warning_transfer.CACHE", self.folder),
            patch("scripts.v6_warning_transfer.read", side_effect=AssertionError),
            patch.object(runner, "provenance", return_value={}),
        ):
            saved = runner.worker("lock", manifest)
        self.assertEqual(saved["manifest_sha256"], sha(manifest))
        self.assertEqual(saved["pair"], self.lock | {"identical_values": False})
        self.lock["sources"]["fit_continued.pt"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "Wrong checkpoint"):
            forecasts(self.folder, self.lock)

    def test_content_changes_and_bad_indices_fail_closed(self):
        sealed = deepcopy(self.lock)
        self.save("wide", self.values + 2)
        with self.assertRaisesRegex(ValueError, "Input digest mismatch"):
            forecasts(self.folder, sealed)
        self.save("wide", self.values, index="wrong")
        with self.assertRaisesRegex(ValueError, "Stale index"):
            forecasts(self.folder, self.lock)
        self.save("wide", self.values, inputs=json.dumps({"other.pt": "b" * 64}))
        with self.assertRaisesRegex(ValueError, "Wrong checkpoint"):
            forecasts(self.folder, self.lock)

    def test_no_dropping_bad_rows_or_hiding_a_null(self):
        for invalid in (
            self.values[:-1],
            self.values.astype(int),
            self.values + np.nan,
        ):
            self.save("wide", invalid)
            with self.assertRaisesRegex(ValueError, "Bad forecast"):
                forecasts(self.folder, self.lock)
        self.save("wide", self.values)
        self.assertTrue(forecasts(self.folder, self.lock)[0]["identical_values"])

    def test_write_once_and_uncommitted_lock_block_evaluation(self):
        path = self.folder / "lock.json"
        path.write_text("{}")
        with (
            patch.object(runner, "LOCK", path),
            patch.object(runner, "command", return_value="dirty"),
            patch("scripts.v6_warning_transfer.read", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(SystemExit, "Commit both"):
                runner.worker("study")
            with (
                patch.object(runner.sys, "platform", "darwin"),
                self.assertRaisesRegex(SystemExit, "Write-once"),
            ):
                runner.main(["lock", "unused"])

    @unittest.skipUnless(
        os.environ.get("WARNING_FULL_SYNTHETIC") == "1", "guarded size check"
    )
    def test_full_shape_synthetic_handoff(self):
        rng = np.random.default_rng(625)
        for name in SPEC["arms"]:
            self.save(name, rng.standard_normal(self.values.shape))
        manifest = self.folder / "manifest.json"
        manifest.write_text(json.dumps(self.lock))
        lock = self.folder / "locked.json"
        n = CFG["known"]["current_voice_clips"]
        days = np.repeat(
            np.arange(7), CFG["partition"]["voice_calls_before_outcome_censoring"]
        )
        call = np.arange(n) * len(days) // n
        first = np.r_[True, np.diff(call) != 0]
        label = rng.integers(-1, 2, n)
        widths = {"log": 47, "words": 384, "cheap": 76, "cheap_history": 44}
        blocks = {
            k: rng.standard_normal(
                (n, widths.get(k, 8)), dtype=np.float32 if k == "words" else np.float64
            )
            for k in sorted({k for spec in SPECS.values() for k in spec})
        }
        blocks["words"] /= np.linalg.norm(blocks["words"], axis=1, keepdims=True)
        data = Corpus(
            days[call],
            call,
            label,
            rng.integers(-1, 2, n),
            rng.random(n) > 0.2,
            first,
            blocks,
        )
        data = substitute(data, rng.standard_normal((n, 3)))
        results = {}
        for mode in ("expanding", "transport"):
            rows, folds, _ = rolling(data, mode == "transport", workspace(data.blocks))
            results[mode] = evaluate(data, rows) | {"folds": folds}
        baseline = json.loads(json.dumps(results, allow_nan=False))

        def fixture(arrays):
            return data, {k: v[:n] for k, v in arrays.items()}, baseline

        with (
            patch("scripts.v6_warning_transfer.CACHE", self.folder),
            patch("scripts.v6_warning_transfer.read", side_effect=AssertionError),
            patch("scripts.v6_warning_transfer.matched_corpus", side_effect=fixture),
            patch.object(runner, "LOCK", lock),
            patch.object(runner, "command", return_value=""),
        ):
            lock.write_text(json.dumps(runner.worker("lock", manifest)))
            prior = json.loads(json.dumps(runner.worker("study"), allow_nan=False))
            self.assertEqual(prior, runner.worker("verify"))
            self.assertEqual(prior["lock_sha256"], sha(lock))


class TransferTests(unittest.TestCase):
    def test_indexed_replay_must_keep_both_prior_forecast_digests_and_manifest(self):
        original = {"pair": {"continued": "a", "wide": "b"}, "manifest_sha256": "c"}
        runner.same_forecasts(original | {"guard": {}}, original)
        for changed in ({"pair": {"continued": "a", "wide": "z"}}, {"manifest_sha256": "d"}):
            with self.assertRaisesRegex(ValueError, "Forecasts changed"):
                runner.same_forecasts(original | changed, original)

    def test_voice_filter_matches_index_not_log_order(self):
        def row(t, status, medium):
            return {0: "7", 3: status, 25: medium, 47: str(t)}

        meta = [{"call": 7, "turn": i} for i in [0, 1, 3, 4]]
        rows = [
            row(4, "no match", "voice"),
            row(3, "complete", ""),
            row(2, "no input", "voice"),
            row(1, "complete", "dtmf"),
            row(0, "complete", "voice"),
        ]
        np.testing.assert_array_equal(voice_indices(meta, rows), [0, 3])
        outside = row(4, "complete", "voice") | {0: "8"}
        np.testing.assert_array_equal(voice_indices(meta, [outside, *rows]), [0, 3])
        for broken in (rows + rows[:1], rows + [row(5, "complete", "voice")]):
            with self.assertRaisesRegex(ValueError, "Incomplete voice join"):
                voice_indices(meta, broken)

    def test_voice_history_and_lag_change_without_touching_controls(self):
        data, arrays = synthetic()
        pred = arrays["wide"]
        result = substitute(data, pred)
        blocks = result.blocks
        np.testing.assert_array_equal(blocks["joint"][:, :3], pred)
        np.testing.assert_array_equal(blocks["joint"][:, 3], pred[:, 1] - pred[:, 0])
        np.testing.assert_array_equal(blocks["lag"][data.first], 0)
        np.testing.assert_array_equal(blocks["joint_past"][data.first], 0)
        np.testing.assert_array_equal(blocks["joint"][data.first, 4:], 0)
        np.testing.assert_allclose(blocks["joint_past"][2, 4:7], pred[:2].mean(axis=0))
        np.testing.assert_allclose(
            blocks["lag"][2, 4:7], pred[1] - pred[:2].mean(axis=0)
        )
        for k in data.blocks.keys() - {"lag", "joint", "joint_past"}:
            self.assertIs(blocks[k], data.blocks[k])
        pred[2:] += 100
        changed = substitute(data, pred)
        for key in ("lag", "joint_past"):
            np.testing.assert_array_equal(changed.blocks[key][:3], blocks[key][:3])
        self.assertFalse(np.array_equal(changed.blocks["joint"][2], blocks["joint"][2]))

    def test_equal_calls_and_boundary_calibration(self):
        r = calibration(
            np.array([0, 1, 1, 1]),
            np.array([1, 0, 0, 0]),
            np.array([1 / 3, 0.1, 0.1, 0.1]),
        )
        self.assertAlmostEqual(r["mean_forecast"], (1 / 3 + 0.1) / 2)
        self.assertAlmostEqual(r["mean_observed"], 0.5)
        self.assertAlmostEqual(
            r["absolute_calibration_error_fixed_bins"], (2 / 3 + 0.1) / 2
        )
        self.assertAlmostEqual(r["bins"][3]["mass"], 0.5)
        self.assertAlmostEqual(r["bins"][1]["mass"], 0.5)
        self.assertIsNone(r["bins"][2])

    def test_control_fingerprints_membership_and_full_replay_are_mandatory(self):
        report = {
            "forecast_fingerprint": {"joint": "a", "base": "b"},
            "folds": [{"fit_calls": 1}],
            "panels": {"all": {"scored": 3}},
            "censoring": {"excluded": {}},
        }
        varied = deepcopy(report)
        varied["forecast_fingerprint"]["joint"] = "new"
        check_controls(varied, report, False)
        with self.assertRaisesRegex(ValueError, "Original replay"):
            check_controls(varied, report, True)
        varied["forecast_fingerprint"]["base"] = "new"
        with self.assertRaisesRegex(ValueError, "Control changed"):
            check_controls(varied, report, False)
        with self.assertRaisesRegex(ValueError, "Changed split"):
            check_controls(report | {"folds": [{"fit_calls": 2}]}, report, False)
        with self.assertRaisesRegex(ValueError, "Panel drift"):
            check_controls(report | {"panels": {"all": {"scored": 2}}}, report, False)

    def test_contrasts_and_censored_alerts_have_correct_orientation(self):
        data, _ = synthetic()
        flat = np.full(len(data.target), 0.5)
        sharp = np.where(data.target == 1, 0.8, 0.2)
        rows = {k: flat for k in ["joint", "lag", "base", "log_history_words", "past"]}
        tables = {"original": rows, "continued": rows, "wide": rows | {"joint": sharp}}
        result = compare(data, tables, 100)
        full = result["panels"]["all"]
        gain = full["wide_over_continued"]["brier_reduction"]
        self.assertAlmostEqual(gain["estimate"], 0.21)
        np.testing.assert_allclose(gain["paired95"], [0.21, 0.21])
        self.assertAlmostEqual(
            full["wide_minus_continued_current_over_lag_brier_gain"]["estimate"], 0.21
        )
        self.assertGreater(
            full["wide_over_continued"]["net_value_gain_per100"]["estimate"], 0
        )
        self.assertEqual(
            result["wide_vs_continued_censoring"]["unobserved_alerts"]["wide"], 0
        )
        flat[0] = np.nan
        with self.assertRaisesRegex(ValueError, "Different coverage"):
            compare(data, tables, 100)

    def test_full_synthetic_calendar_replay_with_swapped_arms(self):
        data, arrays = synthetic()
        frozen = {}
        with patch.dict(CFG["partition"], voice_test_calls=15, voice_transport_calls=9):
            for mode in ("expanding", "transport"):
                rows, folds, _ = rolling(
                    data, mode == "transport", workspace(data.blocks)
                )
                frozen[mode] = evaluate(data, rows, 128) | {"folds": folds}
            report = replay(data, arrays, frozen, 128)
            reversed_report = replay(
                data,
                {"wide": arrays["continued"], "continued": arrays["wide"]},
                frozen,
                128,
            )
        json.dumps(report, allow_nan=False)
        self.assertFalse(report["decision"]["selected"])
        self.assertFalse(report["decision"]["live"])
        for mode, expected in frozen.items():
            results = report[mode]
            self.assertEqual(
                results["replacements_in_joint_slot"]["continued"], expected
            )
            for field in [
                "brier_reduction",
                "net_value_gain_per100",
                "log_loss_reduction",
            ]:
                pair = results["panels"]["all"]["wide_over_continued"][field]
                reverse = reversed_report[mode]["panels"]["all"]["wide_over_continued"][
                    field
                ]
                self.assertAlmostEqual(pair["estimate"], -reverse["estimate"])
                np.testing.assert_allclose(
                    pair["paired95"], -np.array(reverse["paired95"])[::-1]
                )
