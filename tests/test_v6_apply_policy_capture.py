import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import v6_apply_policy as model
from scripts import v6_apply_policy_capture as capture
from scripts import v6_apply_policy_run as run
from scripts import v6_apply_policy_score as score


def _panel():
    gold = np.array([0, 1, 2, 2, -1, -1], np.int64)
    pairs = np.arange(len(gold)).reshape(-1, 2)
    roles = np.array(["licensed", "fixed", "exception", "exception", "fixed", "no_rule"])
    signs = np.array([[-1, 1], [1, 1], [1, -1], [1, -1], [1, 1], [0, 0]])
    n = len(gold)
    common = {
        "offsets": np.arange(0, 3 * n + 1, 3, dtype=np.int64),
        "candidates": np.tile(np.array([[-1, 1], [1, 1], [1, -1]], float), (n, 1)),
        "digests": np.arange(32 * n).astype(np.int8).reshape(n, 32),
    }
    baseline = np.zeros((n, 3, len(capture.frozen.model.SELECTORS)))
    baseline[:, 0, :] = 1
    legacy = common | {
        "indices": np.stack([capture.frozen._choices(item) for item in baseline]),
        "scores": np.vstack(baseline),
    }
    evidence = np.zeros((n, 3, len(model.HEADS)))
    evidence[np.arange(n), [0, 1, 2, 2, 1, 0]] = 1
    evidence[:, :, model.HEADS.index("no_request")] = [1, 0, 0]
    presence = np.ones((n, len(model.HEADS)))
    presence[-2:, 0] = -0.5
    audit = {k: v.copy() for k, v in common.items()} | {
        "indices": np.stack([model.choices(values.T, active) for values, active in zip(evidence, presence, strict=True)]),
        "scores": np.vstack(evidence), "presence": presence, "roles": np.ones((n * 3, model.ROLES)),
        "actions": np.tile(np.array([[2, 1], [1, 2], [1, -1]], float), (n, 1)),
    }
    return audit, legacy, gold, signs, roles, pairs


class CaptureTests(unittest.TestCase):
    def test_all_controls_preserve_support_and_perturb_only_the_requested_quantity(self):
        audit, legacy, gold, signs, _, _ = _panel()
        capture.aligned(audit, legacy)
        choices = capture.selections(audit, legacy)
        self.assertEqual(tuple(choices), capture.SELECTORS)
        np.testing.assert_array_equal(choices["matched"], gold)
        np.testing.assert_array_equal(choices["forced_choice"], [0, 1, 2, 2, 1, 0])
        self.assertTrue((choices["last_only"] == 2).all())
        edges = capture.edges(audit, legacy)
        self.assertEqual(tuple(edges), capture.READERS)
        np.testing.assert_array_equal(edges["matched"][:4], signs[:4])
        self.assertFalse(edges["matched"][4:].any())
        self.assertFalse(edges["learned_mode"][4:].any())
        np.testing.assert_array_equal(edges["learned_mode"][1], [-2, 2])
        np.testing.assert_array_equal(edges["no_binding"][0], [2, 2])
        for name in capture.BASELINES:
            np.testing.assert_array_equal(edges[name], np.tile([-1, 1], (len(gold), 1)))

    def test_reject_tampered_choice_endpoints_order_and_nonfinite_roles(self):
        for name, index, value in (
            ("presence", (0, 0), -1), ("indices", (1, 0), 0), ("scores", (0, 0), 0),
            ("digests", (0, 0), 51), ("candidates", (0, 0), 0),
            ("actions", (0, 1), 3), ("roles", (0, 0), np.nan),
        ):
            with self.subTest(name=name):
                audit, legacy, *_ = _panel()
                audit[name][index] = value
                with self.assertRaises(ValueError):
                    capture.aligned(audit, legacy)
        audit, legacy, *_ = _panel()
        with self.assertRaises(ValueError):
            capture.aligned(audit | {"topic": np.ones(6)}, legacy)

    def test_both_delivery_grids_use_the_same_interpolation_and_capture_missingness(self):
        audit, legacy, _, _, _, prompt = _panel()
        p = np.broadcast_to(np.array([0.25, 0.75], np.float32), (2, *prompt.shape, 2))
        mask = np.ones_like(p, bool)
        mask[1, 1, 0, 1] = False
        paired = capture.paired_table(audit, legacy, {"prompt": prompt, "available": mask, "posterior": p})
        arms = {
            k: np.broadcast_to(np.array([0.25, 0.75], np.float32), (2, 2, 2, 2))
            for k in run.prior.CUES
        }
        transfer = capture.transfer_table(audit, legacy, arms | {"topic": np.tile([0, 1], 3)})
        self.assertEqual(set(paired), {*capture.READERS, "uniform", "inverse"})
        self.assertEqual(set(transfer), set(capture.READERS))
        for name in capture.READERS:
            self.assertEqual(set(transfer[name]), set(run.prior.CUES))
            np.testing.assert_array_equal(paired[name]["available"], mask)
            margins = paired[name]["margins"][0]
            self.assertFalse(margins[~mask].any())
            self.assertEqual(margins.dtype, np.dtype(np.float32))
            expected = transfer[name]["matched"][:, 0].reshape(mask.shape)
            np.testing.assert_array_equal(margins[mask], expected[mask])
        np.testing.assert_array_equal(paired["matched"]["margins"][0, 0, 0, 0], [-0.5, 0.5])
        np.testing.assert_array_equal(paired["inverse"]["margins"][0, 0, 0, 0], [0.5, -0.5])
        np.testing.assert_array_equal(paired["uniform"]["margins"][0, 0, 0, 0], [0.0, 0.0])

    def test_single_request_profile_requires_cold_and_cached_decisions_to_be_identical(self):
        encoder = unittest.mock.Mock()
        encoder.stats.side_effect = [{"batches": k} for k in (0, 2, 2)]
        value = model.Decision(0, np.ones(2), np.ones(1), 1.0, np.ones((1, 5)))
        with patch.object(model, "resolve", return_value=value):
            timing = capture.profile(None, None, rows=None, encoder=encoder)
        self.assertEqual(timing["batches"], 2)
        encoder.stats.side_effect = [{"batches": k} for k in (0, 2, 2)]
        altered = model.Decision(0, value.logits, value.scores, 0.5, value.roles)
        with patch.object(model, "resolve", side_effect=[value, altered]), self.assertRaises(ValueError):
            capture.profile(None, None, rows=None, encoder=encoder)


class AuditTests(unittest.TestCase):
    def test_three_panel_replay_binds_every_frozen_margin_before_looking_up_support(self):
        audit, legacy, *_ = _panel()
        arrays, older = {}, {}
        for panel in run.prior.PANELS:
            fields = {k: np.arange(3) for k in run.prior._fields(panel) if k not in legacy}
            previous = legacy | fields
            current = audit | {"base_" + k: v for k, v in legacy.items()} | fields
            arrays.update({f"{panel}__{k}": v for k, v in current.items()})
            older.update({f"{panel}__{k}": v for k, v in previous.items()})
        seal = {"source": "lock", "fit": "lock", "arrays": run.fingerprint(older)}
        with patch.object(run, "committed", return_value=seal), patch.object(run, "sha", return_value="lock"):
            self.assertEqual(run.frozen_replay(arrays), "lock")
            arrays["novel__posterior"] = np.zeros(3)
            with self.assertRaisesRegex(ValueError, "binding"):
                run.frozen_replay(arrays)

    def test_evidence_counts_identifiable_null_and_same_history_controls_once(self):
        audit, legacy, *labels = _panel()
        reference = score.prior.support_report(legacy, *labels)
        report = score.support_report(audit, legacy, *labels, reference)
        scored = report["strata"]["scored"]
        self.assertEqual((scored["n"], scored["identified"], scored["unidentified"]), (5, 4, 1))
        self.assertEqual(scored["both_on_identified_support"], 4)
        self.assertEqual(scored["any_candidate_both"], 5)
        self.assertEqual(scored["mode_matches_on_identified"], 3)
        self.assertEqual(scored["unidentified_both_primary"], 0)
        matched = scored["selectors"]["matched"]
        self.assertEqual(matched["support_wins_P68"], 3)
        self.assertEqual(matched["support_losses_P68"], 0)
        self.assertEqual(matched["correct_support"], 4)
        self.assertEqual(matched["both_endpoints"], 4)
        self.assertEqual(scored["selectors"]["forced_choice"]["both_endpoints"], 5)
        self.assertEqual(scored["paired_endpoint_changes"]["forced_choice"]["losses"], 1)
        histories = report["histories"]
        self.assertEqual([histories[k]["n"] for k in ("same", "different", "unidentified")], [1, 1, 1])
        self.assertEqual(histories["different"]["selectors"]["P68"]["primary_wins"], 1)
        self.assertEqual(histories["same"]["selectors"]["matched"]["both_supports"], 1)
        self.assertEqual(histories["unidentified"]["selectors"]["matched"]["both_supports"], 0)
        self.assertIsNone(report["strata"]["no_rule"]["selectors"]["matched"]["precision_identified"])

    def test_oracle_preserves_unknowns_and_an_unconfirmed_reference_fails(self):
        audit, legacy, gold, *labels = _panel()
        gold[-2] = -1
        audit["presence"][-2, 0] = 0.5
        audit["indices"][-2, 0] = 1
        endpoints = score._oracle(audit, gold)
        np.testing.assert_array_equal(endpoints[-2:], [[1, 1], [0, 0]])
        with self.assertRaises(ValueError):
            score.support_report(audit, legacy, gold, *labels, {})
        reference = score.prior.support_report(legacy, gold, *labels)
        j = model.HEADS.index("no_request")
        audit["indices"][0, j] = 1
        audit["scores"][:3, j] = [0, 1, 0]
        with self.assertRaisesRegex(ValueError, "request-blind"):
            score.support_report(audit, legacy, gold, *labels, reference)

    def test_no_scoring_without_matching_three_panel_blind_proof(self):
        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(run, "VERIFIED", Path(name).resolve() / "verified.json"),
            patch.object(run, "_sealed", return_value=({}, {})),
            patch.object(run, "_proof", return_value={"source": "frozen"}),
            patch.object(run, "unpack") as unpack,
            patch.object(run, "committed", side_effect=AssertionError("premature key or reference access")),
        ):
            with self.assertRaisesRegex(ValueError, "blind replay"):
                score.grade(save=False)
            run.VERIFIED.write_text(json.dumps({"source": "unknown"}))
            with self.assertRaisesRegex(ValueError, "blind replay"):
                score.grade(save=False)
            unpack.assert_not_called()
            run.VERIFIED.write_text(json.dumps({"source": "frozen"}))
            run.verified()
            unpack.assert_called_once_with({})
        self.assertEqual(len(set(run.keys())), len(run.keys()))
        for panel in run.prior.PANELS:
            self.assertIn(f"{panel}__base_scores", run.keys())
            self.assertIn(f"{panel}__presence", run.keys())
        with self.assertRaises(ValueError):
            run.unpack({})

    def test_replay_proof_requires_fresh_numeric_digest_and_matching_forecasts(self):
        values = {"test": np.arange(5)}
        replay = {
            "source": "code", "plan": "plan", "fit": "fit", "p76_replay": "baseline",
            "forecasts": {"p45": "a", "novel": "b", "P59": "c"},
            "cost": {"seconds": 1.0, "peak_rss_bytes": 1024, "encoder": {"pairs": 3, "batches": 1}},
        }
        prediction = replay | {"arrays": run.fingerprint(values)}
        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(run, "VERIFIED", Path(name).resolve() / "verified.json"),
            patch.object(run, "SCORE", Path(name).resolve() / "score.json"),
            patch.object(run, "_sealed", return_value=(values, prediction)),
            patch.object(run, "_predict") as predict,
            patch.object(run, "sha", return_value="forecast_receipt"),
        ):
            for arrays, receipt in (
                ({"test": np.arange(6)}, replay), (values, replay | {"forecasts": {}}),
                (values, replay | {"fit": "new"}),
            ):
                predict.return_value = arrays, receipt
                with self.assertRaisesRegex(ValueError, "replay drift"):
                    run.verify()
                self.assertFalse(run.VERIFIED.exists())
            predict.return_value = values, replay
            run.verify()
            self.assertEqual(json.loads(run.VERIFIED.read_bytes()), run._proof(prediction))
            with self.assertRaises(FileExistsError):
                run.verify()
