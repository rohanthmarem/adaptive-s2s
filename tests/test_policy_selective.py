import sqlite3
import unittest
from dataclasses import replace

from scripts import policy_confidence_ledger as ledger
from scripts import policy_confidence_panel as panel
from scripts import policy_selective_dev as dev
from scripts import policy_selective_held as held
from scripts import policy_selective_metrics as m


def example(i, code="C", first=0.7, agree=True, region="east"):
    return m.Example((region, i), code, "answer", first, agree)


def rule():
    return {
        "thresholds": {"first": 0.6, "fusion": 0.4, "old": 0.8, "asr": 0.4},
        "fidelity": {"agree": 0.9, "disagree": 0.2, "missing": 0.5},
    }


class CalibrationTest(unittest.TestCase):
    def test_ties_and_discrete_constraint(self):
        self.assertEqual(m.cutoff(range(10), 85), 1)
        self.assertEqual(m.cutoff(range(20), 85), 3)
        self.assertEqual(m.cutoff([1, 2, 3], 85), 1)
        self.assertEqual(m.cutoff([0.1] * 6 + [0.7] * 14, 85), 0.1)
        self.assertTrue(m.decide(example(1, first=0.6), "first", rule()))
        with self.assertRaises(ValueError):
            m.cutoff([], 85)

    def test_pooled_fallback_and_missing(self):
        a = example(1)
        b = example(2, agree=False)
        data = [(a, True), (b, False)]
        rates = m.fidelity(data)
        self.assertEqual(rates["agree"], 2 / 3)
        self.assertEqual(rates["disagree"], 1 / 3)
        self.assertEqual(m.scores(example(4, agree=None), rates)["asr"], 0.5)
        for samples in ([(a, False), (b, True)], [(a, False)]):
            pooled = m.fidelity(samples)
            self.assertEqual(pooled["agree"], pooled["disagree"])
            self.assertTrue(pooled["pooled"])

    def test_no_label_or_reader_leak(self):
        a, b = example(1), example(1, "W", agree=False)
        other = [(example(1, region="west"), True), (example(2, agree=False), False)]
        before = m.crossfit([(a, True), (b, False)] + other)
        after = m.crossfit([(a, False), (b, True)] + other)
        self.assertEqual(before[:2], after[:2])
        self.assertEqual(before[0][1]["asr"], 2 / 3)
        self.assertEqual(before[1][1]["asr"], 1 / 3)
        for name in held.POLICIES:
            self.assertEqual(m.decide(a, name, rule()), m.decide(replace(a, code="W"), name, rule()))

    def test_calibration_uses_only_correct_thresholds(self):
        rows = [(example(i, first=i / 10, agree=i % 2 == 0), i % 2 == 0) for i in range(10)]
        baseline = m.calibrate(rows, 85, 0.3)
        noisy = m.calibrate(rows + [(example(11, "W", first=1.0), True)], 85, 0.3)
        self.assertEqual(baseline["thresholds"]["first"], 0.1)
        self.assertEqual(noisy["thresholds"]["first"], 0.1)
        self.assertEqual(baseline["crossfit_counts"]["first"]["C"], 9)
        with self.assertRaises(ValueError):
            m.calibrate([(example(i, "W"), True) for i in range(3)], 85, 0.3)

    def test_review_hides_arm_and_multiplicity(self):
        clips = [{"row": 1, "key": "a", "question": "digest"}]
        responses = {
            (name, "a"): {"status": "ok", "answer": "reply", "first": 0.6}
            for name in ("literal", "factual")
        }
        view = dev.make_mask(clips, responses, {1: {"prompt": "q", "reference": "r"}})
        self.assertEqual(list(view.values()), [["q", "r", "reply"]])
        self.assertEqual(list(dev.assign(view, " w ").values()), ["w"])
        for invalid in ("C C", "F", "G", "X", ""):
            with self.assertRaises(ValueError):
                dev.assign(view, invalid)


class DiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            example(1, "W", 0.9, False), example(2, first=0.55),
            example(3, first=0.8), m.Example(("east", 1), "I", "protected", None, None),
            m.Example(("east", 2), "N", "abstention", 0.8, False),
            m.Example(("east", 3), "F", "failure", 0, None),
        ]

    def test_protected_bounds_preserve_other_codes_and_denominators(self):
        result = held.summarize(self.rows, rule())
        arms = result["arms"]
        self.assertEqual(arms["baseline"]["emitted"], 4)
        self.assertEqual(arms["old"]["emitted"], 2)
        self.assertEqual(arms["fusion"]["emitted"], 2)
        self.assertEqual(arms["fusion"]["if_protected_emitted"]["emitted"], 3)
        self.assertEqual(arms["fusion"]["counts"], {"C": 2, "G": 2, "N": 1, "F": 1})
        self.assertEqual(arms["first"]["wrong_all"], 1 / 6)
        self.assertEqual(arms["first"]["wrong_per_proposal_emitted"], 1 / 2)
        self.assertEqual(arms["first"]["if_protected_emitted"]["wrong_per_proposal_emitted"], 1 / 3)
        self.assertEqual(arms["first"]["matched_uniform_expected"], {"C": 1, "W": 0.5})
        self.assertEqual(result["fusion_minus"]["first"]["C_gained"], 1)
        self.assertEqual(result["fusion_minus"]["first"]["W_lost"], 1)

    def test_cluster_sampling_is_reproducible(self):
        config = {"seed": 1, "draws": 40}
        data = self.rows + [example(1, region="west")]
        result = held.sensitivity(data, rule(), config)
        self.assertEqual(result, held.sensitivity(data, rule(), config))
        self.assertEqual(result["readers"], 4)
        self.assertEqual(result["bootstrap"]["fusion_retention"]["interval"], [1.0, 1.0])
        self.assertEqual(held.interval([None]), {"valid": 0, "interval": None})

    def test_protected_value_is_never_selected(self):
        jobs = [
            ledger.Request("skip", "factual", "input", None),
            ledger.Request("skip", "literal", "input", None),
            ledger.Request("ok", "factual", "", None),
        ]
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE attempts(n, identity, sent, digest, result TEXT)")
        for i, job in enumerate(jobs):
            body = panel.packed(ledger.empty_result(job, "asr_failure") | {"seconds": 0.0})
            db.execute("INSERT INTO attempts VALUES(?,?,?,?,?)", (
                i, panel.digest(panel.packed(job.identity())), int(bool(job.body)), panel.digest(body), body,
            ))
        db.execute("UPDATE attempts SET result=cast(x'ff' as text) WHERE n<2")
        selected = list(held._unprotected_predictions(db, jobs, {"skip", "ok"}, "skip"))
        self.assertEqual([k for k, _ in selected], ["ok"])
        for column in ("identity", "digest"):
            with self.subTest(column=column):
                db.execute("SAVEPOINT change")
                db.execute(f"UPDATE attempts SET {column}='changed' WHERE n=2")
                with self.assertRaises(ValueError):
                    list(held._unprotected_predictions(db, jobs, {"skip", "ok"}, "skip"))
                db.execute("ROLLBACK TO change")
        with self.assertRaises(ValueError):
            list(held._unprotected_predictions(db, jobs, {"skip", "ok"}, "unknown"))
