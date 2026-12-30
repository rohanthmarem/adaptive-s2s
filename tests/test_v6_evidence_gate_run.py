from dataclasses import replace
from unittest import TestCase, mock

import numpy as np

from scripts import v6_evidence_gate as model
from scripts import v6_evidence_gate_grade as grade
from scripts import v6_evidence_gate_run as run


class ForecastTests(TestCase):
    def test_interleaved_all_routes(self):
        real = model.Gate((), np.ones(1))
        sham = model.Gate((), -np.ones(1))
        reply = model.surface.Reply("", True, (), (0,), (-1,), (12, 13, 14))
        with mock.patch.object(model, "generate", return_value=reply) as call:
            values = run.forecasts(
                None, {"true": real, "permuted": sham}, {"p45": ("turn", "turn two")}
            )
        self.assertEqual(len(values), 2 * len(run.capture.layout("p45", 2)))
        self.assertEqual(call.call_count, 4 * len(run.capture.views("p45")))
        seen = [c.args[2:] for c in call.call_args_list]
        self.assertEqual(seen[0], ("turn", "span", -1))
        self.assertIn(("turn two", "no_action", 0), seen)
        self.assertEqual(seen.count(("turn", "span", 1)), 2)

    def test_sign_and_token_change_fails_replay(self):
        r = model.surface.Reply("", True, (), (0,), (-1,), (8, 9, 10))
        run.check_reply(r, replace(r, timings_ns=(11, 12, 13)))
        for change in (
            {"text": "."},
            {"stopped": False},
            {"operations": (1, 0)},
            {"selected": (0,)},
            {"sources": (0,)},
        ):
            with self.assertRaises(ValueError):
                run.check_reply(r, replace(r, **change))

    def test_no_facts_joined_in_fit(self):
        with (
            mock.patch.object(run.teacher, "training", return_value=((), (), ())),
            self.assertRaises(ValueError),
        ):
            run.fit()

    def test_missing_topic_count(self):
        primary = np.zeros(32, bool)
        with self.assertRaises(ValueError):
            grade.paired(primary, primary, np.arange(30).reshape(10, 3))

    def test_gains_are_paired_not_net(self):
        ix = np.arange(64).reshape(32, 2)
        a, b = np.zeros((2, 64), bool)
        a[0::2], b[1::2] = True, True
        delta = grade.paired(a, b, ix)
        self.assertEqual((delta["gains"], delta["losses"]), (32, 32))
        self.assertEqual(delta["rows"]["low"], 0)

    def test_gate_confusion_reports_false_permissions(self):
        examples = ("option one", "nothing known")
        result = grade.confusion(model.Gate((), np.ones(1)), examples, [True, False])
        self.assertEqual(
            result, {"available": 1, "absent": 1, "false_veto": 0, "false_permit": 1}
        )
        with self.assertRaises(ValueError):
            grade.confusion(model.Gate((), np.ones(1)), examples, [True])
