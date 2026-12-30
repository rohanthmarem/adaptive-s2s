import json
import unittest

from scripts import policy_spokenwoz_link_audit as legacy
from scripts import policy_spokenwoz_transfer_capture as capture
from scripts import policy_spokenwoz_transfer_data as study
from scripts import policy_spokenwoz_transfer_score as score

if __package__:
    from .test_policy_spokenwoz_transfer import DEV, apply, bank, dialogue
else:
    from test_policy_spokenwoz_transfer import DEV, apply, bank, dialogue


def archive(book, row, alter=None):
    summary, cells, _ = apply(book, row)
    records = {}
    for cell in cells:
        completed = cell.memory[1:]
        native = [(1,) if text.startswith("In ") else (0,) for _, text in completed]
        selected = next((i for i, (key, _) in enumerate(completed, 1)
                         if key == ("Area?" if cell.query == DEV[0] else "Food?")), 0)
        routes = dict.fromkeys(study.SELECTORS, selected)
        if alter:
            alter(cell, routes)
        records[cell] = capture.record(cell, routes, native, dict.fromkeys(study.DIRECT, ()), "a" * 64)
    return summary, records


class ScoreTests(unittest.TestCase):
    def grade(self, row, split="dev", histories=None, alter=None):
        book = bank()
        expected, records = archive(book, row, alter)
        frame, result = score.evaluate([("held", row)], split, book, histories or set(), records)
        self.assertEqual(frame, expected)
        self.assertNotIn("Italian", json.dumps(result))
        return result

    def test_oracle_only_on_score_and_not_an_alternative_in_primary(self):
        def stale(cell, routes):
            if len(cell.memory) == 3 and cell.query == DEV[0]:
                routes["linked"] = 2

        q = self.grade(dialogue(), alter=stale)["quartet"]
        panel = q["all_state"]
        self.assertEqual(panel["n"], 1)
        self.assertEqual(set(panel["arms"]), set(study.SELECTORS + study.DIRECT))
        linked = panel["arms"]["linked"]
        self.assertEqual(linked["strict"]["success"], 0)
        self.assertEqual(linked["both_acquisitions"]["success"], 1)
        self.assertEqual(linked["retain_given_both"]["n"], 1)
        self.assertEqual(linked["retain_given_both"]["success"], 0)
        self.assertEqual(q["routing"]["arms"]["linked"]["strict"]["success"], 0)
        self.assertEqual(q["oracle"]["strict"]["success"], 1)
        self.assertEqual(q["high_bar"]["minimum_gain_interval"], [-1.0, -1.0])
        self.assertEqual(q["recoverable"]["n"], 1)

    def test_structural_routing_success_cannot_turn_an_unrecoverable_span_into_a_success(self):
        row = dialogue()
        row["log"][2]["dialog_act"] = {}
        result = self.grade(row)
        q = result["quartet"]
        self.assertEqual(q["all_state"]["n"], 1)
        self.assertEqual(q["all_state"]["arms"]["linked"]["strict"]["success"], 0)
        self.assertEqual(q["routing"]["arms"]["linked"]["strict"]["success"], 1)
        self.assertEqual(q["copyable"]["n"], 0)
        self.assertEqual(q["oracle"]["strict"]["success"], 0)
        self.assertEqual(result["status"], "feasibility_only")
        self.assertFalse(result["promotion"])

    def test_missing_donor_retains_denominator_and_no_native_fallback(self):
        row = dialogue((DEV[0], "Food?"))
        result = self.grade(row)
        q = result["quartet"]
        for panel in ("all_state", "routing", "copyable", "unseen"):
            self.assertEqual(q[panel]["n"], 1)
            self.assertFalse(q[panel]["arms"]["linked"]["strict"]["success"])
        self.assertEqual(q["all_state"]["arms"]["linked"]["cells"]["first"]["invalid"], 1)
        self.assertEqual(q["recoverable"]["n"], 0)
        self.assertEqual(result["singleton"]["all_state"]["n"], 2)
        self.assertEqual(result["singleton"]["all_state"]["arms"]["linked"]["strict"]["success"], 1)

    def test_unknown_and_actual_failure_do_not_change_assignment_or_reduce_false_support(self):
        empty = self.grade(dialogue(filled=False))
        self.assertEqual(empty["quartet"]["routing"]["n"], 1)
        self.assertEqual(empty["quartet"]["all_state"]["n"], 0)
        negative = empty["singleton"]["unchanged_empty"]
        self.assertEqual(negative["n"], 1)
        self.assertEqual(negative["arms"]["linked"]["cells"]["new"]["false_support"], 1)
        row = dialogue()
        book = bank()
        _, table = archive(book, row)
        held = next(c for c in table if len(c.memory) == 3 and c.query == DEV[1])
        table[held] = capture.invalid("alignment")
        _, panel = score.evaluate([("held", row)], "dev", book, set(), table)
        self.assertEqual(panel["quartet"]["all_state"]["n"], 1)
        self.assertEqual(panel["quartet"]["recoverable"]["n"], 0)
        self.assertEqual(panel["quartet"]["all_state"]["arms"]["linked"]["cells"]["second"]["invalid"], 1)
        del table[held]
        with self.assertRaises(ValueError):
            score.evaluate([("held", row)], "dev", book, set(), table)

    def test_previous_unseen_histories_ignore_query_replacements(self):
        seen = legacy.Cell(((None, "A table"), ("Anything?", "In North")), "Different?")
        result = self.grade(dialogue(), histories={seen.history_key()})
        self.assertEqual(result["quartet"]["unseen"]["n"], 0)
        self.assertEqual(result["singleton"]["unseen"]["n"], 1)
        self.assertEqual(result["singleton"]["all_state"]["n"], 2)
        row = dialogue(("", "Food?"))
        summary, _, _ = apply(bank(), row)
        self.assertLess(summary["events"]["assigned"], summary["events"]["requested"])

    def test_donor_sensitivity_deletes_every_dependent_window_once_and_reweights_calls(self):
        tracker = score.Sensitivity()
        for call_id, donors, margin in (
            (1, ("a", "a"), 1), (1, ("b", "c"), -1), (2, ("b", "a"), 1),
        ):
            tracker.add(call_id, donors, dict.fromkeys(study.HIGH, margin))
        result = tracker.summary()
        self.assertEqual(result["donors"], 3)
        self.assertEqual(result["worst_gain"], -1)
        self.assertEqual(result["max_windows"], 2)
        singleton = score.Sensitivity()
        singleton.add(1, ("a",), dict.fromkeys(study.HIGH, 1))
        self.assertIsNone(singleton.summary()["worst_gain"])
