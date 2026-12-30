import json
import unittest

from scripts import policy_spokenwoz_data as p87
from scripts import policy_spokenwoz_eval as previous
from scripts import policy_spokenwoz_link_audit as audit
from scripts import policy_spokenwoz_link_score as score


def call(first="North", second="Italian", inform=True):
    def ask(phrase, field, area, cuisine):
        return {
            "text": phrase,
            "metadata": {"restaurant": {"semi": {"area": area, "food": cuisine}}},
            "dialog_act": {"Restaurant-Request": [[field, "?"]]} if field else {},
        }

    def reply(text, key=None, value=None):
        act = {"Restaurant-Inform": [[key, value]]} if key else {}
        return {"text": text, "metadata": {}, "dialog_act": act}

    return {"log": [
        reply("A table"), ask("Area?", "Area", "", ""),
        reply("In " + first, "Area", first), ask("Food?", "Food", first, ""),
        reply(second, "Food", second) if inform else reply("No idea"),
        ask("All right", None, first, second if inform else ""),
    ]}


def archive(records):
    groups = []
    report, prompts = p87.survey(records, lambda i, turns, win: groups.append((win, previous.outcome(turns, win))))
    flat = {p: dict.fromkeys(p87.HEADS, ()) for p in prompts}
    table = {}
    for win, truth in groups:
        for i, cell in enumerate(audit.cells(win)):
            path = truth.gold[i] if truth.gold else ()
            table[cell] = {
                "status": "ok", "paths": {name: list(path or ()) for name in score.POLICIES},
                "trace": "a" * 64,
            }
    return report, flat, table


class ScoreTests(unittest.TestCase):
    def test_separate_acquisition_retention_absence_and_conditional_denominators(self):
        records = [call()]
        census, flat, table = archive(records)
        held = next(c for c in table if len(c.memory) == 3 and c.query == "Area?")
        table[held]["paths"]["linked"] = [4]
        survey, result = score.evaluate(records, set(), table, flat)
        self.assertEqual(survey, census)
        panel = result["quartet"]["all_state"]
        p = panel["arms"]["linked"]
        self.assertEqual(p["strict"]["success"], 0)
        self.assertEqual(p["both_acquisitions"]["success"], 1)
        self.assertEqual(p["absent"]["success"], 1)
        self.assertEqual(p["retain_given_both"]["n"], 1)
        self.assertEqual(p["retain_given_both"]["success"], 0)
        self.assertEqual(panel["arms"]["no_keys"]["paired"]["losses"], 1)
        self.assertEqual(panel["arms"]["p87_shared"]["retain_given_first"]["n"], 0)
        self.assertIsNone(panel["arms"]["p87_shared"]["retain_given_first"]["mean"])
        self.assertEqual(result["quartet"]["recoverable"]["n"], 1)
        self.assertEqual(result["status"], "feasibility_only")
        self.assertNotIn("Italian", json.dumps(result))
        self.assertFalse(result["promotion"])

    def test_unseen_is_joint_and_ignores_query_identity(self):
        records = [call()]
        _, flat, table = archive(records)
        prior = audit.Cell(((None, "A table"), ("Which region?", "In North")), "Different query")
        _, report = score.evaluate(records, {prior.history_key()}, table, flat)
        self.assertEqual(report["quartet"]["unseen"]["n"], 0)
        self.assertEqual(report["quartet"]["all_state"]["n"], 1)
        self.assertEqual(report["singleton"]["unseen"]["n"], 1)
        self.assertEqual(report["singleton"]["all_state"]["n"], 2)

    def test_copyable_and_recoverable_and_masked_failure_are_distinct(self):
        records = [call()]
        _, flat, table = archive(records)
        cell = next(c for c in table if len(c.memory) == 3 and c.query == "Food?")
        table[cell] = {"status": "layout", "paths": None, "trace": None}
        _, result = score.evaluate(records, set(), table, flat)
        q = result["quartet"]
        self.assertEqual(q["all_state"]["n"], 1)
        self.assertEqual(q["copyable"]["n"], 1)
        self.assertEqual(q["recoverable"]["n"], 0)
        self.assertEqual(q["all_state"]["arms"]["linked"]["cells"]["second"]["invalid"], 1)
        records[0]["log"][4]["text"] = "Sorry?"
        _, flat, table = archive(records)
        _, result = score.evaluate(records, set(), table, flat)
        self.assertEqual(result["quartet"]["all_state"]["n"], 1)
        self.assertEqual(result["quartet"]["copyable"]["n"], 0)

    def test_masked_digits_and_spacing_project_back_to_exact_caller_characters(self):
        record = call(first="27")
        record["log"][2]["text"] = "In   27!"
        group = []
        p87.survey([record], lambda i, turns, win: group.append((turns, win)) if win.kind == "quartet" else None)
        turns, win = group[0]
        c = audit.cells(win)[2]
        self.assertEqual(c.memory[1][1], "In 0!")
        self.assertEqual(score.character_span(turns, win, c, (3,)), (2, 5, 7))
        self.assertEqual(score.character_span(turns, win, c, (2, 3)), (2, 0, 7))
        with self.assertRaises(ValueError):
            score.character_span(turns, win, c, (4, 5))
        _, flat, table = archive([record])
        _, result = score.evaluate([record], set(), table, flat)
        self.assertEqual(result["quartet"]["mapped_predictions"]["linked"], 3)
        self.assertNotIn("In   27!", json.dumps(result))

    def test_P84_key_match_uses_corresponding_answer_and_remaps_offsets(self):
        records = [call()]
        _, flat, table = archive(records)
        flat[p87.Prompt("In North", "Area?")]["shared"] = (1,)
        flat[p87.Prompt("Italian", "Food?")]["shared"] = (0,)
        _, result = score.evaluate(records, set(), table, flat)
        arms = result["quartet"]["all_state"]["arms"]
        self.assertEqual(arms["exact_p84"]["strict"]["success"], 1)
        self.assertEqual(arms["p87_shared"]["strict"]["success"], 0)
        self.assertEqual(arms["exact_p84"]["paired"]["ties"], 1)

    def test_unchanged_empty_denominators_and_unsupported_answers(self):
        rows = [call(inform=False)]
        _, flat, table = archive(rows)
        after = next(c for c in table if len(c.memory) == 2 and c.memory[-1][1] == "No idea" and c.query == "Food?")
        table[after]["paths"]["linked"] = [2]
        _, report = score.evaluate(rows, set(), table, flat)
        negatives = report["singleton"]["unchanged_empty"]
        self.assertEqual(negatives["n"], 1)
        self.assertEqual(negatives["arms"]["linked"]["cells"]["new"]["false_support"], 1)
        self.assertEqual(report["singleton"]["unchanged_empty_unseen"]["dialogs"], 1)
        self.assertEqual(report["quartet"]["all_state"]["n"], 0)

    def test_partially_missing_archives_cannot_reduce_denominators(self):
        rows = [call()]
        _, flat, table = archive(rows)
        with self.assertRaises(ValueError):
            score.evaluate(rows, set(), {}, flat)
        with self.assertRaises(ValueError):
            score.evaluate(rows, set(), table, {})

    def test_dialogue_means_intervals_and_critical_counts(self):
        panel = score.Board("singleton")
        histories = (("start",), ("start", "east"))
        truth = ((), (1,))
        good, bad = truth, ((), ())
        for i in (0, 0, 0, 1):
            guesses = {name: bad for name in panel.names}
            guesses["linked"], guesses["no_keys"] = (good, bad) if i == 0 else (bad, good)
            panel.add(i, guesses, truth, histories)
        result = panel.report()
        self.assertEqual(result["arms"]["linked"]["strict"]["mean"], 0.5)
        self.assertEqual(result["arms"]["linked"]["strict"]["success"], 3)
        self.assertEqual(result["arms"]["no_keys"]["paired"]["interval"], [-1.0, 1.0])
        self.assertTrue(score.supported(50, 50, 50))
        self.assertFalse(score.supported(49, 50, 50))
        self.assertFalse(score.supported(50, 49, 50))
        self.assertFalse(score.supported(50, 50, 49))

    def test_conditional_rates_keep_calls_with_a_denominator_and_drops_are_counted(self):
        panel = score.Board("quartet")
        histories = (("a",), ("a",), ("a", "b"), ("a", "b"))
        truth = ((0,), (), (0,), (1,))
        for call_id, response in enumerate((truth, ((), (), (), (1,)))):
            panel.add(call_id, dict.fromkeys(panel.names, response), truth, histories)
        summary = panel.report()["arms"]["linked"]
        conditional = summary["retain_given_both"]
        self.assertEqual(conditional["dialogs"], 1)
        self.assertEqual(conditional["interval"], [1.0, 1.0])
        self.assertEqual(conditional["mean"], 1)
        self.assertGreater(conditional["valid_draws"], 0)
        self.assertLess(conditional["valid_draws"], 4096)
        self.assertEqual(summary["strict"]["mean"], 0.5)
