import json
import unittest

from scripts import policy_spokenwoz_data as data
from scripts import policy_spokenwoz_eval as grading


def case():
    def caller(text, field=None, value=None):
        acts = {"Hotel-Inform": [[field, value]]} if field else {}
        return {"metadata": {}, "dialog_act": acts, "text": text, "span_info": []}

    def operator(text, field=None, area="", people=""):
        state = {"hotel": {"semi": {"area": area}, "book": {"people": people, "booked": []}}}
        acts = {"Hotel-Request": [[field, "?"]]} if field else {}
        return {"metadata": state, "dialog_act": acts, "text": text, "span_info": []}

    return {"log": [
        caller("Book a room."), operator("Which area?", "Area"),
        caller("  In  WEST   Hills, please.", "Area", "west hills"),
        operator("For how many?", "People", "West Hills"),
        caller("For 12.", "Book People", "12"), operator("OK", area="West Hills", people="12"),
    ]}


def window(record, kind="quartet"):
    windows = []
    data.survey([record], lambda i, turns, win: windows.append((turns, win)))
    return next((turns, win) for turns, win in windows if win.kind == kind)


def predictions(records):
    _, prompts = data.survey(records)
    forecasts = {}
    for row in prompts:
        words = data.words(row.history)
        if row.request == "Which area?" and "west" in words:
            left = words.index("west")
            path = (left, left + 1)
        elif row.request == "For how many?" and "0" in words:
            path = (words.index("0"),)
        else:
            path = ()
        forecasts[row] = dict.fromkeys(data.HEADS, ())
        forecasts[row]["shared"] = path
        forecasts[row]["forced_choice"] = path or (0,)
    return forecasts


class TruthTests(unittest.TestCase):
    def test_second_field_must_be_empty_until_the_second_reply(self):
        record = case()
        record["log"][1]["metadata"]["hotel"]["book"]["people"] = "ten"
        self.assertEqual(grading.outcome(*window(record)).state, "not_empty")
        self.assertEqual(grading.outcome(*window(record, "singleton")).state, "eligible")
        self.assertEqual(data.survey([record]), data.survey([case()]))

    def test_original_character_coordinates_and_unmasked_token_ordinals(self):
        turns, win = window(case())
        target = grading.outcome(turns, win)
        self.assertEqual(target.state, "eligible")
        self.assertTrue(target.copyable)
        self.assertEqual(target.gold, ((5, 6), (), (5, 6), (11,)))
        self.assertEqual(target.evidence[0].chars, (2, 6, 18))
        self.assertEqual(target.evidence[1].chars, (4, 4, 6))
        self.assertEqual(win.cells[-1].history, "Book a room.\nIn WEST Hills, please.\nFor 0.")
        target = grading.outcome(*window(case(), "singleton"))
        self.assertEqual(target.gold, ((), (5, 6)))
        self.assertEqual(target.evidence[0].attestation, "matched")

    def test_missing_state_is_distinct_from_null_and_booked_is_never_a_source(self):
        record = case()
        record["log"][1]["metadata"]["hotel"]["semi"] = {}
        record["log"][1]["metadata"]["hotel"]["book"]["booked"] = [{"area": ""}]
        self.assertEqual(grading.outcome(*window(record)).state, "missing_state")
        record = case()
        record["log"][1]["metadata"]["hotel"]["semi"]["area"] = "not mentioned"
        self.assertEqual(grading.outcome(*window(record)).state, "eligible")
        record["log"][1]["metadata"]["hotel"]["semi"]["area"] = "don't care"
        self.assertEqual(grading.outcome(*window(record)).state, "not_empty")
        record = case()
        record["log"][5]["metadata"]["hotel"]["semi"]["area"] = "North"
        self.assertEqual(grading.outcome(*window(record)).state, "first_changed")
        record = case()
        record["log"][5]["metadata"]["hotel"]["book"]["people"] = "west hills"
        self.assertEqual(grading.outcome(*window(record)).state, "same_value")
        record["log"][5]["metadata"]["hotel"]["book"]["people"] = "any"
        self.assertEqual(grading.outcome(*window(record)).state, "unspecified")
        record["log"][5]["metadata"]["hotel"]["book"]["people"] = ""
        self.assertEqual(grading.outcome(*window(record)).state, "empty_post")

    def test_exact_literal_and_independent_inform_are_both_required(self):
        for reply, issue in (
            ("In West Hills or west hills", "ambiguous"),
            ("In west hils", "absent"),
            ("In West, Hills", "absent"),
        ):
            record = case()
            record["log"][2]["text"] = reply
            target = grading.outcome(*window(record))
            self.assertEqual(target.evidence[0].source, issue)
            self.assertFalse(target.copyable)
            self.assertEqual(target.state, "eligible")
            self.assertIsNone(target.gold[0])
        for act, issue in (
            ({}, "missing"),
            ({"Hotel-Inform": [["Area", "north"]]}, "mismatch"),
            ({"Hotel-Inform": [["Area", "west hills"], ["Area", "north"]]}, "conflict"),
            ({"Restaurant-Inform": [["Area", "west hills"]]}, "missing"),
        ):
            record = case()
            record["log"][2]["dialog_act"] = act
            target = grading.outcome(*window(record))
            self.assertEqual(target.evidence[0].attestation, issue)
            self.assertIsNone(target.gold[2])
            self.assertEqual(target.evidence[0].source, "unique")
        record = case()
        long_value = " ".join("part" for _ in range(13))
        record["log"][2]["text"] = long_value
        record["log"][2]["dialog_act"]["Hotel-Inform"][0][1] = long_value
        for i in (3, 5):
            record["log"][i]["metadata"]["hotel"]["semi"]["area"] = long_value
        self.assertEqual(grading.outcome(*window(record)).evidence[0].source, "over_length")

    def test_visible_premention_and_masked_collision_are_different(self):
        record = case()
        record["log"][0]["text"] += " 12"
        target = grading.outcome(*window(record))
        self.assertTrue(target.evidence[1].prior)
        self.assertIsNone(target.gold[1])
        self.assertFalse(target.copyable)
        record["log"][0]["text"] = "Book 10 rooms"
        target = grading.outcome(*window(record))
        self.assertTrue(target.evidence[1].masked_collision)
        self.assertFalse(target.evidence[1].prior)
        self.assertTrue(target.copyable)
        record["log"][3]["text"] = "Is that for 12?"
        self.assertTrue(grading.outcome(*window(record)).evidence[1].echo)

    def test_span_indices_diagnosed_independently_never_used_for_truth(self):
        record = case()
        record["log"][2]["span_info"] = [
            ["Hotel-Inform", "Area", "west hills", 1, 2],
            ["Hotel-Inform", "Area", "west hills", 6, 18],
            ["Hotel-Inform", "Area", "else", 1, 5],
        ]
        record["log"][2]["text"] = "  In  WEST   Hills please."
        _, report = grading.evaluate([record], predictions([record]))
        self.assertEqual(report["spans"]["word_only"], 1)
        self.assertEqual(report["spans"]["character_only"], 1)
        self.assertEqual(report["spans"]["neither"], 1)
        self.assertTrue(grading.outcome(*window(record)).copyable)


class ControlTests(unittest.TestCase):
    def test_offsets_and_matched_swaps_and_linked_controls(self):
        record = case()
        turns, win = window(record)
        estimates = grading.actions(win, predictions([record]))
        self.assertEqual(estimates["shared"], grading.outcome(turns, win).gold)
        self.assertEqual(estimates["swapped_request"], ((), (5, 6), (11,), (5, 6)))
        self.assertEqual(estimates["stale"], ((5, 6), (), (5, 6), ()))
        self.assertEqual(estimates["last_only"], ((5, 6), (), (), (11,)))
        self.assertEqual(estimates["linked_content"], ((5, 6), (), (5, 6), (11,)))
        self.assertEqual(estimates["linked_whole"], ((4, 5, 6, 7, 8), (), (4, 5, 6, 7, 8), (10, 11)))
        self.assertEqual(estimates["whole"], ((4, 5, 6, 7, 8),) * 2 + ((10, 11),) * 2)
        self.assertEqual(estimates["first"], ((4,), (4,), (10,), (10,)))
        self.assertEqual(estimates["last"], ((8,), (8,), (11,), (11,)))
        self.assertEqual(estimates["abstain"], ((),) * 4)
        estimates = grading.actions(window(record, "singleton")[1], predictions([record]))
        self.assertNotIn("swapped_request", estimates)
        self.assertEqual(estimates["stale"], ((), ()))

    def test_no_support_and_invalid_prediction_are_distinct(self):
        record = case()
        estimates = predictions([record])
        _, win = window(record)
        estimates[win.cells[1]] = dict.fromkeys(data.HEADS, None)
        _, report = grading.evaluate([record], estimates)
        main = report["quartet"]["all_state"]
        self.assertEqual(main["n"], 1)
        self.assertEqual(main["arms"]["shared"]["strict"], 0)
        absence = main["arms"]["shared"]["cells"]["absent"]
        self.assertEqual(absence["invalid"], 1)
        self.assertEqual(absence["false_support"], 0)
        self.assertEqual(absence["correct"], 0)
        self.assertEqual(main["arms"]["abstain"]["cells"]["absent"]["correct"], 1)
        self.assertFalse(report["transfer"])
        self.assertEqual(report["status"], "feasibility_only")
        estimates.pop(win.cells[1])
        with self.assertRaises(ValueError):
            grading.evaluate([record], estimates)

    def test_unresolved_and_repeated_evidence_stay_in_denominators(self):
        record = case()
        record["log"][4]["text"] = "West Hills for twelve."
        forecasts = predictions([record])
        _, win = window(record)
        forecasts[win.cells[2]]["shared"] = (10, 11)
        _, report = grading.evaluate([record], forecasts)
        q = report["quartet"]
        self.assertEqual(q["all_state"]["n"], 1)
        self.assertEqual(q["copyable"]["n"], 0)
        self.assertEqual(q["all_state"]["arms"]["shared"]["strict"], 0)
        self.assertEqual(q["all_state"]["arms"]["shared"]["cells"]["retained"]["same_text_wrong_offset"], 1)
        self.assertEqual(report["singleton"]["all_state"]["n"], 2)
        self.assertEqual(report["singleton"]["copyable"]["n"], 1)
        self.assertNotIn("Hills", json.dumps(report))

    def test_no_inform_empty_post_is_a_separate_negative_control(self):
        record = case()
        record["log"][5]["metadata"]["hotel"]["book"]["people"] = ""
        record["log"][4]["dialog_act"] = {}
        _, report = grading.evaluate([record], predictions([record]))
        self.assertEqual(report["singleton"]["all_state"]["n"], 1)
        self.assertEqual(report["singleton"]["unchanged_empty"]["n"], 1)
        self.assertEqual(report["singleton"]["unchanged_empty"]["arms"]["shared"]["cells"]["new"]["false_support"], 1)
        self.assertEqual(report["quartet"]["states"], {"empty_post": 1})

    def test_equal_dialogue_weight_and_paired_cluster_intervals(self):
        stats = grading.Comparisons(("shared", "control"))
        for _ in range(3):
            stats.add(0, {"shared": True, "control": False})
        stats.add(1, {"shared": False, "control": True})
        report = stats.summary()
        self.assertEqual(report["shared"]["dialogue_mean"], 0.5)
        self.assertEqual(report["shared"]["strict"], 3)
        diff = report["control"]["paired"]
        self.assertEqual((diff["gains"], diff["losses"], diff["ties"]), (3, 1, 0))
        self.assertEqual(diff["interval"], [-1.0, 1.0])
        self.assertEqual(report, stats.summary())

    def test_primary_decision_enforces_all_three_preregistered_conditions(self):
        def decision(n=50, calls=50, lower=0.01, f=0):
            return grading.transfer_pass(n, calls, lower, f, [0, 1])

        self.assertTrue(decision())
        self.assertFalse(decision(n=49))
        self.assertFalse(decision(calls=49))
        self.assertFalse(decision(lower=0.0))
        self.assertFalse(decision(f=1))
        self.assertFalse(grading.transfer_pass(0, 0, None, 0, []))
