import copy
import json
import unittest

from scripts import policy_spokenwoz_data as data


def agent(cue, field=None, area="", food=""):
    return {
        "text": cue, "speaker": "AGENT", "span_info": [],
        "dialog_act": {} if field is None else {"Restaurant-Request": [[field, "?"]]},
        "metadata": {"restaurant": {"semi": {"area": area, "food": food}, "book": {"booked": []}}},
    }


def user(text, field=None, value=None):
    return {
        "text": text, "speaker": "USER", "metadata": {}, "span_info": [],
        "dialog_act": {} if field is None else {"Restaurant-Inform": [[field, value]]},
    }


def example():
    return {"log": [
        user("Dinner please"), agent("Which area?", "Area"),
        user("North.", "Area", "north"), agent("What cuisine?", "Food", "north"),
        user("Thai!", "Food", "thai"), agent("All set.", None, "north", "thai"),
    ]}


class SourceTests(unittest.TestCase):
    def test_regular_object_in_source_order_duplicate_and_nan_rejected(self):
        raw = b'{"b": {"log":[]}, "a": {"log":[1]}}'
        self.assertEqual(list(data.dialogues(raw, 2)), [{"log": []}, {"log": [1]}])
        for wrong in (
            b'{"a":{},"a":{}}', b'{"a":{"log":[],"log":[]},"c":{}}',
            b'{"a":{},"b":{}}[]', b'{"a":{},"b":{},}', b'{"a":{},"b":{"x":NaN}}',
            b'{"a":{},"b":{"x":1e999}}', b'{"a":[],"b":{}}', b'["a","b"]', b'{"a":{}}',
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                list(data.dialogues(wrong, 2))

    def test_roles_come_from_state_anchor_and_crosscheck_explicit_turns(self):
        record = example()
        record["log"].insert(0, agent("Hello"))
        events = []
        report, _ = data.survey([record], lambda index, turns, win: events.append((index, win.start)))
        self.assertCountEqual(events, [(0, 2), (0, 4), (0, 2)])
        self.assertEqual(report["counts"]["agent"], 4)
        self.assertEqual(report["counts"]["user"], 3)
        record["log"][1]["speaker"] = "AGENT"
        with self.assertRaises(ValueError):
            data.survey([record])

    def test_one_act_spelling_bound_globally_and_contiguous_order_only(self):
        normal = example()
        alternate = example()
        for turn in alternate["log"]:
            turn["dialogue_act"] = turn.pop("dialog_act")
        alternate["log"] = {str(i): row for i, row in reversed(list(enumerate(alternate["log"])))}
        a, b = data.survey([alternate]), data.survey([normal])
        self.assertEqual(a[1], b[1])
        self.assertEqual(a[0]["act_schema"], "dialogue_act")
        with self.assertRaises(ValueError):
            data.survey([normal, alternate])
        alternate["log"].pop("4")
        with self.assertRaises(ValueError):
            data.survey([alternate])
        normal["log"][0]["dialogue_act"] = {}
        with self.assertRaises(ValueError):
            data.survey([normal])

    def test_masked_projection_contains_original_questions_and_only_user_answers(self):
        record = example()
        record["log"][0]["text"] = "Dinner  at \n 19:45"
        record["log"][1]["text"] = "Which area?  22"
        windows = []
        seal, prompts = data.survey([record], lambda i, turns, win: windows.append(win))
        item = next(win for win in windows if win.kind == "quartet")
        self.assertEqual([(p.history, p.request) for p in item.cells], [
            ("Dinner at 0:0\nNorth.", "Which area? 0"), ("Dinner at 0:0\nNorth.", "What cuisine?"),
            ("Dinner at 0:0\nNorth.\nThai!", "Which area? 0"),
            ("Dinner at 0:0\nNorth.\nThai!", "What cuisine?"),
        ])
        self.assertEqual(seal["counts"]["singleton"], 2)
        self.assertEqual(seal["counts"]["quartet"], 1)
        self.assertEqual(seal["counts"]["cells"], 8)
        self.assertEqual(len(set(prompts)), len(prompts))
        self.assertEqual([p.key() for p in prompts], sorted(p.key() for p in prompts))
        self.assertIn(data.Prompt("Thai!", "Which area? 0"), prompts)
        blob = b"".join(p.encoded() for p in prompts)
        self.assertEqual(data.unpack(blob), prompts)
        for line in blob.splitlines():
            self.assertEqual(set(json.loads(line)), {"history", "request"})
        for forbidden in ("AGENT", "USER", "Food", "Restaurant", "All set.", "19", "22", "45"):
            self.assertNotIn(forbidden, blob.decode())
        self.assertNotIn("North", json.dumps(seal))
        for wrong in (
            blob + blob, blob[:-1], b"".join(p.encoded() for p in reversed(prompts)),
            b'{"history":"USER: hello","request":"Q","role":"user"}' + b"\n",
            data.Prompt("number 23", "request").encoded(),
        ):
            with self.assertRaises(ValueError):
                data.unpack(wrong)

    def test_state_and_attestation_changes_do_not_modify_census_or_selection(self):
        original = example()
        alternate = copy.deepcopy(original)
        alternate["goal"] = {"profile": "not visible"}
        alternate["log"][3]["metadata"]["restaurant"]["semi"] = {}
        alternate["log"][4]["dialog_act"] = {}
        alternate["log"][5]["metadata"]["restaurant"]["book"]["booked"] = [{"area": "overlap"}]
        alternate["log"][2]["span_info"] = [["Restaurant-Inform", "Area", "else", 8, 8]]
        self.assertEqual(data.survey([alternate]), data.survey([original]))
        seal, _ = data.survey([original, alternate])
        self.assertEqual(seal["counts"]["dialogs"], 2)
        self.assertEqual(seal["counts"]["quartet"], 2)
        self.assertGreater(seal["overlap"]["cross_dialogue_cells"], 0)
        self.assertGreater(seal["overlap"]["shared_request_episodes"], 0)

    def test_strict_adjacent_questions_single_request_and_field_aliases(self):
        record = example()
        record["log"][1]["dialog_act"]["Restaurant-Request"].append(["Food", "?"])
        seal, _ = data.survey([record])
        self.assertEqual(seal["counts"]["singleton"], 1)
        self.assertEqual(seal["counts"]["quartet"], 0)
        self.assertEqual(seal["counts"]["multi_request"], 1)
        record = example()
        record["log"][3]["dialog_act"] = {"Restaurant-Request": [["area", "?"]]}
        seal, _ = data.survey([record])
        self.assertEqual(seal["counts"]["singleton"], 2)
        self.assertEqual(seal["counts"]["quartet"], 0)
        record["log"].insert(3, user("Wait."))
        self.assertEqual(data.survey([record])[0]["counts"]["quartet"], 0)
        for domain, key, target in (
            ("hotel", "Day", "bookday"), ("train", "Day", "day"),
            ("train", "Book People", "bookpeople"), ("train", "Dept", None),
            ("restaurant", "Price", "pricerange"), ("taxi", "Dest", "destination"),
            ("restaurant", "time", "booktime"), ("taxi", "leave At", "leaveat"),
            ("profile", "Area", None), ("booking", "people", None),
        ):
            self.assertEqual(data.field_name(domain, key), target)
        self.assertEqual(data.field_name("train", "Day", "book"), "bookday")

    def test_profile_and_contact_never_reach_either_prompt_type(self):
        for secret in (
            "My name is Indigo", "indigo@example.net", "my address is 3 Test Lane",
            "one two three four five", "Call my phone", "Reference AB123456", "CB2 1TN",
            "my plate number", "01234 555 999", "I live at Indigo Place",
        ):
            record = example()
            record["log"][2]["text"] = secret
            report, prompts = data.survey([record])
            self.assertEqual(report["counts"]["quartet"], 0)
            self.assertFalse(prompts)
            self.assertNotIn(secret, json.dumps(report))
        for flag in ("act", "span", "previous"):
            record = example()
            if flag == "act":
                record["log"][2]["dialog_act"]["Profile-Inform"] = [["Name", "personal"]]
            elif flag == "span":
                record["log"][2]["span_info"] = [["Profile-Inform", "Email", "personal", 0, 0]]
            else:
                record["log"][1]["dialog_act"] = {"Profile-Request": [["Name", "?"]]}
            self.assertFalse(data.survey([record])[1])

    def test_unreadable_and_long_inputs_are_sealed_not_truncated(self):
        record = example()
        record["log"][1]["text"] = ""
        record["log"][2]["text"] = "long " * 205
        report, prompts = data.survey([record])
        self.assertEqual(report["counts"]["singleton"], 2)
        self.assertEqual(report["counts"]["quartet"], 1)
        self.assertTrue(any(not p.request and len(data.words(p.history)) > 192 for p in prompts))
