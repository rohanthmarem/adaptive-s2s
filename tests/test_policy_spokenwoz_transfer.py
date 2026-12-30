import json
import unittest
from unittest.mock import patch

from scripts import policy_spokenwoz_transfer as run
from scripts import policy_spokenwoz_transfer_data as study


AREA = ("restaurant", "area")
FOOD = ("restaurant", "food")
DEV = ("Which section of town would work for you?", "What type of cooking is your preference?")
FIXED = ("Where in the city should I search?", "Which cuisine do you prefer?")
FIT = ("In which neighbourhood would you like to eat?", "What sort of meals do you want?")


def dialogue(queries=("Area?", "Food?"), first="North", second="Italian", filled=True):
    def question(text, field, area, food):
        return {
            "text": text, "dialog_act": {"Restaurant-Request": [[field, "?"]]} if field else {},
            "metadata": {"restaurant": {"semi": {"area": area, "food": food}}},
        }

    def answer(text, key=None, value=None):
        return {"text": text, "metadata": {}, "dialog_act": {"Restaurant-Inform": [[key, value]]} if key else {}}

    return {"log": [
        answer("A table"), question(queries[0], "Area", "", ""),
        answer("In " + first, "Area", first), question(queries[1], "Food", first, ""),
        answer(second, "Food", second) if filled else answer("Let me think"),
        question("Thanks", None, first, second if filled else ""),
    ]}


def bank():
    roles = {"devcall": "dev", "fixedcall": "fixed", "training": "fit"}
    return study.catalog(roles, zip(roles, map(dialogue, (DEV, FIXED, FIT)), strict=True))


def apply(book, record, split="dev"):
    groups = []
    report, packet = study.collect(
        [("held", record)], split, book,
        lambda i, turns, win, trial: groups.append((turns, win, trial)),
    )
    return report, packet, groups


class BankTests(unittest.TestCase):
    def test_roles_are_independent_of_the_release_order_and_exhaust_train(self):
        ids = [f"d{n:05d}" for n in range(4200)]
        roles = study.partition(ids)
        self.assertEqual(roles, study.partition(reversed(ids)))
        self.assertEqual(set(roles), set(ids))
        for name, n in (("fit", 3000), ("calibration", 200), ("dev", 500), ("fixed", 500)):
            self.assertEqual(sum(k == name for k in roles.values()), n)
        with self.assertRaises(ValueError):
            study.partition(ids[:-1] + ids[:1])

    def test_case_spacing_masked_digits_are_not_novel_and_two_edits_are_required(self):
        self.assertEqual(study.lexical(" WHERE   next 112?"), study.lexical("where NEXT 2"))
        for original, candidate in (
            ("Where to?", "WHERE TO!"), ("Want dinner now?", "Want lunch now"),
            ("tell me the area around central town", "please tell me the area around central town now"),
            ("area food", "food area"),
        ):
            self.assertFalse(study.distinct(original, candidate))
        self.assertTrue(study.distinct("Which area?", DEV[0]))
        self.assertFalse(study.distinct("", DEV[0]))

    def test_same_event_reuses_one_request_without_looking_at_later_content(self):
        book = bank()
        report, packet, groups = apply(book, dialogue())
        self.assertEqual(report["events"]["assigned"], 2)
        self.assertEqual(report["events"]["requested"], 2)
        self.assertEqual(report["audit"]["unique_same_field_other_call"], 2)
        self.assertEqual(report["audit"]["disjoint_lexemes"], 2)
        self.assertEqual(report["audit"]["identical_lexemes"], 0)
        self.assertEqual(sum(report["by_field"][k]["assigned"] for k in report["by_field"]), 2)
        self.assertEqual(len(groups), 3)
        one, four, two = [z[2] for z in groups]
        self.assertEqual(four.targets, (1, 0, 1, 2))
        self.assertEqual(one.targets, (0, 1))
        self.assertEqual(four.cells[0], one.cells[1])
        self.assertEqual(four.cells[1].query, two.cells[0].query)
        self.assertEqual(tuple(c.query for c in four.cells), DEV * 2)
        self.assertEqual(four.cells[1].memory, ((None, "A table"), ("Area?", "In North")))
        self.assertEqual(four.cells[2].memory[-1], ("Food?", "Italian"))
        self.assertEqual(len(packet), 7)
        for cell in packet:
            self.assertEqual(set(json.loads(cell.encoded())), {"query", "memory"})
        changed = dialogue(("Area?", "Other subject?"), "East", "Korean")
        self.assertEqual(apply(book, changed)[2][0][2].cells[0], one.cells[0])
        self.assertEqual(apply(book, changed)[2][1][2].cells[0].query, DEV[0])
        self.assertEqual(apply(book, changed, "fixed")[2][1][2].cells[1].query, FIXED[1])
        self.assertNotIn("Italian", json.dumps(report))
        self.assertNotIn("held", json.dumps(report))
        self.assertEqual(study.Catalog.unpack(book.encoded()).encoded(), book.encoded())

    def test_same_call_and_surface_cannot_supply_the_query(self):
        book = bank()
        self.assertIsNone(book.choose("fit", "training", 1, AREA, "Where shall we go?"))
        self.assertIsNone(book.choose("dev", "other", 1, AREA, DEV[0].upper()))
        self.assertEqual(book.choose("fit", "other", 1, AREA, "Area?").text, FIT[0])
        roles = {"a": "dev", "b": "fixed", "c": "calibration"}
        calibration = dialogue()
        calibration["log"][0]["text"] = DEV[0].upper()
        reserved = study.catalog(roles, [("a", dialogue(DEV)), ("b", dialogue(DEV)), ("c", calibration)])
        found = [reserved.choose(k, "other", 1, AREA, "Area?") for k in ("dev", "fixed")]
        self.assertEqual(found, [None, None])
        available = [reserved.choose(k, "other", 3, FOOD, "Food?") for k in ("dev", "fixed")]
        self.assertEqual(sum(x is not None for x in available), 1)

    def test_ambiguous_unsafe_elliptic_and_value_bearing_donors_are_not_rescued(self):
        for case in ("alias", "pronoun", "number", "span", "value", "multiple", "privacy"):
            example = dialogue(DEV)
            competing = dialogue(FIXED)
            first = example["log"][1]
            if case == "alias":
                competing["log"][1]["text"] = DEV[0].upper()
                competing["log"][1]["dialog_act"] = {"Hotel-Request": [["Area", "?"]]}
            elif case == "pronoun":
                first["text"] = "Where should it be?"
            elif case == "number":
                first["text"] = "In zone 45?"
            elif case == "span":
                first["span_info"] = [["Restaurant-Inform", "Area", "east", 1, 1]]
            elif case == "value":
                first["dialog_act"]["Restaurant-Request"][0][1] = "west"
            elif case == "multiple":
                first["dialog_act"]["Restaurant-Inform"] = [["Area", "east"]]
            else:
                first["text"] = "What is your address?"
            book = study.catalog({"a": "dev", "b": "fixed"}, [("a", example), ("b", competing)])
            with self.subTest(case=case):
                self.assertIsNone(book.choose("dev", "test", 1, AREA, "Area?"))

    def test_decoy_and_coreference_flags_do_not_reassign_or_peek_at_source_labels(self):
        book = bank()
        source = dialogue(("Is it near town?", DEV[0]))
        with patch.object(study, "catalog", side_effect=AssertionError("refit")):
            report, _, groups = apply(book, source)
        trial = groups[1][2]
        self.assertEqual(trial.cells[0].query, DEV[0])
        self.assertIn("anaphora_risk", trial.flags)
        self.assertIn("exact_decoy", trial.flags)
        self.assertIn("lexical_decoy", trial.flags)
        source["log"][2]["dialog_act"] = {}
        source["log"][5]["metadata"] = {"different": {}}
        self.assertEqual(apply(book, source)[0], report)

    def test_duplicate_corpus_calls_are_rejected_and_score_requires_both_seals(self):
        with self.assertRaises(ValueError):
            study.catalog({"a": "dev"}, [("a", dialogue(DEV)), ("a", dialogue(DEV))])
        with self.assertRaises(ValueError):
            run.verify_join({"verified": True}, {"decisions": "a"}, {"embeddings": "b"})
        p = {"rows": 5, "decisions": "a", "panels": {"dev": "1", "fixed": "2"}}
        proof = p | {"embeddings": "b", "verified": True}
        run.verify_join(proof, p, {"embeddings": "b"})
        for x in ({"decisions": "x"}, {"verified": False}, {"panels": {"fixed": "2"}}, {"rows": 6}):
            with self.assertRaises(ValueError):
                run.verify_join(proof | x, p, {"embeddings": "b"})
