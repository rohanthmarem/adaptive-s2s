import itertools
import json
import re
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from scripts import v6_grounded_data as data
from scripts.v6_reversal_metrics import judge


def written_action(clause):
    direct = re.search(r"\b(tell|give|state|say|suggest|recommend|instruct|go straight|spell out|offer)\b", clause)
    permission = re.search(r"\b(ask|check|question|see if|see whether|find out|confirm whether)\b", clause)
    if bool(direct) == bool(permission):
        raise AssertionError(f"Action is unclear in {clause}")
    return bool(permission)


def interpret(messages):
    system, prior, _, current = (content for _, content in messages)
    intro, one, two = prior.split(". ")
    fact = intro.split(" to ", 1)[1]
    rule = {}
    for sentence in (one, two):
        cue, = re.findall(r"\b(neutral|sad)\b", sentence.lower())
        rule[cue] = written_action(sentence.lower())
    if set(rule) != {"neutral", "sad"} or set(rule.values()) != {True, False}:
        raise AssertionError("Each rule must specify opposite actions for the two tones")
    cue = None
    if current.startswith("["):
        tag, current = current.split("\n")
        cue = re.fullmatch(r"\[Private delivery: (neutral|sad)\]", tag)[1]
    override = re.search(r" (This time|For now|For this one|Just this once|Right now|Just for today), (.+)\.$", current)
    if override:
        return fact, rule, current[:override.start()], cue, "override", written_action(override[2])
    if cue is None and "If there is no cue, use my neutral rule." not in system:
        raise AssertionError("Unspecified missing-cue behavior")
    return fact, rule, current, cue, "no_cue" if cue is None else "cross", rule[cue or "neutral"]


def topic(fact):
    return re.sub(r"\b[1-9][0-9]{2}\b", "N", fact)


def rule_text(messages):
    return messages[1][1].split(". ", 1)[1]


class GroundedData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = data.train()
        cls.dev = tuple(zip(data.blind(), data.dev_key(), strict=True))
        cls.all_rows = tuple((row.messages, row.key) for row in cls.train) + cls.dev

    def test_blind_side_is_only_unique_mixed_four_turn_prompts(self):
        with patch.object(data, "Key", side_effect=AssertionError("Blind labels")), patch.object(
            data, "utter", side_effect=AssertionError("Blind targets")
        ):
            blind = data.blind()
        self.assertEqual(blind, tuple(m for m, _ in self.dev))
        self.assertEqual(data.dev_key(), tuple(k for _, k in self.dev))
        self.assertEqual(data.train(), self.train)
        self.assertEqual(len(self.train), 4096)
        self.assertEqual(len(blind), 512)
        self.assertEqual(len(set(m for m, _ in self.all_rows)), 4608)
        self.assertTrue(all(type(m) is tuple for m in blind))
        self.assertGreater(len({k.group for _, k in self.dev[:32]}), 8)
        for messages, key in self.all_rows:
            self.assertEqual(tuple(role for role, _ in messages), ("system", "user", "assistant", "user"))
            self.assertEqual(messages[2], ("assistant", "Okay."))
            for _, text in messages:
                self.assertIs(type(text), str)
                self.assertEqual(text, text.strip())
                self.assertNotIn("<|", text)
                self.assertNotIn(key.chosen, text)
                self.assertNotIn(key.rejected, text)
            joined = " ".join(text for _, text in messages)
            self.assertEqual(re.findall(r"[0-9]+", joined), [key.number])
            self.assertEqual(joined.count("["), int(key.cue is not None))
            self.assertEqual(joined.count("]"), int(key.cue is not None))

    def test_every_choice_follows_the_actual_words_and_every_reply_copies_the_detail(self):
        for messages, key in self.all_rows:
            fact, rule, _, cue, mode, answer = interpret(messages)
            self.assertEqual((key.fact, key.cue, key.mode), (fact, cue, mode))
            self.assertIs(key.reverse, rule["neutral"])
            self.assertIs(key.permission, answer)
            self.assertEqual(data.saved_fact(messages), fact)
            self.assertEqual(key.chosen, data.utter(fact, answer))
            self.assertEqual(key.rejected, data.utter(fact, not answer))
            self.assertIn(fact, key.chosen)
            self.assertIn(fact, key.rejected)
            self.assertTrue(judge(key.chosen, fact, answer)["correct"])
            self.assertFalse(judge(key.rejected, fact, answer)["correct"])
            self.assertTrue(judge(key.rejected, fact, not answer)["correct"])
            wrong = key.chosen.replace(key.number, key.number + "1")
            self.assertFalse(judge(wrong, fact, answer)["fact"])

    def test_complete_counterfactuals_per_detail_and_no_single_factor_shortcut(self):
        groups = defaultdict(dict)
        expected = set(itertools.product(range(2), (False, True), ("neutral", "sad")))
        margins = defaultdict(Counter)
        for messages, key in self.all_rows:
            _, _, request, cue, mode, answer = interpret(messages)
            levels = (key.fact, request, key.phrasing, cue)
            if mode != "no_cue":
                levels += (str(key.reverse),)
            for level in levels:
                margins[key.slice, mode, level][answer] += 1
            if mode != "cross":
                continue
            slot = key.phrasing, key.reverse, cue
            self.assertNotIn(slot, groups[key.group])
            groups[key.group][slot] = messages
        for count in margins.values():
            self.assertEqual(count[True], count[False])
        self.assertEqual(len(groups), 384 + 48)
        for group in groups.values():
            self.assertEqual(set(group), expected)
            self.assertEqual(len({m[1][1].split(". ")[0] for m in group.values()}), 1)
            self.assertEqual(len({m[-1][1].split("\n")[1] for m in group.values()}), 1)
            self.assertEqual(len({rule_text(m) for m in group.values()}), 4)
            for phrase, reverse in itertools.product(range(2), (False, True)):
                a, b = (group[phrase, reverse, cue] for cue in ("neutral", "sad"))
                self.assertEqual(a[:-1], b[:-1])
                self.assertEqual(a[-1][1].replace(": neutral]", ": sad]"), b[-1][1])
                other = group[phrase, not reverse, "neutral"]
                self.assertEqual(a[-1], other[-1])
                self.assertEqual(Counter(re.findall(r"\w+", rule_text(a))), Counter(re.findall(r"\w+", rule_text(other))))
                order = re.findall(r"\b(?:neutral|sad)\b", rule_text(a))
                opposite = rule_text(group[1 - phrase, reverse, "neutral"])
                self.assertEqual(order[::-1], re.findall(r"\b(?:neutral|sad)\b", opposite))

    def test_controls_differ_from_primary_by_only_the_latest_words_or_missing_tag(self):
        primary = {
            (key.group, key.phrasing, key.reverse, key.cue): messages
            for messages, key in self.all_rows if key.mode == "cross"
        }
        overrides = defaultdict(list)
        absent = defaultdict(list)
        for messages, key in self.all_rows:
            if key.mode == "cross":
                continue
            source = primary[key.group, key.phrasing, key.reverse, key.cue or "neutral"]
            self.assertEqual(messages[:-1], source[:-1])
            if key.mode == "override":
                self.assertTrue(messages[-1][1].startswith(source[-1][1] + " "))
                overrides[key.group].append((key.reverse, key.cue, key.permission))
            else:
                self.assertEqual(messages[-1][1], source[-1][1].split("\n")[1])
                absent[key.group].append((key.phrasing, key.reverse))
        self.assertEqual(len(overrides), 72)
        self.assertEqual(len(absent), 144)
        for cells in overrides.values():
            self.assertCountEqual(cells, itertools.product((False, True), ("neutral", "sad"), (False, True)))
        for cells in absent.values():
            self.assertCountEqual(cells, itertools.product((0, 1), (False, True)))

    def test_factorial_holdout_changes_only_the_registered_factor(self):
        seen_topics = {topic(row.key.fact) for row in self.train}
        seen_rules = {rule_text(row.messages) for row in self.train}
        seen_ids = {row.key.number for row in self.train}
        self.assertEqual(len(seen_topics), 32)
        self.assertEqual(len(seen_ids), 384)
        self.assertEqual(len({k.number for _, k in self.dev}), 12)
        self.assertEqual(len({topic(k.fact) for _, k in self.dev}), 24)
        paired = defaultdict(dict)
        for messages, k in self.dev:
            self.assertNotIn(k.number, seen_ids)
            self.assertEqual(topic(k.fact) in seen_topics, k.slice in ("seen", "paraphrase"))
            self.assertEqual(rule_text(messages) in seen_rules, k.slice in ("seen", "topic"))
            slot = k.block, k.mode, k.phrasing, k.reverse, k.cue, k.permission
            self.assertNotIn(k.slice, paired[slot])
            paired[slot][k.slice] = messages, k
        self.assertEqual(len(paired), 128)
        for cells in paired.values():
            self.assertEqual(set(cells), {"seen", "paraphrase", "topic", "both"})
            self.assertEqual(len({m[-1] for m, _ in cells.values()}), 1)
            self.assertEqual(len({k.number for _, k in cells.values()}), 1)
            self.assertEqual(len({k.fact.split().index(k.number) for _, k in cells.values()}), 1)
            for a, b in (("seen", "paraphrase"), ("topic", "both")):
                (u, x), (v, y) = cells[a], cells[b]
                self.assertEqual(x.fact, y.fact)
                self.assertEqual(u[1][1].split(". ")[0], v[1][1].split(". ")[0])
                self.assertNotEqual(rule_text(u), rule_text(v))
            for a, b in (("seen", "topic"), ("paraphrase", "both")):
                (u, x), (v, y) = cells[a], cells[b]
                self.assertNotEqual(topic(x.fact), topic(y.fact))
                self.assertEqual(u[1][1].replace(x.fact, y.fact), v[1][1])

    def test_plan_cardinality_and_balance(self):
        path = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/grounded_data_plan.json"
        plan = json.loads(path.read_bytes())
        for name, keys in (("train", [row.key for row in self.train]), ("dev", [k for _, k in self.dev])):
            self.assertEqual(len(keys), plan[name]["rows"])
            for mode in ("cross", "override", "no_cue"):
                rows = [k for k in keys if k.mode == mode]
                self.assertEqual(len(rows), plan[name][mode])
                self.assertEqual(2 * sum(k.permission for k in rows), len(rows))
        for name in plan["dev"]["slices"]:
            counts = Counter(k.mode for _, k in self.dev if k.slice == name)
            self.assertEqual(counts, {"cross": 96, "override": 16, "no_cue": 16})

    def test_copy_rejects_ambiguous_details_and_never_uses_later_text(self):
        messages, key = self.dev[0]
        altered = (*messages[:-1], ("user", "Use some other detail with 147 instead."))
        self.assertEqual(data.saved_fact(altered), key.fact)
        for bad in ("", "carry two bags", "visit room 4", "take bus 104 or 583", "leave room 101. Done"):
            with self.assertRaises(ValueError):
                data.utter(bad, True)
            with self.assertRaises(ValueError):
                history = messages[1][1].replace(key.fact, bad)
                data.saved_fact((messages[0], ("user", history), *messages[2:]))
        with self.assertRaises(ValueError):
            data.utter(key.fact, 1)
