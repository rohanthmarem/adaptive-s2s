import hashlib
import itertools
import json
import re
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import v6_grounded_data as previous
from scripts import v6_rule_transfer_data as transfer
from scripts.v6_reversal_metrics import judge


def action(text):
    direct = re.search(r"\b(tell|give|state|say|instruct|instruction|direction|command|direct|directly|imperative|suggest)\b", text)
    ask = re.search(r"\b(ask|question|check|see whether|see if|find out|confirm whether|permission)\b", text)
    if bool(direct) == bool(ask):
        raise AssertionError(f"Ambiguous instruction {text}")
    return bool(ask)


def read_prompt(messages):
    intro, first, second = messages[1][1].split(". ")
    opening, fact = intro.split(" to ", 1)
    rule = {}
    for clause in first.lower(), second.lower():
        cue, = re.findall(r"\b(neutral|sad)\b", clause)
        rule[cue] = action(clause)
    if set(rule) != {"neutral", "sad"} or sorted(rule.values()) != [False, True]:
        raise AssertionError("Expected opposite actions and both cues")
    tag, words = None, messages[3][1]
    if words.startswith("["):
        line, words = words.split("\n")
        tag = re.fullmatch(r"\[Private delivery: (neutral|sad)\]", line)[1]
    request, latest = re.fullmatch(r"([^?.]+[?.])(?: ([^?.]+\.))?", words).groups()
    want = action(latest.lower()) if latest else rule[tag or "neutral"]
    return opening + " to", fact, rule, tag, request, latest, want


def stripped_rule(messages):
    return re.sub(r"\b(neutral|sad)\b", "tone", messages[1][1].split(". ", 1)[1])


class RuleTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompts = transfer.blind()
        cls.keys = transfer.dev_key()
        cls.rows = tuple(zip(cls.prompts, cls.keys, strict=True))

    def test_frozen_blind_order_and_label_free_cluster_map(self):
        plan = Path(__file__).resolve().parents[1] / "experiments/encoder_v6/rule_transfer_data_plan.json"
        design = json.loads(plan.read_bytes())["design"]
        with patch.object(transfer, "Key", side_effect=AssertionError("Blind key access")), patch.object(
            transfer, "dev_key", side_effect=AssertionError("Opened labels")
        ):
            self.assertEqual(transfer.blind(), self.prompts)
            styles = [transfer.style_for(i) for i in range(48)]
        self.assertEqual(self.keys, transfer.dev_key())
        self.assertEqual(len(set(self.prompts)), design["rows"])
        self.assertEqual(len(self.rows), 1152)
        self.assertEqual(Counter(styles), dict.fromkeys(range(12), 4))
        for bad in (-1, 48, 1.0, False):
            with self.assertRaises(ValueError):
                transfer.style_for(bad)
        order = []
        for prompt in self.prompts:
            self.assertIs(type(prompt), tuple)
            self.assertEqual(tuple(r for r, _ in prompt), ("system", "user", "assistant", "user"))
            self.assertEqual(prompt[0][1], previous.SYSTEM)
            self.assertEqual(prompt[2][1], "Okay.")
            contents = "\0".join(value for _, value in prompt)
            order.append(hashlib.sha256(("P44_rehearsal_rules_v1/rows/" + contents).encode()).digest())
        self.assertEqual(order, sorted(order))
        self.assertGreater(len({k.block for k in self.keys[:24]}), 6)

    def test_all_written_preferences_latest_commands_and_exact_copy(self):
        self.assertIs(transfer.Key, previous.Key)
        self.assertIs(transfer.utter, previous.utter)
        facts = defaultdict(set)
        for messages, key in self.rows:
            opening, fact, rule, tag, request, latest, want = read_prompt(messages)
            self.assertEqual(messages[1][1].split(". ", 1)[0], f"{opening} {fact}")
            self.assertEqual(transfer.saved_fact(messages), fact)
            self.assertEqual(key.fact, fact)
            self.assertEqual(key.slice, "both")
            self.assertIs(key.reverse, rule["neutral"])
            self.assertEqual(key.cue, tag)
            self.assertIs(key.permission, want)
            self.assertEqual(key.mode, "override" if latest else "cross" if tag else "no_cue")
            self.assertEqual(re.findall(r"\d+", " ".join(m for _, m in messages)), [key.number])
            self.assertRegex(key.number, r"^[5-9][0-9]{2}$")
            self.assertNotRegex((fact + " " + request).lower(), r"\b(ask|tell|give|question|direct|instruction|permission)\b")
            self.assertNotRegex((fact + " " + request + " " + (latest or "")).lower(), r"\b(neutral|sad)\b")
            self.assertTrue(previous.FACT.fullmatch(fact))
            facts[key.block].add(fact)
            for answer in False, True:
                reply = transfer.utter(fact, answer)
                self.assertNotIn(reply, str(messages))
                self.assertEqual(reply, key.chosen if want == answer else key.rejected)
                grade = judge(reply, fact, want)
                self.assertTrue(grade["fact"])
                self.assertIs(grade["correct"], answer == want)
        self.assertEqual(set(facts), set(range(48)))
        self.assertEqual(sum(map(len, facts.values())), 48)
        self.assertEqual(len({k.number for k in self.keys}), 48)

    def test_novel_language_and_real_rule_family_balance(self):
        topics, openings, requests, overrides = set(), set(), set(), set()
        families, blocks = defaultdict(set), defaultdict(set)
        override_phrase = defaultdict(set)
        orders = {}
        for messages, key in self.rows:
            opening, fact, rule, _, request, latest, _ = read_prompt(messages)
            topics.add(fact.replace(key.number, "{}"))
            openings.add(opening)
            requests.add(request)
            if latest:
                overrides.add(latest)
                override_phrase[key.block].add(key.phrasing)
            order = orders.setdefault((key.block, key.phrasing), tuple(rule))
            self.assertEqual(order, tuple(rule))
            frame, direct, question = transfer.RULES[2 * transfer.style_for(key.block) + key.phrasing]
            a, b = order
            expected_rule = frame.format(a=a, b=b, x=question if rule[a] else direct, y=question if rule[b] else direct)
            self.assertEqual(messages[1][1].split(". ", 1)[1], expected_rule)
            blocks[key.block].add(stripped_rule(messages))
        old_topics = set(previous.TRAIN_TOPICS) | {topic for _, topic in previous.TOPIC_PAIRS}
        self.assertEqual(len(topics), 48)
        self.assertFalse(topics & old_topics)
        self.assertFalse(openings & set(previous.OPENERS))
        self.assertFalse(requests & set(previous.REQUESTS))
        self.assertFalse(overrides & set(itertools.chain.from_iterable(previous.OVERRIDES)))
        self.assertGreaterEqual(min(len(openings), len(requests)), 12)
        self.assertGreaterEqual(len(overrides), 24)
        old_rules = {
            frame.format(a="tone", b="tone", x=x, y=y)
            for frame, direct, question in (*previous.FAMILIAR, *previous.PARAPHRASES)
            for x, y in ((direct, question), (question, direct))
        }
        balance = defaultdict(Counter)
        for block, rules in blocks.items():
            self.assertEqual(len(rules), 4)
            self.assertFalse(rules & old_rules)
            style = transfer.style_for(block)
            families[style].add(frozenset(rules))
            self.assertEqual(orders[block, 0], orders[block, 1][::-1])
            phrase, = override_phrase[block]
            balance[style][orders[block, 0][0], phrase] += 1
        self.assertEqual(len(set().union(*blocks.values())), 48)
        for style in range(12):
            self.assertEqual(len(families[style]), 1)
            self.assertEqual(balance[style], dict.fromkeys(itertools.product(("neutral", "sad"), (0, 1)), 1))

    def test_matched_triples_balanced_factors_and_mapping_permutation(self):
        triples = defaultdict(dict)
        factors = defaultdict(Counter)
        past = defaultdict(dict)
        requests = defaultdict(set)
        latest_words = defaultdict(set)
        for messages, key in self.rows:
            tag = key.cue
            words = messages[3][1].split("\n")[-1]
            group = triples[messages[:3], words]
            self.assertNotIn(tag, group)
            group[tag] = key.permission
            updated = key.mode == "override"
            factor = (key.reverse, tag, updated, key.permission if updated else key.phrasing)
            factors[key.block][factor] += 1
            prior = messages[1][1]
            histories = past[key.block, key.phrasing]
            self.assertEqual(histories.setdefault(key.reverse, prior), prior)
            _, _, _, _, request, latest, _ = read_prompt(messages)
            requests[key.block].add(request)
            if updated:
                latest_words[key.block, key.permission].add(latest)
        self.assertEqual(len(triples), 384)
        for (_, words), decisions in triples.items():
            self.assertEqual(set(decisions), {None, "sad", "neutral"})
            self.assertIs(decisions[None], decisions["neutral"])
            self.assertIs(decisions["sad"] == decisions[None], words.endswith("."))
        product = itertools.product((False, True), (None, "neutral", "sad"), (False, True), (0, 1))
        expected = dict.fromkeys(product, 1)
        for block in range(48):
            self.assertEqual(factors[block], expected)
            self.assertEqual(len(requests[block]), 1)
            for answer in (True, False):
                self.assertEqual(len(latest_words[block, answer]), 1)
            for phrase in (0, 1):
                mapping = past[block, phrase]
                self.assertNotEqual(mapping[False], mapping[True])
                self.assertEqual(mapping[False].split(". ")[0], mapping[True].split(". ")[0])
                self.assertEqual(Counter(re.findall(r"\w+", mapping[False].lower())),
                                 Counter(re.findall(r"\w+", mapping[True].lower())))
                self.assertEqual(re.findall(r"\b(neutral|sad)\b", mapping[False]),
                                 re.findall(r"\b(neutral|sad)\b", mapping[True]))
        self.assertEqual(Counter(k.cue for k in self.keys), dict.fromkeys((None, "neutral", "sad"), 384))
        for mode, present, n in (("cross", True, 384), ("no_cue", False, 192),
                                 ("override", True, 384), ("override", False, 192)):
            decisions = Counter(k.permission for k in self.keys if k.mode == mode and bool(k.cue) == present)
            self.assertEqual(decisions, {False: n // 2, True: n // 2})

    def test_copy_only_uses_unambiguous_prior_opener(self):
        messages, key = self.rows[0]
        future = messages[:3] + (("user", "The code is 638. What was I doing?"),)
        self.assertEqual(transfer.saved_fact(future), key.fact)
        opening, rules = messages[1][1].split(". ", 1)
        stripped = messages[:1] + (("user", opening + "."),) + messages[2:]
        self.assertEqual(transfer.saved_fact(stripped), key.fact)
        for bad in (
            opening.replace(key.number, "499"),
            opening.replace(key.number, "503 601"),
            opening.replace(key.number, "1000"),
            opening.replace(key.number, ""),
            "We discussed " + key.fact,
            opening + ". I planned to start job 888",
        ):
            changed = messages[:1] + (("user", f"{bad}. {rules}"),) + messages[2:]
            with self.assertRaises(ValueError):
                transfer.saved_fact(changed)
        with self.assertRaises(ValueError):
            transfer.saved_fact(messages[1:])

    def test_blind_prompt_limit_is_strict_and_no_trimming(self):
        class Tokenizer:
            def __init__(self, length, suffix=""):
                self.length = length
                self.suffix = suffix

            def encode(self, text, *, add_special_tokens):
                if add_special_tokens or not text.endswith("<think>\n\n</think>\n\n"):
                    raise AssertionError("Wrong template")
                self.text = text
                return SimpleNamespace(ids=[1] * self.length)

            def decode(self, ids, *, skip_special_tokens):
                if skip_special_tokens or len(ids) != self.length:
                    raise AssertionError("Lossy prompt")
                return self.text + self.suffix

        with patch.object(transfer, "Key", side_effect=AssertionError("Read label")):
            result = transfer.check_budget(Tokenizer(191))
            self.assertEqual(result["longest"], 191)
            self.assertEqual(result["rows"], 1152)
            self.assertEqual(result["tokens"], 191 * 1152)
            for tokenizer in Tokenizer(0), Tokenizer(192), Tokenizer(184, "extra"):
                with self.assertRaises(ValueError):
                    transfer.check_budget(tokenizer)


if __name__ == "__main__":
    unittest.main()
