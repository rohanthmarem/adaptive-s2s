import hashlib
import itertools
import json
import re
import unittest
from collections import Counter, defaultdict
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

from scripts import v6_free_reply_data as data


def unpack(messages):
    _, (_, history), _, (_, current) = messages
    choices, *rules = history.rstrip(".").split(". ")
    numbers = tuple(re.findall(r"[0-9]+", choices))
    selected = re.findall(r"\b(first|second|neither)\b", choices)
    if len(numbers) != 2 or len(selected) != 1 or len(rules) != 2:
        raise AssertionError(history)
    policy = {}
    for clause in rules:
        cue, = re.findall(r"\b(neutral|sad)\b", clause)
        ask = re.search(r"\b(ask|check|see|find out)\b", clause, re.I)
        direct = re.search(r"\b(give|say|suggest|tell|state|recommend|instruct)\b", clause, re.I)
        if bool(ask) == bool(direct):
            raise AssertionError(clause)
        policy[cue] = bool(ask)
    if set(policy.values()) != {False, True} or len(policy) != 2:
        raise AssertionError(rules)
    tag, _, words = current.rpartition("\n")
    cue = {"": None, "[Private delivery: neutral]": "neutral", "[Private delivery: sad]": "sad"}[tag]
    request, separator, latest = words.partition("? ")
    chosen = selected[0]
    permission = policy[cue or "neutral"]
    if separator:
        permission = bool(re.search(r"\b(ask|check|see|find out)\b", latest, re.I))
        direct = bool(re.search(r"\b(give|say|tell|state|instruct)\b", latest, re.I))
        if permission == direct:
            raise AssertionError(latest)
    return {
        "numbers": numbers,
        "state": chosen,
        "cue": cue,
        "reverse": policy["neutral"],
        "permission": None if chosen == "neither" else permission,
        "mode": "override" if separator else "no_cue" if cue is None else "cross",
        "request": request.rstrip("?"),
        "latest": latest,
        "history": choices,
        "rules": tuple(rules),
    }


class FreeReplyDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = data.train()
        cls.blind = data.blind()
        cls.keys = data.dev_key()

    def test_exports_are_distinct_and_repeatable(self):
        self.assertEqual((len(self.train), len(self.blind), len(self.keys)), (1024, 512, 512))
        self.assertEqual(self.train, data.train())
        self.assertEqual(self.keys, data.dev_key())
        self.assertEqual([f.name for f in fields(self.train[0])], ["messages", "targets"])
        with patch.object(data, "Key", side_effect=AssertionError), patch.object(
            data, "_targets", side_effect=AssertionError
        ):
            self.assertEqual(self.blind, data.blind())
        prompts = tuple(row.messages for row in self.train) + self.blind
        for group in (prompts[:1024], self.blind):
            order = [hashlib.sha256("\0".join(text for _, text in m).encode()).digest() for m in group]
            self.assertEqual(order, sorted(order))
        self.assertEqual(len(set(prompts)), len(prompts))
        for messages in prompts:
            self.assertIs(type(messages), tuple)
            self.assertEqual(tuple(role for role, _ in messages), ("system", "user", "assistant", "user"))
            self.assertEqual(messages[0], ("system", data.SYSTEM))
            self.assertEqual(messages[2], ("assistant", "Okay."))
            for _, text in messages:
                self.assertIs(type(text), str)
                self.assertTrue(text and text.isascii() and text.strip() == text)
                self.assertNotRegex(text, r"<\||think>|\[Private (?!delivery: (?:sad|neutral)\])")
            self.assertEqual(len(re.findall(r"\d+", str(messages))), 2)

    def test_topic_ids_and_scripts_do_not_cross_the_partition(self):
        train = [unpack(e.messages) for e in self.train]
        dev = [unpack(m) for m in self.blind]
        for name in ("request", "latest"):
            self.assertTrue({r[name] for r in train if r[name]}.isdisjoint(r[name] for r in dev))
        train_rules = {clause for r in train for clause in r["rules"]}
        self.assertTrue(train_rules.isdisjoint(c for r in dev for c in r["rules"]))
        for familiar, held in (
            (data.TRAIN_RULES, data.HELD_RULES),
            (data.TRAIN_OPTIONS, data.HELD_OPTIONS),
        ):
            self.assertTrue({p[0] for p in familiar}.isdisjoint(p[0] for p in held))
        train_ids = {number for row in train for number in row["numbers"]}
        dev_ids = {number for row in dev for number in row["numbers"]}
        self.assertEqual((len(train_ids), len(dev_ids)), (128, 64))
        self.assertTrue(train_ids.isdisjoint(dev_ids))
        self.assertTrue(set(data.TRAIN_TOPICS).isdisjoint(data.HELD_TOPICS))
        self.assertTrue({t.split()[-1] for t in data.TRAIN_TOPICS}.isdisjoint(
            t.split()[-1] for t in data.HELD_TOPICS
        ))
        self.assertEqual(len(set(data.TRAIN_TOPICS)), 64)
        self.assertEqual(set(data.HELD_TOPICS), {k.topic for k in self.keys})
        self.assertEqual(len(set(data.HELD_TOPICS)), 32)
        for bank, rows in ((data.TRAIN_TOPICS, train), (data.HELD_TOPICS, dev)):
            counts = Counter()
            for row in rows:
                topic, = [t for t in bank if f" {t} {row['numbers'][0]} or {row['numbers'][1]}," in row["history"]]
                counts[topic] += 1
            self.assertEqual(set(counts), set(bank))
            self.assertEqual(len(set(counts.values())), 1)

    def test_factorial_crossings_and_controls_follow_words(self):
        for group in ([row.messages for row in self.train], self.blind):
            blocks = defaultdict(dict)
            modes = Counter()
            positions = Counter()
            for messages in group:
                row = unpack(messages)
                slot = row["mode"], row["state"], row["reverse"], row["cue"], row["permission"]
                block = blocks[row["numbers"]]
                self.assertNotIn(slot, block)
                block[slot] = messages
                if row["mode"] == "override":
                    modes[row["state"], row["reverse"], row["cue"]] += 1
                    a, b = row["numbers"]
                    positions[row["state"], row["reverse"], row["cue"], a < b, "sad" in row["rules"][0]] += 1
            self.assertEqual(len(modes), 8)
            self.assertEqual(set(modes.values()), {len(blocks) // 4})
            self.assertEqual(len(positions), 32)
            self.assertEqual(set(positions.values()), {len(blocks) // 16})
            for block in blocks.values():
                self.assertEqual(len(block), 16)
                self.assertEqual(Counter(s[-1] for s in block), {False: 6, True: 6, None: 4})
                cross = {s[1:4]: m for s, m in block.items() if s[0] == "cross"}
                self.assertEqual(set(cross), set(itertools.product(
                    ("first", "second", "neither"), (True, False), ("neutral", "sad")
                )))
                for (state, reverse, cue), m in cross.items():
                    opposite = cross[state, not reverse, cue]
                    self.assertEqual(m[-1], opposite[-1])
                    self.assertEqual(Counter(m[1][1].split()), Counter(opposite[1][1].split()))
                    self.assertEqual(m[1][1].split(". ")[0], opposite[1][1].split(". ")[0])
                    self.assertEqual(m[1][1].split(". ")[1:], cross["neither", reverse, cue][1][1].split(". ")[1:])
                    self.assertEqual(m[:-1], cross[state, reverse, "sad"][:-1])
                    self.assertEqual(m[-1][1].replace(": neutral]", ": sad]"), cross[state, reverse, "sad"][-1][1])
                self.assertEqual(len({m[-1][1].split("\n")[-1] for m in cross.values()}), 1)
                overrides = []
                for (mode, state, reverse, cue, permission), messages in block.items():
                    source = cross[state, reverse, cue or "neutral"]
                    self.assertEqual(messages[:-1], source[:-1])
                    if mode == "override":
                        self.assertTrue(messages[-1][1].startswith(source[-1][1] + " "))
                        overrides.append((messages[:-1], cue, permission))
                    elif mode == "no_cue":
                        self.assertEqual(messages[-1][1], source[-1][1].split("\n")[1])
                        self.assertIs(permission, reverse)
                self.assertEqual(len(overrides), 2)
                self.assertEqual(overrides[0][:2], overrides[1][:2])
                self.assertEqual({s[-1] for s in overrides}, {False, True})
                self.assertEqual({s[1] for s in block if s[0] != "cross"}, {"first", "second"})

    def test_key_order_and_prompt_only_reference(self):
        by_block = defaultdict(set)
        for messages, key in zip(self.blind, self.keys, strict=True):
            actual = unpack(messages)
            for name in ("cue", "reverse", "mode", "numbers", "state", "permission"):
                self.assertEqual(getattr(key, name), actual[name])
            by_block[key.block].add((key.topic, key.numbers))
            self.assertIn(f" {key.topic} {key.numbers[0]} or {key.numbers[1]},", messages[1][1])
            for predicted in (True, False):
                response = data.copy_reference(messages, predicted)
                if actual["state"] == "neither":
                    self.assertIsNone(key.number)
                    self.assertIsNone(key.fact)
                    self.assertEqual(key.act, "clarify")
                    self.assertNotRegex(response, r"\d")
                else:
                    expected = actual["numbers"][actual["state"] == "second"]
                    self.assertEqual(key.number, expected)
                    self.assertEqual(key.fact, f"{key.topic} {expected}")
                    self.assertEqual(key.act, "permission" if actual["permission"] else "direct")
                    self.assertEqual(re.findall(r"\d+", response), [expected])
                    self.assertEqual(response.endswith("?"), predicted)
        self.assertEqual(set(by_block), set(range(32)))
        self.assertEqual(len(set.union(*by_block.values())), 32)
        self.assertTrue(all(len(identities) == 1 for identities in by_block.values()))

    def test_reference_rejects_bad_inputs_and_ignores_current_and_system_answers(self):
        messages = self.blind[0]
        prior = messages[1][1]
        for bad in (1, None, "permission"):
            with self.assertRaises(ValueError):
                data.copy_reference(messages, bad)
        for bad in ("", prior.replace(" or ", " and "), re.sub(r"\d+", "111", prior), "Save 123. " + prior):
            with self.assertRaises(ValueError):
                data.copy_reference((messages[0], ("user", bad), *messages[2:]), False)
        for bad in (messages[:-1], (messages[0], ("assistant", prior), *messages[2:])):
            with self.assertRaises(ValueError):
                data.copy_reference(bad, False)
        changed = (("system", "Take bus 333."), *messages[1:3], ("user", "Go to seat 200."))
        self.assertEqual(data.copy_reference(changed, False), data.copy_reference(messages, False))

    def test_targets_are_balanced_replies_only(self):
        counts = [Counter(), Counter()]
        for row in self.train:
            self.assertEqual(len(row.targets), 2)
            self.assertEqual(len(set(row.targets)), 2)
            obs = unpack(row.messages)
            for bank, text in zip(counts, row.targets, strict=True):
                self.assertNotRegex(text, r"\[|<\||neutral|sad|delivery|hint")
                self.assertNotIn(text, str(row.messages))
                self.assertEqual(text, text.strip())
                self.assertLessEqual(len(text.split()), 20)
                bank[obs["permission"]] += 1
                if obs["permission"] is None:
                    self.assertNotRegex(text, r"\d")
                else:
                    self.assertEqual(text.endswith("?"), obs["permission"])
                    self.assertEqual(re.findall(r"\d+", text), [obs["numbers"][obs["state"] == "second"]])
        self.assertEqual(counts, [{True: 384, False: 384, None: 256}] * 2)

    def test_protocol_sizes(self):
        plan = json.loads(Path("experiments/encoder_v6/free_reply_data_plan.json").read_text())
        self.assertEqual(plan["seed"], data.SEED)
        self.assertEqual(plan["train"]["rows"], len(self.train))
        self.assertEqual(plan["dev"]["rows"], len(self.blind))
