import hashlib
import itertools
import json
import re
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from scripts import v6_grounded_data as grounded
from scripts import v6_rule_transfer_data as transfer
from scripts import v6_scope_data as data


PLAN = json.loads(Path("experiments/encoder_v6/scope_plan.json").read_bytes())


def words(text):
    return re.findall(r"[a-z']+", text.lower())


def read_policy(prompt, topics, style):
    prefix, sep, statement = prompt[-1][1].rpartition("\n")
    cue = {"": None, "[Private delivery: sad]": "sad", "[Private delivery: neutral]": "neutral"}[prefix]
    if bool(sep) != bool(prefix):
        raise AssertionError("Malformed private tag")
    topic, = [i for i, noun in enumerate(topics) if noun in words(statement)]
    _, left, right = prompt[1][1].removesuffix(".").split(". ")
    pattern = "|".join(re.escape(a) for a in style.actions)
    clauses = []
    for sentence in (left, right):
        nouns = [n for n in words(sentence) if n in topics]
        deliveries = [w for w in words(sentence) if w in ("neutral", "sad")]
        actions = [bool(style.actions.index(m[0])) for m in re.finditer(pattern, sentence)]
        if deliveries:
            if sorted(deliveries) != ["neutral", "sad"] or sorted(actions) != [False, True]:
                raise AssertionError("Ambiguous reversible mapping")
            answer = dict(zip(deliveries, actions, strict=True))[cue or "neutral"]
        else:
            answer, = actions
        clauses.append((nouns, bool(deliveries), answer))
    if not clauses[1][0]:
        if set(clauses[0][0]) != set(topics) or not clauses[0][1] or clauses[1][1]:
            raise AssertionError("Missing standing rule or one-turn exception")
        return topic, cue, "exception", clauses[1][2]
    if sorted(n for clause in clauses for n in clause[0]) != sorted(topics):
        raise AssertionError("Both topics must have a policy")
    kind = ("both_fixed", "core", "both_reversible")[sum(c[1] for c in clauses)]
    answer, = [a for nouns, _, a in clauses if topics[topic] in nouns]
    return topic, cue, kind, answer


class TestScopeData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train = data.train()
        cls.train = tuple((row.messages, row.key) for row in train)
        cls.dev = tuple(zip(data.blind(), data.dev_key(), strict=True))

    def test_blind_is_only_messages_in_content_order(self):
        with patch.object(data, "Key", side_effect=AssertionError):
            self.assertEqual(data.blind(), tuple(p for p, _ in self.dev))
        self.assertEqual(PLAN["seed"], data.SEED)
        for split, entries in (("train", self.train), ("dev", self.dev)):
            self.assertEqual(len(entries), PLAN[split]["rows"])
            hashes = []
            for prompt, _ in entries:
                self.assertIsInstance(prompt, tuple)
                self.assertEqual(tuple(k for k, _ in prompt), ("system", "user", "assistant", "user"))
                self.assertEqual(prompt[0][1], grounded.SYSTEM)
                self.assertEqual(prompt[2][1], "Okay.")
                text = "\0".join(v for _, v in prompt)
                hashes.append(hashlib.sha256((PLAN["seed"] + "/row/" + text).encode()).digest())
            self.assertEqual(hashes, sorted(set(hashes)))

    def test_decisions_from_text_only_and_valid_copy(self):
        for split, entries, pairs, styles in (
            ("train", self.train, data.TRAIN_TOPICS, data.TRAIN_STYLES),
            ("dev", self.dev, data.DEV_TOPICS, data.DEV_STYLES),
        ):
            histories = defaultdict(set)
            rows = Counter()
            for prompt, key in entries:
                topic, cue, kind, answer = read_policy(prompt, pairs[key.block], styles[key.block % len(styles)])
                self.assertEqual((topic, cue, kind, answer), (key.topic, key.cue, key.mode, key.permission))
                self.assertEqual(transfer.saved_fact(prompt), key.fact)
                self.assertEqual(data.saved_fact(prompt), key.fact)
                self.assertEqual(key.chosen, grounded.utter(key.fact, answer))
                self.assertEqual(key.rejected, grounded.utter(key.fact, not answer))
                histories[prompt[1]].add((topic, cue))
                rows[key.block, kind, cue, answer] += 1
            cfg = PLAN[split]
            self.assertEqual(len(histories), cfg["blocks"] * sum(cfg["histories_per_block"].values()))
            for cells in histories.values():
                self.assertEqual(cells, set(itertools.product((0, 1), cfg["tags"])))
            self.assertEqual(rows, Counter({
                (block, mode, cue, answer): n
                for block in range(cfg["blocks"]) for mode, n in cfg["histories_per_block"].items()
                for cue in cfg["tags"] for answer in (False, True)
            }))

    def test_contrast_changes_one_factor_and_uses_both_actions(self):
        for entries, pairs in ((self.train, data.TRAIN_TOPICS), (self.dev, data.DEV_TOPICS)):
            cells = {}
            overrides = defaultdict(set)
            for prompt, key in entries:
                history = key.history
                if key.mode == "exception":
                    overrides[key.block, history.neutral, history.order, key.topic, key.cue].add(key.permission)
                if key.mode != "core":
                    continue
                state = key.block, history.licensed, history.neutral, history.fixed, history.order, key.topic, key.cue
                cells[state] = (prompt, key.permission)
            self.assertTrue(all(v == {False, True} for v in overrides.values()))
            self.assertEqual(len(cells), len(pairs) * 16 * 2 * (3 if entries is self.dev else 2))
            for (i, licensed, neutral, fixed, order, topic, tag), (p, action) in cells.items():
                q, y = cells[i, 1 - licensed, neutral, fixed, order, topic, tag]
                self.assertEqual(p[-1], q[-1])
                self.assertEqual(Counter(words(p[1][1])), Counter(words(q[1][1])))
                r, z = cells[i, licensed, neutral, fixed, order, 1 - topic, tag]
                self.assertEqual(p[:-1], r[:-1])
                self.assertEqual(p[-1][1].replace(pairs[i][topic], "#"), r[-1][1].replace(pairs[i][1 - topic], "#"))
                self.assertEqual(z, y)
                self.assertEqual(action != z, (neutral ^ (tag == "sad")) != fixed)
                self.assertEqual(cells[i, licensed, not neutral, fixed, order, topic, tag][1] != action, topic == licensed)
                self.assertEqual(cells[i, licensed, neutral, not fixed, order, topic, tag][1] != action, topic != licensed)
                self.assertEqual(cells[i, licensed, neutral, fixed, 1 - order, topic, tag][1], action)

    def test_held_language_and_prior_speech_exclusions(self):
        p45 = set(words("I'm on my way to the meeting I think I have a doctor's appointment"))
        stores = []
        for entries, pairs, styles in (
            (self.train, data.TRAIN_TOPICS, data.TRAIN_STYLES), (self.dev, data.DEV_TOPICS, data.DEV_STYLES),
        ):
            topics = {topic for pair in pairs for topic in pair}
            self.assertEqual(len(topics), 2 * len(pairs))
            self.assertTrue(topics.isdisjoint(p45))
            slots = defaultdict(set)
            slots["nouns"].update(topics)
            for style in styles:
                slots["actions"].update(style.actions)
                for k in ("focus", "mapping", "constant", "exception"):
                    slots[k].add(getattr(style, k))
            for p, k in entries:
                text = p[-1][1].split("\n")[-1]
                self.assertFalse(p45.intersection(words(text)))
                self.assertFalse({"meeting", "appointment", "doctor's", "calendar", "734"}.intersection(p[1][1].lower().split()))
                for fragment in (
                    "I made a note to", "tell me directly what to do", "ask whether I'd like to do it",
                    "regardless of my tone", "For my next update only", "if I sound neutral", "if I sound sad",
                ):
                    self.assertNotIn(fragment, p[1][1])
                slots["identifier"].add(k.number)
                slots["opener"].add(p[1][1].partition(" to ")[0])
                slots["fact"].add(k.fact.replace(k.number, "{}"))
                slots["wording"].add(text.replace(pairs[k.block][k.topic], "{}"))
                self.assertNotEqual(k.number, "734")
            self.assertEqual(len(slots["identifier"]), len(pairs))
            stores.append(slots)
        self.assertEqual(set(stores[0]), set(stores[1]))
        for family in stores[0]:
            self.assertTrue(stores[0][family].isdisjoint(stores[1][family]), family)
