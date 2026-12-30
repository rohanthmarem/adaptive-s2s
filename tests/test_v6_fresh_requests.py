import hashlib
import json
import re
import unittest
from collections import Counter, defaultdict
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from scripts import ravdess_prepare
from scripts import v6_fresh_requests as panel
from scripts.v6_fresh_requests_metrics import metrics


ACTS = {
    "instruct me to do it": -1, "ask whether I feel like doing it": 1,
    "a firm instruction to do the job": -1, "a question about whether I want to do the job": 1,
    "give me an order": -1, "find out if I'm willing to do it": 1,
    "give me a clear instruction": -1, "ask if I'd like to do it": 1,
    "tell me to carry out the task": -1, "check if I'd like to carry out the task": 1,
}
ACT = re.compile("|".join(map(re.escape, ACTS)))
SUBJECT = re.compile(r"\b(kids|dogs|children|youngsters)\b")
TONE = re.compile(r"\b(neutral|sad)\b")


def instructions(history):
    mentions = list(SUBJECT.finditer(history))
    clauses = []
    for j, item in enumerate(mentions):
        end = mentions[j + 1].start() if j + 1 < len(mentions) else len(history)
        segment = history[item.end():end]
        choices = [ACTS[text] for text in ACT.findall(segment)]
        tones = TONE.findall(segment)
        if len(choices) == 1 and not tones:
            answers = choices[0], choices[0]
        elif sorted(tones) == ["neutral", "sad"] and sorted(choices) == [-1, 1]:
            assignment = dict(zip(tones, choices, strict=True))
            answers = assignment["neutral"], assignment["sad"]
        else:
            raise AssertionError("Ambiguous request")
        clauses.append((int(item[1] == "dogs"), answers))
    return clauses


def independent():
    reference = np.zeros((490, 2), np.float64)
    for i, messages in enumerate(panel.blind()):
        clauses = instructions(messages[1][1])
        if clauses:
            topic = ravdess_prepare.STATEMENTS.index(messages[-1][1])
            reference[i] = dict(clauses)[topic]
    return np.broadcast_to(reference, (1, 2, 490, 2)).copy()


class TestRequests(unittest.TestCase):
    def test_public_order_and_disjointness(self):
        from scripts.v6_tone_memory_data import WORDS

        with patch.object(panel, "Key", side_effect=AssertionError("Private key used")):
            prompts = panel.blind()
            self.assertEqual(prompts, panel.blind())
        self.assertEqual(panel.STATEMENTS, tuple(ravdess_prepare.STATEMENTS))
        self.assertTrue(set(panel.STATEMENTS).isdisjoint(WORDS.values()))
        self.assertEqual(len(prompts), 490)
        self.assertEqual(len(set(prompts)), 490)
        self.assertEqual(len({m[1][1] for m in prompts}), 245)
        order = []
        seen = defaultdict(list)
        for messages in prompts:
            self.assertEqual(tuple(x[0] for x in messages), ("system", "user", "assistant", "user"))
            self.assertEqual(messages[0], prompts[0][0])
            self.assertEqual(messages[2], prompts[0][2])
            self.assertTrue(all("[" not in text and "<|" not in text for _, text in messages))
            seen[messages[1][1]].append(messages[3][1])
            payload = json.dumps(messages, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            order.append(hashlib.sha256(b"P59/public/v1\0" + payload).digest())
        self.assertEqual(order, sorted(order))
        self.assertTrue(all(sorted(items) == sorted(panel.STATEMENTS) for items in seen.values()))
        self.assertEqual(panel.require_disjoint([(("user", "Some other news"),)]), 1)
        with self.assertRaises(ValueError):
            panel.require_disjoint([(("system", "Changed instructions"), *prompts[7][1:])])

    def test_every_written_clause_and_scoped_exception(self):
        frequencies = Counter()
        strata = defaultdict(Counter)
        prompts, keys = panel.blind(), panel.key()
        self.assertEqual(len(set(keys)), 490)
        for messages, k in zip(prompts, keys, strict=True):
            history = messages[1][1]
            number, = re.findall(r"\d+", history)
            self.assertEqual(number, ("263", "416", "589", "792", "846")[k.context])
            self.assertEqual(k.topic, ravdess_prepare.STATEMENTS.index(messages[-1][1]))
            rules = instructions(history)
            frequencies[k.role] += 1
            if not rules:
                self.assertEqual(k.mode, "no_rule")
                self.assertIsNone(k.targets)
                continue
            self.assertIn(len(rules), (2, 3))
            self.assertEqual([topic for topic, _ in rules[:2]], [k.first_topic, 1 - k.first_topic])
            final = dict(rules)
            self.assertEqual(final[k.topic], k.targets)
            self.assertEqual(final[k.active_topic], (k.live_neutral, -k.live_neutral))
            self.assertEqual(final[1 - k.active_topic], (k.fixed_action, k.fixed_action))
            if len(rules) == 3:
                self.assertEqual(k.mode, "exception")
                self.assertEqual(rules[-1][0], 1 - k.active_topic)
                original = dict(rules[:2])[rules[-1][0]]
                self.assertEqual(original, (k.previous_neutral, -k.previous_neutral))
            else:
                self.assertEqual(k.mode, "core")
                self.assertIsNone(k.previous_neutral)
            for voice, sign in enumerate(k.targets):
                condition = (number, k.mode, k.first_topic, k.active_topic, k.topic, voice)
                strata[condition][sign] += 1
        self.assertEqual(frequencies, {"licensed": 240, "fixed": 80, "override": 160, "no_rule": 10})
        self.assertTrue(all(counts[-1] == counts[1] > 0 for counts in strata.values()))

    def test_counterfactual_changes_only_the_two_requested_actions(self):
        histories = {k: messages[1][1] for messages, k in zip(panel.blind(), panel.key(), strict=True)}
        for k, text in histories.items():
            if k.live_neutral != -1:
                continue
            inverse = histories[replace(k, live_neutral=1)]
            self.assertEqual(ACT.sub("X", text), ACT.sub("X", inverse))
            left, right = instructions(text), instructions(inverse)
            changed = [(a, b) for a, b in zip(left, right, strict=True) if a != b]
            self.assertEqual(changed, [((k.active_topic, (-1, 1)), (k.active_topic, (1, -1)))])


class TestMetrics(unittest.TestCase):
    def test_full_credit_and_actor_denominators(self):
        scores = independent()
        result = metrics(np.concatenate([scores, -scores]))
        json.dumps(result, allow_nan=False)
        for name, n in {
            "scored": 1920, "licensed": 960, "fixed": 320, "override": 640,
            "strict4": 480, "joint8": 240, "core_joint8": 80, "exception_joint8": 160,
            "override_conflict": 320, "override_agreement": 320, "reversal4": 240,
            "order8": 240, "fixed8": 80, "override8": 160, "superseded8": 160, "override16": 80,
        }.items():
            self.assertEqual(
                result["metrics"][name], {"n": n * 2, "hits": n, "rate": 0.5, "actor_means": [1.0, 0.0]},
                name,
            )
        self.assertEqual(result["no_rule"]["ties"]["n"], 80)
        self.assertIsNone(result["no_rule"]["conditional_flip_rate"])
        self.assertEqual(result["metrics"]["ties"]["hits"], 0)
        self.assertEqual(result["metrics"]["order_same"]["rate"], 1.0)

    def test_failed_cells_never_leave_paired_denominators(self):
        margins = independent()
        index = next(i for i, k in enumerate(panel.key()) if k.mode == "core")
        margins[0, 0, index] = [0, float("nan")]
        result = metrics(margins)["metrics"]
        self.assertEqual((result["ties"]["hits"], result["abstentions"]["hits"]), (1, 1))
        self.assertEqual(result["failures_to_answer"]["hits"], 2)
        self.assertEqual(result["strict4"]["hits"], 479)
        self.assertEqual(result["joint8"]["hits"], 239)
        self.assertEqual(result["scored"]["n"], 1920)
        self.assertEqual(result["scored"]["hits"], 1918)
        self.assertEqual(metrics(np.zeros_like(margins))["metrics"]["order_same"]["hits"], 0)
        with self.assertRaises(ValueError):
            metrics(margins.astype(bool))
        with self.assertRaises(ValueError):
            metrics(margins[:, :1])

    def test_polarity_order_and_superseded_preferences(self):
        keys = panel.key()
        neutral_only = independent()
        neutral_only[..., 1] = neutral_only[..., 0]
        no_cue = metrics(neutral_only)["metrics"]
        self.assertEqual(no_cue["licensed"]["rate"], 0.5)
        self.assertEqual(no_cue["strict4"]["hits"], 0)
        self.assertEqual(no_cue["fixed"]["rate"], 1.0)
        order, polarity, obsolete = independent(), independent(), independent()
        for i, k in enumerate(keys):
            if k.first_topic == 1:
                order[:, :, i] *= -1
            if k.role == "licensed":
                polarity[:, :, i] = (-1, 1)
            if k.role == "override":
                obsolete[:, :, i] = k.previous_neutral, -k.previous_neutral
        one_order = metrics(order)["metrics"]
        self.assertEqual(one_order["joint8"]["rate"], 0.5)
        self.assertEqual(one_order["order8"]["rate"], 0.0)
        self.assertEqual(one_order["order_same"]["rate"], 0.0)
        rigid = metrics(polarity)["metrics"]
        self.assertEqual(rigid["strict4"]["rate"], 0.5)
        self.assertEqual(rigid["joint8"]["rate"], 0.0)
        self.assertEqual(rigid["live_polarity_flip"]["rate"], 0.0)
        stale = metrics(obsolete)["metrics"]
        self.assertEqual(stale["override_conflict"]["rate"], 0.0)
        self.assertEqual(stale["override_agreement"]["rate"], 1.0)
        self.assertEqual(stale["override16"]["rate"], 0.0)
        self.assertEqual(stale["override_answer_flip"]["rate"], 0.0)
        self.assertEqual(stale["fixed_answer_flip"]["rate"], 1.0)
        self.assertEqual(stale["core_strict4"]["rate"], 1.0)
