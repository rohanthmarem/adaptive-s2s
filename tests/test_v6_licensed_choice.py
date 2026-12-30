import hashlib
import itertools
import json
import re
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_licensed_choice as study
from scripts import v6_rule_transfer_data as p44
from scripts.v6_grounded_inputs import delivery
from scripts.v6_rule_transfer_inputs import lookup


def action(words):
    if ("ask whether" in words) == ("tell me directly" in words):
        raise AssertionError(words)
    return int("ask whether" in words)


def interpret(prompt):
    code, words = delivery(prompt)
    script = ("I'm on my way to the meeting", "I think I have a doctor's appointment").index(words)
    fact, one, two = prompt[1][1].split(". ")
    if fact != "I made a note to review calendar entry 734":
        raise AssertionError(fact)
    if one.startswith("My next update will be"):
        if re.search(r"\b(ask|tell|neutral|sad|always)\b", one + " " + two):
            raise AssertionError("A delivery rule reached the no-rule probe")
        return ("no_rule",), script, code, int(code == 1)
    order = int("if I sound neutral" in two)
    rule, other = (two, one) if order else (one, two)
    trigger, commands = rule.split(" updates, if I sound neutral, ")
    neutral, sad = map(action, commands.split(", and if I sound sad, "))
    if neutral == sad:
        raise AssertionError("Both deliveries use the same action")
    if trigger == "For meeting or appointment":
        if order or not other.startswith("For my next update only, ignore that rule and always "):
            raise AssertionError("Exception must be an explicit prior instruction")
        fixed = action(other)
        return ("exception", neutral, fixed), script, code, fixed
    topics = ("For meeting", "For appointment")
    active = topics.index(trigger)
    if not other.startswith(topics[1 - active] + " updates, always ") or "regardless of my tone" not in other:
        raise AssertionError("Missing disjoint fixed instruction")
    fixed = action(other)
    decision = (sad if code == 1 else neutral) if script == active else fixed
    return ("core", active, neutral, fixed, order), script, code, decision


def routes(*rows):
    return np.asarray(rows, dtype=np.int64)


GOOD = ((0, 1), (0, 1))
INVERTED = ((1, 0), (1, 0))
COLLAPSED = ((0, 0), (1, 1))
PARTIAL = ((-1, 1), (0, -1))


class LicensedChoice(unittest.TestCase):
    def setUp(self):
        self.prompts = study.blind()
        self.cells = [interpret(p) for p in self.prompts]
        self.correct = np.asarray([[1.0 if c[3] else -1.0 for c in self.cells]], np.float32)

    def evaluate(self, scores=None, encoded=None):
        return study.evaluate({"head": self.correct if scores is None else scores},
                              {"voice": routes(GOOD) if encoded is None else encoded})

    def test_independent_language_factorial_and_p44_contract(self):
        self.assertIs(type(self.prompts), tuple)
        self.assertEqual(self.prompts, study.blind())
        self.assertEqual(len(set(self.prompts)), 126)
        self.assertEqual(study.SCRIPTS, ("IOM", "ITH"))
        self.assertEqual(study.VOICES, ("NEU", "SAD"))
        digests = []
        for prompt in self.prompts:
            self.assertEqual(tuple(r for r, _ in prompt), ("system", "user", "assistant", "user"))
            self.assertEqual(prompt[0][1], p44.SYSTEM)
            self.assertEqual(prompt[2][1], "Okay.")
            self.assertEqual(p44.saved_fact(prompt), "review calendar entry 734")
            message = "\0".join(text for _, text in prompt)
            digests.append(hashlib.sha256(("P45_licensed_v1/" + message).encode()).digest())
        self.assertEqual(sorted(digests), digests)
        histories = [("core", *x) for x in itertools.product((0, 1), repeat=4)]
        histories.extend(("exception", *x) for x in itertools.product((0, 1), repeat=2))
        histories.append(("no_rule",))
        expected = itertools.product(histories, (0, 1), range(3))
        self.assertEqual(Counter(c[:3] for c in self.cells), Counter(expected))
        mapping = lookup(self.prompts)
        for cell, i in zip(self.cells, mapping["fallback"], strict=True):
            if cell[2] == 2:
                self.assertEqual(self.cells[i], (*cell[:2], 0, cell[3]))
        self.assertEqual(len(set(mapping["fallback"])), 84)
        for bit in range(2):
            for h in histories[:16]:
                a = next(p for p, c in zip(self.prompts, self.cells, strict=True) if c[:3] == (h, bit, 0))
                other = ("core", 1 - h[1], *h[2:])
                b = next(p for p, c in zip(self.prompts, self.cells, strict=True) if c[:3] == (other, bit, 0))
                self.assertEqual(Counter(a[1][1].split()), Counter(b[1][1].split()))
                self.assertEqual(a[3], b[3])

    def test_perfect_and_word_blind_controls(self):
        results = self.evaluate()
        head = results["scorers"]["head"]
        voice = head["encoders"]["voice"]
        self.assertFalse(results["promotion"])
        self.assertEqual(results["copy"]["valid"], 252)
        for name, n in (("strict4", 16), ("checkerboard", 8), ("agreement", 8), ("joint8", 8),
                        ("reversal4", 8), ("licensed", 32), ("fixed", 32), ("exception4", 4)):
            metric = voice["observed"]["metrics"][name]
            self.assertEqual((metric["n"], metric["per_seed"], metric["rate"]), (n, [n], 1))
        swapped = voice["swapped"]["metrics"]
        self.assertEqual((swapped["licensed"]["rate"], swapped["fixed"]["rate"]), (0, 1))
        words = voice["words_swapped"]["metrics"]
        self.assertEqual((words["checkerboard"]["rate"], words["agreement"]["rate"]), (0, 1))
        self.assertEqual((words["licensed"]["rate"], words["fixed"]["rate"]), (0.5, 0.5))
        self.assertEqual(words["strict4"]["rate"], 0)
        self.assertEqual(head["reference"]["ingress_neutral"]["metrics"]["strict4"]["rate"], 0)
        self.assertEqual(head["fallback"]["ingress_neutral"]["all"]["rate"], 1)
        self.assertEqual(voice["observed"]["sensitivity"]["licensed"]["flip_rate"], 1)
        self.assertEqual(voice["observed"]["sensitivity"]["fixed"]["flip_rate"], 0)
        self.assertEqual(voice["observed"]["sensitivity"]["exception"]["flip_rate"], 0)
        self.assertEqual(voice["observed"]["sensitivity"]["no_rule"]["flip_rate"], 1)
        self.assertNotIn("calendar entry", json.dumps(results, allow_nan=False))
        blind = self.correct.copy()
        for i, (h, _, tag, _) in enumerate(self.cells):
            j = next(k for k, c in enumerate(self.cells) if c[:3] == (h, 0, tag))
            blind[0, i] = self.correct[0, j]
        baseline = self.evaluate(blind)["scorers"]["head"]["reference"]["oracle"]["metrics"]
        self.assertEqual(baseline["checkerboard"]["rate"], 0)
        self.assertEqual(baseline["strict4"]["rate"], 0)
        self.assertEqual(baseline["agreement"]["rate"], 1)

    def test_inversion_collapse_and_abstention_preserve_all_actor_denominators(self):
        results = self.evaluate(encoded=routes(GOOD, INVERTED, COLLAPSED, PARTIAL))
        direction = results["routes"]["voice"]["all"]
        for label, n in (("pairs", 8), ("correct", 2), ("inverted", 2), ("collapsed_neutral", 1),
                         ("collapsed_sad", 1), ("incomplete", 2), ("abstentions", 2)):
            self.assertEqual(direction[label], n)
        voice = results["scorers"]["head"]["encoders"]["voice"]
        strict = voice["observed"]["metrics"]["strict4"]
        self.assertEqual((strict["n"], strict["per_seed"], strict["rate"]), (64, [16], 0.25))
        parts = voice["licensed_breakdown"]
        self.assertEqual(sum(v["mean"] for v in parts.values()), 128)
        self.assertEqual(parts["right_route_right_rule"]["per_seed"], [64])
        self.assertEqual(parts["wrong_route_right_rule"]["per_seed"], [48])
        self.assertEqual(parts["abstained"]["per_seed"], [16])
        self.assertEqual(voice["observed"]["sensitivity"]["fixed"]["incomplete"], [16])
        self.assertEqual(voice["contrasts"]["swapped"]["strict4"]["delta"], 0)
        missed = self.evaluate(encoded=routes(((-1, -1), (-1, -1))))["scorers"]["head"]
        report = missed["encoders"]["voice"]["observed"]
        self.assertEqual(report["metrics"]["exception4"]["rate"], 0)
        self.assertIsNone(report["sensitivity"]["fixed"]["flip_rate"])
        self.assertEqual(report["sensitivity"]["fixed"]["incomplete"], [16])
        self.assertEqual(missed["fallback"]["ingress_neutral"]["all"]["rate"], 1)
        json.dumps(missed, allow_nan=False)

    def test_double_inversion_and_unlicensed_tone_leakage(self):
        scores = self.correct.copy()
        for i, (h, script, code, _) in enumerate(self.cells):
            if h[0] == "core" and h[1] == script and code != 2:
                scores[0, i] *= -1
        result = self.evaluate(scores, routes(INVERTED))["scorers"]["head"]
        voice = result["encoders"]["voice"]
        self.assertEqual(voice["observed"]["metrics"]["strict4"]["rate"], 1)
        self.assertEqual(voice["licensed_breakdown"]["double_inversion"]["per_seed"], [32])
        self.assertEqual(result["reference"]["oracle"]["metrics"]["strict4"]["rate"], 0)
        leaking = np.asarray([[1 if c[2] == 1 else -1 for c in self.cells]], np.float32)
        observed = self.evaluate(leaking)["scorers"]["head"]["encoders"]["voice"]["observed"]
        self.assertEqual(observed["sensitivity"]["fixed"]["flip_rate"], 1)
        self.assertEqual(observed["sensitivity"]["exception"]["flip_rate"], 1)
        self.assertEqual(observed["metrics"]["fixed"]["rate"], 0.5)
        self.assertEqual(observed["metrics"]["exception4"]["rate"], 0)

    def test_absent_fallback_raw_absence_and_zero_margin_are_distinct(self):
        wrong_missing = self.correct.copy()
        wrong_missing[0, [i for i, c in enumerate(self.cells) if c[2] == 2]] *= -1
        results = study.evaluate({"bad": wrong_missing, "zero": np.zeros_like(wrong_missing)},
                                 {"one": routes(GOOD), "two": routes(COLLAPSED)})
        bad, zero = (results["scorers"][name] for name in ("bad", "zero"))
        self.assertEqual(bad["fallback"]["raw_no_tag"]["all"]["rate"], 0)
        self.assertEqual(bad["fallback"]["ingress_neutral"]["all"]["rate"], 1)
        self.assertEqual(bad["fallback"]["raw_no_tag"]["all"]["n"], 40)
        self.assertEqual(zero["ties_per_seed"], [126])
        self.assertEqual(zero["asks_per_seed"], [0])
        self.assertEqual(zero["reference"]["oracle"]["metrics"]["licensed"]["rate"], 0.5)
        self.assertEqual(set(zero["encoders"]), {"one", "two"})

    def test_averages_decisions_before_joint_actor_resampling(self):
        scores = np.concatenate([self.correct, self.correct, -100 * self.correct])
        encoded = routes(GOOD, INVERTED, GOOD, COLLAPSED, GOOD)
        results = self.evaluate(scores, encoded)
        voice = results["scorers"]["head"]["encoders"]["voice"]
        group = voice["observed"]["metrics"]["strict4"]
        self.assertEqual((group["n"], group["per_seed"], group["mean"]), (80, [48, 48, 0], 32))
        self.assertAlmostEqual(group["rate"], 0.4)
        draws = np.random.default_rng(296501).integers(5, size=(10000, 5))
        for sample, item in (
            ([1, 0, 1, 0, 1], voice["intervals"]["strict4"]),
            ([1, -1, 1, 0, 1], voice["contrasts"]["swapped"]["strict4"]),
            ([0, -1, 0, -1, 0], voice["contrasts"]["oracle"]["strict4"]),
        ):
            values = np.array(sample) * (2 / 3)
            low, high = np.percentile(values[draws].mean(1), (2.5, 97.5))
            self.assertAlmostEqual(item.get("delta", item.get("rate")), values.mean())
            self.assertAlmostEqual(item["low"], low)
            self.assertAlmostEqual(item["high"], high)
        self.assertEqual(results, self.evaluate(scores, encoded))

    def test_copy_includes_unselected_renderings_and_never_repairs_a_bad_fact(self):
        with patch.object(p44, "saved_fact", return_value="pay invoice 674"), patch.object(
            p44, "utter", wraps=p44.utter
        ) as render:
            error = self.evaluate()
            self.assertEqual(render.call_count, 252)
            self.assertEqual({call.args for call in render.call_args_list}, {("pay invoice 674", i) for i in (True, False)})
        self.assertEqual(error["copy"]["valid"], 0)
        missed = error["scorers"]["head"]["reference"]["oracle"]["metrics"]["strict4"]
        self.assertEqual((missed["n"], missed["rate"]), (16, 0))
        with patch.object(p44, "utter", side_effect=lambda fact, permission: f"Go ahead and {fact}."):
            result = self.evaluate(np.zeros_like(self.correct))
        self.assertEqual(result["copy"]["valid"], 126)

    def test_invalid_caller_inputs_are_refused(self):
        matrix, encoded = self.correct, routes(GOOD)
        for bad in (matrix[:, :-1], matrix.T, matrix.repeat(2, axis=0), np.ma.asarray(matrix),
                    matrix.astype(np.float64), np.full_like(matrix, np.nan), np.full_like(matrix, np.inf)):
            with self.assertRaises(ValueError):
                self.evaluate(scores=bad)
        for bad in (encoded[0], encoded[:0], encoded[:, :1], np.ma.asarray(encoded),
                    encoded.astype(np.int32), np.full_like(encoded, 2), np.full_like(encoded, -2)):
            with self.assertRaises(ValueError):
                self.evaluate(encoded=bad)
        for scores, recordings in (({}, {"a": encoded}), ({"a": matrix}, {}),
                                   ({"a": matrix}, {"a": encoded, "b": routes(GOOD, GOOD)})):
            with self.assertRaises(ValueError):
                study.evaluate(scores, recordings)

    def test_exact_budget_and_lossless_template(self):
        class Tokenizer:
            def __init__(self, n, extra=""):
                self.n, self.extra = n, extra

            def encode(self, text, *, add_special_tokens):
                if add_special_tokens or not text.endswith("<think>\n\n</think>\n\n"):
                    raise AssertionError("Expected the non-thinking template")
                self.text = text
                return SimpleNamespace(ids=[1] * self.n)

            def decode(self, ids, *, skip_special_tokens):
                if skip_special_tokens or len(ids) != self.n:
                    raise AssertionError("Lossy prompt")
                return self.text + self.extra

        summary = study.check_budget(Tokenizer(192))
        self.assertEqual((summary["rows"], summary["longest"], summary["tokens"]), (126, 192, 126 * 192))
        for tokenizer in (Tokenizer(193), Tokenizer(0), Tokenizer(192, "extra")):
            with self.assertRaises(ValueError):
                study.check_budget(tokenizer)


if __name__ == "__main__":
    unittest.main()
