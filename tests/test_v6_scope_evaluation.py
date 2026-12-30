import json
import unittest
from contextlib import contextmanager
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_licensed_choice as choice
from scripts import v6_rule_transfer_report as ingress
from scripts import v6_scope_evaluation as grade


def matrices():
    rng = np.random.default_rng(71)
    return {
        panel: {
            arm: rng.integers(-2, 3, size=(n, rows)).astype(np.float32)
            for arm, n in grade.SPEC["arms"].items()
        }
        for panel, rows in grade.SPEC["rows"].items()
    }


def targets(keys):
    return np.asarray([1 if key.permission else -1 for key in keys], np.float32)


def factorial():
    truth = np.zeros((20, 2, 3), bool)
    for i, (active, neutral, fixed, _) in enumerate(product(range(2), repeat=4)):
        truth[i, active] = (neutral, 1 - neutral, neutral)
        truth[i, 1 - active] = fixed
    for i in range(4):
        truth[16 + i] = i % 2
    return truth


@contextmanager
def scope_fixture():
    module = grade.scope
    grid = np.random.default_rng(49).permutation(960).reshape(8, 20, 2, 3)
    correct = np.empty(960, bool)
    correct[grid] = factorial()
    keys = [SimpleNamespace(permission=x) for x in correct]
    with (
        patch.object(module.data, "blind", return_value=(None,) * 960),
        patch.object(module.data, "dev_key", return_value=keys),
        patch.object(module, "_grid", return_value=grid),
        patch.object(module, "_copy", return_value=np.ones((960, 2), bool)),
    ):
        yield targets(keys), grid


def speech_fixture():
    oracle = np.broadcast_to(np.arange(2), (18, 2, 2)).copy()
    routes = {name: np.zeros_like(oracle) for name in grade.speech.SOURCES}
    routes["gated"] = oracle
    routes["pair"][:, 0, 1] = -1
    return routes, oracle, {"selection": "synthetic"}


def prior_scores(scores, names):
    return {k: scores[grade.PREVIOUS[k]] for k in names}


def archives(margins, speech):
    g = grade.grounded
    t = grade.transfer
    original = {k: np.zeros((n, 512), np.float32) for k, n in g.SEEDS.items()}
    original.update(prior_scores(margins["p43"], grade.SPEC["replay"]["p43"]))
    raw = {k: np.zeros((n, 1152), np.float32) for k, n in ingress.ARMS.items()}
    raw.update(prior_scores(margins["p44"], grade.PREVIOUS))
    maps = grade.scope.transfer.lookup(t.data.blind())
    routes, modal, identity = speech
    p45 = prior_scores(margins["p45"], grade.SPEC["replay"]["p45"])
    return {
        "p43": {"result": g.evaluate(original)},
        "p44": {"result": t.evaluate(ingress.ingress(raw, maps))},
        "p45": {"speech": identity, **grade.speech.grade(p45, routes, modal)},
    }


class ScopeEvaluation(unittest.TestCase):
    def test_validate_entire_freeze_before_accessing_inputs(self):
        valid = matrices()
        with patch.object(grade, "_frozen", side_effect=AssertionError):
            for wrong in (
                {}, valid | {"extra": {}}, valid | {"p48": {}},
                valid | {"p43": valid["p43"] | {"extra": None}},
                valid | {"p45": {k: v for k, v in valid["p45"].items() if k != "base"}},
            ):
                with self.assertRaises(ValueError):
                    grade.evaluate(wrong)
            a = valid["p44"]["p44_reader"]
            for value in (
                a[:1], a[:, :-1], a.T, np.ma.array(a), a.astype(float), a.tolist(),
                np.full_like(a, np.inf), np.full_like(a, np.nan),
            ):
                with self.assertRaises(ValueError):
                    grade.evaluate(valid | {"p44": valid["p44"] | {"p44_reader": value}})

    def test_changed_frozen_source_stops_before_scoring(self):
        with (
            patch.object(grade.scope, "sha"),
            patch.dict(grade.SPEC, git_blobs={__file__: "0" * 40}),
            patch.object(grade.speech, "read_inputs", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "Changed frozen file"),
        ):
            grade.evaluate(matrices())

    def test_paired_topic_unit_and_seed_failure_despite_perfect_ensemble(self):
        scores = matrices()["p48"]
        with scope_fixture() as (gold, grid):
            scores["attention"][:] = gold
            scores["attention"][2] *= -1
            scores["p43_attention"][:] = gold
            scores["p43_attention"][:, grid[:5, 0, 0, 0]] *= -1
            report, check = grade._scope(scores)
        head = report["arms"]["attention"]
        self.assertEqual(head["oracle"]["strict4"], {"n": 128, "wins": 128, "rate": 1})
        self.assertEqual(head["per_seed"]["strict4"], [128, 128, 0])
        self.assertEqual(head["per_seed"]["joint16"], [64, 64, 0])
        self.assertEqual(head["controls"]["words_swapped"]["checkerboard"]["wins"], 0)
        self.assertEqual(head["controls"]["swapped"]["strict4"]["wins"], 0)
        self.assertEqual(report["paired"]["p43_attention"], {
            "wins": 5, "ties": 3, "losses": 0, "delta": 5 / 128,
        })
        self.assertFalse(check["passed"])
        self.assertFalse(check["criteria"]["strict4"])
        self.assertFalse(check["criteria"]["topics"])

    def test_replay_and_paired_retention_with_fake_audio_and_frozen_numeric_references(self):
        margins = matrices()
        audio = speech_fixture()
        g = grade.grounded.data.dev_key()
        t = grade.transfer.data.dev_key()
        for name, keys in (("p43", g), ("p44", t)):
            for arm in ("attention", "p43_attention"):
                margins[name][arm][:] = targets(keys)
        wrong = next(i for i, k in enumerate(g) if k.slice == "both" and k.mode == "cross")
        margins["p43"]["attention"][0, wrong] *= -1
        margins["p44"]["attention"][:, [k.cue is None for k in t]] *= -1
        _, lookup = choice._panel()
        margins["p45"]["attention"][:, lookup[:20]] = np.where(factorial(), 1, -1)
        margins["p45"]["p43_attention"][:] = 0
        with scope_fixture() as (gold, _), patch.dict(choice.BOOT, draws=25):
            margins["p48"]["attention"][:] = gold
            saved = archives(margins, audio)
            with (
                patch.object(grade, "_frozen", return_value=saved),
                patch.object(grade.speech, "read_inputs", return_value=audio),
            ):
                result = grade.evaluate(margins)
        self.assertEqual(result["study"], "P48")
        self.assertFalse(result["promotion"])
        self.assertEqual(set(result["replay"]), {"p43", "p44", "p45"})
        p43 = result["p43"]["arms"]["attention"]
        self.assertEqual(p43["both"]["blocks"]["per_seed"], [11, 12, 12])
        self.assertEqual(p43["both"]["rows"]["per_seed"], [95, 96, 96])
        self.assertEqual(p43["override"]["rows"]["n"], 64)
        self.assertEqual(p43["raw_missing"]["blocks"]["n"], 4)
        gap = result["p43"]["paired_vs_p43_attention"]["both"]
        self.assertEqual(gap["blocks"], {"wins": 0, "losses": 1, "ties": 11, "delta": -1 / 36})
        self.assertEqual(gap["rows"]["delta"], -1 / 288)
        self.assertFalse(result["checks"]["p43"]["passed"])
        p44 = result["p44"]["arms"]["attention"]
        self.assertEqual(p44["cross"]["blocks"]["per_seed"], [48] * 3)
        self.assertEqual(p44["override"]["rows"]["n"], 384)
        for mode in ("missing", "missing_override"):
            self.assertEqual(p44["ingress_" + mode]["rows"]["per_seed"], [192] * 3)
            self.assertEqual(p44["raw_" + mode]["rows"]["per_seed"], [0] * 3)
        self.assertTrue(result["checks"]["p44"]["passed"])
        p45 = result["p45"]
        self.assertEqual(p45["arms"]["attention"]["gated"]["strict4"]["per_seed"], [288] * 3)
        self.assertEqual(p45["arms"]["attention"]["oracle"]["strict4"]["n"], 16)
        self.assertEqual(p45["routes"]["pair"]["abstentions"], 18)
        self.assertEqual(p45["paired"]["scorers"]["p43_attention"]["strict4"]["low"], 1)
        self.assertTrue(result["checks"]["p45"]["passed"])
        self.assertTrue(result["checks"]["p48"]["passed"])
        payload = json.dumps(result, allow_nan=False)
        self.assertLess(len(payload), 120000)
        self.assertNotIn(g[0].fact, payload)
        self.assertNotIn(t[0].fact, payload)
        self.assertNotIn(choice.WORDS[0], payload)

    def test_fail_closed_on_changed_prior_raw_absence_seed_or_speech_join(self):
        margins = matrices()
        audio = speech_fixture()
        with patch.dict(choice.BOOT, draws=17), patch.object(grade.speech, "read_inputs", return_value=audio):
            saved = archives(margins, audio)
            saved["p43"]["result"]["arms"]["base"]["per_seed"][0]["all"]["ask"] += 1
            with self.assertRaisesRegex(ValueError, "P43 base"):
                grade._p43(margins["p43"], saved["p43"])
            saved["p44"]["result"]["arms"]["reader_absence"]["mean"]["missing"]["strict"] += 1
            with self.assertRaisesRegex(ValueError, "P44 reader_absence"):
                grade._p44(margins["p44"], saved["p44"])
            saved["p45"]["result"]["scorers"]["attention"]["ties_per_seed"][0] += 1
            with self.assertRaisesRegex(ValueError, "P45 result"):
                grade._p45(margins["p45"], saved["p45"])
            saved["p45"]["speech"] = {"selection": "changed"}
            with self.assertRaisesRegex(ValueError, "P45 speech"):
                grade._p45(margins["p45"], saved["p45"])
