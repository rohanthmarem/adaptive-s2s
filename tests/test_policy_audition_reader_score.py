import io
import json
import tempfile
import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import policy_audition_reader as runner
from scripts import policy_audition_reader_design as design
from scripts import policy_audition_reader_predict as predict
from scripts import policy_audition_reader_score as score
from scripts import reasoning_audition_design as base
from scripts import reasoning_audition_score as audit
from scripts.reasoning_gain_store import digest, encode, sha


def synthetic_panel():
    language = base.registration()["language"]
    speakers = [f"cremad_test{i:02}" for i in range(18)]
    rows = [*base.crema_grid(speakers, base.HELD_LINES[:2]), *base.rav_grid(audit.RAV)]
    names = sorted({n for row in rows for n in row[2:]})
    inv = base.inventory(rows, {name: i for i, name in enumerate(names)}, False)
    index = {k: inv[k] for k in ("pairs", "line")}
    frames = []
    for reverse, flip, swap in product((False, True), repeat=3):
        tone = "reject {foil}, use {goal}" if flip else "use {goal}, reject {foil}"
        price = "cancel {other}, allow {value}" if swap else "allow {value}, cancel {other}"
        first, last = (price, tone) if reverse else (tone, price)
        frames.append("{line} - " + first + ". Next " + last + ".")
    raw = encode({"frames": frames})
    ordered = design.owner(raw, sha(raw), language)
    queries, key = design.panel(language, ordered, index)
    return index, queries, key, language, ordered


class Panel(unittest.TestCase):
    def test_all_matched_operators_and_no_blind_scaffolding(self):
        index, queries, key, language, frames = synthetic_panel()
        self.assertEqual(set(queries), {"texts", "rows"})
        self.assertEqual(len(queries["texts"]), 256)
        self.assertEqual(queries["rows"].shape, (88320, 3))
        ordered = queries["rows"][key["inverse"]].reshape(8, 690, 4, 2, 2, 3)
        for family, line, goal, amount in product(range(8), range(4), range(4), range(2)):
            p = key["table"][line, family, goal, amount]
            text = queries["texts"][p]
            self.assertIn(base.WORDS[base.HELD_LINES[line]], text)
            self.assertIn("reject " + language["goals"][3 - goal], text)
            self.assertIn("use " + language["goals"][goal], text)
            self.assertIn("cancel " + str(60 - amount * 40), text)
            self.assertIn("allow " + str(20 + amount * 40), text)
            self.assertEqual(key["instructions"][p].tolist(), [goal, amount])
            segment = ordered[family, index["line"] == line, goal, amount]
            np.testing.assert_array_equal(segment[:, 0, :2], index["pairs"][index["line"] == line])
            np.testing.assert_array_equal(segment[:, 1, :2], segment[:, 0, :2][:, ::-1])
            self.assertTrue((segment[..., 2] == p).all())
        self.assertEqual(digest((queries, key)), digest(design.panel(language, frames, index)))
        key["inverse"][:2] = key["inverse"][:2][::-1]
        with self.assertRaises(ValueError):
            design.audit_grid(queries, key, index["pairs"], index["line"])

    def test_all_denominators_and_decoy_counts_are_exposure_aware(self):
        _, _, key, _, _ = synthetic_panel()
        goal, price = key["instructions"].T
        q = {"gold": np.eye(8)[2 * goal + price], "wrong": np.eye(8)[2 * (3 - goal) + (1 - price)]}
        for selected, support in ((slice(None), 256), (slice(0, 2), 128), (slice(2, 4), 128)):
            outcomes = score.instructions(q, key, selected)
            self.assertEqual(outcomes["gold"]["total"], support)
            self.assertEqual(outcomes["gold"]["joint"], support)
            self.assertEqual(outcomes["gold"]["per_family_joint"], [support // 8] * 8)
            self.assertEqual(outcomes["wrong"]["joint"], 0)
            self.assertEqual(outcomes["wrong"]["rejected_goal"], support)
            self.assertEqual(outcomes["wrong"]["rejected_cost"], support)

    def test_amount_goal_and_order_are_different_interventions(self):
        tagged = np.arange(2 * 3 * 4 * 2 * 2).reshape(2, 3, 4, 2, 2)
        altered = score.counterfactuals(tagged)
        for f, i, g, c, o in np.ndindex(tagged.shape):
            self.assertEqual(altered["goal_swap"][f, i, g, c, o], tagged[f, i, 3 - g, c, o])
            self.assertEqual(altered["cost_swap"][f, i, g, c, o], tagged[f, i, g, 1 - c, o])
            self.assertEqual(altered["take_swap"][f, i, g, c, o], tagged[f, i, g, c, 1 - o])


class Scoring(unittest.TestCase):
    def test_voice_target_filter_does_not_parse_other_votes(self):
        csv = io.StringIO(
            '"","fileName","N","H","S","A","D","F","numResponses"\r\n'
            'invalid,"different",invalid\n'
            '200001,"wanted",invalid\n'
            '100021,"wanted",2,3,4,0,0,1,10\r\n'
        )
        names = ["cremad_wanted"]
        result = audit.crema_votes(score.selected_voice(csv, names), names)
        self.assertEqual(result["cremad_wanted"][1], (Fraction(1, 5), Fraction(3, 10), Fraction(2, 5), 0))

    def test_mixed_orders_ties_other_and_invalid_recount(self):
        scalar = [
            [Fraction(v, 10) for v in row]
            for row in ([3, 4, 1, 0], [1, 2, 5, 0], [2, 1, 2, 4], [7, 1, 0, 2])
        ]
        pairs = np.array([[0, 1], [0, 2], [3, 2]])
        speakers = np.array(["one", "one", "two"])
        same = np.array([True, False, False])
        payoff, _ = audit.utilities(np.array(scalar, float), pairs)
        action = np.random.default_rng(15).integers(-1, 3, (8, 3, 4, 2, 2), dtype=np.int8)
        values = audit.scores(np.broadcast_to(payoff, (*action.shape, 3)), action)
        actual = score.exact_actor_totals(action, values, pairs, speakers, scalar, same, lambda: None)
        grouped = {"one": [], "two": []}
        matched = []
        for family, i, goal, price, exchange in np.ndindex(action.shape):
            a, b = pairs[i, ::-1] if exchange else pairs[i]
            selected = action[family, i, goal, price, exchange]
            value = (scalar[a][goal], scalar[b][goal], Fraction(3 if price else 1, 5), -1)[selected]
            grouped[speakers[i]].append(value)
            if same[i]:
                matched.append(value)
            self.assertEqual(values[family, i, goal, price, exchange], float(value))
        self.assertEqual(actual["grid"], {k: sum(v) / len(v) for k, v in grouped.items()})
        self.assertEqual(actual["same_hard"], {"one": sum(matched) / len(matched)})
        perfect = np.broadcast_to(payoff.argmax(-1).astype(np.int8), action.shape)
        totals = score.exact_actor_totals(perfect, np.broadcast_to(payoff.max(-1), action.shape), pairs, speakers, scalar, same, lambda: None)
        self.assertIsInstance(totals["grid"]["one"], Fraction)
        broken = values.copy()
        broken[0, 0, 0, 1, 1] += 1
        with self.assertRaises(ValueError):
            score.exact_actor_totals(action, broken, pairs, speakers, scalar, same, lambda: None)

    def test_strict_switch_excludes_ties_and_counts_both_sides(self):
        votes = np.array([[0.4, 0, 0.2, 0.1], [0, 0, 0.2, 0.8]])
        pairs = np.array([[0, 1]])
        payoff, _ = audit.utilities(votes, pairs)
        best = payoff.argmax(-1).astype(np.int8)
        self.assertEqual(audit.switched(payoff, best, False)["eligible"], 2)
        self.assertEqual(audit.switched(payoff, best, True)["both_correct"], 4)
        best[0, 0, 0, 0] = -1
        self.assertEqual(audit.switched(payoff, best, False)["both_correct"], 1)
        self.assertEqual(audit.switched(payoff, best, True)["both_correct"], 3)

    def test_invalid_and_unmasked_native_ties_stay_in_denominators(self):
        class AllVocabulary:
            def greedy(self, states):
                self.shape = states.shape
                ids = np.full(len(states), 1, np.int32)
                ids[:4] = [2, 3, 248046, 162]
                flags = np.ones(len(states), bool)
                flags[0] = False
                return ids, flags

        _, queries, key, _, _ = synthetic_panel()
        session = AllVocabulary()
        observed, report = predict.native_outputs(
            session, "native_no_audio", [np.ones((256, 1024), np.float16)], queries["rows"], [1, 2, 3], lambda: None,
        )
        self.assertEqual(session.shape, (256, 1024))
        self.assertEqual(report["decisions"], 88320)
        rows = queries["rows"][:, 2]
        self.assertTrue((observed["actions"][rows == 1] == 2).all())
        counts = score.invalid_counts({"example": observed}, key, slice(None))["example"]
        self.assertEqual(counts, {
            "tied_max": int((rows == 0).sum()), "special": int((rows == 2).sum()),
            "other_ordinary": int((rows == 3).sum()),
        })

    def test_learning_claim_cannot_substitute_better_secondary_head(self):
        results = {
            "comparisons": {
                a + "_minus_" + b: {"exact": {"strictly_positive": True}, "same_hard": {"delta": 0.1}}
                for a, b in score.contrasts()
            },
            "arms": {
                arm: {key: {"both_correct": n} for key in ("goal_switch", "cost_switch")}
                for arm, n in (("raw", 2), ("ridge_raw", 1))
            },
            "vote_brier": {"direct": 0.1, "raw": 0.2},
        }
        language = {"joint": {"joint": 200}, "ridge": {"joint": 198}}
        self.assertTrue(score.gates(results, language)["overall"])
        results["comparisons"]["native_fixed_minus_native_fixed_goal_swap"]["exact"]["strictly_positive"] = False
        self.assertTrue(score.gates(results, language)["native_learned"])
        self.assertFalse(score.gates(results, language)["overall"])
        results["arms"]["raw"]["cost_switch"]["both_correct"] = 1
        self.assertFalse(score.gates(results, language)["reader"])
        results["comparisons"]["direct_minus_raw"]["same_hard"]["delta"] = None
        self.assertFalse(score.gates(results, language)["listener"])


class Custody(unittest.TestCase):
    def test_early_stages_cannot_read_the_votes_or_answers(self):
        for stage in runner.STAGES[:-1]:
            for name in ("custody", "key", "second"):
                with self.assertRaises(ValueError):
                    runner.loader(stage, {name: "0" * 64})(name)
        for stage in ("text", "fit", "predict", "replay"):
            with self.assertRaises(ValueError):
                runner.owner_frames(stage, {}, {})
        self.assertEqual(set(runner.READS["predict"]), {"acoustic", "bridge", "old", "queries"})
        self.assertNotIn("first", runner.READS["predict"])
        self.assertNotIn("training", runner.READS["score"])

    def test_private_seal_is_exclusive_and_cannot_be_changed(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, "PRIVATE", Path(folder).resolve()):
            data = np.ones((5, 2, 1024), np.float16)
            fingerprint = runner.write_output("positions", data)
            get = runner.loader("fit", {"positions": fingerprint})
            np.testing.assert_array_equal(get("positions"), data)
            with self.assertRaises(FileExistsError):
                runner.write_output("positions", data)
            runner.cache("positions").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                get("positions")
            proof = runner.write_output("text", {"sample": data})
            np.testing.assert_array_equal(runner.loader("fit", {"text": proof})("text")["sample"], data)

    def test_replay_catches_a_single_invalid_or_noncommand_change(self):
        def forecast():
            return {
                "native": {name: {"actions": np.zeros(88320, np.int8)} for name in predict.NATIVE},
                "analytic": {name: np.zeros(88320, np.int8) for name in predict.ANALYTIC},
                "context": "same",
            }

        first, second = forecast(), forecast()
        self.assertTrue(predict.replay(first, second)["exact"])
        second["native"]["native_fixed"]["actions"][-1] = -1
        with self.assertRaises(ValueError):
            predict.replay(first, second)
        second = forecast()
        second["context"] = "different"
        with self.assertRaises(ValueError):
            predict.replay(first, second)

    def test_public_registration_integrity_without_owner_or_held_access(self):
        plan = runner.receipt("plan").read_bytes()
        self.assertEqual(sha(plan), runner.PLAN_SHA)
        spec = json.loads(plan)
        self.assertEqual(tuple(spec["operation"]["stages"]), runner.STAGES)
        self.assertEqual(tuple(spec["operation"]["mlx"]), runner.MLX)
        self.assertFalse(spec["promotion"] or spec["deployment"])
        for phase, fingerprint in spec["lineage"]["p94b"].items():
            self.assertEqual(sha(runner.prior.receipt(phase).read_bytes()), fingerprint)
        sealed = json.loads(runner.receipt("sources").read_bytes())
        self.assertEqual(sealed["plan_sha256"], runner.PLAN_SHA)
        self.assertEqual(set(sealed["files"]), set(runner.SOURCES))
        for name, fingerprint in sealed["files"].items():
            self.assertEqual(sha(Path(name).read_bytes()), fingerprint)
