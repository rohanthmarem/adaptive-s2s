import json
from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import numpy as np

from scripts.v6_tone_metrics import evaluate
from scripts.v6_translate_metrics import chrf

PLAN = json.loads(Path("experiments/encoder_v6/tone_readout_plan.json").read_bytes())
ARMS = ("context", "static", "shuffled", "diagonal", "zero")
END, ALT = 248045, 248044


def text(ids):
    return "".join(chr(96 + token) for token in ids)


def packet(answers=((1,), (2,), (3,), (4,)), queries=2):
    targets = np.full((queries, 4, 6), -1, dtype=np.int64)
    for j, ids in enumerate(answers):
        targets[:, j, : len(ids) + 1] = [*ids, END]
    base = np.where(targets[:, None] == -1, 0, -3).astype(np.float32).repeat(4, axis=1)
    logp = {arm: base.copy() for arm in ARMS}
    generated = {arm: targets[:, :1].repeat(4, axis=1) for arm in ARMS}
    for arm in ("context", "diagonal"):
        for j in range(4):
            logp[arm][:, j, j] = np.where(targets[:, j] == -1, 0, -1)
        generated[arm] = targets.copy()
    return {
        "targets": targets,
        "token_logp": logp,
        "generated": generated,
        "components": np.arange(queries, dtype=np.int64) % 2,
        "stops": [END, ALT],
        "decode": text,
        "evaluation": {**deepcopy(PLAN["evaluation"]), "draws": 101},
    }


class ToneMetrics(TestCase):
    def test_perfect_matching_passes_without_promotion_or_beating_diagonal(self):
        data = packet()
        for group in ("generated", "token_logp"):
            for array in data[group].values():
                array.setflags(write=False)
        result = evaluate(**data)
        self.assertEqual(set(result), {"metrics", "diagnostics", "gate", "promote"})
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result, evaluate(**data))
        self.assertTrue(result["gate"]["passed"])
        self.assertFalse(result["promote"])
        for domain in ("likelihood", "overlap"):
            block = result["metrics"][domain]
            self.assertEqual(block["arms"]["context"]["both"], 1)
            self.assertEqual(block["paired"]["diagonal"]["both"]["delta"], 0)
            self.assertEqual(block["paired"]["permuted"]["both"]["low"], 1)
        self.assertEqual(result["metrics"]["draws"], 101)
        arms = result["diagnostics"]["arms"]
        self.assertEqual(arms["context"]["distinct"], 4)
        self.assertEqual(arms["context"]["same_reply_pairs"], 0)
        self.assertEqual(arms["zero"]["distinct"], 1)
        self.assertEqual(arms["zero"]["same_reply_pairs"], 1)
        self.assertEqual(arms["zero"]["first_fork_margin"], 0)
        self.assertEqual(arms["zero"]["trigram_repetition"], 0)

    def test_stop_included_length_normalization_changes_answer_ranking(self):
        data = packet(((1,), (2, 2), (3, 3, 3), (4, 4, 4, 4)))
        x = data["token_logp"]["context"]
        x[x == -3] = -1.1
        result = evaluate(**data)
        normalized = result["metrics"]["likelihood"]["arms"]["context"]
        totals = result["diagnostics"]["total_logp"]["context"]
        self.assertEqual(normalized["both"], 1)
        self.assertEqual(normalized["diagonal"], -1)
        self.assertEqual(totals["both"], 0)
        self.assertEqual(totals["assignment"], 1)
        self.assertAlmostEqual(totals["diagonal"], -3.5)

    def test_wrong_reference_order_is_not_reassigned_from_scores(self):
        data = packet()
        scores = data["token_logp"]["context"]
        data["token_logp"]["context"] = scores[:, :, [1, 0, 3, 2]]
        result = evaluate(**data)
        likelihood = result["metrics"]["likelihood"]["arms"]
        self.assertEqual(likelihood["context"]["top1"], 0)
        self.assertEqual(likelihood["context"]["assignment"], 0)
        self.assertAlmostEqual(likelihood["permuted"]["assignment"], 1 / 9)
        self.assertEqual(result["metrics"]["overlap"]["arms"]["context"]["top1"], 1)
        self.assertFalse(result["gate"]["passed"])

    def test_fork_ignores_shared_prefix_and_averages_each_tail_separately(self):
        data = packet(((7, 1), (7, 2, 2), (7, 3, 3, 3), (7, 4, 4, 4, 4)))
        x = data["token_logp"]["context"]
        x[:, :, :, 0] = -3
        for i in range(4):
            x[:, i, i, 1] = -2
        result = evaluate(**data)
        arm = result["diagnostics"]["arms"]["context"]
        self.assertEqual(arm["first_fork_margin"], 2)
        self.assertEqual(arm["after_fork_margin"], 4)
        self.assertEqual(arm["after_fork_pairs"], 12)
        mean = result["metrics"]["likelihood"]["arms"]["context"]["diagonal"]
        self.assertAlmostEqual(mean, -(6 / 3 + 7 / 4 + 8 / 5 + 9 / 6) / 4)

    def test_fork_at_stop_counts_for_first_but_no_tail_is_imputed(self):
        prefixes = packet(((1,), (1, 2), (1, 2, 3), (1, 2, 3, 4)))
        arm = evaluate(**prefixes)["diagnostics"]["arms"]["context"]
        self.assertEqual(arm["first_fork_margin"], 4)
        self.assertEqual(arm["first_fork_pairs"], 12)
        self.assertEqual(arm["after_fork_pairs"], 0)
        self.assertIsNone(arm["after_fork_margin"])
        partial = packet(((1,), (1, 2), (1, 3), (1, 4)))
        arm = evaluate(**partial)["diagnostics"]["arms"]["context"]
        self.assertEqual(arm["after_fork_pairs"], 6)
        self.assertEqual(arm["after_fork_margin"], 4)

    def test_only_content_decoded_chrf_scale_and_union_of_empty_and_capped(self):
        data = packet()
        sample = "PRIVATE SAMPLE"
        surfaces = {1: sample, 11: " PrivaTe  SaMpl ", 12: "   "}

        def render(ids):
            self.assertIs(type(ids), list)
            self.assertTrue(ids)
            self.assertTrue(all(type(i) is int and 0 <= i < 100 for i in ids))
            return "".join(surfaces.get(i, text([i])) for i in ids)

        data["decode"] = render
        data["generated"]["context"][:] = [
            [11, ALT, -1, -1, -1, -1],
            [END, -1, -1, -1, -1, -1],
            [12, END, -1, -1, -1, -1],
            [12] * 6,
        ]
        result = evaluate(**data)
        self.assertNotIn(sample, json.dumps(result))
        overlap = result["metrics"]["overlap"]["arms"]["context"]
        self.assertAlmostEqual(overlap["diagonal"], 25 * chrf(surfaces[11], sample))
        arm = result["diagnostics"]["arms"]["context"]
        self.assertEqual(arm["empty"], 0.75)
        self.assertEqual(arm["stopped"], 0.75)
        self.assertEqual(arm["capped"], 0.25)
        self.assertEqual(arm["empty_or_capped"], 0.75)
        self.assertEqual(arm["same_reply_pairs"], 0.5)
        self.assertEqual(arm["distinct"], 2)
        self.assertEqual(arm["median_generated_length"], 1)
        self.assertFalse(result["gate"]["checks"]["empty_or_capped_vs_zero"])

    def test_trigram_repeats_are_within_reply_and_pooled_by_triple(self):
        data = packet()
        data["generated"]["context"][:] = [
            [1, 2, 1, 2, 1, ALT],
            [1, 2, 1, END, -1, -1],
            [END, -1, -1, -1, -1, -1],
            [3, END, -1, -1, -1, -1],
        ]
        result = evaluate(**data)
        arm = result["diagnostics"]["arms"]["context"]
        self.assertEqual(arm["trigrams"], 8)
        self.assertEqual(arm["repeated_trigrams"], 2)
        self.assertEqual(arm["trigram_repetition"], 0.25)
        self.assertEqual(arm["stopped"], 1)
        self.assertEqual(arm["median_generated_length"], 2)
        self.assertFalse(result["gate"]["checks"]["trigram_repetition_vs_zero"])

    def test_roundoff_clamped_without_changing_raw_input(self):
        data = packet()
        x = data["token_logp"]["context"]
        x[x == -1] = 1e-5
        result = evaluate(**data)
        self.assertEqual(result["metrics"]["likelihood"]["arms"]["context"]["diagonal"], 0)
        self.assertEqual(result["diagnostics"]["arms"]["context"]["clamped_tokens"], 16)
        self.assertTrue((x[:, 0, 0, 0] > 0).all())


class RegisteredGate(TestCase):
    def test_static_tie_blocks_each_primary_independently(self):
        for field, domain in (("token_logp", "likelihood"), ("generated", "overlap")):
            data = packet()
            data[field]["static"] = data[field]["context"].copy()
            gate = evaluate(**data)["gate"]
            self.assertFalse(gate["passed"])
            self.assertFalse(gate["checks"][domain + ".both.positive_vs_static"])

    def test_positive_mean_without_positive_lower_bound_fails(self):
        data = packet()
        x = data["generated"]
        x["shuffled"][0] = x["context"][0]
        result = evaluate(**data)
        change = result["metrics"]["overlap"]["paired"]["shuffled"]["both"]
        self.assertEqual(change["delta"], 0.5)
        self.assertEqual(change["low"], 0)
        self.assertFalse(result["gate"]["passed"])
        self.assertFalse(result["gate"]["checks"]["overlap.both.lower_ci_vs_shuffled"])

    def test_deranged_lower_bound_is_required_even_if_all_real_controls_pass(self):
        data = packet()
        logp = data["token_logp"]
        logp["zero"][..., :2] = -5
        scores = [[-3, -4, -1, -2], [-4, -3, -2, -1], [-1, -2, -4, -3], [-2, -1, -3, -4]]
        logp["context"][..., :2] = np.array(scores)[:, :, None]
        gate = evaluate(**data)["gate"]
        self.assertFalse(gate["passed"])
        failed = [key for key, passed in gate["checks"].items() if not passed]
        self.assertEqual(failed, ["likelihood.both.lower_ci_vs_permuted"])

    def test_diagonal_mean_may_tie_zero_but_not_decline(self):
        data = packet()
        data["token_logp"]["zero"][..., :2] = -1
        self.assertTrue(evaluate(**data)["gate"]["passed"])
        data["token_logp"]["zero"][..., :2] = 0
        gate = evaluate(**data)["gate"]
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["diagonal_logp_nondecreasing_vs_zero"])

    def test_exact_five_point_gain_and_error_increases_are_inclusive(self):
        data = packet(queries=20)
        logp = data["token_logp"]
        logp["shuffled"] = logp["context"].copy()
        logp["shuffled"][:2, 0] = logp["shuffled"][:2, 1]
        generated = data["generated"]
        generated["zero"][:3] = [END, -1, -1, -1, -1, -1]
        generated["context"][:4] = [END, -1, -1, -1, -1, -1]
        rows = generated["context"].reshape(-1, 6)
        rows[16] = [1, 1, 1, 1, END, -1]
        for i in range(17, 35):
            rows[i] = [i % 4 + 1] * 3 + [END, -1, -1]
        result = evaluate(**data)
        self.assertEqual(result["diagnostics"]["arms"]["context"]["trigram_repetition"], 0.05)
        self.assertTrue(result["gate"]["passed"])
        logp["shuffled"][0] = logp["context"][0]
        self.assertFalse(evaluate(**data)["gate"]["checks"]["likelihood.both.gain_over_shuffled"])


class InputContract(TestCase):
    def test_exact_arms_dtype_shape_and_component_requirements(self):
        for field in ("token_logp", "generated"):
            for name in (*ARMS, "extra"):
                data = packet()
                if name == "extra":
                    data[field][name] = data[field]["zero"]
                else:
                    del data[field][name]
                with self.assertRaises(ValueError):
                    evaluate(**data)
            key = packet()[field]["context"]
            for wrong in (key.astype(np.float64), key[:1], key[..., :5], np.ma.masked_all_like(key)):
                data = packet()
                data[field]["context"] = wrong
                with self.assertRaises(ValueError):
                    evaluate(**data)
        targets = packet()["targets"]
        for field, invalid in (
            ("targets", (targets.astype(np.int32), targets[:, :3], targets.tolist())),
            ("components", (np.array([1, 1]), np.array([-1, 1]), np.array([0, 1], np.int32))),
            ("stops", ([END], [END, END], [END, True], [END, 248320], [-1, END], (END, ALT))),
            ("decode", (None, lambda ids: ids)),
        ):
            for wrong in invalid:
                data = packet()
                data[field] = wrong
                with self.assertRaises(ValueError):
                    evaluate(**data)

    def test_bad_token_structure_or_out_of_vocabulary_ids_fail(self):
        invalid = [
            [1, -1, END, -1, -1, -1],
            [1, END, 2, END, -1, -1],
            [1, -1, -1, -1, -1, -1],
            [-2, END, -1, -1, -1, -1],
            [248320, END, -1, -1, -1, -1],
        ]
        for row in invalid:
            data = packet()
            data["generated"]["static"][0, 0] = row
            with self.assertRaises(ValueError):
                evaluate(**data)
        for row in invalid + [
            [END, -1, -1, -1, -1, -1],
            [1, ALT, -1, -1, -1, -1],
            [2, END, -1, -1, -1, -1],
            [1] * 6,
        ]:
            data = packet()
            data["targets"][0, 0] = row
            with self.assertRaises(ValueError):
                evaluate(**data)

    def test_nonfinite_positive_and_nonzero_padded_scores_fail(self):
        for pos, bad in ((0, np.nan), (0, -np.inf), (0, 1.1e-5), (2, -1), (2, 1e-7)):
            data = packet()
            data["token_logp"]["static"][0, 0, 0, pos] = bad
            with self.assertRaises(ValueError):
                evaluate(**data)

    def test_zero_must_be_constant_over_codes_in_both_payloads(self):
        for field in ("generated", "token_logp"):
            data = packet()
            data[field]["zero"][0, 1] = data[field]["context"][0, 1]
            with self.assertRaises(ValueError):
                evaluate(**data)

    def test_changing_registration_does_not_relax_the_gate(self):
        changed = {**PLAN["evaluation"]["gate"], "minimum_gain_over_shuffled": 0.01}
        for field, replacement in (
            ("promote", True),
            ("margin", 0),
            ("primary", ["likelihood.both"]),
            ("controls", ["shuffled"]),
            ("gate", changed),
        ):
            data = packet()
            data["evaluation"][field] = replacement
            with self.assertRaises(ValueError):
                evaluate(**data)
