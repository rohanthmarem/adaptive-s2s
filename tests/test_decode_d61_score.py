from copy import deepcopy
from fractions import Fraction
from itertools import product
from unittest import TestCase

from scripts.decode_d56.clocks import graph_cost
from scripts.decode_d61.score import analyze, limits, optimize, project, timeline
from test_decode_d58_score import MS, reference, trials, turn


def recorded():
    warm = reference()
    cold = deepcopy(warm[0])
    cold["index"] = 0
    evidence = []
    for row in [cold, *warm]:
        marks = [[44, 200, MS, 40 * MS]]
        steps = [[0, 40 * MS]]
        for _ in range(68):
            t = steps[-1][-1]
            steps.append([t, t + 15 * MS])
            marks.append([1, t, t + MS, t + 15 * MS])
        offer = steps[33][1]
        graph = graph_cost(marks, steps, offer)
        ns = row["ns"]
        ns.update(first_issued=offer, head_eval=501 * MS, request_to_ready=1384 * MS,
                  end_to_decision=ns["end_to_ready"] - 284 * MS)
        evidence.append(dict(index=row["index"], variant=row["variant"], voice={"graph": graph}))
    return dict(summary=dict(first=cold, warm=warm), evidence=evidence)


def experiment():
    return dict(first=[turn("native"), turn("clip"), turn("full")], warm=trials())


def costs(ns=10 * MS):
    return [(330 * MS, [ns] * 32) for _ in range(5)]


class Bound(TestCase):
    def test_dynamic_program_checks_optimistic_pairings_without_overlapping_tokens(self):
        result = optimize([10] * 4, [8, 1, 8])
        self.assertEqual((result["gain_ns"], result["starts"]), (24, [1, 3]))
        self.assertEqual(optimize([10] * 4, [20, 20, 25])["starts"], [])
        self.assertEqual(optimize([7] * 3, [5, 5])["gain_ns"], 9)

    def test_dynamic_program_matches_exhaustive_enumeration_including_ties(self):
        scalars = (10, 9, 12, 7, 10)
        for prices in product((2, 9, 19, 40), repeat=4):
            choices = []
            for mask in product((0, 1), repeat=4):
                if any(x and y for x, y in zip(mask, mask[1:])):
                    continue
                gain = sum(scalars[i] + scalars[i + 1] - prices[i] for i, use in enumerate(mask) if use)
                choices.append((-gain, sum(mask)))
            out = optimize(scalars, prices)
            self.assertEqual((-out["gain_ns"], len(out["starts"])), min(choices))

    def test_fractional_cost_is_rounded_once_at_end(self):
        self.assertEqual(optimize([1] * 4, [Fraction(7, 5)] * 3)["gain_ns"], 1)

    def test_negative_or_invalid_costs_are_not_savings(self):
        for x, y in (([], []), ([10, 12], []), ([10, -1], [1]), ([10, 2], [0]),
                     ([10, False], [2]), ([10, 2], [float("nan")])):
            with self.assertRaises(ValueError):
                optimize(x, y)

    def test_one_id_draft_can_pay_at_most_sixteen_pairs_in_33_feedback_steps(self):
        out = optimize([10] * 33, [10] * 32)
        self.assertEqual(out["gain_ns"], 160)
        self.assertEqual(len(out["starts"]), 16)
        self.assertLessEqual(max(out["starts"]), 32)
        self.assertTrue(all(b - a > 1 for a, b in zip(out["starts"], out["starts"][1:])))

    def test_break_even_uses_integer_strict_target_and_distinct_paired_threshold(self):
        row = limits(330 * MS, 1360 * MS, 1500 * MS)
        self.assertEqual(row["unit_gain_ns"], 160 * MS)
        self.assertEqual(row["unit_ready_ns"], 1200 * MS)
        self.assertFalse(row["unit_under_target"])
        self.assertEqual(row["need_ns"], dict(strict=160 * MS + 1, absolute=0, paired=60 * MS))
        self.assertAlmostEqual(row["max_ratio"]["strict"], 1 - 1 / (160 * MS))
        self.assertAlmostEqual(row["max_ratio"]["paired"], 1.625)
        self.assertLess(limits(330 * MS, 1600 * MS, 1600 * MS)["max_ratio"]["strict"], 0)

    def test_reconstructs_both_full_elapsed_and_evaluation_only_budgets(self):
        frozen = recorded()
        budget, spans = timeline(frozen["summary"]["first"], frozen["evidence"][0])
        self.assertEqual((budget, spans), (461 * MS, [15 * MS] * 33))

    def test_cannot_borrow_prefill_or_tail_or_change_clock_origin(self):
        data = recorded()
        row, trace = data["summary"]["first"], data["evidence"][0]
        for key in ("request_to_first_id", "head_eval", "end_to_decision", "first_issued"):
            change = deepcopy(row)
            change["ns"][key] += 1
            with self.assertRaises(ValueError):
                timeline(change, trace)
        damaged = deepcopy(trace)
        damaged["voice"]["graph"]["steps_ns"].pop()
        with self.assertRaises(ValueError):
            timeline(row, damaged)


class Projection(TestCase):
    def test_real_approval_regression_cannot_be_hidden_in_faster_disposal(self):
        native, candidate = turn("native"), turn("clip")
        native["wall_ns"] += 500 * MS
        candidate["decision_ns"] = native["decision_ns"] + 300 * MS
        candidate["wall_ns"] = candidate["decision_ns"] + 5
        row = project(native, candidate, reference()[1]["ns"])
        self.assertEqual(row["head_credit_ns"], 70 * MS)
        self.assertEqual(row["decision_credit_ns"], -300 * MS)
        self.assertEqual(row["ready_ns"], 1590 * MS)
        self.assertEqual(row["last_release_ns"], 2320 * MS)

    def test_all_warm_pairs_and_only_one_separate_cold_control(self):
        result = analyze(recorded(), experiment(), costs())
        self.assertEqual(result["first"]["index"], 0)
        self.assertEqual([x["index"] for x in result["warm"]["control"]["cases"]], [1, 4, 6, 7])
        self.assertEqual([x["index"] for x in result["warm"]["tiles"]["cases"]], [2, 3, 5, 8])
        for group in result["warm"].values():
            self.assertEqual(group["clip"]["n"], 4)
            self.assertEqual(group["full"]["n"], 4)
            self.assertEqual(group["oracle"]["n"], 4)
            self.assertEqual(group["clip"]["under_target"], 0)
            self.assertEqual(group["clip"]["earlier"], 4)
            self.assertEqual(group["clip"]["median_gain_ns"], 70 * MS)
        self.assertEqual(result["decision"], "negative")
        self.assertFalse(result["authorized"])

    def test_oracle_never_becomes_a_candidate_or_claim(self):
        data = experiment()
        for row in data["warm"]:
            if row["arm"] == "clip":
                row.update(turn("clip", [False] * 10))
        result = analyze(recorded(), data, costs(1))
        tile = result["warm"]["tiles"]
        self.assertEqual(tile["oracle"]["under_target"], 4)
        self.assertEqual(tile["clip"]["earlier"], 0)
        self.assertEqual(result["decision"], "negative")
        self.assertFalse(result["authorized"])

    def test_extra_paid_cpu_is_summed_and_savings_cannot_offset_it(self):
        data = experiment()
        clips = [row for row in data["warm"] if row["arm"] == "clip"]
        clips[0]["cpu_ns"] += 2000 * MS + 1
        clips[1]["cpu_ns"] = 0
        out = analyze(recorded(), data, costs())["warm"]["tiles"]["clip"]
        self.assertEqual(out["extra_cpu_ns"], 2000 * MS + 1)
        self.assertFalse(out["gates"]["request_cpu"])

    def test_winning_comparator_cannot_replace_primary(self):
        data = experiment()
        for row in data["warm"]:
            if row["arm"] == "full":
                row.update(turn("full", round_ns=10_100_000))
        result = analyze(recorded(), data, costs())
        self.assertTrue(result["warm"]["tiles"]["full"]["passed"])
        self.assertFalse(result["warm"]["tiles"]["clip"]["passed"])
        self.assertEqual(result["decision"], "negative")

    def test_earlier_median_and_paired_gates_do_not_imply_strict_success(self):
        data = experiment()
        for row in data["warm"]:
            if row["arm"] == "clip":
                row.update(turn("clip", round_ns=10_100_000))
        result = analyze(recorded(), data, costs())
        self.assertTrue(result["warm"]["tiles"]["clip"]["passed"])
        self.assertEqual(result["decision"], "intermediate_only")

    def test_strict_requires_every_tile_and_never_enables_launch(self):
        data = experiment()
        for row in data["warm"]:
            if row["arm"] == "clip":
                row.update(turn("clip", round_ns=10_100_000))
        original = recorded()
        for row in original["summary"]["warm"]:
            if row["variant"] == "tiles":
                row["ns"].update(end_to_ready=1319 * MS, end_to_decision=1305 * MS,
                                 request_to_private_pcm=1110 * MS, request_to_ready=1114 * MS)
        result = analyze(original, data, costs())
        self.assertEqual(result["decision"], "strict_projection_only")
        self.assertFalse(result["authorized"])
        last = original["summary"]["warm"][-1]["ns"]
        last.update(end_to_ready=1320 * MS, end_to_decision=1306 * MS)
        result = analyze(original, data, costs())
        self.assertEqual(result["warm"]["tiles"]["clip"]["under_target"], 3)
        self.assertEqual(result["decision"], "intermediate_only")

    def test_no_omissions_or_reordering(self):
        for mutate in (
            lambda original, data, controls: original["evidence"].pop(),
            lambda original, data, controls: original["summary"]["warm"].reverse(),
            lambda original, data, controls: original["summary"]["first"].update(index=1),
            lambda original, data, controls: data["warm"].reverse(),
            lambda original, data, controls: data["first"].pop(),
            lambda original, data, controls: controls.pop(),
            lambda original, data, controls: controls[0][1].pop(),
            lambda original, data, controls: data["warm"][2].update(identity_sha256="f" * 64),
        ):
            args = recorded(), experiment(), costs()
            mutate(*args)
            with self.assertRaises(ValueError):
                analyze(*args)
