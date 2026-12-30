from copy import deepcopy
from unittest import TestCase

from scripts.decode_d58.score import assess, measured, project


MS = 1_000_000
ORDER = (
    ("native", "clip", "full"),
    ("full", "clip", "native"),
    ("clip", "full", "native"),
    ("native", "full", "clip"),
)


def turn(arm, outcomes=None, round_ns=12_600_000, setup=8 * MS):
    if outcomes is None:
        outcomes = [True] * 13 + [False] * 7
    if arm == "native":
        outcomes = []
        setup = 0
    steps = [[0, 40 * MS + setup]]
    checks = []
    t = steps[0][1]
    for hit in outcomes:
        checks.append(dict(after=len(steps), match=hit, used=hit, shift=44 if not checks else 1 + checks[-1]["used"],
                           draft_ns=MS, verify_ns=9 * MS, draft_cpu_ns=1000, verify_cpu_ns=2000))
        steps.append([t, t + round_ns - 10])
        if hit:
            steps.append([t + round_ns - 9, t + round_ns - 1])
        t += round_ns
    while len(steps) < 69:
        steps.append([t, t + 10 * MS - 1])
        t += 10 * MS
    return dict(arm=arm, status="accepted", terminal="stop", steps_ns=steps, checks=checks, generated=69,
                offer_after=34, offer_ns=steps[34][0], decision_ns=t + 50, wall_ns=t + 100,
                cpu_ns=100 * MS, draft_vocab={"native": 0, "clip": 32768, "full": 248320}[arm],
                target_vocab=248320, identity_sha256="a" * 64, trajectory_sha256=("b" if arm == "clip" else "c") * 64)


def reference():
    rows = []
    for index, variant in enumerate(("control", "tiles", "tiles", "control", "tiles", "control", "control", "tiles"), 1):
        tiled = variant == "tiles"
        ns = dict(end_to_ready=(1570 if tiled else 1675) * MS, end_to_last_release=(2300 if tiled else 2400) * MS,
                  request_cpu=2000 * MS, turn_cpu=8000 * MS, head_eval=502 * MS, request_to_first_id=40 * MS,
                  projected_stall=0, request_to_private_pcm=1380 * MS, request_to_decision=1100 * MS)
        rows.append(dict(index=index, variant=variant, offer_after=34, ns=ns))
    return rows


def trials():
    return [turn(arm) for order in ORDER for arm in order]


class CostVeto(TestCase):
    def test_round_wall_is_measured_across_both_issues_including_misses(self):
        row = measured(turn("clip"))
        self.assertEqual((row["attempts"], row["matches"], row["hits"], row["singles"]), (20, 13, 13, 0))
        self.assertEqual(row["round_ns"], 252 * MS)
        self.assertEqual(row["draft_ns"], 20 * MS)
        self.assertEqual(row["verify_ns"], 180 * MS)
        self.assertEqual(row["no_bonus_verify_ns"], 63 * MS)

    def test_projected_credit_cannot_exceed_measured_whole_head_saving(self):
        native = turn("native")
        clipped = turn("clip")
        output = project(native, clipped, reference()[1]["ns"])
        self.assertEqual(output["setup_ns"], 8 * MS)
        self.assertAlmostEqual(output["r"], 1.26)
        self.assertEqual(output["normalized_gain_ns"], 101_200_000)
        self.assertEqual(output["head_credit_ns"], 70 * MS)
        self.assertEqual(output["ready_ns"], 1500 * MS)
        self.assertEqual(output["last_release_ns"], 2230 * MS)
        self.assertEqual(output["additional_cpu_ns"], 0)

    def test_no_prefill_or_singles_windfall(self):
        tile = reference()[1]["ns"]
        candidate = turn("clip", [False] * 10, setup=-10 * MS)
        item = project(turn("native"), candidate, tile)
        self.assertEqual(item["setup_ns"], 0)
        self.assertEqual(item["singles"], 23)
        self.assertEqual(item["head_credit_ns"], -36_400_000)
        self.assertGreater(item["ready_ns"], tile["end_to_ready"])

    def test_slow_disposal_or_approval_can_erase_the_entire_gain(self):
        native, candidate = turn("native"), turn("clip")
        candidate["wall_ns"] = native["wall_ns"] + 400 * MS
        candidate["cpu_ns"] = 110 * MS
        tile = reference()[1]["ns"]
        output = project(native, candidate, tile)
        self.assertEqual(output["decision_credit_ns"], -400 * MS)
        self.assertEqual(output["ready_ns"], tile["end_to_ready"] + 120 * MS)
        self.assertEqual(output["additional_cpu_ns"], 10 * MS)

    def test_equal_at_threshold_is_not_an_improvement(self):
        prior = reference()
        for item in prior:
            if item["variant"] == "tiles":
                item["ns"]["end_to_ready"] = 1500 * MS
        prior[1]["ns"]["end_to_ready"] = 1745 * MS
        result = assess(trials(), prior)
        self.assertIn("all_earlier", result["failed"])
        self.assertNotIn("paired", result["failed"])
        self.assertFalse(result["passed"])

    def test_full_draft_comparator_cannot_substitute_for_primary(self):
        rows = [turn(t["arm"], round_ns=10_100_000) if t["arm"] == "full" else t for t in trials()]
        result = assess(rows, reference())
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed"], ["absolute", "paired"])
        self.assertTrue(result["full"]["passed"])
        self.assertFalse(result["authorized"])
        self.assertEqual(len(result["clip"]["pairs"]), 4)

    def test_no_cpu_subsidy_and_all_tail_checks_bind(self):
        rows = trials()
        for row in rows:
            if row["arm"] == "clip":
                row["cpu_ns"] = 901 * MS
        prior = reference()
        prior[1]["ns"]["end_to_last_release"] = 2600 * MS
        prior[2]["ns"]["projected_stall"] = 1
        result = assess(rows, prior)
        self.assertTrue(set(("request_cpu", "turn_cpu", "stall", "last_release")).issubset(result["failed"]))

    def test_passing_does_not_authorize_audio_or_launch(self):
        rows = [turn(arm, round_ns=10_100_000) for order in ORDER for arm in order]
        result = assess(rows, reference())
        self.assertTrue(result["passed"])
        self.assertFalse(result["authorized"])
        self.assertFalse(result["measured_candidate_audio"])

    def test_missing_reordered_or_substituted_turns_never_drop_from_the_denominator(self):
        rows = trials()
        for malformed in (rows[:-1], rows[1:] + rows[:1], rows[:2] + rows[:1] + rows[3:]):
            with self.assertRaises(ValueError):
                assess(malformed, reference())
        with self.assertRaises(ValueError):
            assess(rows, reference()[1:])

    def test_no_free_token_no_guess_after_offer_no_early_exit(self):
        for edit in (
            lambda row: row.update(offer_after=33),
            lambda row: row.update(terminal="length"),
            lambda row: row.update(status="incomplete"),
            lambda row: row.update(target_vocab=32768),
            lambda row: row.update(draft_vocab=248320),
            lambda row: row["checks"][1].update(after=2),
            lambda row: row["checks"][0].update(shift=45),
            lambda row: row["checks"][2].update(match=False),
            lambda row: row["checks"][3].update(used=1),
            lambda row: row["checks"][5].update(draft_ns=50 * MS),
            lambda row: row["checks"].pop(7),
            lambda row: row["steps_ns"][34].__setitem__(0, row["offer_ns"] - 1),
            lambda row: row.update(decision_ns=row["offer_ns"]),
            lambda row: row.update(cpu_ns=False),
            lambda row: row.update(identity_sha256="f" * 64),
            lambda row: row.update(trajectory_sha256="d" * 64),
        ):
            rows = trials()
            edit(rows[1])
            with self.assertRaises(ValueError):
                assess(rows, reference())

    def test_unreported_debt_budget_and_incorrect_extra_bonus_veto(self):
        for outcomes in ([False] * 11, [True] * 10, [True] * 11 + [False] * 10, [True] * 17):
            with self.assertRaises(ValueError):
                measured(turn("clip", outcomes))

    def test_final_match_on_offer_is_charged_but_never_counted_as_used(self):
        candidate = turn("clip", [True] * 16 + [False])
        candidate["checks"][-1]["match"] = True
        result = measured(candidate)
        self.assertEqual((result["matches"], result["hits"], result["singles"]), (17, 16, 0))
        changed = deepcopy(candidate)
        changed["checks"][-1]["used"] = True
        with self.assertRaises(ValueError):
            measured(changed)
