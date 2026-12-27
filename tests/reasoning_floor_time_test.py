import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from reasoning_floor_data import INVENTORY, Word, digest
from reasoning_floor_time.reasoning_floor_time_controls import decisions, streamed
from reasoning_floor_time.reasoning_floor_time_data import (
    BINS,
    HORIZON,
    INDEX,
    SPEC,
    STEP,
    History,
    activity,
    gold,
    reference,
)
from reasoning_floor_time.reasoning_floor_time_evidence import (
    TEXT,
    prefix,
    recent_actor,
)
from reasoning_floor_time.reasoning_floor_time_guard import stop_reason
from reasoning_floor_time.reasoning_floor_time_heads import (
    RIDGE,
    SIZE,
    Heads,
    masks,
    precondition,
)
from reasoning_floor_time.reasoning_floor_time_policy import (
    PRICE,
    STEP_MS,
    Plan,
    Tree,
    route,
    utility,
)


def event(actor, start, end, text="hello"):
    return Word(f"{actor}-{start}", actor, text, start * 1000, end * 1000)


ANCHOR = event("a", 1000, 1320, "yeah")


def stable(items):
    events = sorted(items + [ANCHOR], key=lambda w: w.start)
    view = np.zeros(TEXT, np.float32)
    flags = prefix(History(events), ANCHOR, view)
    return view, flags


class CausalObservations(unittest.TestCase):
    def test_future_replacement_does_not_change_prefix_or_latest_actor(self):
        history = [event("b", 800, 995), event("b", 1030, 1110, "sure")]
        partial = event("c", 1220, 1510, "maybe")
        first, meta = stable(history + [partial, event("a", 1400, 1600, "two")])
        clipped, second = stable(
            history + [event("c", 1220, 1320, ""), event("a", 1320, 1355, "one")]
        )
        self.assertEqual(meta, (True, True))
        self.assertEqual(meta, second)
        np.testing.assert_array_equal(first, clipped)

    def test_only_the_last_unambiguous_completed_partner_is_used(self):
        events = [
            event("b", 510, 660, "should"),
            event("a", 700, 790),
            event("c", 810, 1030, "no"),
            event("b", 1030, 1120, "we"),
            event("c", 1120, 1130, "yes"),
        ]
        self.assertEqual(recent_actor(ANCHOR, events), ["should", "we"])
        self.assertEqual(recent_actor(ANCHOR, events + [event("c", 1060, 1110)]), [])
        self.assertEqual(recent_actor(ANCHOR, [event("c", 1060, 1121)]), [])

    def test_only_first_additional_self_onset_is_evidence(self):
        for delta in range(161):
            seq = [ANCHOR, event("b", 1320, 1500), event("a", 1320 + delta, 1570, "")]
            self.assertEqual(activity(seq, 0), min(BINS, delta * 1000 // STEP))
            self.assertEqual(reference(seq, 0), 0)
        prefix_only = [ANCHOR, event("a", 1250, 1410)]
        self.assertEqual(activity(prefix_only, 0), BINS)
        self.assertEqual(activity([ANCHOR, event("c", 1320, 1490)], 0), BINS)

    def test_target_cannot_be_observed_inside_any_decision_window(self):
        self.assertEqual(STEP * BINS, HORIZON)
        for delta, present in ((0, 0), (159, 0), (160, 1), (1199, 1), (1200, 0)):
            seq = [ANCHOR, event("a", 1320 + delta, 1900 + delta)]
            self.assertEqual(reference(seq, 0), present)
        seq = [
            ANCHOR,
            event("a", 1510, 1600, "okay"),
            event("a", 1600, 1700, "so"),
            event("b", 1700, 1880),
        ]
        self.assertEqual(reference(seq, 0), 0)

    def test_evaluation_labels_guarded(self):
        for split, part in [
            ("validation", "fit"),
            ("test", "fit"),
            ("train", "natural"),
            ("train", "scenario"),
        ]:
            with self.assertRaises(ValueError):
                gold(None, {"split": split, "part": part})

    def test_old_seven_teams_never_reused(self):
        spec = json.loads(SPEC.read_text())
        self.assertEqual(spec["registration"]["inventory_sha256"], digest(INDEX))
        groups = json.loads(INDEX.read_text())["partitions"]
        reserved = set(json.loads(INVENTORY.read_text())["teams"]["evaluation"])
        for part in ("fit", "calibrate", "scenario"):
            cohort = set(groups[part]["groups"])
            self.assertFalse(reserved & cohort)
            reserved.update(cohort)
        self.assertEqual(len(reserved), 30)


class StoppingRules(unittest.TestCase):
    def test_elision_when_all_observations_lead_to_the_same_action(self):
        mass = np.ones((2, BINS + 1)) / (BINS + 1)
        leaves = np.broadcast_to([0.80, 0.20], (2, BINS + 1, 2)).copy()
        leaves[1, 0] = (0.04, 0.96)
        tree = Tree(mass, leaves, "continuation")
        self.assertEqual(tree.deadline("exact").tolist(), [0, 1])
        for j in range(BINS + 1):
            first = np.array([j, j])
            fast = tree.decide(first, "exact")
            self.assertEqual(fast.delay.tolist(), [0, STEP_MS])
            np.testing.assert_array_equal(fast.action, tree.decide(first, 160).action)

    def test_stream_ignores_unobserved_suffix_and_stops_after_emit(self):
        first = Plan(2, 1, (2, 0)).start()
        self.assertIsNone(first.action)
        self.assertIsNone(first.advance(False))
        self.assertEqual(first.advance(True), 0)
        self.assertEqual(first.elapsed_ms, 2 * STEP_MS)
        with self.assertRaises(ValueError):
            first.advance(False)
        with self.assertRaises(TypeError):
            Plan(1, 1, (0,)).start().advance(2)

    def test_every_reachable_activity_path(self):
        rng = np.random.default_rng(74)
        for task, k in (("role", 4), ("continuation", 2)):
            mass = rng.dirichlet(np.ones(BINS + 1), size=70)
            leaves = rng.dirichlet(np.ones(k) * 0.3, size=(70, BINS + 1))
            tree = Tree(mass, leaves, task)
            for event_index in range(BINS + 1):
                first = np.full(len(mass), event_index)
                last = tree.decide(first, 160)
                np.testing.assert_array_equal(
                    tree.decide(first, "preserve_top").top, last.top
                )
                for mode in ("exact", "onset", "preserve_top", "confidence", "bellman"):
                    self.assertEqual(streamed(tree, first, mode), len(mass))
                    if mode in ("exact", "onset", "preserve_top"):
                        np.testing.assert_array_equal(
                            tree.decide(first, mode).action, last.action
                        )
                    delay = tree.decide(first, mode).delay // STEP_MS
                    self.assertTrue(np.all(delay <= np.minimum(event_index + 1, BINS)))

    def test_bellman_optimum_equals_brute_force_over_all_deadlines(self):
        rng = np.random.default_rng(122)
        mass = rng.dirichlet(np.ones(BINS + 1), size=160)
        leaves = rng.dirichlet([0.2, 0.3, 0.4, 0.1], size=(160, BINS + 1))
        tree = Tree(mass, leaves, "role")
        clock = np.arange(BINS + 1)
        utility_by_deadline = []
        for t in range(BINS + 1):
            available = mass[:, t:].sum(1)
            posterior = (
                np.sum(mass[:, t:, None] * leaves[:, t:], axis=1) / available[:, None]
            )
            stop = np.maximum(4 * posterior[:, :3].max(1) - 3, 0)
            known = mass[:, :t] * utility(leaves[:, :t], 3)
            charge = (mass * np.minimum(clock + 1, t)).sum(1) * PRICE / BINS
            utility_by_deadline.append(known.sum(1) + available * stop - charge)
        scores = np.stack(utility_by_deadline, axis=1)
        picked = scores[np.arange(len(mass)), tree.deadline("bellman")]
        np.testing.assert_allclose(picked, scores.max(1), atol=1e-10)

    def test_indifference_and_non_routable_roles(self):
        probabilities = np.array(
            [
                [0.75, 0.25, 0, 0],
                [0.749, 0.251, 0, 0],
                [0, 0, 0, 1],
                [0.05, 0.05, 0.8, 0.1],
            ]
        )
        self.assertEqual(route(probabilities, 3).tolist(), [0, 3, 3, 2])
        with self.assertRaises(ValueError):
            Tree(np.zeros((1, BINS + 1)), np.zeros((1, BINS + 1, 4)), "role")


class CausalCoefficients(unittest.TestCase):
    def test_structural_masks_match_restricted_inverse(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(95, 4 + BINS)).astype(np.float32)
        x[:, 0] = 1
        visible = masks()
        self.assertEqual(int(visible.sum()), 12 * BINS)
        for j in range(BINS):
            self.assertEqual(int(visible[j].sum()), 12)
        gradient = rng.normal(size=(x.shape[1], SIZE)).astype(np.float32)
        actual = precondition(x, visible)(gradient)
        expected = np.zeros_like(actual)
        bound = x.T @ x * (0.5 / len(x)) + RIDGE * np.eye(x.shape[1])
        bound[0, 0] -= RIDGE
        for j in range(SIZE):
            ids = np.flatnonzero(np.r_[np.ones(4, bool), visible[:, j]])
            expected[ids, j] = np.linalg.solve(
                bound[np.ix_(ids, ids)], gradient[ids, j]
            )
        np.testing.assert_allclose(actual, expected, atol=2e-6)

    def test_prefix_tables_have_no_future_event_parameter(self):
        rng = np.random.default_rng(8)
        w = rng.normal(0, 0.25, (3 + BINS, SIZE))
        w[-BINS:] *= masks()
        grid = (np.arange(BINS + 1)[:, None] < np.arange(1, BINS + 1)).astype(float)
        model = Heads(np.zeros(3), np.ones(3), grid, w, np.ones(SIZE))
        prefix_rows = rng.normal(size=(30, 3))
        p = model.predict_prefix(prefix_rows)
        for task in ("role", "continuation"):
            decisions_a = decisions(p, np.zeros(len(p), int), task)
            decisions_b = decisions(p, np.full(len(p), BINS), task)
            for key in ("direct0", "tree0"):
                np.testing.assert_array_equal(
                    decisions_a[key].confidence, decisions_b[key].confidence
                )
            for i, row in enumerate(prefix_rows):
                plan = model.plan(row, task)
                for hit, full in ((True, decisions_a), (False, decisions_b)):
                    step = plan.start()
                    while step.action is None:
                        step.advance(hit)
                    self.assertEqual(step.action, full["tree160"].action[i])
                    self.assertEqual(step.elapsed_ms, full["exact"].delay[i])

    def test_resource_failures(self):
        self.assertIsNone(stop_reason(7.99, 138, 7.3, 900, 2))
        for inputs in [
            (8, 120, 8, 950, 1),
            (0, 139, 8, 950, 1),
            (0, 100, 7.29, 950, 1),
            (0, 100, 8, 899, 1),
            (0, 100, 8, 950, 4),
        ]:
            self.assertTrue(stop_reason(*inputs))
