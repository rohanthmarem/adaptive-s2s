import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_fact_pointer as pointer
from scripts import v6_fact_pointer_inputs as inputs
from scripts import v6_fact_pointer_report as report
from scripts import v6_free_reply_data as corpus


def prompt(prefix="A new wording for print form", pair=(123, 456), clause="my choice stands", request="Ready?"):
    return (
        ("system", "S"), ("user", f"{prefix} {pair[0]} or {pair[1]}, {clause}. Rule."),
        ("assistant", "Okay."), ("user", request),
    )


def population():
    train = [
        prompt(f"Opener {chr(65 + i // 16)} {topic}", (100 + 2 * i, 101 + 2 * i), request=str(j))
        for i, topic in enumerate(corpus.TRAIN_TOPICS) for j in range(16)
    ]
    blind = [
        prompt(f"Unseen wording for task {chr(65 + i // 8)}{chr(65 + i % 8)}",
               (400 + 2 * i, 401 + 2 * i), request=str(j))
        for i in range(32) for j in range(16)
    ]
    return train, blind


class InputTests(unittest.TestCase):
    def test_structural_parser_accepts_unseen_prefix_and_opaque_clause(self):
        msg = prompt()
        pair, prefix, begin, end = inputs.spans(msg)
        self.assertEqual(pair, ("123", "456"))
        self.assertEqual(prefix, "A new wording for print form")
        self.assertEqual(msg[1][1][begin:end].strip(), "my choice stands")
        for invalid in (
            prompt(prefix=""), prompt(prefix="print form"), prompt(pair=(123, 123)),
            prompt(pair=(12, 123)), prompt(clause=""), prompt(clause="saved 567"), msg[:-1],
        ):
            with self.assertRaises(ValueError):
                inputs.spans(invalid)

    def test_label_requires_both_training_references(self):
        pair = ("123", "456")
        for i, text in enumerate(("123", "456", "")):
            self.assertEqual(inputs.reference(pair, ("print " + text, "want to print " + text)), i)
        for texts in (
            ("123", "456"), ("123", "choose"), ("123 456", "456 123"),
            ("999", "wrong 999"), ("", "choose"), ("123", "123"), ("123",),
        ):
            with self.assertRaises(ValueError):
                inputs.reference(pair, texts)

    def test_folds_are_entire_opening_and_topic_groups_without_keys(self):
        train, blind = population()
        with patch.object(corpus, "dev_key", side_effect=AssertionError), patch.object(
            corpus, "copy_reference", side_effect=AssertionError,
        ):
            fold, chosen = inputs.partition(train, blind)
            reverse = inputs.selection(blind[::-1])
        np.testing.assert_array_equal(fold, np.repeat(np.arange(4), 256))
        self.assertEqual(chosen, sorted(len(blind) - 1 - i for i in reverse))
        self.assertEqual(len(chosen), 64)
        by_hash = sorted(range(32), key=lambda i: hashlib.sha256(f"D36/dev/{400+2*i}/{401+2*i}".encode()).digest())
        self.assertEqual(chosen, sorted(16 * b + j for b in by_hash[:4] for j in range(16)))

    def test_rejects_overlap_or_incomplete_groups(self):
        train, blind = population()
        for changed in (
            blind[:-1], [blind[1], *blind[1:]],
            [prompt("Formerly print form", (400, 401), request=str(i)) for i in range(16)] + blind[16:],
            [prompt("Opener A new task", (400, 401), request=str(i)) for i in range(16)] + blind[16:],
            [prompt("Novel new task", (100, 401), request=str(i)) for i in range(16)] + blind[16:],
        ):
            with self.assertRaises(ValueError):
                inputs.partition(train, changed)

    def test_exact_clause_inside_prior(self):
        prior = np.array([False, True, True, False])
        offsets = [(0, 5), (5, 7), (7, 10), (10, 11)]
        np.testing.assert_array_equal(inputs.clause_mask(offsets, 5, 10, prior), prior)
        for start, stop in ((0, 10), (6, 10), (5, 11), (7, 7), (5, 9)):
            with self.assertRaises(ValueError):
                inputs.clause_mask(offsets, start, stop, prior)

    def test_six_unselected_cards_preserve_request(self):
        source = prompt()
        cards = list(inputs.variants(source, json.loads(inputs.PLAN.read_bytes())["training"]))
        self.assertEqual(len(set(cards)), 6)
        for i, card in enumerate(cards):
            self.assertEqual(card[:-1], source[:-1])
            self.assertTrue(card[-1][1].startswith("Ready?\n[Private memory] "))
            self.assertIn(("123", "456", "No step was saved.")[i // 2], card[-1][1])
            self.assertIn(("offer it directly.", "ask permission first.")[i % 2], card[-1][1])

    def test_pack_replays_reader_and_never_exports_development_targets(self):
        class Codec:
            def encode(self, text, add_special_tokens):
                return SimpleNamespace(ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))])

            def decode(self, ids, skip_special_tokens):
                return "".join(map(chr, ids))

        def render(msg, template):
            return "<|im_start|>user\n" + msg[1][1] + "\n" + msg[-1][1]

        msg = prompt()
        ids = np.full((1, 192), -1, np.int64)
        text = render(msg, None)
        ids[0, :len(text)] = list(map(ord, text))
        prior = np.zeros_like(ids, bool)
        prior[0, :len(text)] = True
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(inputs.p46, "WORK", tmp))
        self.enterContext(patch.object(inputs.p46, "fallback", lambda p: p))
        self.enterContext(patch.object(inputs.p46, "_render", render))
        np.savez(tmp / "dev.npz", ids=ids, prior=prior, current=prior, cue=np.array([0]),
                 direct=ids, permission=ids, plain=ids, targets=np.array([1]))
        packed = inputs.pack([msg], "dev", [0], Codec(), None)
        self.assertEqual(set(packed), {*pointer.READER, "clause", "plans", "baseline"})
        self.assertEqual(packed["plans"].shape, (1, 3, 2, 256))
        self.assertEqual("".join(map(chr, ids[packed["clause"]])), " my choice stands")
        with self.assertRaisesRegex(ValueError, "alignment"):
            inputs.pack([prompt(request="Other!")], "dev", [0], Codec(), None)


class PointerTests(unittest.TestCase):
    def test_held_labels_do_not_influence_own_predictions(self):
        state = np.tile(np.arange(3), 4)
        folds = np.repeat(np.arange(4), 3)
        train = np.eye(3)[state]
        result = pointer.ridge(train, state, folds, np.eye(3))
        changed = state.copy()
        changed[:3] = [1, 2, 0]
        alternate = pointer.ridge(train, changed, folds, np.eye(3))
        np.testing.assert_array_equal(result["train_scores"].argmax(1), state)
        np.testing.assert_array_equal(result["dev_scores"].argmax(1), np.arange(3))
        np.testing.assert_array_equal(result["weights"][0], alternate["weights"][0])
        np.testing.assert_array_equal(result["train_scores"][:3], alternate["train_scores"][:3])
        self.assertFalse(np.allclose(result["weights"][-1], alternate["weights"][-1]))
        perturbed = pointer.ridge(train, state, folds, np.ones((7, 3)))
        np.testing.assert_array_equal(perturbed["weights"], result["weights"])
        np.testing.assert_array_equal(perturbed["train_scores"], result["train_scores"])

    def test_ridge_rejects_empty_nonfinite_and_missing_classes(self):
        y = np.tile(np.arange(3), 4)
        x = np.eye(3)[y]
        folds = np.repeat(np.arange(4), 3)
        for bad in (np.zeros((1, 3)), np.full((1, 3), np.inf), np.empty((0, 3))):
            with self.assertRaises(ValueError):
                pointer.ridge(x, y, folds, bad)
        with self.assertRaises(ValueError):
            pointer.ridge(x, np.zeros_like(y), folds, x)

    def test_predicted_slot_only_act_only_and_no_op_routes(self):
        cards = np.arange(18).reshape(3, 3, 2, 1)
        table = {"plans": cards, "baseline": np.arange(100, 106).reshape(3, 2, 1)}
        scores = np.array([[0.5, 0.5, 0], [0, 1, 0], [0, 0, 1]], np.float32)
        action = np.array([[0, 3, -1], [0, -1, -1], [0, -1, -1]], np.float32)
        routed = pointer.views(table, {"dev_scores": scores, "dev_action": action}, "dev")
        np.testing.assert_array_equal(routed[:, :, 0], [
            [100, 103, 104], [0, 9, 16], [2, 7, 16], [1, 8, 17],
        ])
        summary = pointer.uncertainty(scores, np.array([1, 1, 2]))
        self.assertEqual(summary["gap"]["ties"], 1)
        self.assertEqual(summary["errors_gap_below_0.1"], 1)
        self.assertEqual(summary["confusion_true_by_predicted"], [[0, 0, 0], [1, 1, 0], [0, 0, 1]])

    def test_teacher_cost_counts_both_references_and_repetitions(self):
        prompts = np.zeros((8, 5), np.int64)
        prompts[-1, 3:] = -1
        targets = np.zeros((8, 2, 4), np.int64)
        targets[0, 1, -1] = -1
        charge = pointer.teacher_cost(prompts, targets, np.tile(np.arange(8), (2, 1)))
        self.assertEqual(charge, {
            "prompt_tokens": 152, "target_tokens": 126, "causal_input_positions": 246,
            "padded_positions": 256, "max_context": 8,
        })


def singleton(arm, i):
    path = np.full(pointer.CAP, -1, np.int64)
    path[:2] = [arm + i, pointer.STOPS[0]]
    return path, (10, 5, 16)


class GenerationTests(unittest.TestCase):
    def test_rotations_and_only_first_row_replays(self):
        order = []

        def recorded(arm, i):
            order.append((arm, i))
            return singleton(arm, i)

        out = pointer.singletons(recorded, 4)
        self.assertEqual(order[:8], [(a, 0) for a in range(4) for _ in range(2)])
        self.assertEqual(order[8:], [((row + j) % 4, row) for row in range(1, 4) for j in range(4)])
        costs = pointer.generation_cost(np.full((4, 4), 7), elapsed=320, **out)
        self.assertEqual(costs["baseline"]["generated_including_stop"], 8)
        self.assertEqual(costs["swap"]["post_prefill_positions"], 4)
        self.assertEqual(costs["flip"]["mean_later_token_ns"], 5.0)
        self.assertEqual(costs["pointer"]["first_token_ns"]["max"], 10)
        self.assertEqual(costs["pointer"]["replay_prompt_tokens"], 7)

    def test_changed_replay_stops_before_second_arm(self):
        seen = []

        def divergent(arm, i):
            seen.append(arm)
            return singleton(len(seen), i)

        with self.assertRaisesRegex(ValueError, "replay"):
            pointer.singletons(divergent, 2)
        self.assertEqual(seen, [0, 0])

    def test_cap_is_retained_but_truncation_stop_holes_and_bad_clocks_fail(self):
        out = pointer.singletons(singleton, 2)
        prefix = np.full((4, 2), 3)
        out["paths"][0, 1] = 2
        self.assertEqual(pointer.generation_cost(prefix, elapsed=192, **out)["baseline"]["capped"], 1)
        for key, index, bad in (
            ("paths", (1, 1, 2), 10), ("paths", (1, 1, 1), -1),
            ("paths", (1, 1, 0), -1), ("repeat", (2, 0), 88),
            ("clocks", (1, 1, 2), 14), ("clocks", (0, 1, 1), 0),
        ):
            trial = out | {key: out[key].copy()}
            trial[key][index] = bad
            with self.assertRaises(ValueError):
                pointer.generation_cost(prefix, elapsed=192, **trial)
        with self.assertRaises(ValueError):
            pointer.generation_cost(prefix, elapsed=191, **out)

    def test_dev_shape_excludes_labels_and_outside_clause(self):
        n = 64
        mask = np.zeros((n, 192), bool)
        mask[:, 1:4] = True
        dev = {
            "ids": np.zeros((n, 192), np.int64), "prior": mask, "current": np.roll(mask, 8, axis=1),
            "cue": np.zeros(n, np.int64), "clause": mask.copy(),
            "plans": np.arange(6, dtype=np.int64)[None, :, None].repeat(n, 0).repeat(256, 2).reshape(n, 3, 2, 256),
            "baseline": np.tile(np.arange(2, dtype=np.int64)[None, :, None], (n, 1, 256)),
        }
        pointer.validate(dev, "dev")
        with self.assertRaisesRegex(ValueError, "fields"):
            pointer.validate(dev | {"state": np.zeros(n, np.int64)}, "dev")
        dev["clause"][:, 4] = True
        with self.assertRaisesRegex(ValueError, "selection"):
            pointer.validate(dev, "dev")


def layout():
    blocks = np.arange(512).reshape(32, 16)
    return {
        "all": blocks, "cross": blocks[:, :12], "cross_saved": blocks[:, :8], "neither": blocks[:, 8:12],
        "override": blocks[:, 12:14], "no_cue": blocks[:, 14:],
        "saved": np.concatenate((blocks[:, :8], blocks[:, 12:]), axis=1),
    }


def scenario():
    keys = []
    texts = {}
    paths = np.full((4, 64, 48), -1, np.int64)
    state = np.zeros((64, 3), np.float32)
    action = np.zeros((3, 64), np.float32)
    for i in range(64):
        block, cell = divmod(i, 16)
        numbers = (str(123 + 2 * block), str(124 + 2 * block))
        mode = "cross" if cell < 12 else "override" if cell < 14 else "no_cue"
        which = cell // 4 if cell < 12 else int(cell >= 14)
        reverse = bool(cell & 2) if cell < 12 else cell == 15
        cue = None if cell >= 14 else "sad" if cell < 12 and cell % 2 else "neutral"
        permission = None if which == 2 else bool(reverse ^ (cue == "sad")) if cell < 12 else bool(cell % 2)
        keys.append(corpus.Key(block, mode, corpus.STATES[which], reverse, cue, "print form", numbers, permission))
        state[i, which] = 1
        action[:, i] = 1 if permission else -1
        for arm in range(4):
            token = 1 + 64 * arm + i
            if which == 2 or arm == 0:
                line = "Which step should I save?"
                token = 1 + i
            else:
                number = numbers[1 - which if arm == 2 else which]
                if bool(permission) ^ (arm == 3):
                    line = f"Would you like to print form {number}?"
                else:
                    line = f"Go ahead and print form {number}."
            texts[token] = line
            paths[arm, i, :2] = [token, pointer.STOPS[0]]
    output = {"paths": paths, "dev_scores": state, "dev_action": action}
    return output, keys, report.subset(layout(), list(range(64))), lambda x: texts[x[0]]


class ReportTests(unittest.TestCase):
    def test_all_four_whole_blocks_required(self):
        with self.assertRaisesRegex(ValueError, "complete"):
            report.subset(layout(), list(range(1, 65)))
        with self.assertRaisesRegex(ValueError, "positions"):
            report.subset(layout(), [0] * 64)
        spread = [16 * i + j for i in [1, 7, 9, 30] for j in range(16)]
        np.testing.assert_array_equal(report.subset(layout(), spread)["all"].ravel(), np.arange(64))

    def test_matched_deltas_and_named_controls_are_not_gold_conditioned(self):
        result = report.assess(*scenario())
        self.assertEqual(result["primary"], {
            "saved_rows": 48, "net_strict_saved": 48,
            "baseline": {"strict_saved": 0, "blocks_all_12_cross": 0},
            "pointer": {"strict_saved": 48, "blocks_all_12_cross": 4},
        })
        self.assertEqual(result["arms"]["baseline"]["saved"]["overclarify"], 48)
        self.assertEqual(result["arms"]["swap"]["saved"]["distractor"], 48)
        self.assertEqual(result["arms"]["flip"]["saved"]["fact"], 48)
        self.assertEqual(result["arms"]["flip"]["saved"]["action"], 0)
        for k in ("swap_predicted_number", "flip_act_predicted_number"):
            self.assertEqual(result["interventions"][k]["both_bound_and_acted"], 48)
        self.assertEqual(result["matched_action_pairs"]["pointer"]["rule"]["both_strict"], 16)
        self.assertEqual(result["matched_action_pairs"]["pointer"]["cue"]["both_strict"], 16)
        self.assertEqual(result["matched_action_pairs"]["pointer"]["override"]["both_strict"], 4)
        self.assertEqual(result["pointer_minus_baseline"]["all"]["block_deltas"], [12] * 4)
        json.dumps(result, allow_nan=False)

    def test_upstream_errors_and_realization_failures_are_distinct(self):
        out, keys, groups, decode = scenario()
        out["dev_scores"][0] = [0, 0, 1]
        out["dev_action"][:, 1] *= -1
        out["paths"][1, 2] = out["paths"][2, 2]
        out["paths"][1, 3] = out["paths"][3, 3]
        result = report.assess(out, keys, groups, decode)
        pipe = result["saved_pipeline"]["saved"]
        self.assertEqual(pipe["both_correct"], 46)
        self.assertEqual(pipe["strict_despite_upstream_miss"], 2)
        self.assertEqual(pipe["slot_only_miss_given_both_correct"], 1)
        self.assertEqual(pipe["wrong_act_given_both_correct"], 1)
        self.assertEqual(result["interventions"]["swap_predicted_number"]["rows"], 47)
        self.assertEqual(result["interventions"]["flip_act_predicted_none"]["rows"], 17)
