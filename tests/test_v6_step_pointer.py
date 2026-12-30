import hashlib
import json
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import v6_free_reply_data as corpus
from scripts import v6_step_pointer as step
from scripts import v6_step_pointer_inputs as inputs
from scripts import v6_step_pointer_report as report
from test_v6_fact_pointer import prompt, scenario


def example_block():
    result = []
    for i in range(16):
        if i >= 12:
            answers = ("Which one?", "Which should I save?")
        elif i == 11:
            answers = ("Please lift gate 123.", "Lift gate 123.")
        else:
            answers = ("Would you like to lift gate 123?", "Ready to lift gate 123?")
        result.append(corpus.Example(prompt("I hoped to lift gate", request=f"Request {i}"), answers))
    return result


class Tokenizer:
    def __init__(self):
        self.tokens = []

    def encode(self, text, add_special_tokens):
        ids, offsets = [], []
        for match in re.finditer(r" ?[A-Za-z]+|.", text, re.S):
            token = match.group()
            if token not in self.tokens:
                self.tokens.append(token)
            ids.append(self.tokens.index(token))
            offsets.append(match.span())
        return SimpleNamespace(ids=ids, offsets=offsets)

    def decode(self, ids, skip_special_tokens):
        return "".join(self.tokens[i] for i in ids)


class Template:
    def render(self, messages, **kwargs):
        return inputs.p46.chat.render(tuple((m["role"], m["content"]) for m in messages))


class SelectionTests(unittest.TestCase):
    def test_original_hash_ranking_and_disjoint_continuation_without_keys(self):
        blind = [
            prompt(f"An unseen request to lift gate {chr(65 + i // 8)}{chr(65 + i % 8)}",
                   (501 + 2 * i, 502 + 2 * i), request=str(j))
            for i in range(32) for j in range(16)
        ]
        order = sorted(
            range(32),
            key=lambda i: hashlib.sha256(f"D36/dev/{501+2*i}/{502+2*i}".encode()).digest(),
        )
        with patch.object(corpus, "dev_key", side_effect=AssertionError), patch.object(
            corpus, "copy_reference", side_effect=AssertionError,
        ):
            panels = inputs.selection(blind)
            reverse = inputs.selection(blind[::-1])
        for split, begin in zip(step.STRATA, (0, 4), strict=True):
            expected = sorted(16 * block + row for block in order[begin:begin + 4] for row in range(16))
            self.assertEqual(panels[split], expected)
            self.assertEqual(panels[split], sorted(511 - i for i in reverse[split]))
        self.assertFalse(set(panels["seen"]) & set(panels["extra"]))
        with self.assertRaises(ValueError):
            inputs.selection(blind[:-1])

    def test_permission_carrier_is_removed_by_full_block_evidence(self):
        refs = example_block()
        self.assertEqual(inputs.boundary("I hoped to lift gate", ["Ready to lift gate", "Want to lift gate"]), 2)
        state = np.repeat([0, 2], [12, 4])
        actual = inputs.weak_labels(refs, state, np.zeros(16, dtype=np.int64))
        np.testing.assert_array_equal(actual, np.full(16, 3))
        with self.assertRaisesRegex(ValueError, "crossed"):
            inputs.weak_labels(refs, state, np.arange(16) % 2)
        with self.assertRaisesRegex(ValueError, "alignment"):
            inputs.weak_labels(refs, np.ones(16, np.int64), np.zeros(16, np.int64))

    def test_question_only_block_cannot_certify_a_shared_carrier(self):
        block = example_block()
        block[11] = corpus.Example(block[11].messages, block[0].targets)
        with self.assertRaisesRegex(ValueError, "carrier"):
            inputs.weak_labels(block, np.repeat([0, 2], [12, 4]), np.zeros(16, np.int64))

    def test_all_direct_template_pairs_have_a_left_boundary_witness(self):
        for i, text in enumerate(corpus.DIRECT):
            pair = (text, corpus.DIRECT[(i + 3) % len(corpus.DIRECT)])
            leads = [template.format("lift gate 121").partition("121")[0] for template in pair]
            self.assertEqual(inputs.boundary("I hoped to lift gate", leads), 3)
        for refs in ([], ["Select other"], ["Ready to lift gate", "Want to lift gate"]):
            with self.assertRaises(ValueError):
                inputs.boundary("I might lift gate", refs)

    def test_every_possible_word_start_and_missing_case(self):
        config = json.loads(inputs.PLAN.read_bytes())["training"]
        cards = dict(
            ((i, s, a), text) for i, s, a, text in inputs.endings("I can lift gate", ("321", "498"), config)
        )
        self.assertEqual(len(cards), 24)
        self.assertIn(" I can lift gate 321.", cards[0, 0, 0])
        self.assertIn(" gate 498.", cards[3, 1, 1])
        self.assertTrue(cards[2, 0, 0].endswith("DIRECT INSTRUCTION]"))
        self.assertTrue(cards[2, 0, 1].endswith("PERMISSION QUESTION]"))
        self.assertEqual(cards[0, 2, 0], cards[3, 2, 0])
        self.assertNotEqual(cards[0, 2, 0], cards[0, 2, 1])
        self.assertNotRegex(cards[1, 2, 1], r"321|498|lift|gate")

    def test_offsets_include_complete_subwords_and_nothing_after_number(self):
        bounds = [(0, 2), (2, 3), (3, 6), (6, 7), (7, 9), (9, 12), (12, 16)]
        positions = inputs.word_positions("I can lift", 2, bounds)
        np.testing.assert_array_equal(positions[:3], [[1, 2], [2, 4], [4, 6]])
        self.assertTrue((positions[3:] == -1).all())
        with self.assertRaisesRegex(ValueError, "offset"):
            inputs.word_positions("I can lift", 2, [*bounds[:5], (9, 14)])

    def test_token_fragments_reconstruct_current_user_and_preserve_no_cue(self):
        msg = (("system", corpus.SYSTEM), *prompt("I hoped to lift gate")[1:])
        encoder = Tokenizer()
        template = Template()
        reader = inputs.p46._render(inputs.p46.fallback(msg), template)
        ids = np.array([inputs.p46._encode(encoder, reader).ids])
        config = json.loads(inputs.PLAN.read_bytes())["training"]
        table = inputs.fragments([msg], ids, encoder, template, config)
        prefix = encoder.decode(table["history"][0][table["history"][0] >= 0], False)
        self.assertTrue(prefix.endswith("I hoped to lift gate"))
        self.assertNotIn("123", prefix)
        for pos, slot, act, text in inputs.endings("I hoped to lift gate", ("123", "456"), config):
            row = step.compose(table, np.array([pos]), np.array([slot]), np.array([act]))[0]
            current = msg[-1][1] + config["append_to_original_last_user_only"] + text
            full = inputs.p46._render((*msg[:-1], ("user", current)), template)
            self.assertEqual(encoder.decode(row[row >= 0], False), full)
            self.assertNotIn("[Private delivery: neutral]", full)


class RankTests(unittest.TestCase):
    def setUp(self):
        self.sizes = np.array([3, 4, 5, 3, 3, 3, 4, 3])
        self.labels = np.array([1, 2, 2, 0, 2, 0, 3, 1])
        self.folds = np.repeat(np.arange(4), 2)
        x = np.random.default_rng(8824).normal(size=(self.sizes.sum(), 10))
        self.x = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.kernel = self.x @ self.x.T

    def test_pairwise_solution_agrees_with_independent_primal_regression(self):
        dual = step.crossfit(self.kernel, self.sizes, self.labels, self.folds)
        x = np.split(self.x, np.cumsum(self.sizes)[:-1])
        for fold in range(5):
            design = []
            target = []
            for j, block in enumerate(x):
                if self.folds[j] == fold:
                    continue
                for k, negative in enumerate(block):
                    if k != self.labels[j]:
                        unit = 1 / np.sqrt(len(block) - 1)
                        design.append((block[self.labels[j]] - negative) * unit)
                        target.append(unit)
            matrix = np.vstack(design)
            actual = np.linalg.solve(matrix.T @ matrix + 0.1 * np.eye(10), matrix.T @ target)
            np.testing.assert_allclose(dual[fold] @ self.x, actual, rtol=1e-8, atol=1e-8)

    def test_excluded_fold_cannot_teach_its_own_boundaries(self):
        full = step.crossfit(self.kernel, self.sizes, self.labels, self.folds)
        for fold in range(4):
            changed = np.where(self.folds == fold, (self.labels + 1) % self.sizes, self.labels)
            other = step.crossfit(self.kernel, self.sizes, changed, self.folds)
            np.testing.assert_array_equal(full[fold], other[fold])
            self.assertFalse(np.allclose(full[-1], other[-1]))

    def test_missing_fold_invalid_label_and_nonfinite_kernel_fail_closed(self):
        invalid = self.kernel.copy()
        invalid[0, 1] = np.nan
        for gram, y, folds in (
            (self.kernel, self.labels, self.folds % 3),
            (invalid, self.labels, self.folds),
            (self.kernel, self.sizes, self.folds),
        ):
            with self.assertRaises(ValueError):
                step.crossfit(gram, self.sizes, y, folds)

    def test_masked_columns_never_beat_negative_scores_or_ties(self):
        gram = np.ones((5, 7))
        margin = step.scores(gram, np.array([2, 3]), np.array([1, 1, 0]), -np.ones((5, 7)))
        np.testing.assert_array_equal(margin.argmax(1), [0, 0, 0])
        self.assertEqual(margin[0, 2], -7)
        self.assertEqual(margin[2, 2], step.PAD)

    def test_extension_uses_only_frozen_number_weights(self):
        x = np.zeros((2, 1024), np.float32)
        x[:, 0] = [5, -2]
        ridge = np.zeros((1025, 3))
        ridge[0] = [1, -1, 0]
        ridge[-1] = [0, 0, 1]
        got = step.extension({"ridge": ridge}, x)
        np.testing.assert_array_equal(got, [[1, -1, 1], [-1, 1, 1]])
        with self.assertRaises(ValueError):
            step.extension({"ridge": ridge}, x * 0)


class AssessmentTests(unittest.TestCase):
    def setUp(self):
        raw, keys, groups, decode = scenario()
        self.keys, self.groups, self.decode = keys, groups, decode
        self.prompts = [prompt("I could print form", pair=key.numbers) for key in keys]
        self.table = {"scores": raw["dev_scores"], "action": raw["dev_action"]}
        self.output = {"seen_paths": raw["paths"], "seen_span": np.zeros((64, 16), np.float32)}
        self.output["seen_span"][:, 2] = 1

    def assess(self):
        return report.assess(
            "seen", self.table, self.output, self.prompts, self.keys, self.groups, self.decode,
        )

    def test_unchanged_judgment_and_flip_swap_checks(self):
        result = self.assess()
        self.assertEqual(result["primary"]["net_strict_saved"], 48)
        for kind in ("swap_predicted_number", "flip_act_predicted_number"):
            self.assertEqual(result["interventions"][kind]["both_bound_and_acted"], 48)
        self.assertEqual(result["span"]["saved"]["exact_span_slot_act"], 48)
        self.assertEqual(result["surface"]["pointer"]["neither"]["standalone_clarification"], 16)
        serialized = json.dumps(result, allow_nan=False)
        self.assertNotIn("print form", serialized)
        self.assertNotIn("Which step", serialized)

    def test_wrong_span_is_retained_even_if_literal_generation_fails(self):
        self.output["seen_span"][:16, 3] = 2
        base = self.decode
        self.decode = lambda ids: "Next, check." if ids == [65] else base(ids)
        result = self.assess()
        self.assertEqual(result["span"]["saved"]["rows"], 48)
        self.assertEqual(result["span"]["saved"]["too_late"], 12)
        self.assertEqual(result["span"]["saved"]["failed_with_wrong_span"], 1)
        self.assertEqual(result["span"]["saved"]["strict_with_wrong_span"], 11)
        self.assertEqual(result["surface"]["pointer"]["saved"]["unknown_no_number"], 1)
        self.assertEqual(result["primary"]["net_strict_saved"], 47)

    def test_standalone_criterion_does_not_rewrite_the_judge(self):
        original = self.assess()
        panel = {"seen": original, "extra": original}
        replay = {"rows": 64, "exact": 64}
        self.assertTrue(report.screen(panel, replay)["passed"])
        self.assertFalse(report.screen(panel, {"rows": 64, "exact": 63})["passed"])
        base = self.decode
        self.decode = lambda ids: "Nothing was saved, which step should I save?" if ids == [9] else base(ids)
        result = self.assess()
        self.assertEqual(result["surface"]["pointer"]["neither"]["strict"], 16)
        self.assertEqual(result["surface"]["pointer"]["neither"]["absence_preface"], 1)
        self.assertEqual(result["surface"]["pointer"]["neither"]["not_standalone"], 1)
        self.assertFalse(report.screen({"seen": original, "extra": result}, replay)["passed"])

    def test_no_key_join_before_frozen_prediction_replay(self):
        with patch.object(report, "committed", side_effect=ValueError("uncommitted")), patch.object(
            corpus, "dev_key", side_effect=AssertionError,
        ):
            with self.assertRaisesRegex(ValueError, "uncommitted"):
                report.grade()
