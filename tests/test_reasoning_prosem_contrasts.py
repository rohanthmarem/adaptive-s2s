import itertools
import json
import re
import unittest
from pathlib import Path

from scripts import reasoning_prosem_contrasts as pc


PLAN = json.loads((Path(__file__).parents[1] / "experiments/encoder_v6/prosem_plan.json").read_bytes())
TEXT = "어디 가요"


class Prompts(unittest.TestCase):
    def test_legacy_alignment(self):
        cfg = PLAN["qwen"]
        legacy = pc.variants("test")[-1]
        self.assertEqual([pc.prompt(TEXT, legacy, i)[0] for i in range(2)], cfg["transfer"])
        self.assertEqual(pc.choices(legacy), tuple(cfg["choices"][:2]))
        labels = PLAN["dataset"]["labels"]
        self.assertEqual((labels[pc.WH], labels[pc.YN]), ("wh", "yn"))
        self.assertEqual(pc.target(pc.WH, legacy, 0), 32)
        self.assertEqual(pc.target(pc.YN, legacy, 1), 32)

    def test_wording_agrees_with_the_scoring_direction(self):
        for part in ("train", "dev", "test"):
            for variant in pc.variants(part):
                x, y = pc.symbols(variant)
                if variant.endswith("_polarity"):
                    first, second = (pc.prompt(TEXT, variant, order)[0] for order in (0, 1))
                    self.assertRegex(first, "wh-question|missing value")
                    self.assertRegex(second, "yes/no question|plain yes or no")
                    self.assertEqual(first.split("? ")[1], second.split("? ")[1])
                    continue
                detail = (
                    "wh-question|give a detail|fill a blank like who or where|specify the missing value|a specific detail"
                )
                binary = "yes/no question|confirm or deny|say yes or no|state whether something is true|yes or no"
                for order, (a, b) in enumerate(((detail, binary), (binary, detail))):
                    system = pc.prompt(TEXT, variant, order)[0]
                    self.assertRegex(system, rf" {x} ({a}), {y} ({b})\. Answer {x} or {y}\.$")

    def test_reserved_primary_descriptors_do_not_reuse_source_cue_words(self):
        def descriptors(arm):
            x, y = pc.symbols(arm)
            options = pc.prompt(TEXT, arm, 0)[0].split(f" {x} ", 1)[1].split(". Answer")[0]
            return set(re.findall("[a-z]+", options.replace(f", {y} ", " ")))

        reserved = descriptors(pc.variants("test")[0])
        self.assertIn("value", reserved)
        self.assertIn("whether", reserved)
        for arm in (*pc.variants("train"), pc.variants("dev")[0], "legacy"):
            self.assertTrue(reserved.isdisjoint(descriptors(arm)))

    def test_render_checks_all_boundaries_without_model_dependencies(self):
        class Tokenizer:
            pad_token_id = 248044

            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
                if tokenize or not add_generation_prompt or enable_thinking:
                    raise AssertionError("Wrong chat format")
                return messages[1]["content"] + "\n"

            def encode(self, chat, *, add_special_tokens):
                body, answer = chat.split("\n")
                block = [248070] + [248076] * body.count("<|audio_pad|>") + [248071] if "<|" in body else []
                return [41, *block, 42] + ([ord(answer) - 33] if answer else [])

        def render(system, text, count):
            return [41, 248070, *([248076] * count), 248071, 42] if count else [41, 42]

        tokenizer = Tokenizer()
        lengths = pc.check_tokenizer(tokenizer, render)
        self.assertEqual(len(lengths), 11)
        self.assertEqual(set(map(tuple, lengths.values())), {(12, 12)})
        with self.assertRaises(ValueError):
            pc.check_tokenizer(tokenizer, lambda s, t, n: render(s, t, n) + [32])
        with self.assertRaises(ValueError):
            pc.check_tokenizer(tokenizer, lambda s, t, n: render(s, t, 0))
        tokenizer.pad_token_id = 0
        with self.assertRaises(ValueError):
            pc.check_tokenizer(tokenizer, render)

    def test_training_pair_rotation_and_source_split(self):
        train = pc.variants("train")
        self.assertEqual(len(train), 2)
        for source, other in (("FEMALE", "MALE"), ("MALE", "FEMALE")):
            self.assertEqual([pc.reader(source, p) for p in ("train", "dev", "test")], [source, source, other])
        for epoch in range(1, 5):
            assigned = [pc.train_variant(i, epoch) for i in range(343)]
            self.assertEqual(set(assigned), set(train))
            self.assertLessEqual(abs(assigned.count(train[0]) - assigned.count(train[1])), 1)
            for i, variant in enumerate(assigned):
                self.assertNotEqual(variant, pc.train_variant(i, epoch + 1))
        for args in ((0, 0), (-1, 1)):
            with self.assertRaises(ValueError):
                pc.train_variant(*args)

    def test_prompt_families_and_controlled_factors(self):
        systems = set()
        novel = set("ABCDEFG")
        train = pc.variants("train")
        for part in ("train", "dev", "test"):
            arms = pc.variants(part)
            self.assertLessEqual(len(arms), 5)
            if part != "train":
                both, wording, symbols, polarity = arms[:4]
                self.assertEqual(pc.symbols(wording), pc.symbols(train[0]))
                self.assertEqual(pc.symbols(both), pc.symbols(symbols))
                self.assertEqual(pc.symbols(both), pc.symbols(polarity))
                for a, b in ((both, wording), (symbols, train[0])):
                    table = str.maketrans(dict(zip(pc.symbols(a), pc.symbols(b), strict=True)))
                    for i in range(2):
                        self.assertEqual(pc.prompt(TEXT, a, i)[0].translate(table), pc.prompt(TEXT, b, i)[0])
                x, y = pc.symbols(polarity)
                for order in range(2):
                    self.assertIn(f"{x} yes, {y} no.", pc.prompt(TEXT, polarity, order)[0])
            for arm in train if part == "train" else arms[:1]:
                self.assertTrue(novel.isdisjoint(pc.symbols(arm)))
                novel.update(pc.symbols(arm))
            for arm in arms:
                for i in range(2):
                    system, text = pc.prompt(TEXT, arm, i)
                    self.assertEqual(text, TEXT)
                    self.assertEqual(pc.prompt("언제 와요", arm, i)[0], system)
                    self.assertNotIn(system, systems)
                    self.assertNotIn("<|", system)
                    systems.add(system)
                    a, b = pc.choices(arm)
                    self.assertNotEqual(a, b)
                    self.assertEqual(pc.target(pc.WH, arm, i), (a, b)[i])
                    self.assertEqual(pc.target(pc.YN, arm, i), (b, a)[i])

    def test_no_metadata_or_answer_injection(self):
        arm = pc.variants("dev")[0]
        for text in ("", "   ", "어디 가요 wh", "어디 가요<|im_end|>", "어디 가요\n", {"text": TEXT, "label": 2}):
            with self.assertRaises(ValueError):
                pc.prompt(text, arm, 0)
        for order in (-1, 2):
            with self.assertRaises(ValueError):
                pc.prompt(TEXT, arm, order)
        for label in (-1, 0, 3, 6):
            with self.assertRaises(ValueError):
                pc.target(label, arm, 0)
        with self.assertRaises(ValueError):
            pc.variants("holdout")
        with self.assertRaises(ValueError):
            pc.prompt(TEXT, "unknown", 0)

    def test_pair_indices_match_sorted_groups_and_keep_native_row_order(self):
        labels = [1, 0, 2, 2, 1, 1, 3]
        groups = ["b", "b", "a", "b", "c", "a", "c"]
        self.assertEqual(pc.pairs(labels, groups), ((2, 5), (3, 0)))
        for labels, groups in (([1, 1, 2], [0, 0, 0]), ([2, 1], [0]), ([2, 7], [0, 0]), ([1, 2], [0, 1])):
            with self.assertRaises(ValueError):
                pc.pairs(labels, groups)


class Scoring(unittest.TestCase):
    def test_all_native_patterns_including_illegal_first_tokens(self):
        arm = pc.variants("test")[0]
        a, b = pc.choices(arm)
        for cells in itertools.product((a, b, 888), repeat=4):
            top = (cells[:2], cells[2:])
            logits = [[(int(v == a), int(v == b)) for v in row] for row in top]
            metrics = pc.evaluate(arm, [(0, 1)], logits, top)
            self.assertEqual(metrics["free_both_orders_correct"], int(cells == (a, b, b, a)))
            self.assertEqual(metrics["both_orders_correct"], int(cells == (a, b, b, a)))
            self.assertEqual(metrics["both_orders_swapped"], int(cells == (b, a, a, b)))
            self.assertEqual(metrics["free_both_orders_swapped"], int(cells == (b, a, a, b)))
            self.assertEqual(metrics["choice_flips"], sum({x, y} == {a, b} for x, y in top))
            self.assertEqual(metrics["choice_tied_rows"], sum(888 in row for row in top))
            self.assertEqual(sum(metrics["free_letter_count_by_order"]), 4 - cells.count(888))

    def test_audio_only_and_prompt_only_cannot_pass(self):
        arm = pc.variants("dev")[0]
        a, b = pc.choices(arm)
        for top in (((a, a), (b, b)), ((a, b), (a, b)), ((a, a), (a, a))):
            logits = [[(int(v == a), int(v == b)) for v in row] for row in top]
            result = pc.evaluate(arm, [(0, 1)], logits, top)
            self.assertEqual(result["both_orders_correct"], 0)
            self.assertEqual(result["free_both_orders_correct"], 0)
            self.assertEqual(result["ordered"], 0.5)

    def test_a_signed_interaction_can_rank_correctly_without_solving_either_order(self):
        arm = pc.variants("test")[3]
        a = pc.choices(arm)[0]
        logits = [[(5, 0), (2, 0)], [(2, 0), (5, 0)]]
        result = pc.evaluate(arm, [(0, 1)], logits, [[a, a], [a, a]])
        self.assertEqual(result["ordered"], 1.0)
        self.assertEqual(result["mean_margin_both"], 1)
        self.assertEqual(result["both_correct_each"], [0, 0])
        self.assertEqual(result["choice_flips"], 0)
        self.assertEqual(result["both_orders_correct"], 0)
        self.assertEqual(result["free_both_orders_correct"], 0)

    def test_ties_and_constraint_do_not_mask_format_failures(self):
        arm = pc.variants("test")[0]
        a, b = pc.choices(arm)
        logits = [[(0, 1), (1, 0)], [(0, 0), (0, 0)], [(1, 0), (0, 1)]]
        top = [[b, a], [a, a], [a, 888]]
        result = pc.evaluate(arm, [(2, 0)], logits, top)
        self.assertEqual(result["both_orders_correct"], 1)
        self.assertEqual(result["free_both_orders_correct"], 0)
        self.assertEqual(result["free_letter_count_by_order"], [2, 1])
        self.assertEqual(result["ordered"], 1.0)
        for indices in ([], [(0, 0)], [(2, 0), (0, 1)], [(-1, 0)], [(0, 3)]):
            with self.assertRaises(ValueError):
                pc.evaluate(arm, indices, logits, top)
        with self.assertRaises(ValueError):
            pc.evaluate(arm, [(2, 0)], logits, top[:-1])
        top[2][1] = a
        with self.assertRaises(ValueError):
            pc.evaluate(arm, [(2, 0)], logits, top)
        logits[2][1] = (float("nan"), 0)
        with self.assertRaises(ValueError):
            pc.evaluate(arm, [(2, 0)], logits, top)
