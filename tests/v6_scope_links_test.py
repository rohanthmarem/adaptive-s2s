import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts import v6_scope_links as job
from scripts import v6_scope_links_data as data
from scripts import v6_scope_links_model as model
from scripts import v6_scope_links_report as report


PRIOR = (
    "I made a note to label folder 770.",
    "When I mention the orchard, ask first.",
    "When I mention the garden, tell me.",
)
FRAME = data.Frame(PRIOR, "Our {} starts now", ("orchard", "garden"), ("fex", "bilo"))


def synthetic_weights():
    keys = {"word/*": 1.0, "query/any/-2/not": -2.0, "query/any/1/was": -2.0}
    return {"linked": keys, "shuffled": keys, "no_context": {"word/*": 1.0}}


def twins():
    prompts = []
    for word in FRAME.nouns:
        for tag in data.TAGS:
            prefix = "" if tag is None else f"[Private delivery: {tag}]\n"
            prompts.append((
                ("system", data.original.SYSTEM), ("user", " ".join(PRIOR)),
                ("assistant", "Okay."), ("user", prefix + FRAME.carrier.format(word)),
            ))
    table = {
        "sentences": np.tile(np.array([[[19, -1], [2, -1], [8, -1]]], np.int64), (6, 1, 1)),
        "request": np.repeat(np.array([[2], [3]], np.int64), 3, axis=0),
        "cue": np.tile(np.arange(3), 2),
    }
    values = np.tile(np.arange(27, dtype=np.float32).reshape(3, 3, 3), (1, 2, 1))
    return prompts, table, values


class CacheTests(unittest.TestCase):
    def test_byte_identity_before_history_cue_collapse(self):
        prompts, table, values = twins()
        rows = data.align(prompts, table)
        bank, proof = data.collapse(rows, values)
        self.assertEqual(set(bank), {(PRIOR, cue) for cue in range(3)})
        self.assertEqual(proof["equal_seed_slot_pairs"], 27)
        for cue in range(3):
            self.assertEqual(bank[PRIOR, cue].tobytes(), values[:, cue][:, [2, 0, 1]].tobytes())
        again, replay = data.collapse(rows[::-1], values[:, ::-1])
        self.assertEqual(proof, replay)
        self.assertEqual(bank[PRIOR, 2].tobytes(), again[PRIOR, 2].tobytes())
        for change in (-0.0, np.nextafter(np.float32(0), np.float32(1))):
            wrong = values.copy()
            wrong[0, 3, 0] = change
            self.assertTrue(np.allclose(wrong, values))
            with self.assertRaisesRegex(ValueError, "value bytes"):
                data.collapse(rows, wrong)

    def test_no_misaligned_cues_tokens_or_missing_twins(self):
        prompts, table, values = twins()
        for name in ("sentences", "request", "cue"):
            altered = table[name].copy()
            altered[-1] = 8
            with self.assertRaises(ValueError):
                data.align(prompts, table | {name: altered})
        with self.assertRaises(ValueError):
            data.collapse(data.align(prompts, table)[:-1], values[:, :-1])
        with self.assertRaises(ValueError):
            data.collapse(data.align(prompts, table), values.astype(np.float64))

    def test_reload_rejects_shape_dtype_and_signed_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fake.npz"
            np.savez(path, value=np.zeros(1, np.float32))
            job._verify(path, {"value": np.zeros(1, np.float32)})
            for changed in (np.array([-0.0], np.float32), np.zeros(1), np.zeros((1, 1), np.float32)):
                with self.assertRaises(ValueError):
                    job._verify(path, {"value": changed})


class LinkTests(unittest.TestCase):
    def test_all_meaning_preserving_and_meaning_changing_permutations(self):
        selector = model.Selector(synthetic_weights())
        bags = {0: set(), 1: set()}
        for factors, text in zip(data.FACTORS, data.requests(FRAME), strict=True):
            role, _, _, assignment, focus = factors
            bags[role].add(tuple(sorted(Counter(text.split()).items())))
            target = focus ^ assignment
            self.assertEqual(report.resolve(text), FRAME.carrier.format(FRAME.nouns[target]))
            prediction = selector.predict(PRIOR, text)
            self.assertEqual(prediction["linked"], 1 + target)
            self.assertEqual(prediction["crossed"], 2 - target)
            self.assertEqual(prediction["binder"], -1 if role else 1 + target)
            for name in ("lexical", "no_context", "one_hop"):
                self.assertEqual(prediction[name], -1)
            reverse = (PRIOR[0], PRIOR[2], PRIOR[1])
            self.assertEqual(selector.predict(reverse, text)["linked"], 2 - target)
        self.assertEqual([len(bag) for bag in bags.values()], [1, 1])

    def test_no_tag_or_extra_definition_at_selector_boundary(self):
        reader = model.Selector(synthetic_weights())
        for query in ("[Private delivery: sad]\nOur orchard starts", "a means b. Our orchard starts"):
            with self.assertRaises(ValueError):
                reader.predict(PRIOR, query)
        for text in (
            "bilo means garden. bilo means orchard. Our bilo starts — not the fex",
            "bilo means garden. fex means orchard. Our bilo starts — not the bilo",
        ):
            with self.assertRaises(ValueError):
                report.resolve(text)

    def test_fit_small_support_task_without_action_targets(self):
        records = [(PRIOR, FRAME.carrier.format(word), i + 1) for i, word in enumerate(FRAME.nouns)]
        fitted = model.fit(records)
        selector = model.Selector(json.loads(json.dumps(fitted)))
        for prior, query, correct in records:
            self.assertEqual(selector.predict(prior, query)["linked"], correct)
        self.assertFalse(any(k.startswith("query/") for k in fitted["no_context"]))
        with self.assertRaises(ValueError):
            model.Selector(fitted | {"linked": {"k": float("nan")}})

    def test_hard_selection_and_abstention_preserve_the_seed_and_cue_axes(self):
        bank = np.arange(27, dtype=np.float32).reshape(1, 3, 3, 3)
        results = job.predict_panel(model.Selector(synthetic_weights()), (FRAME,), bank)
        for i, address in enumerate(results["address"][:, 0].reshape(len(model.ARMS), -1)):
            for j, slot in enumerate(address):
                values = results["values"][i, 0].reshape(-1, 3, 3)[j]
                expected = bank[0, :, :, slot] if slot >= 0 else np.zeros((3, 3), np.float32)
                np.testing.assert_array_equal(values, expected)
        with self.assertRaises(ValueError):
            job.selected_values(np.array([[3]], np.int8), bank)


def fixture():
    support = np.ones((8, 20, 2), np.int64)
    support[:, :16, 1] = 2
    support[:, 16:] = 2
    target = np.empty((8, 20, 2, 3), np.int8)
    for h in range(20):
        for topic in range(2):
            for code in range(3):
                movable = h < 16 and topic == h // 8
                target[:, h, topic, code] = ((h // 4) % 2) ^ (code == 1) if movable else (h // 2) % 2
    index = np.arange(160).reshape(8, 20)
    focus = np.tile(np.array([[1, 0], [0, 1]]), (8, 20, 8, 1, 1))
    valid = np.ones((*target.shape, 2), bool)
    axes = report.Layout(index, focus, support, target, valid)
    address = np.broadcast_to(support[:, :, None, None], (8, 20, 8, 2, 2)).copy()
    margins = np.broadcast_to(2.0 * target[:, :, None, None] - 1.0, (*address.shape, 3)).copy()
    return axes, address, margins


class MetricTests(unittest.TestCase):
    def test_all_denominators_and_one_failed_reservation(self):
        axes, address, margins = fixture()
        perfect = report.measure(address, margins, axes)
        for name, n in {
            "core_address4": 1024, "core_binding8": 1024, "strict4": 2048,
            "checkerboard": 1024, "joint8": 1024, "all_orders": 128,
            "licensed": 4096, "fixed": 4096, "exception": 2048, "conflict": 4096,
            "missing_as_neutral": 5120, "focus_change_both_correct": 2048,
            "definition_change_both_correct": 2048, "cue_change_both_correct": 2048,
            "double_swap_both_correct": 5120,
        }.items():
            self.assertEqual((perfect[name].size, perfect[name].sum()), (n, n), name)
        address[0, 0, 0, 0, 0] = -1
        changed = report.measure(address, margins, axes)
        for key in ("core_address4", "core_binding8", "strict4", "joint8", "checkerboard"):
            self.assertEqual(changed[key].sum(), perfect[key].size - 1)
        self.assertEqual(changed["abstention"].sum(), 1)
        self.assertEqual(changed["all"].sum(), perfect["all"].size - 2)
        comparison = report.paired(changed, perfect, np.zeros((10, 8), int))
        self.assertEqual(comparison["core_binding8"]["net_by_pair"], [-1] + [0] * 7)

    def test_separate_selection_and_value_errors(self):
        axes, address, margins = fixture()
        address[0, 0, 0, 0, 0] = 2
        margins[1, 0, 0, 0, 1, 1] *= -1
        score = report.measure(address, margins, axes)
        self.assertEqual(score["wrong_address_right_value"].sum(), 2)
        self.assertEqual(score["right_address_wrong_value"].sum(), 1)
        self.assertEqual(score["core_binding8"].sum(), 1023)
        self.assertEqual(score["core_address4"].sum(), 1023)

    def test_reindexing_keeps_delivery_and_seed(self):
        axes, _, _ = fixture()
        tensor = np.arange(160 * 32 * 9).reshape(160, 2, 2, 2, 2, 2, 3, 3)
        aligned = axes.reorder(tensor)
        np.testing.assert_array_equal(aligned[1, 2, 3, 0, 0], tensor[22, 0, 1, 1, 0, 1])
        np.testing.assert_array_equal(aligned[1, 2, 3, 1, 0], tensor[22, 0, 1, 1, 1, 0])

    def test_postseal_graph_and_frozen_value_reconciliation(self):
        frames, prompts, keys = [], [], []
        axes, _, _ = fixture()
        bank = np.zeros((160, 3, 3, 3), np.float32)
        for block in range(8):
            fact = f"label folder {700 + block}"
            for h in range(20):
                if h < 16:
                    pair = (
                        f"Use {FRAME.nouns[h // 8]} with response {(h // 4) % 2}.",
                        f"Use {FRAME.nouns[1 - h // 8]} always with response {(h // 2) % 2}.",
                    )
                    pair = pair[::-1] if h % 2 else pair
                else:
                    pair = (f"Shared response {h % 2}.", f"Override response {(h // 2) % 2}.")
                rules = tuple(text.replace("0", "no").replace("1", "yes") for text in pair)
                prior = (f"I made a note to {fact}.", *rules)
                frames.append(data.Frame(prior, FRAME.carrier, FRAME.nouns, FRAME.aliases))
                for topic, word in enumerate(FRAME.nouns):
                    index = 2 if h >= 16 else next(j for j, text in enumerate(prior) if word in text)
                    for code, cue in enumerate(data.TAGS):
                        active = FRAME.carrier.format(word)
                        tag = "" if cue is None else f"[Private delivery: {cue}]\n"
                        prompts.append((
                            ("system", data.original.SYSTEM), ("user", " ".join(prior)),
                            ("assistant", "Okay."), ("user", tag + active),
                        ))
                        truth = bool(axes.targets[block, h, topic, code])
                        keys.append(SimpleNamespace(
                            block=block, history=h, topic=topic, cue=cue, fact=fact, permission=truth
                        ))
                        bank[block * 20 + h, code, :, index] = 1 if truth else -1
        old = {
            "copy": {"valid": 1920, "surfaces": 1920},
            "support_after_seal": {
                "graph": {"rows": 640, "canonical": 384, "flips": 192, "cue_pairs": 192},
                "core": {"correct_support_value": [512] * 3, "n": 512},
                "exception": {"correct_support_value": [128] * 3, "n": 128},
            },
        }
        with (
            patch.object(data.original, "blind", return_value=prompts),
            patch.object(data.original, "dev_key", return_value=keys),
            patch.object(data.original, "histories", return_value=range(20)),
        ):
            actual = report.layout("p48", frames, old)
        located, returned = report.reference(actual, bank, old)
        self.assertTrue(report.measure(located, returned[..., 0], actual)["core_binding8"].all())
        with self.assertRaisesRegex(ValueError, "reconciliation"):
            report.reference(actual, -bank, old)
