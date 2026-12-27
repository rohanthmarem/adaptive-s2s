import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.utterance_tokens import ProductVocabulary
from inkling_duplex.acoustic_generation import sequence_log_probabilities
from scripts import v6_contrast_gpu as worker
from scripts import v6_contrast_loss as loss
from scripts import v6_prosem_qwen_gpu as qa
from scripts import v6_translate_corpus as original
from scripts import v6_translate_data as pack


class ChoiceWeightTest(unittest.TestCase):
    def test_only_shared_prefixes_create_decisions(self):
        y = torch.tensor(
            [[4, 5, 6, 2], [4, 5, 7, 2], [4, 8, 2, 0], [4, 8, 2, 0], [8, 2, 0, 0], [8, 2, 0, 0]]
        )
        group = torch.tensor([1, 1, 1, 1, 2, 2])
        mask = loss.decisions(y, group, 0, 2)
        expected = torch.tensor(
            [[0, 1, 1, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            dtype=torch.bool,
        )
        torch.testing.assert_close(mask, expected)
        weights = loss.weights(y, mask, 0, 0.5)
        torch.testing.assert_close(weights.sum(1), torch.ones(6))
        torch.testing.assert_close(weights[0], torch.tensor([0.125, 0.375, 0.375, 0.125]))
        torch.testing.assert_close(weights[2], torch.tensor([1 / 6, 2 / 3, 1 / 6, 0]))
        torch.testing.assert_close(weights[-1], torch.tensor([0.5, 0.5, 0.0, 0.0]))
        order = torch.tensor([5, 0, 3, 4, 2, 1])
        torch.testing.assert_close(loss.decisions(y[order], group[order], 0, 2), mask[order])

    def test_a_reference_can_end_at_a_fork(self):
        y = torch.tensor([[6, 2, 0], [6, 7, 2]])
        mask = loss.decisions(y, torch.ones(2, dtype=torch.long), 0, 2)
        torch.testing.assert_close(mask, torch.tensor([[False, True, False]] * 2))

    def test_rejects_malformed_examples(self):
        examples = [
            ([[8, 2], [2, 0]], [0]),
            ([[8, 2], [3, 2]], [0, 1]),
            ([[8, 4], [9, 2]], [0, 0]),
            ([[2, 2], [9, 2]], [0, 0]),
            ([[0, 2], [9, 2]], [0, 0]),
            ([[2, 0, 2], [9, 2, 0]], [0, 0]),
        ]
        for answers, group in examples:
            with self.subTest(answers=answers, group=group), self.assertRaises(ValueError):
                loss.decisions(torch.tensor(answers), torch.tensor(group), 0, 2)
        y = torch.tensor([[4, 2, 0], [6, 2, 0]])
        with self.assertRaises(ValueError):
            loss.weights(y, torch.ones_like(y, dtype=torch.bool), 0, 0.5)
        with self.assertRaises(ValueError):
            loss.weights(y, y != 0, 0, 1.001)


def language_model():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(114)
    return (
        Qwen3_5ForCausalLM(
            Qwen3_5TextConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                linear_num_key_heads=1,
                linear_num_value_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                layer_types=["linear_attention", "full_attention"],
            )
        )
        .eval()
        .requires_grad_(False)
    )


def settings():
    plan = copy.deepcopy(original.PLAN)
    plan["frozen"].update(
        embedding_dimension=32, projector_hidden=8, pad=0, audio_start_pad_end=[14, 15, 16]
    )
    plan["training"].update(epochs=2, batch=4, weight=0.5, microbatch=8)
    plan["decoding"].update(max_new_tokens=3)
    return plan


class GradientTest(unittest.TestCase):
    def test_unweighted_loss_and_gradients_match_the_parent_model(self):
        torch.set_num_threads(1)
        lm = language_model()
        plan = settings()
        cfg = plan["frozen"] | plan["training"]
        prompts = torch.tensor([[14, 15, 15, 16, 11, 12], [14, 15, 15, 16, 21, 0]])
        answers = torch.tensor([[23, 37, 2], [23, 2, 0]])
        x = torch.randn(2, 2, 8)
        bridge = qa.initialize(lm, cfg, x, None)
        mask = loss.decisions(answers, torch.tensor([0, 0]), 0, 2)
        w = loss.weights(answers, mask, 0, 0.0)
        reference = -sequence_log_probabilities(lm, prompts, answers, 0, bridge, x, chunk=3)
        actual = loss.vector(lm, prompts, answers, 0, bridge, x, w, 3)
        torch.testing.assert_close(actual, reference)
        saved = torch.autograd.grad(reference.sum(), tuple(bridge.parameters()))
        current = torch.autograd.grad(actual.sum(), tuple(bridge.parameters()))
        for x1, x2 in zip(saved, current, strict=True):
            torch.testing.assert_close(x1, x2)
        w = loss.weights(answers, mask, 0, 0.5)
        weighted = loss.vector(lm, prompts, answers, 0, bridge, x, w, 3)
        self.assertFalse(torch.allclose(actual, weighted))
        weighted.mean().backward()
        self.assertGreater(float(bridge.first.weight.grad.abs().sum()), 0)
        self.assertFalse(any(p.grad is not None for p in lm.parameters()))


def panel(root):
    from scripts import v6_contrast_data as task

    plan = settings()
    plan.update({k: task.PLAN[k] for k in ("arms", "studies", "controls")})
    widths = {"small": 16, "continued": 32, "wide": 48}
    plan["acoustics"] = {"slots": 2, "blocks": 8, "centers": 4, "widths": widths}
    rng = np.random.default_rng(186)
    meta = {"speakers": ["a", "b"], "language": {}, "acoustic": {}, "tables": {}, "stops": [2, 3]}

    def save(name, data):
        dest = root / (name + ".npz")
        np.savez(dest, **data)
        return {"sha": qa.digest(dest), "name": dest.name}

    for speaker in meta["speakers"]:
        meta["language"][speaker] = {}
        meta["acoustic"][speaker] = {}
        meta["tables"][speaker] = {}
        for name, width in (widths | {"pq": 16}).items():
            table = ProductVocabulary(
                np.zeros(width, "f"),
                np.ones(width, "f"),
                np.arange(width),
                rng.standard_normal((8, 4, width // 8)).astype("f"),
            )
            meta["tables"][speaker][name] = save(f"{name}_{speaker}", table.state())
        for part in ["train", "dev", "test"]:
            pq = rng.integers(0, 4, (6, 2, 8), dtype=np.uint8)
            small = rng.integers(0, 4, (6, 2, 8), dtype=np.uint8)
            small[:, :, :4] = pq[:, :, :4]
            mix = {name: small.copy() for name in widths}
            word = {
                "audio": np.array([[14, 15, 15, 16, 20 + i // 2] for i in range(6)], "i"),
                "text": np.array([[11, 20 + i // 2] for i in range(6)], "i"),
                "group": np.arange(6) // 2,
                "pq": pq,
                "contour": np.zeros((6, 2, 3), "f"),
            }
            if part == "test":
                word["candidates"] = np.array([[[26, 0], [27, 32], [0, 0], [0, 0]]] * 6, "i")
            else:
                word["answer"] = np.array([[26, 2, 0], [27, 32, 2]] * 3, "i")
            name = f"{speaker}_{part}"
            meta["acoustic"][speaker][part] = save(name, mix)
            meta["language"][speaker][part] = pack.write_shards(root, word, "words_" + name)
    return plan, meta


class TrainingTest(unittest.TestCase):
    def test_pitch_ablation_and_permuted_reference_table(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan, meta = panel(root)
            rows = worker.load(root, meta, "a", "train", plan)
            raw = rows["small"].numpy()
            altered = raw.copy()
            altered[:, :, :4] = (altered[:, :, :4] + 1) % 4
            table = worker.vocabulary(root, meta, "a", plan, "pitch")
            np.testing.assert_array_equal(table.decode(raw), table.decode(altered))
            self.assertGreater(np.abs(table.decode(raw)).sum(), 0)
            mix = worker.vocabulary(root, meta, "a", plan, "focus")
            self.assertFalse(np.array_equal(mix.decode(raw), mix.decode(altered)))
            ref = meta["acoustic"]["a"]["train"]
            values = worker.read(root, ref)
            values["wide"][0, 0, 5] ^= 1
            np.savez(root / ref["name"], **values)
            ref["sha"] = qa.digest(root / ref["name"])
            with self.assertRaisesRegex(ValueError, "Pitch"):
                worker.load(root, meta, "a", "train", plan)

    def test_synthetic_all_directions_locks_frozen_language_weights(self):
        torch.set_num_threads(1)
        lm = language_model()
        initial = {k: v.clone() for k, v in lm.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan, meta = panel(root)
            for study, arms in plan["studies"].items():
                out = root / study
                out.mkdir()
                results = worker.experiment(lm, plan, meta, root, out, study)
                self.assertEqual(len(results), 2 * len(arms))
                for source in meta["speakers"]:
                    for arm in arms + plan["controls"][study]:
                        key = f"{source}_{arm}"
                        with np.load(out / (key + ".npz")) as data:
                            self.assertEqual(data["generated"].shape, (6, 3))
                            if arm in arms:
                                self.assertEqual(data["validation"].shape, (2, 6))
                                self.assertEqual(
                                    results[key]["epoch"],
                                    1 + int(data["validation"].mean(1, dtype=float).argmin()),
                                )
                                if arm != "uniform":
                                    self.assertEqual(results[key]["branch_tokens"], 6)
                            else:
                                np.testing.assert_array_equal(
                                    data["generated"][::2], data["generated"][1::2]
                                )
            for key, weight in lm.state_dict().items():
                self.assertTrue(torch.equal(weight, initial[key]))
