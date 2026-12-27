from unittest import TestCase

import numpy as np
import torch

from inkling_duplex.timed_bridge import TimedBridge, validate_mask
from inkling_duplex.utterance_bridge import SlotConfig
from scripts import v6_reply_data as data
from scripts import v6_reply_gpu as gpu


def samples():
    x = torch.zeros(2, 3, 6)
    x[0, 0] = torch.tensor([1, 2, 0.24, 0.24, 0.3, 0.6])
    x[1, 0] = torch.tensor([3, 4, 0.32, 0.32, 0.2, 0.7])
    x[1, 1] = torch.tensor([5, 6, 0.4, 0.08, 0.4, 0.8])
    return x


class TimedBridgeTest(TestCase):
    def setUp(self):
        self.x = samples()
        self.cfg = SlotConfig(6, 1, 7, 5, 77)
        self.bridge = TimedBridge.from_chunks(self.cfg, self.x, 0.02)

    def test_padding_excluded_from_stats_and_embedding_replacement(self):
        self.assertEqual(self.bridge.center[:2].tolist(), [3, 4])
        original = torch.randn(2, 4, 5)
        tokens = torch.tensor([[1, 77, 2, 3], [1, 77, 77, 2]])
        result = self.bridge.inject(tokens, original, self.x)
        torch.testing.assert_close(result[tokens != 77], original[tokens != 77])
        y = self.bridge(self.x)
        torch.testing.assert_close(result[tokens == 77], y[validate_mask(self.x)])
        torch.testing.assert_close(y[0, 0], self.bridge(self.x[:1, :1])[0, 0])
        torch.testing.assert_close(TimedBridge.restore(self.bridge.export())(self.x), y)
        result.sum().backward()
        self.assertGreater(self.bridge.first.weight.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            self.bridge.inject(tokens.flip(0), original, self.x)

    def test_constant_condition_preserves_only_number_of_slots(self):
        outputs = self.bridge(self.x, zero=True)
        valid = outputs[validate_mask(self.x)]
        torch.testing.assert_close(valid, valid[0].expand_as(valid))
        self.assertFalse(outputs[~validate_mask(self.x)].any())

    def test_rejects_nonfinite_corrupt_and_all_padding(self):
        for i, j, k, value in (
            (0, 0, 3, 0.0),
            (0, 2, 3, 0.2),
            (1, 0, 3, -0.5),
            (1, 2, 1, 1.0),
            (0, 0, 1, float("nan")),
            (1, 1, 2, 0.7),
        ):
            changed = self.x.clone()
            changed[i, j, k] = value
            with self.subTest(i=i, j=j, k=k, value=value), self.assertRaises(ValueError):
                self.bridge(changed)
        with self.assertRaises(ValueError):
            self.bridge(torch.zeros_like(self.x))

    def test_uniform_and_fixed_feature_controls(self):
        raw = np.arange(8 * 2, dtype=np.float32).reshape(8, 2)
        level = np.linspace(0.1, 0.2, 8, dtype=np.float32)
        audio = {"length": np.array([3, 5]), "energy": level, "quality": level + 1}
        x = data.pack(raw, audio)
        self.assertEqual(x.shape, (2, 2, 6))
        np.testing.assert_allclose(x[:, :, -3], [[0.24, 0], [0.32, 0.08]])
        np.testing.assert_allclose(x[0, 0, :2], raw[:3].mean(0))
        np.testing.assert_allclose(x[1, 0, -2], level[3:7].mean())
        fixed = data.equal_time(raw, audio["length"])
        self.assertEqual(fixed.shape, (2, 8, 6))
        self.assertTrue(validate_mask(torch.as_tensor(fixed)).all())
        np.testing.assert_allclose(fixed[0, :, :2].mean(0), raw[:3].mean(0), atol=1e-5)
        np.testing.assert_allclose(fixed[0, :, -4:], fixed[1, :, -4:])

    def test_tokenizer_has_no_access_to_label_or_recording(self):
        def render(system_prompt, history, user_text, num_audio_tokens):
            self.assertEqual(system_prompt, "Listen.")
            self.assertEqual(history, [])
            self.assertEqual(user_text, "Words")
            return [1, *([248076] * num_audio_tokens), 2]

        row = {
            "system_prompt": "Listen.",
            "history": [],
            "script_text": "Words",
            "delivery": "happy",
            "script_id": "s",
            "target_reply": "secret",
        }
        panel = {
            "clips": [row, row | {"delivery": "sad", "target_reply": "other"}],
            "choices": {"s": ["other", "secret"]},
            "pairs": [(0, 1)],
        }
        inputs = data.language(panel, [1, 2], render, lambda s: [len(s)], 9, held=True)
        self.assertEqual(set(inputs), {"audio", "fixed_audio", "text", "candidates"})
        self.assertEqual(inputs["audio"].shape, (2, 4))
        self.assertEqual((inputs["fixed_audio"] == 248076).sum(), 16)
        self.assertTrue(np.array_equal(inputs["text"][0], inputs["text"][1]))
        self.assertTrue(np.array_equal(inputs["candidates"][0], inputs["candidates"][1]))
        self.assertEqual(inputs["candidates"][0].tolist(), [[5, 9], [6, 9]])
        train = data.language(panel, [1, 2], render, lambda s: [len(s)], 9, held=False)
        self.assertEqual(train["target"].tolist(), [[6, 9], [5, 9]])
        self.assertEqual(train["pairs"].tolist(), [[0, 1]])


class ObjectiveTest(TestCase):
    def test_two_by_two_controls_exchange_replies_not_pad_counts(self):
        x = samples()
        sample = {
            "audio": torch.tensor([[1, 2], [3, 4]]),
            "target": torch.tensor([[11, 12], [21, 22]]),
            "small": x,
            "pairs": torch.tensor([[0, 1]]),
        }
        row = torch.tensor([0])
        p, r, s = gpu.examples(sample, row, "paired", torch.tensor([False]))
        self.assertEqual(r[:, 0].tolist(), [11, 21, 21, 11])
        self.assertEqual(p[:, 0].tolist(), [1, 1, 3, 3])
        torch.testing.assert_close(s, x[[0, 0, 1, 1]])
        p2, r2, s2 = gpu.examples(sample, row, "shuffled", torch.tensor([True]))
        torch.testing.assert_close(s, s2)
        torch.testing.assert_close(p, p2)
        self.assertEqual(r2[:, 0].tolist(), [21, 11, 11, 21])
        stats = gpu.features(sample, "timing")
        self.assertFalse(stats[:, :, :-4].any())
        torch.testing.assert_close(stats[:, :, -4:], x[:, :, -4:])
        self.assertTrue(sample["small"].equal(x))

    def test_objective_and_gradient_honor_pair_direction(self):
        scores = torch.tensor([-0.1, -2, -0.5, -0.1], requires_grad=True)
        loss = gpu.losses(scores, 4, 0.25)
        self.assertEqual(tuple(loss.shape), (2,))
        self.assertGreater(loss[1].item(), loss[0].item())
        loss.sum().backward()
        self.assertTrue((scores.grad[::2] < 0).all())
        self.assertTrue((scores.grad[1::2] > 0).all())
        with self.assertRaises(ValueError):
            gpu.losses(scores[:3], 4, 0.25)

    def test_randomization_is_per_pair_and_reproducible(self):
        a = gpu.exchange(405, 1)
        self.assertTrue(torch.equal(a, gpu.exchange(405, 1)))
        self.assertFalse(torch.equal(a, gpu.exchange(405, 2)))
        self.assertTrue(130 < a.sum().item() < 275)


def synthetic_inputs(root, plan):
    inputs = {}
    for part in ("train", "val", "test"):
        profile = {"clips": 2, "pairs": 1, "scripts": 1}
        plan["cohort"][part] = profile
        table = {}
        prompts = {
            "text": np.array([[1, 4, 3], [1, 4, 3]]),
            "audio": np.array([[1, 15, 4, 3, 0], [1, 15, 15, 4, 3]]),
            "fixed_audio": np.array([[1, 15, 4, 3], [1, 15, 4, 3]]),
        }
        replies = np.array([[22, 24, 2], [26, 2, 0]])
        if part == "test":
            prompts["candidates"] = np.stack([replies, replies])
        else:
            prompts["target"] = replies
            prompts["pairs"] = np.array([[0, 1]])
        arrays = {k: {k: samples().numpy()} for k in plan["widths"]}
        arrays["fixed"] = {"fixed": samples().numpy()[:, :1, :]}
        for key, states in (arrays | {"language": prompts}).items():
            path = root / f"{part}_{key}.npz"
            np.savez(path, **states)
            table[key] = {
                "file": path.name,
                "sha": gpu.qa.digest(path),
                "shape": {k: list(v.shape) for k, v in states.items()},
            }
        inputs[part] = {"data": table}
    return {"inputs": inputs, "stops": [2, 3]}


def test_small_frozen_qwen_replays_all_arms_and_held_controls(tmp_path):
    from copy import deepcopy

    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.set_num_threads(1)
    torch.manual_seed(205)
    model = (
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
    original = deepcopy(model.state_dict())
    plan = deepcopy(data.PLAN)
    plan["frozen"].update(
        embedding_dimension=32, projector_hidden=16, pad=0, audio_start_pad_end=[14, 15, 16]
    )
    plan["training"].update(
        epochs=2, lr=0.003, batch_pairs=1, micro_pairs=1, wiring={"pairs": 1, "steps": 5}
    )
    plan["widths"] = dict.fromkeys(plan["widths"], 2)
    plan["labels"] = ["n", "e"]
    plan["decoding"].update(max_new_tokens=3, batch=2)
    manifest = synthetic_inputs(tmp_path, plan)
    for study, arms in plan["studies"].items():
        out = tmp_path / study
        out.mkdir()
        results = gpu.experiment(model, plan, manifest, tmp_path, out, study)
        assert sorted(results["arms"]) == sorted(arms)
        assert results["wiring"]["initial"] > results["wiring"]["final"]
        for arm in arms + plan["controls"][study]:
            with np.load(out / (arm + ".npz")) as payload:
                assert payload["generated"].shape == (2, 3)
                assert payload["logp"].shape == (2, 2)
                assert np.isfinite(payload["logp"]).all()
                if arm == "text":
                    np.testing.assert_array_equal(payload["logp"][0], payload["logp"][1])
                    np.testing.assert_array_equal(payload["generated"][0], payload["generated"][1])
        for arm in arms:
            assert results["arms"][arm]["replay_error"] < 0.001
            assert np.load(out / (arm + "_dev.npy")).shape == (2, 4)
    for name, state in model.state_dict().items():
        assert torch.equal(state, original[name])


def test_damaged_candidates_and_leaked_outputs_are_rejected(tmp_path):
    from copy import deepcopy

    import pytest

    plan = deepcopy(data.PLAN)
    plan["frozen"].update(pad=0, audio_start_pad_end=[14, 15, 16])
    plan["widths"] = dict.fromkeys(plan["widths"], 2)
    plan["labels"] = ["n", "e"]
    manifest = synthetic_inputs(tmp_path, plan)
    split = gpu.loaded(tmp_path, "test", "mechanism", manifest, plan)
    with pytest.raises(ValueError):
        gpu.validate(split | {"target": split["candidates"][:, 0]}, "test", plan)
    split["candidates"][1] = split["candidates"][1].flip(0)
    with pytest.raises(ValueError):
        gpu.validate(split, "test", plan)
    (tmp_path / "test_language.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        gpu.loaded(tmp_path, "test", "mechanism", manifest, plan)
