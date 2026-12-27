from copy import deepcopy
from itertools import product
from unittest import TestCase

import numpy as np

from scripts import v6_local_reply as reply
from scripts import v6_voice_wiring as voice


def fixture():
    return [
        {
            "speaker": speaker,
            "pair_id": speaker + script,
            "script_id": script,
            "history": [{"role": "assistant", "text": "Previous"}],
            "script_text": "Shared " + script,
            "system_prompt": reply.SYSTEM,
            "delivery": label,
            "allowed_action": voice.ACTIONS[label],
            "audio_path": f"{speaker}/{script}/{label}.wav",
            "recording_setup": "same",
            "target_reply": script + " " + label,
            "split": "train",
            "needs_audio": True,
        }
        for speaker, script, label in product(("one", "two"), ("a", "b"), voice.ACTIONS)
    ]


class LocalReply(TestCase):
    def test_choice_identity_and_orientation_are_independent_of_input_order(self):
        rows = fixture()[::-1]
        panel = reply.panel(rows)
        self.assertEqual(len(panel["pairs"]), 4)
        for first, second in panel["pairs"]:
            self.assertEqual(rows[first]["delivery"], "tentative")
            self.assertEqual(rows[second]["delivery"], "firm")
            self.assertEqual(rows[first]["history"], rows[second]["history"])
        for row in rows:
            self.assertEqual(
                panel["choices"][row["script_id"]],
                sorted([row["script_id"] + " tentative", row["script_id"] + " firm"]),
            )

    def test_fails_on_inconsistent_control_or_reference(self):
        rows = fixture()
        for field, value in (
            ("recording_setup", "different"),
            ("system_prompt", "other"),
            ("history", []),
            ("needs_audio", False),
            ("target_reply", "other"),
            ("target_reply", rows[1]["target_reply"]),
            ("script_text", "changed"),
        ):
            variant = deepcopy(rows)
            variant[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                reply.panel(variant)

    def test_prior_and_direction_differ_from_getting_both_right(self):
        panel = reply.panel(fixture())
        text = np.tile(np.array([1.0, 0.0]), (8, 1))
        scores = np.array(
            [
                [0.0, 2.0],
                [2.0, 0.0],
                [0.0, 2.0],
                [0.0, 3.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [2.0, 0.0],
                [0.0, 1.0],
            ]
        )
        counts = np.array([3, 3, 3, 4, 3, 4, 4, 4])
        result = reply.summarize(panel, scores, text, counts)
        self.assertEqual(result["both"], 1)
        self.assertEqual(result["individual"], 4)
        self.assertEqual(result["both_wrong"], 1)
        self.assertEqual(result["assignment"], 1)
        self.assertEqual(result["assignment_ties"], 1)
        self.assertEqual(result["equal_count"]["pairs"], 2)
        self.assertEqual(result["equal_count"]["both"], 1)
        self.assertEqual(result["by_script"][0]["pairs"], 2)
        self.assertEqual(len(result["by_slot"]), 2)
        self.assertNotIn("Previous", str(result))
        scores[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            reply.summarize(panel, scores, text, counts)


def test_complete_reference_likelihood_reuses_only_identical_prompts_and_choices():
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from inkling_duplex.acoustic_generation import sequence_log_probabilities
    from inkling_duplex.timed_bridge import TimedBridge
    from inkling_duplex.utterance_bridge import SlotConfig

    torch.set_num_threads(1)
    torch.manual_seed(26)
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
                pad_token_id=0,
                eos_token_id=2,
                bos_token_id=1,
            )
        )
        .eval()
        .requires_grad_(False)
    )
    chunks = torch.tensor(
        [
            [[a, b, 0.32, 0.32, 0.31, 0.91]]
            for a, b in [(1.0, 2.0), (2.0, 4.0), (5.0, 6.0), (7.0, 9.0)]
        ]
    )
    bridge = TimedBridge.from_chunks(SlotConfig(6, 1, 5, 32, 54), chunks, 0.02).eval()
    fields = {
        "text": torch.tensor([[1, 3, 4]] * 4),
        "audio": torch.tensor([[1, 54, 3, 4]] * 4),
        "candidates": torch.tensor(
            [[[8, 2], [9, 2]], [[8, 2], [9, 2]], [[8, 2], [10, 2]], [[8, 2], [10, 2]]]
        ),
        "small": chunks,
    }
    with torch.inference_mode():
        for arm in ("text", "constant", "paired"):
            text = arm == "text"
            choice = None if text else bridge
            actual = reply.evaluate(model, choice, fields, arm)
            control = (
                sequence_log_probabilities(
                    model,
                    fields["text" if text else "audio"].repeat_interleave(2, dim=0),
                    fields["candidates"].flatten(0, 1),
                    0,
                    choice,
                    None if text else chunks.repeat_interleave(2, dim=0),
                    arm == "constant",
                )
                .reshape(-1, 2)
                .numpy()
            )
            np.testing.assert_allclose(actual, control, rtol=5e-6, atol=1e-6)
            assert np.all(actual[[0, 2], 1] != actual[[2, 0], 1])
            if arm != "paired":
                np.testing.assert_array_equal(actual[0], actual[1])
            else:
                assert not np.array_equal(actual[0], actual[1])


def test_reject_changed_replay_inputs(tmp_path):
    import json

    from pytest import raises

    path = tmp_path / "partial.json"
    path.write_text(json.dumps({"identity": {"run": 2}, "scores": [[0.0, 1.0]] * 32}))
    assert reply.checked(path, {"run": 2}).shape == (32, 2)
    with raises(ValueError):
        reply.checked(path, {"run": 1})
    path.write_text(json.dumps({"identity": {"run": 2}, "scores": [[0.0, 1.0]] * 31}))
    with raises(ValueError):
        reply.checked(path, {"run": 2})
