import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from adaptive_s2s.utterance_tokens import ProductVocabulary
from inkling_duplex.utterance_bridge import SlotConfig, UtteranceBridge
from scripts import v6_prosem_metrics as metrics
from scripts import v6_prosem_qwen_gpu as study


class Core(nn.Module):
    def forward(self, inputs_embeds, use_cache):
        assert not use_cache
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lookup = nn.Embedding(50, 9)
        self.model = Core()
        self.next_word = nn.Linear(9, 50, bias=False)

    def get_input_embeddings(self):
        return self.lookup

    def get_output_embeddings(self):
        return self.next_word


class AcousticChoices(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(200)
        self.cfg = {
            "choices": [2, 4, 6, 8, 10, 12, 14], "pad": 0,
            "audio_start_pad_end": [17, 18, 19], "batch": 5,
            "lr": .0005, "weight_decay": .01,
        }
        self.lm = Tiny().eval().requires_grad_(False)
        self.values = torch.randn(14, 2, 4)
        self.bridge = UtteranceBridge.create(
            SlotConfig(4, 2, 11, 9, 18), self.values, None, .5
        )
        self.ids = torch.tensor([[17, 18, 18, 19, 20, 0], [17, 18, 18, 19, 20, 21]] * 7)
        self.y = torch.arange(7).repeat_interleave(2)

    def test_update_split_preserves_objective_for_uneven_and_class_weighted_batches(self):
        from copy import deepcopy
        from unittest.mock import patch

        from scripts import v6_translate_gpu as translation

        cfg=self.cfg | {"batch": 11, "clip_grad": 1.0, "seed": 17,"vocab_chunk": 5}
        labels=self.y.clone()
        labels[2:5:2]=0
        answer=torch.tensor([[2,8,4],[11,8,0]]*7)
        data={"audio":self.ids, "answer":answer,"small":self.values}

        def train(count, translate):
            bridge=deepcopy(self.bridge)
            opt=torch.optim.SGD(bridge.parameters(),lr=.01,momentum=.2)
            torch.manual_seed(4135)
            with patch.object(study,"MICROBATCH",count):
                if translate:
                    loss=translation.train_epoch(self.lm,bridge,data,cfg,"small",opt,1)
                else:
                    loss=study.update(self.lm,bridge,self.ids,self.values,labels,cfg,opt)
            return loss, [opt.state[p]["momentum_buffer"] for p in bridge.parameters() if p.grad is not None]

        for translation_mode in (True,False):
            full,reference=train(16,translation_mode)
            split,actual=train(4,translation_mode)
            self.assertAlmostEqual(full,split,places=5)
            self.assertTrue(len(actual)>0)
            for a,b in zip(reference,actual,strict=True):
                torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-6)

    def test_choice_loss_equals_full_unpadded_forward(self):
        scores, _ = study.decide(
            self.lm, self.ids, self.cfg, self.bridge, self.values, False, False
        )
        expected = []
        for j, row in enumerate(self.ids):
            inputs = row[row != 0][None, :]
            h = self.bridge.inject(inputs, self.lm.lookup(inputs), self.values[j:j+1])
            expected.append(self.lm.next_word(h.sum(1))[0][self.cfg["choices"]])
        torch.testing.assert_close(scores, torch.stack(expected))
        scores.sum().backward()
        self.assertGreater(float(self.bridge.first.weight.grad.abs().max()), 0)
        self.assertTrue(all(x.grad is None for x in self.lm.parameters()))

    def test_text_and_zero_reuse_identical_prompts(self):
        for name in ("text", "zero"):
            audio = name == "zero"
            inputs = self.ids if audio else self.ids[:, 4:]
            logits, greedy = study.infer(
                self.lm, inputs, self.cfg, self.bridge if audio else None,
                self.values if audio else None, zero=audio
            )
            self.assertEqual(greedy.shape, (14,))
            for col in (0, 1):
                np.testing.assert_array_equal(logits[col::2], np.repeat(logits[col:col+1], 7, axis=0))
            self.assertFalse(np.array_equal(logits[0], logits[1]))

    def test_only_bridge_changes_and_reloaded_policy_matches(self):
        optimizer = torch.optim.AdamW(self.bridge.parameters())
        initial = self.bridge.export()
        loss = study.update(self.lm, self.bridge, self.ids, self.values, self.y, self.cfg, optimizer)
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(initial["weights"]["first.weight"], self.bridge.first.weight))
        self.assertTrue(all(x.grad is None for x in self.lm.parameters()))
        a, b = study.infer(self.lm, self.ids, self.cfg, self.bridge, self.values)
        c, d = study.infer(self.lm, self.ids, self.cfg, UtteranceBridge.restore(self.bridge.export()), self.values)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)

    def test_dev_selection_matches_the_independent_pair_scorer(self):
        y = np.array([0, 6, 4, 2, 3, 5, 1])
        groups = np.array([0, 0, 0, 1, 1, 2, 2])
        panel = metrics.Panel(y, groups, groups.copy(), np.full(len(y), 24))
        for values in [np.zeros((7, 7), "f"), np.eye(7, dtype="f")[y], torch.randn(7, 7).numpy()]:
            result = study.validation(y, groups, values)
            self.assertAlmostEqual(result[0], metrics.macro_f1(y, values.argmax(1)))
            self.assertAlmostEqual(result[1], panel.order(values).mean())
        self.assertEqual(study.select([[.5, .9], [.6, .3], [.6, .7], [.6, .7]]), 3)

    def test_complete_both_speakers_with_disjoint_test_inputs(self):
        cfg = self.cfg | {
            "arms": ["small", "pq", "contour"], "epochs": 2,
            "embedding_dimension": 9, "projector_hidden": 11, "seed": 8,
        }
        plan = {"qwen": cfg, "dataset": {"speakers": ["aa", "bb"]}}
        frozen = {k: v.clone() for k, v in self.lm.state_dict().items()}
        manifest = {"inputs": {}, "vocabularies": {}}
        groups = np.arange(14) // 2
        labels = np.arange(14) % 7
        audio = np.array([[17, 18, 18, 19, 20 + g, 0] for g in groups], dtype="i")
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "output"
            out.mkdir()
            for speaker in plan["dataset"]["speakers"]:
                manifest["inputs"][speaker] = {}
                for part in ("train", "dev", "test"):
                    values = rng.standard_normal((14, 2, 4)).astype("f")
                    if part == "train":
                        vocab = ProductVocabulary.fit(values, blocks=2, centers=4, iterations=3, seed=7)
                        codebook = root / f"{speaker}.npz"
                        np.savez(codebook, **vocab.state())
                        manifest["vocabularies"][speaker] = study.digest(codebook)
                    data = {
                        "text": audio[:, 4:], "audio": audio,
                        "first": audio.copy(), "second": audio.copy(),
                        "small": values, "contour": values[:, :, :2],
                        "pq": vocab.encode(values),
                    }
                    data["first"][:, -1] = 30
                    data["second"][:, -1] = 31
                    if part != "test":
                        data["labels"] = labels
                    if part == "dev":
                        data["groups"] = groups
                    path = root / f"{speaker}_{part}.npz"
                    np.savez(path, **data)
                    manifest["inputs"][speaker][part] = {
                        "name": path.name, "sha": study.digest(path),
                        "shapes": {k: list(v.shape) for k, v in data.items()},
                    }
            result = study.experiment(self.lm, plan, manifest, root, out)
            self.assertEqual(len(result), 6)
            for key, item in result.items():
                self.assertNotEqual(item["source"], item["target"])
                self.assertIn(item["epoch"], (1, 2))
                self.assertEqual(item["replay_error"], 0)
                dev = np.load(out / (key + ".npy"))
                self.assertEqual(dev.shape, (2, 14, 7))
                self.assertEqual(item["epoch"], study.select([
                    study.validation(labels, groups, x) for x in dev
                ]))
                model = UtteranceBridge.restore(torch.load(out / (key + ".pt"), weights_only=True))
                held = study.load_split(root, manifest["inputs"][item["target"]]["test"], "test")
                replay, native = study.infer(
                    self.lm, held["audio"], cfg, model, held[item["arm"]]
                )
                with np.load(out / (key + ".npz")) as outputs:
                    np.testing.assert_array_equal(replay, outputs["real"])
                    np.testing.assert_array_equal(native, outputs["real_top"])
                    self.assertEqual(outputs["transfer"].shape, (14, 2, 2))
                    self.assertFalse(np.array_equal(outputs["transfer"][:, 0], outputs["transfer"][:, 1]))
                    self.assertFalse(np.array_equal(outputs["real"], outputs["untrained"]))
                    np.testing.assert_array_equal(outputs["zero"][::2], outputs["zero"][1::2])
                with np.load(out / (item["target"] + ".npz")) as outputs:
                    np.testing.assert_array_equal(outputs["text"][::2], outputs["text"][1::2])
            for k, v in self.lm.state_dict().items():
                torch.testing.assert_close(v, frozen[k], rtol=0, atol=0)
            invalid = dict(manifest["inputs"]["aa"]["train"])
            with self.assertRaisesRegex(ValueError, "split contents"):
                study.load_split(root, invalid, "test")
            invalid["sha"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                study.load_split(root, invalid, "train")
