import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from adaptive_s2s.utterance_tokens import ProductVocabulary
from scripts import v6_translate_data as pack
from scripts import v6_translate_gpu as worker
from scripts import v6_translate_corpus as cut


class TranslationWorker(unittest.TestCase):
    def test_shuffle_is_a_reproducible_bijection_inside_each_prompt(self):
        group = torch.tensor([7, 2, 2, 2, 7, 0, 0, 8, 8, 8, 8])
        order = worker.permutation(group, 78312)
        torch.testing.assert_close(group, group[order])
        torch.testing.assert_close(order, worker.permutation(group, 78312))
        self.assertEqual(sorted(order.tolist()), list(range(len(group))))
        self.assertTrue((order != torch.arange(len(group))).any())

    def test_unlabeled_input_validation_rejects_target_leakage_and_damaged_shards(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            tables = rows(True, "capacity")
            item = pack.write_shards(p, tables, "test", 260)
            self.assertGreater(len(item["shards"]), 1)
            t = worker.load_split(p, item, "test", "capacity", 0)
            np.testing.assert_array_equal(t["audio"].numpy(), tables["audio"])
            bad = tables | {"answer": np.full((8, 1), 7)}
            with self.assertRaises(ValueError):
                worker.load_split(p, pack.write_shards(p, bad, "leaked"), "test", "capacity", 0)
            with self.assertRaises(ValueError):
                worker.load_split(p, item, "train", "capacity", 0)
            bad = tables["candidates"].copy()
            bad[0, 0, 0] = 9
            with self.assertRaises(ValueError):
                worker.load_split(p, pack.write_shards(p, tables | {"candidates": bad}, "odd"),
                                  "test", "capacity", 0)
            (p / item["shards"][0]["name"]).write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                worker.load_split(p, item, "test", "capacity", 0)

    def test_held_decoding_does_not_see_candidates_and_handles_duplicate_text(self):
        data = {k: torch.from_numpy(v) for k, v in rows(True, "capacity").items()}
        cfg = {"pad": 0, "max_new_tokens": 3, "batch": 3, "stops": [2], "vocab_chunk": 32}
        calls = []

        def free(lm, ids, pad, stops, limit, bridge, slots, zero):
            calls.append(len(ids))
            self.assertLess(int(ids.max()), 28)
            return torch.tensor([[3, 4, 2]] * len(ids)), torch.tensor([3] * len(ids))

        def score(lm, ids, refs, *args, **kwargs):
            return refs[:, 0].float()

        with patch.object(worker, "greedy_tokens", free), patch.object(
            worker, "sequence_log_probabilities", score
        ):
            out = worker.evaluate(None, data, cfg, "text")
            self.assertEqual(sum(calls), 4)
            self.assertEqual(out["generated"].shape, (8, 3))
            np.testing.assert_array_equal(out["logp"][:, :2], [[29, 30]] * 8)
            np.testing.assert_array_equal(out["logp"][:, 2:], np.zeros((8, 2)))

    def test_synthetic_tiny_qwen_covers_both_held_directions_and_all_arms(self):
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        torch.set_num_threads(1)
        torch.manual_seed(202)
        model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=16,
            linear_value_head_dim=16, layer_types=["linear_attention", "full_attention"],
        )).eval().requires_grad_(False)
        original = {k: v.clone() for k, v in model.state_dict().items()}
        plan = json.loads(json.dumps(cut.PLAN))
        plan["frozen"].update(embedding_dimension=32, projector_hidden=8, pad=0,
                              audio_start_pad_end=[14, 15, 16])
        plan["training"].update(epochs=2, batch=4)
        plan["decoding"].update(max_new_tokens=3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {"inputs": {}, "speakers": ["alice", "bob"],
                        "stops": [2, 3], "vocabularies": {}}
            for tag in plan["studies"]:
                out = root / tag
                out.mkdir()
                manifest["inputs"][tag] = {}
                for s in manifest["speakers"]:
                    splits = {}
                    manifest["inputs"][tag][s] = splits
                    if tag == "bytes":
                        vocab = ProductVocabulary.fit(
                            np.random.default_rng(4).normal(size=(8, 2, 4)).astype("f"),
                            blocks=2, centers=4, iterations=3, seed=7,
                        )
                        path = root / (s + ".npz")
                        np.savez(path, **vars(vocab))
                        manifest["vocabularies"][s] = worker.qa.digest(path)
                    for part in ("train", "dev", "test"):
                        data = rows(part == "test", tag)
                        splits[part] = pack.write_shards(root, data, "_".join([tag, s, part]))
                report = worker.experiment(model, plan, manifest, root, out, tag)
                self.assertEqual(len(report), 6)
                for key, rec in report.items():
                    self.assertNotEqual(rec["source"], rec["target"])
                    self.assertIn(rec["epoch"], [1, 2])
                    self.assertTrue((out / f"{key}.pt").is_file())
                    with np.load(out / f"{key}.npz") as predictions:
                        self.assertEqual(predictions["generated"].shape, (8, 3))
                        self.assertEqual(predictions["logp"].shape, (8, 4))
                        self.assertTrue(np.isfinite(predictions["logp"]).all())
                        self.assertEqual(predictions["validation"].shape, (2, 8))
                    if rec["arm"] == "pq":
                        for control in ("constant", "text"):
                            self.assertTrue((out / f"{rec['source']}_{control}.npz").is_file())
            for key, value in original.items():
                torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)


def rows(held, study):
    rng = np.random.default_rng(534)
    data = {
        "audio": np.array([[14, 15, 15, 16, 20 + i // 2, i // 4] for i in range(8)], "i"),
        "text": np.array([[12, 20 + i // 2] for i in range(8)], "i"),
        "group": np.arange(8) // 2,
    }
    if study == "bytes":
        data["pq"] = rng.integers(0, 4, (8, 2, 2), dtype=np.uint8)
        data["contour"] = rng.standard_normal((8, 2, 3)).astype("f")
    else:
        for arm in ("small", "continued", "wide"):
            data[arm] = rng.standard_normal((8, 2, 4)).astype("f")
    if held:
        data["candidates"] = np.array([[[29, 12], [30, 0], [0, 0], [0, 0]]] * 8, "i")
    else:
        data["answer"] = np.array([[29, 3, 2], [30, 2, 0]] * 4, "i")
    return data
