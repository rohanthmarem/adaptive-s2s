import json
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from scripts import v6_speaker_gpu as speech
from scripts import v6_speaker_groups as identities

PLAN = json.loads(Path("experiments/encoder_v6/speaker_plan.json").read_bytes())


class Speakers(unittest.TestCase):
    def setUp(self):
        self.data = [
            (name, str(i // 3), "phrase" + str(i % 3)) for name in ("a", "b", "c") for i in range(9)
        ]
        self.train = np.tile(np.arange(9) < 6, 3)
        self.domain = np.repeat([6, 7, 8], 9)
        self.true = identities.encode(self.data, self.train, self.domain)
        self.parts = identities.development(self.data, self.train, self.domain)

    def test_local_codes_keep_only_training_speakers(self):
        self.assertEqual(self.true.tolist(), [0, 0, 0, 1, 1, 1, -1, -1, -1] * 3)
        self.assertEqual(set(self.parts), {"actor", "prompt", "corpus"})
        self.assertTrue(all(len(v) == 9 for v in self.parts.values()))
        with self.assertRaises(ValueError):
            identities.encode(self.data, np.arange(len(self.data)) != 1, self.domain)
        bad = self.domain.copy()
        bad[3] = 7
        with self.assertRaises(ValueError):
            identities.encode(self.data, self.train, bad)
        with self.assertRaises(ValueError):
            identities.encode(self.data[:-1], self.train, self.domain)

    def test_permutation_is_reproducible_per_seed_and_preserves_corpus_frequencies(self):
        def fn(seed):
            return speech.assignment(
                self.true, self.domain, self.train, "permuted", seed, PLAN["probe"]
            )

        swapped = fn(32677)
        np.testing.assert_array_equal(swapped, fn(32677))
        self.assertFalse(np.array_equal(swapped, fn(51701)))
        self.assertFalse(np.array_equal(swapped, self.true))
        for label in [6, 7, 8]:
            keep = self.domain == label
            np.testing.assert_array_equal(np.sort(swapped[keep]), np.sort(self.true[keep]))
        self.assertTrue((swapped[~self.train] == -1).all())
        for bad in [
            self.true + 1,
            self.true[:-2],
            self.true.astype(float),
            np.tile([0, 0, 0, 2, 2, 2, -1, -1, -1], 3),
        ]:
            with self.assertRaises(ValueError):
                speech.assignment(bad, self.domain, self.train, "speaker", 32677, PLAN["probe"])

    def test_cosine_ties_and_eligibility_are_recomputed_after_filtering(self):
        vectors = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [9, 7]], np.float32)
        parts = {
            "actor": np.array([1, 2, 1, 2, 1, 2, 3]),
            "prompt": np.array([1, 1, 2, 2, 3, 3, 4]),
            "corpus": np.full(7, 6),
        }
        labels = np.array([1, 1, 1, 1, 1, 1, 2])
        score = identities.match(vectors, labels, parts)
        self.assertEqual(score["6"]["eligible"], 6)
        self.assertEqual(score["6"]["speakers"], 2)
        self.assertEqual(score["6"]["balanced_top1"], 1)
        vectors[:] = 1
        self.assertEqual(identities.match(vectors, labels, parts)["6"]["top1"], 0.5)
        with self.assertRaises(ValueError):
            identities.match(vectors[:-1], labels, parts)
        vectors[1] = 0
        with self.assertRaises(ValueError):
            identities.match(vectors, labels, parts)

    def test_anonymous_domains_have_independent_normalizers(self):
        sizes = np.tile([0, 0, 0, 1, 1, 1, -1, -1, -1], 3)
        sizes[12:15] = [1, 1, 2]
        groups, targets = speech.vocabulary(sizes, self.domain, "cpu")
        self.assertEqual(groups.tolist(), [6, 6, 7, 7, 7, 8, 8])
        self.assertEqual(targets[14].item(), 4)
        legal = torch.tensor([[True, True, False], [False, True, True]])
        scores = torch.tensor([[0.0, 0.0, 100.0], [-100.0, 1.0, 0.0]], requires_grad=True)
        penalty = speech.divergence(scores, legal)
        self.assertAlmostEqual(penalty[0].item(), 0)
        self.assertAlmostEqual(penalty[1].item(), 0.11094407167, places=6)
        penalty.sum().backward()
        self.assertEqual(scores.grad[0].abs().max().item(), 0)
        self.assertEqual(scores.grad[1, 0].item(), 0)
        self.assertGreater(scores.grad[1, 1].item(), 0)

    def test_detached_probe_and_encoder_use_separate_gradients(self):
        before = torch.get_rng_state()
        probe = speech.SpeakerProbe(self.true, self.domain, 8, 4, "cpu", PLAN["probe"])
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        old = [p.detach().clone() for p in probe.network.parameters()]
        ids = torch.from_numpy(np.flatnonzero(self.train))
        features = torch.randn(len(ids), 8, requires_grad=True)
        penalty, stats = probe.step(
            features, ids, torch.tensor(self.domain)[ids], torch.ones(len(ids))
        )
        self.assertTrue(
            any(not torch.equal(p, x) for p, x in zip(old, probe.network.parameters(), strict=True))
        )
        self.assertEqual(stats.shape, (3,))
        self.assertIsNone(features.grad)
        penalty.mean().backward()
        self.assertGreater(features.grad.abs().sum().item(), 0.0)
        self.assertTrue(all(p.grad is None and p.requires_grad for p in probe.network.parameters()))

    def test_fixed_auxiliary_labels_do_not_change_shared_schedule_or_epoch_zero(self):
        initial, bank, ids = fixture()
        growth = json.loads(Path("experiments/encoder_v6/listener_growth_plan.json").read_bytes())
        growth["train"].update(epochs=1, batch_size=12)
        seed = 32677
        sample = speech.listener.Examples(bank, "mixed", "cpu")
        schedule = PLAN["base"]["loss"]
        baseline = speech.exits.fit(initial, sample, growth, seed, schedule)
        runs = []
        for mode in ["speaker", "permuted"]:
            model, record, preds = speech.fit(initial, sample, growth, seed, PLAN, mode, ids)
            self.assertEqual(record["steps"], 3)
            self.assertEqual(record["masks"], baseline[1]["masks"])
            self.assertEqual(record["permutations"], baseline[1]["permutations"])
            self.assertEqual(set(model["weights"]), set(initial["weights"]))
            self.assertTrue(np.array_equal(preds[0], baseline[2][0]))
            self.assertFalse(np.array_equal(preds[1], baseline[2][1]))
            self.assertTrue(np.isfinite(preds).all())
            self.assertGreater(record["grid"][1]["probe"][1], 0.0)
            runs.append((record, preds))
        self.assertNotEqual(runs[0][0]["assignment"], runs[1][0]["assignment"])
        self.assertFalse(np.array_equal(runs[0][1][1], runs[1][1][1]))

    def test_zero_penalty_replays_all_logits(self):
        initial, bank, ids = fixture()
        growth = json.loads(Path("experiments/encoder_v6/listener_growth_plan.json").read_bytes())
        growth["train"].update(epochs=1, batch_size=12)
        sample = speech.listener.Examples(bank, "mixed", "cpu")
        baseline = speech.exits.fit(initial, sample, growth, 32677, PLAN["base"]["loss"])
        zero = PLAN | {"probe": PLAN["probe"] | {"weight": 0}}
        candidate = speech.fit(initial, sample, growth, 32677, zero, "speaker", ids)
        np.testing.assert_allclose(candidate[2], baseline[2], atol=2e-6, rtol=0)


def fixture():
    rng = np.random.default_rng(17)
    n = 54
    train = np.arange(n) < 36
    codes = np.tile(np.repeat([6, 7, 8], 6), 3)
    frames = rng.integers(-64, 65, (n * 20, 42), dtype=np.int8)
    groups = np.where(train, (np.arange(n) % 6) // 3, -1)
    torch.manual_seed(157)
    parent = StreamingAffect(
        EncoderConfig(width=32, heads=4, layers=12, pool_width=32, dropout=0.1)
    ).eval()
    with torch.no_grad():
        _, raw, _ = parent(
            torch.from_numpy(frames).view(n, 20, 42) / 31.75, torch.ones(n, 5, dtype=torch.bool)
        )
    votes = (raw * 1.7).softmax(-1).numpy()
    votes[codes == 7, 4] += votes[codes == 7, 6]
    votes[codes == 7, 6] = 0
    y = np.arange(n) % 6
    bank = {
        "ticks": np.full(n, 5, dtype=int),
        "frames": frames,
        "votes": votes,
        "y": y,
        "train": train,
        "classes": codes,
    }
    return {"weights": parent.state_dict(), "config": asdict(parent.cfg)}, bank, groups
