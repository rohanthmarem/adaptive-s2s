import unittest

import torch

from adaptive_s2s.utterance_tokens import ProductVocabulary
from inkling_duplex.utterance_bridge import UtteranceBridge, SlotConfig


class PrefixTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2)
        self.training = torch.randn(18, 8, 12)
        self.vocab = ProductVocabulary.fit(
            self.training.numpy(), blocks=3, centers=8, iterations=5, seed=27
        )
        self.codes = torch.from_numpy(self.vocab.encode(self.training.numpy()))
        self.dense = torch.from_numpy(self.vocab.decode(self.codes.numpy()))
        self.cfg = SlotConfig(width=12, slots=8, hidden=16, embedding=11, pad=92)

    def test_discrete_and_reconstructed_values_have_identical_gradients(self):
        torch.manual_seed(7)
        compact = UtteranceBridge.create(self.cfg, self.codes, self.vocab, .1)
        torch.manual_seed(7)
        continuous = UtteranceBridge.create(self.cfg, self.dense, None, .1)
        self.assertEqual(compact.trainable, continuous.trainable)
        a = compact(self.codes)
        b = continuous(self.dense)
        torch.testing.assert_close(a, b, rtol=3e-5, atol=2e-6)
        direction = torch.randn_like(a) / a.numel()
        (a * direction).sum().backward()
        (b * direction).sum().backward()
        for x, y in zip(compact.parameters(), continuous.parameters(), strict=True):
            torch.testing.assert_close(x.grad, y.grad, atol=1e-6, rtol=5e-5)

    def test_reloading_byte_path_needs_no_float_slots(self):
        compact = UtteranceBridge.create(self.cfg, self.codes, self.vocab, .1)
        fitted = UtteranceBridge.restore(compact.export())
        self.assertEqual(fitted.cfg, self.cfg)
        expected = compact(self.codes)
        torch.testing.assert_close(expected, fitted(self.codes))
        zero = fitted(self.codes, zero=True)
        torch.testing.assert_close(zero[0], zero[-1])
        self.assertFalse(torch.allclose(zero, expected))
        for bad in [self.dense, self.codes[:, 1:], self.codes + 8, self.codes.long()]:
            with self.assertRaises(ValueError):
                fitted(bad)

    def test_injection_preserves_words_and_gradient(self):
        dense = UtteranceBridge.create(self.cfg, self.dense, None, .1)
        ids = torch.tensor([[4, 23, *([92] * 8), 13, 11]] * len(self.dense))
        original = torch.randn(len(ids), ids.size(-1), self.cfg.embedding)
        output = dense.inject(ids, original, self.dense)
        torch.testing.assert_close(output[:, :2], original[:, :2])
        torch.testing.assert_close(output[:, 10:], original[:, 10:])
        torch.testing.assert_close(output[:, 2:10], dense(self.dense))
        output.square().mean().backward()
        self.assertGreater(float(dense.first.weight.grad.abs().max()), 0)
        with self.assertRaises(ValueError):
            dense.inject(ids[:, 3:], original[:, 3:], self.dense)

    def test_invalid_data_or_malformed_export(self):
        for x in [self.dense[:, 1:], torch.full_like(self.dense, torch.nan), self.codes]:
            with self.assertRaises(ValueError):
                UtteranceBridge.create(self.cfg, x, None, .2)
        with self.assertRaises(ValueError):
            UtteranceBridge.create(self.cfg, self.codes, self.vocab, 0)
        model = UtteranceBridge.create(self.cfg, self.dense, None, .1)
        data = model.export()
        data["weights"]["scale"] = torch.zeros(12)
        with self.assertRaises(ValueError):
            UtteranceBridge.restore(data)
