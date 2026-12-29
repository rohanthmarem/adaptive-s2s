import unittest
from dataclasses import replace

import torch

from adaptive_s2s import polyglot as poly
from adaptive_s2s.chunk_teacher import load_adaptation


class EncoderTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2296)
        self.shape = poly.Geometry(width=16, heads=4, depth=3, taps=(1, 2, 3), rank=2, limit=36)
        self.teacher = poly.Encoder(self.shape).double().eval().requires_grad_(False)
        self.model = poly.convert(self.teacher).eval()
        self.x = torch.randn(2, 48, 80, dtype=torch.double)
        self.n = torch.tensor([5, 3])

    def test_tensor_names_and_shapes(self):
        ckpt = {"model.encoder." + k: v for k, v in self.teacher.float().state_dict().items()}
        other = poly.Encoder.from_ssl(ckpt | {"model.decoder.unused": torch.empty(0)}, self.shape)
        self.assertEqual(len(ckpt), 7 + 15 * self.shape.depth)
        self.assertFalse(other.training)
        self.assertFalse(any(p.requires_grad for p in other.parameters()))
        for key, row in other.state_dict().items():
            self.assertTrue(torch.equal(row, self.teacher.state_dict()[key]))
        for other in (
            dict(list(ckpt.items())[1:]),
            ckpt | {"model.encoder.extra": torch.ones(1)},
            ckpt | {"model.encoder.conv1.weight": torch.ones(4, 8)},
            ckpt | {"model.encoder.conv2.bias": torch.ones(16, dtype=torch.float16)},
        ):
            with self.subTest(), self.assertRaises(ValueError):
                poly.Encoder.from_ssl(other, self.shape)

    @torch.no_grad()
    def test_unchanged_prefix_and_replay(self):
        expected = self.model(self.x)
        self.assertEqual(len(expected), 3)
        for stop in (1, 2, 5):
            start = self.model(self.x[:, : 8 * stop])
            changed = self.x.clone()
            changed[:, 8 * stop :] = torch.randn_like(changed[:, 8 * stop :])
            alternative = self.model(changed)
            teacher = self.teacher(changed)
            for i, y in enumerate(expected):
                self.assertEqual(tuple(y.shape), (2, 24, 16))
                self.assertTrue(torch.equal(y[:, : 4 * stop], alternative[i][:, : 4 * stop]))
                torch.testing.assert_close(y[:, : 4 * stop], start[i], atol=1e-10, rtol=0)
                self.assertFalse(
                    torch.equal(self.teacher(self.x)[i][:, : 4 * stop], teacher[i][:, : 4 * stop])
                )

    @torch.no_grad()
    def test_cache_carries_exact_two_and_one(self):
        state = None
        pieces = [[], [], []]
        for section in (self.x[:, :8], self.x[:, 8:32], self.x[:, 32:]):
            out, state = self.model.step(section, state)
            self.assertTrue(torch.equal(state.mel, section[:, -2:]))
            self.assertEqual(tuple(state.hidden.shape), (2, 1, 16))
            for k, v in state.cache:
                self.assertEqual(k.shape, v.shape)
                self.assertEqual(tuple(k.shape), (2, 4, state.frames, 4))
            for history, z in zip(pieces, out, strict=True):
                history.append(z)
        full = self.model(self.x)
        for parts, ref in zip(pieces, full, strict=True):
            torch.testing.assert_close(torch.cat(parts, dim=1), ref, rtol=0, atol=1e-10)
        first, first_state = self.model.step(self.x[:, :8])
        for a, b in zip(pieces, first, strict=True):
            self.assertTrue(torch.equal(a[0], b))
        for change in (
            {"frames": 5},
            {"cache": state.cache[:-1]},
            {"cache": first_state.cache},
            {"mel": state.mel[:, :1]},
            {"hidden": state.hidden.float()},
            {"owner": object()},
        ):
            with self.subTest(), self.assertRaises(ValueError):
                self.model.step(self.x[:, :8], replace(state, **change))
        self.model.step(self.x[:, :24], state)
        with self.assertRaises(ValueError):
            self.model.step(self.x[:, :32], state)

    @torch.no_grad()
    def test_padding_has_no_signal(self):
        for model in (self.teacher, self.model):
            mixed = model(self.x, self.n)
            for i, ticks in enumerate(self.n.tolist()):
                single = model(self.x[i : i + 1, : 8 * ticks])
                for both, only in zip(mixed, single, strict=True):
                    torch.testing.assert_close(both[i, : 4 * ticks], only[0], atol=1e-10, rtol=0)
                    self.assertEqual(int(torch.count_nonzero(both[i, 4 * ticks :])), 0)

    def test_all_parameters_adapt_and_reload(self):
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.assertEqual(sum(p.numel() for p in trainable), 3 * 18 * 16 * 2)
        opt = torch.optim.AdamW(trainable, lr=0.01)
        for _ in range(2):
            opt.zero_grad()
            actual = self.model(self.x, self.n)
            teacher = self.teacher(self.x, self.n)
            loss = sum((x - y).square().mean() for x, y in zip(actual, teacher, strict=True))
            loss.backward()
            opt.step()
        self.assertTrue(all(p.grad is not None and p.grad.abs().max() > 0 for p in trainable))
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        state = {k: p.detach().clone() for k, p in self.model.named_parameters() if p.requires_grad}
        restored = poly.convert(self.teacher)
        load_adaptation(restored, state)
        merged = poly.merge(restored)
        self.assertIsNone(merged.layers[0].self_attn.k_proj.bias)
        self.assertFalse(any(p.requires_grad for p in merged.parameters()))
        self.assertEqual(set(merged.state_dict()), set(self.teacher.state_dict()))
        with torch.no_grad():
            for a, b in zip(self.model(self.x), merged(self.x), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-10)

    def test_rejects_invalid(self):
        with self.assertRaises(ValueError):
            self.teacher.step(self.x)
        with self.assertRaises(ValueError):
            poly.convert(self.model)
        for x in (
            self.x[:, :0],
            self.x[:, :17],
            self.x[:, :, :7],
            self.x[0],
            torch.cat([self.x] * 2, 1),
        ):
            with self.subTest(), self.assertRaises(ValueError):
                self.model(x)
        for n in (self.n[:1], self.n + 3, self.n - 3, self.n.float()):
            with self.subTest(), self.assertRaises(ValueError):
                self.model(self.x, n)
        for change in (
            {"width": 15},
            {"taps": (1, 2, 4)},
            {"taps": (3, 1, 2)},
            {"rank": 0},
            {"limit": 31},
        ):
            with self.subTest(), self.assertRaises(ValueError):
                replace(self.shape, **change)
