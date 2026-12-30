import unittest

import torch
from torch.nn import functional as F

from inkling_duplex.rule_reader import RuleReader


def inputs():
    rng = torch.Generator().manual_seed(287)
    embedding = torch.randn(40, 1024, generator=rng).mul_(0.03).half()
    ids = torch.tensor([
        [30, 1, 2, 3, 4, 5, 6, 30, 7, 8, 9, 30],
        [30, 30, 8, 7, 5, 30, 1, 2, 3, 4, -1, -1],
        [4, 3, 2, 1, 30, 6, 7, 8, 9, 5, 2, -1],
    ])
    prior = (ids >= 0) & (ids < 30) & (torch.arange(12) < torch.tensor([[7], [5], [4]]))
    current = (ids >= 0) & (ids < 30) & ~prior
    return embedding, ids, prior, current, torch.tensor([0, 1, 2])


def reference(reader, embedding, ids, prior, current, cue):
    state = {key: value.double() for key, value in reader.export().items()}

    def norm(value, name):
        return F.layer_norm(value, (128,), state[name + ".weight"], state[name + ".bias"])

    def encode(tokens):
        x = F.rms_norm(embedding[tokens].double(), (1024,), eps=1e-6)
        phase = torch.arange(len(tokens))[:, None] / (10000 ** (torch.arange(64).double() / 64))
        pos = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        x = x @ state["project.weight"].T + 0.05 * pos
        for i, rate in enumerate((1, 2, 4)):
            key = f"blocks.{i}."
            y = norm(x, key + "norm")
            weight = state[key + "kernel.weight"].reshape(256, 5, 128).transpose(1, 2)
            y = F.conv1d(y.T[None], weight, padding=2 * rate, dilation=rate)[0].T
            x = x + y[:, :128] * y[:, 128:].sigmoid()
        return norm(x, "norm")

    def read(sequence, query, value):
        return 0.5 * sum(
            (sequence @ q).softmax(0) @ (sequence @ v)
            for q, v in zip(state["query"][query], state["value"][value], strict=True)
        )

    scores = []
    for row, old, new, code in zip(ids, prior, current, cue, strict=True):
        a, b = encode(row[old]), encode(row[new])
        history = read(a, code, 0) + state["bias"][0]
        latest = read(b, 3, 0) + state["bias"][1]
        gate = torch.sigmoid(read(b, 4, 1) + state["bias"][2])
        scores.append((1 - gate) * history + gate * latest)
    return torch.stack(scores).float()


class RuleReaderTests(unittest.TestCase):
    def test_capacity_and_isolated_deterministic_initialization(self):
        before = torch.random.get_rng_state()
        model = RuleReader(seed=296311)
        again = RuleReader(seed=296311)
        other = RuleReader(seed=296312)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 627203)
        self.assertTrue(all(p.dtype == torch.float32 and p.requires_grad for p in model.parameters()))
        for name, x in model.state_dict().items():
            self.assertTrue(torch.equal(x, again.state_dict()[name]))
        self.assertFalse(torch.equal(model.project.weight, other.project.weight))
        for seed in (True, -1, 2**64, 0.0):
            with self.assertRaises(ValueError):
                RuleReader(seed=seed)

    def test_fp32_ragged_logits_match_unpadded_independent_double_convolutions(self):
        data = inputs()
        model = RuleReader(seed=48).eval()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            got = model(*data)
        self.assertEqual(got.shape, (3,))
        self.assertEqual(got.dtype, torch.float32)
        torch.testing.assert_close(got, reference(model, *data), atol=1e-5, rtol=2e-5)
        order = torch.tensor([2, 0, 2, 1])
        reordered = model(data[0], *(x[order] for x in data[1:]))
        torch.testing.assert_close(reordered, got[order], atol=1e-5, rtol=2e-5)

    def test_ignore_nonuser_content_padding_offsets_and_unused_embedding_rows(self):
        embed, ids, prior, current, cue = inputs()
        reader = RuleReader(seed=17).eval()
        expected = reader(embed, ids, prior, current, cue)
        embed[[0, 30, 31, 39]] = float("nan")
        moved = F.pad(ids.masked_fill(ids == 30, 31), (4, 3), value=-1)
        moved[:, :4] = 39
        actual = reader(embed, moved, F.pad(prior, (4, 3)), F.pad(current, (4, 3)), cue)
        self.assertTrue(torch.equal(actual, expected))
        for i in range(len(ids)):
            a, b = ids[i, prior[i]], ids[i, current[i]]
            compact = torch.cat([a, b])[None]
            mask = torch.arange(compact.shape[1])[None] < len(a)
            one = reader(embed, compact, mask, ~mask, cue[i:i + 1])
            torch.testing.assert_close(one, expected[i:i + 1], atol=1e-5, rtol=2e-5)

    def test_order_cue_and_latest_words_matter_without_a_cached_or_forced_answer(self):
        embed, ids, prior, current, cue = inputs()
        model = RuleReader(seed=27).eval()
        args = embed, ids, prior, current, cue
        baseline = model(*args)
        for which in (prior, current):
            changed = ids.clone()
            changed[0, which[0]] = ids[0, which[0]].flip(0)
            result = model(embed, changed, prior, current, cue)
            self.assertNotEqual(result[0].item(), baseline[0].item())
            self.assertTrue(torch.equal(result[1:], baseline[1:]))
        self.assertTrue(torch.equal(baseline, model(*args)))
        with torch.no_grad():
            model.query[2].neg_()
        alternate = model(*args)
        self.assertTrue(torch.equal(alternate[:2], baseline[:2]))
        self.assertNotEqual(alternate[2].item(), baseline[2].item())
        with torch.no_grad():
            model.bias[:2].fill_(-50)
        self.assertTrue((model(*args) < -1).all())

    def test_frozen_gradients_no_input_mutation_and_dropout_only_in_training(self):
        data = inputs()
        snapshot = [v.clone() for v in data]
        data[0].requires_grad_()
        reader = RuleReader(seed=9)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(37)
            logits = reader(*data)
            self.assertFalse(torch.equal(logits, reader(*data)))
            F.binary_cross_entropy_with_logits(logits, torch.tensor([1.0, 0.0, 1.0])).backward()
        for name, p in reader.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all() and p.grad.count_nonzero(), name)
        self.assertIsNone(data[0].grad)
        reader.eval()
        before = torch.random.get_rng_state()
        self.assertTrue(torch.equal(reader(*data), reader(*data)))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(snapshot, data, strict=True)))

    def test_detached_checkpoint_reloads_exactly_without_vocabulary_or_batch_state(self):
        with torch.inference_mode():
            data = inputs()
        model = RuleReader(seed=12).eval()
        before = model.export()
        output = model(*data)
        output.square().mean().backward()
        state = model.export()
        self.assertEqual(set(state), set(dict(model.named_parameters())))
        for key, value in state.items():
            self.assertEqual(value.device.type, "cpu")
            self.assertFalse(value.requires_grad)
            self.assertTrue(torch.equal(value, before[key]))
        copy = RuleReader.restore(state).eval()
        state["bias"].fill_(float("nan"))
        self.assertTrue(torch.equal(output, copy(*data)))
        self.assertTrue(torch.equal(output, model(*data)))
        for bad in (
            state, before | {"embedding": data[0]}, before | {"bias": before["bias"].half()},
            before | {"query": before["query"][:3]}, {k: v for k, v in before.items() if k != "value"},
        ):
            with self.assertRaises(ValueError):
                RuleReader.restore(bad)

    def test_guard_table_alignment_vocabulary_right_padding_and_unbroken_roles(self):
        embed, ids, prior, current, cue = data = inputs()
        model = RuleReader(seed=9).eval()
        gap = prior.clone()
        gap[0, 3] = False
        suffix = current.clone()
        suffix[1, 10] = True
        for i, bad in (
            (0, embed.float()), (0, embed[:, :-1]), (0, embed[:0]),
            (0, embed.index_fill(0, torch.tensor([2]), float("nan"))),
            (1, ids.int()), (1, ids[:0]), (1, ids[:, :-1]),
            (1, ids.masked_fill(ids == 4, -1)), (1, ids.masked_fill(ids < 0, -2)),
            (1, ids.masked_fill(ids == 30, len(embed))),
            (2, gap), (2, prior & False), (2, prior.long()), (2, current),
            (3, suffix), (3, current & False), (3, current[:, 1:]),
            (4, cue.int()), (4, cue + 1), (4, cue - 1), (4, cue[None]),
        ):
            with self.subTest(index=i, shape=bad.shape), self.assertRaises(ValueError):
                model(*data[:i], bad, *data[i + 1:])
        with self.assertRaises(ValueError):
            model(embed, ids, current, prior, cue)
        with self.assertRaises(ValueError):
            model(embed, F.pad(ids, (0, 181), value=-1), F.pad(prior, (0, 181)),
                  F.pad(current, (0, 181)), cue)
        with self.assertRaises(ValueError):
            model.half()(*data)
