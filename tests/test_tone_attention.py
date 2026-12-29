import io
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from inkling_duplex.tone_attention import ToneAttention


class SmallAttention(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.layer_idx = index
        self.v_proj = nn.Linear(8, 4, bias=False)
        self.o_proj = nn.Linear(8, 8, bias=False)

    def forward(self, x, past):
        key, value = x[..., :4], self.v_proj(x)
        if past is not None:
            key = torch.cat((past[0], key), dim=1)
            value = torch.cat((past[1], value), dim=1)
        positions = torch.arange(key.size(1))
        future = positions[None, :] > positions[-x.size(1) :, None]
        scores = x[..., :4] @ key.transpose(1, 2) / 2
        context = scores.masked_fill(future, -torch.inf).softmax(-1) @ value
        mixed = torch.cat((context, context), dim=-1) * x.sigmoid()
        return self.o_proj(mixed), (key, value)


class SmallDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Module() for _ in range(24))
        for i in (19, 23):
            self.layers[i].block_type = "full_attention"
            self.layers[i].self_attn = SmallAttention(i)

    def forward(self, inputs_embeds, cache=None, use_cache=False):
        x, updated = inputs_embeds, {}
        for i in (19, 23):
            previous = None if cache is None else cache[i]
            residual, updated[i] = self.layers[i].self_attn(x, previous)
            x = x + residual
        return SimpleNamespace(last_hidden_state=x, cache=updated if use_cache else None)


def frozen():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        lm = nn.Module()
        lm.model = SmallDecoder()
        return lm.eval().requires_grad_(False)


def active(lm, rank=4):
    layer = ToneAttention(lm, rank=rank, seed=37)
    with torch.no_grad():
        for i, projection in enumerate(layer.projections.values()):
            values = torch.arange(projection.B.numel()).reshape_as(projection.B)
            projection.B.copy_((values + i).sin() / 5)
            projection.G.mul_(10)
    return layer


def inputs(batch=4):
    return torch.arange(batch * 48).float().sin().view(batch, 6, 8)


def stamp(lm):
    return [(name, id(p), p._version, p.requires_grad, p.grad) for name, p in lm.named_parameters()]


class ToneAttentionTests(unittest.TestCase):
    def test_local_seed_capacity_identity_and_first_gradient(self):
        lm = frozen()
        original = stamp(lm)
        state = torch.random.get_rng_state()
        layer = ToneAttention(lm, seed=7)
        control = ToneAttention(lm, seed=7)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 72 * 4)
        for p, q in zip(layer.parameters(), control.parameters(), strict=True):
            self.assertEqual(p.dtype, torch.float32)
            self.assertTrue(torch.equal(p, q))
        codes = torch.arange(4)
        x = inputs(1).expand(4, -1, -1)
        baseline = lm.model(x, use_cache=True)
        initial = layer.bind(lm, codes).model(x, use_cache=True)
        self.assertTrue(torch.equal(baseline.last_hidden_state, initial.last_hidden_state))
        for i in baseline.cache:
            self.assertTrue(torch.equal(baseline.cache[i][1], initial.cache[i][1]))
        shared = control.bind(lm, codes, torch.zeros(4, 6, dtype=torch.bool))
        shared.model(x).last_hidden_state.square().mean().backward()
        initial.last_hidden_state.square().mean().backward()
        for name, branch in layer.projections.items():
            self.assertEqual(branch.G.unique(dim=0).size(0), 4)
            self.assertFalse(branch.B.count_nonzero())
            self.assertFalse(branch.G.grad.count_nonzero())
            self.assertFalse(branch.A.grad.count_nonzero())
            self.assertTrue(branch.B.grad.count_nonzero())
            torch.testing.assert_close(branch.B.grad, control.projections[name].B.grad)
            with torch.no_grad():
                branch.B.sub_(branch.B.grad)
        layer.zero_grad(set_to_none=True)
        layer.bind(lm, codes).model(x).last_hidden_state[0].square().mean().backward()
        for p in layer.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertTrue(p.grad.count_nonzero())
        self.assertEqual(stamp(lm), original)

    @torch.no_grad()
    def test_dense_reference_centering_and_reordered_codes(self):
        lm = frozen()
        layer = active(lm, rank=8)
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 72 * 8)
        x = inputs()
        codes = torch.tensor([3, 0, 3, 1])
        mask = torch.arange(6)[None, :] >= torch.arange(4)[:, None]
        view = layer.bind(lm, codes, mask)
        for index in (19, 23):
            for name in ("v_proj", "o_proj"):
                base = getattr(lm.model.layers[index].self_attn, name)
                branch = layer.projections[f"{index}_{name}"]
                actual = getattr(view.model.layers[index].self_attn, name)(x)
                expected = base(x).double()
                for row, code in enumerate(codes):
                    gain = branch.G[code].double() - branch.G.double().mean(0)
                    for time in range(x.size(1)):
                        diagonal = 1 + gain * mask[row, time]
                        matrix = branch.B.double() @ torch.diag(diagonal) @ branch.A.double()
                        expected[row, time] += matrix @ x[row, time].double()
                torch.testing.assert_close(actual, expected.float())
        order = torch.tensor([2, 0, 1, 3])
        permuted = layer.bind(lm, codes[order], mask[order])
        torch.testing.assert_close(
            view.model(x).last_hidden_state[order], permuted.model(x[order]).last_hidden_state
        )
        all_codes = layer.bind(lm, torch.arange(4))
        shared = layer.bind(lm, codes, torch.zeros_like(mask))
        repeated = x[:1].expand(4, -1, -1)
        by_code = all_codes.model.layers[19].self_attn.v_proj(repeated)
        common = shared.model.layers[19].self_attn.v_proj(repeated)
        torch.testing.assert_close(by_code.mean(0), common[0])
        self.assertFalse(torch.equal(common, lm.model.layers[19].self_attn.v_proj(repeated)))
        self.assertTrue(torch.equal(common[0], common[3]))

    def test_fp32_sum_before_output_cast_under_autocast(self):
        for dtype in (torch.float16, torch.bfloat16):
            lm = frozen().to(dtype)
            layer = ToneAttention(lm)
            branch = layer.projections["19_v_proj"]
            with torch.no_grad():
                lm.model.layers[19].self_attn.v_proj.weight.zero_()[0, 0] = 1
                branch.A.zero_()[0, 0] = 1
                branch.B[0, 0] = 2**-13 - 1
                branch.G.zero_()
            x = torch.ones(1, 1, 8, dtype=dtype)
            projection = layer.bind(lm, torch.tensor([0])).model.layers[19].self_attn.v_proj
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                out = projection(x)
            self.assertEqual(out.dtype, dtype)
            self.assertEqual(out[0, 0, 0].item(), 2**-13)

    @torch.no_grad()
    def test_prefill_value_cache_and_incremental_decode_match_full_sequence(self):
        lm = frozen()
        layer = active(lm)
        codes = torch.tensor([2, 0])
        x = inputs(2)
        mask = torch.ones(2, 6, dtype=torch.bool)
        mask[:, :2] = False
        full = layer.bind(lm, codes, mask).model(x, use_cache=True)
        prefill = layer.bind(lm, codes, mask[:, :3]).model(x[:, :3], use_cache=True)
        decode = layer.bind(lm, codes).model
        coded = decode(x[:, :3], use_cache=True)
        shared = layer.bind(lm, codes, torch.zeros(2, 3, dtype=torch.bool))
        common = shared.model(x[:, :3], use_cache=True)
        values = prefill.cache[19][1]
        torch.testing.assert_close(values[:, :2], common.cache[19][1][:, :2])
        torch.testing.assert_close(values[:, 2:], coded.cache[19][1][:, 2:])
        self.assertFalse(torch.equal(values, coded.cache[19][1]))
        self.assertFalse(torch.equal(values, common.cache[19][1]))
        outputs, cache = [prefill.last_hidden_state], prefill.cache
        for token in x[:, 3:].split(1, dim=1):
            result = decode(token, cache=cache, use_cache=True)
            outputs.append(result.last_hidden_state)
            cache = result.cache
        torch.testing.assert_close(torch.cat(outputs, dim=1), full.last_hidden_state)
        for i in (19, 23):
            torch.testing.assert_close(cache[i][1], full.cache[i][1])
        other = decode(x[:, 3:4], cache=coded.cache, use_cache=True)
        self.assertFalse(torch.allclose(other.last_hidden_state, outputs[1]))

    def test_view_isolation_true_bypass_and_trainable_only_round_trip(self):
        lm = frozen()
        original = stamp(lm)
        layer = active(lm)
        x = inputs(2).requires_grad_()
        codes = torch.tensor([1, 2])
        mask = torch.ones(2, 6, dtype=torch.bool)
        first = layer.bind(lm, codes, mask)
        expected = first.model(x).last_hidden_state
        codes.zero_()
        mask.zero_()
        other = layer.bind(lm, codes, mask)
        self.assertFalse(torch.equal(other.model(x).last_hidden_state, expected))
        self.assertTrue(torch.equal(first.model(x).last_hidden_state, expected))
        payload = io.BytesIO()
        torch.save(layer.state_dict(), payload)
        payload.seek(0)
        state = torch.load(payload, weights_only=True)
        self.assertEqual(
            set(state),
            {f"projections.{k}.{p}" for k in layer.projections for p in ("A", "B", "G")},
        )
        restored = ToneAttention(lm, seed=42)
        restored.load_state_dict(state, strict=True)
        replay = restored.bind(lm, torch.tensor([1, 2])).model(x)
        self.assertTrue(torch.equal(expected, replay.last_hidden_state))
        with torch.no_grad():
            next(layer.parameters()).fill_(torch.nan)
        bypass = layer.bind(lm, enabled=False)
        self.assertIs(bypass, lm)
        output = bypass.model(x).last_hidden_state
        self.assertTrue(torch.equal(output, lm.model(x).last_hidden_state))
        output.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(all(p.grad is None for p in layer.parameters()))
        self.assertEqual(stamp(lm), original)

    def test_backbone_rank_and_binding_validation(self):
        lm = frozen()
        for args in (
            {"rank": 0},
            {"rank": 4.0},
            {"seed": True},
            {"layers": []},
            {"layers": [19, 19]},
            {"layers": [-1]},
            {"layers": [18]},
            {"layers": [24]},
        ):
            with self.assertRaises(ValueError):
                ToneAttention(lm, **args)
        layer = ToneAttention(lm)
        codes = torch.tensor([0, 1])
        for invalid in (None, [0], codes.float(), codes[:, None], codes[:0], codes - 1, codes + 3):
            with self.assertRaises(ValueError):
                layer.bind(lm, invalid)
        for invalid in (True, codes, codes.bool(), torch.ones(1, 3, dtype=torch.bool)):
            with self.assertRaises(ValueError):
                layer.bind(lm, codes, invalid)
        for invalid in (
            inputs(1),
            inputs(2)[..., :7],
            inputs(2)[:, :2],
            inputs(2).long(),
            inputs(2).half(),
        ):
            with self.assertRaises(ValueError):
                bound = layer.bind(lm, codes, torch.ones(2, 6, dtype=torch.bool))
                bound.model.layers[19].self_attn.v_proj(invalid)
        with self.assertRaises(ValueError):
            layer.bind(lm, codes, enabled=0)
        with self.assertRaises(ValueError):
            layer.bind(lm.train(), codes)
        with self.assertRaises(ValueError):
            layer.bind(lm.eval().requires_grad_(True), codes)
        wrong = frozen()
        wrong.model.layers[19].self_attn.v_proj = nn.Linear(8, 3).eval().requires_grad_(False)
        with self.assertRaises(ValueError):
            ToneAttention(wrong)
        wrong.model.layers[19].self_attn.v_proj = nn.Linear(8, 2).eval().requires_grad_(False)
        with self.assertRaises(ValueError):
            layer.bind(wrong, codes)

    def test_nonfinite_and_malformed_weights(self):
        lm = frozen()
        layer = ToneAttention(lm)
        layer.validate(inputs().half())
        for invalid in (torch.nan, torch.inf, -torch.inf):
            with self.assertRaises(ValueError):
                layer.validate(torch.tensor([1.0, invalid]))
        with torch.no_grad():
            layer.projections["23_o_proj"].G[2, 0] = torch.nan
        with self.assertRaises(ValueError):
            layer.bind(lm, torch.arange(4))
        layer.projections["23_o_proj"].G = nn.Parameter(torch.zeros(5, 4))
        with self.assertRaises(ValueError):
            layer.validate()
        with self.assertRaises(ValueError):
            ToneAttention(lm).half().validate()
