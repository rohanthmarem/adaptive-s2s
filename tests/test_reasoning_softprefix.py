import hashlib
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from adaptive_s2s.affect_runtime import BridgeTicks
from adaptive_s2s.audio_hnet import UniformTickChunker
from inkling_duplex import reasoning_softprefix as api


class Listener:
    reader = SimpleNamespace(keys=api.VIEWS, rank=192)

    def stream(self):
        return Turn()


class Turn:
    def __init__(self):
        self.values = []

    def push(self, frame):
        assert frame.shape == (1280,) and frame.dtype == np.float32
        self.values.append(frame[0])

    def vector(self):
        return np.full(960, np.mean(self.values), np.float32)

    def bridge_ticks(self):
        x = torch.tensor(self.values)
        return BridgeTicks(x[:, None].expand(-1, 8), x.abs(), x.clamp(-1, 1))


class Vocab:
    pad_token_id = api.PAD
    markers = {"<|audio_start|>": api.START, "<|audio_pad|>": api.AUDIO, "<|audio_end|>": api.END,
               "<|im_end|>": api.STOP, "<|endoftext|>": api.PAD}

    def convert_tokens_to_ids(self, text):
        return self.markers[text]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "".join(m["role"] + "\n" + m["content"] + "<|im_end|>" for m in messages) + "assistant\n"

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [self.markers[x] if x in self.markers else ord(x)
                for x in re.findall(r"<\|[^|]+\|>|.", text, flags=re.S)]

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class ZeroWords(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.zeros(1, 1024))

    def forward(self, ids):
        return self.weight.expand(*ids.shape, 1024)


class TinyLanguage(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = ZeroWords()
        self.calls = []

    def get_input_embeddings(self):
        return self.words

    def get_output_embeddings(self):
        return self.head

    def model(self, *, inputs_embeds, use_cache, cache=None):
        self.calls.append((cache, inputs_embeds.shape[1]))
        hidden = inputs_embeds.cumsum(1)
        if cache is not None:
            hidden[..., 1] = 1
        return SimpleNamespace(last_hidden_state=hidden, cache=1 if use_cache else None)

    def head(self, states):
        logits = states.new_full((len(states), api.STOP + 1), -100)
        logits[:, 65] = states[:, 0]
        logits[:, 66] = -states[:, 0]
        logits[:, api.STOP] = 40 * states[:, 1] - 20
        return logits


@pytest.mark.parametrize("width", [960, 384, 8])
def test_pack_matches_historical_clock_and_masks_inactive_values(width):
    x = torch.randn(8, 10, width)
    lengths = torch.arange(1, 9)
    valid = torch.arange(10)[None] < lengths[:, None]
    e, q = torch.rand(8, 10), torch.rand(8, 10)
    old, mask = UniformTickChunker(width, stride=4).pack(x, valid, e, q)
    x[~valid], e[~valid], q[~valid] = float("nan"), float("inf"), -1
    packed = api.pack(x, lengths, e, q)
    assert torch.equal(mask, packed.valid)
    assert not packed.values[~mask].any()
    assert torch.equal(old[..., :width], packed.values[..., :width])
    assert torch.equal(old[..., -4:], packed.values[..., -4:])
    assert not packed.values[..., width:-4].any()


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 9])
def test_incremental_full_prefix_and_tick_boundaries(n):
    wave = np.repeat(np.arange(1, n + 1, dtype=np.float32), 1280)
    turn = api.Utterance(Listener())
    assert turn.push(wave[:1279]) is None
    assert turn.tick_count == 0
    ready = turn.push(np.r_[wave[1279:], np.ones(91, np.float32)])
    final = turn.finish()
    assert turn.tail_samples == 91 and turn.tick_count == n
    assert final.counts().item() == (n + 3) // 4
    assert final.values[0, -1, -4].item() == pytest.approx(n * 0.08)
    assert final.values[0, -1, -3].item() == pytest.approx(((n - 1) % 4 + 1) * 0.08)
    assert final.values[0, 0, 0].item() == pytest.approx((min(4, n) + 3) / 4)
    if n < 4:
        assert ready is None
    else:
        assert torch.equal(ready.values, final.values[:, :n // 4])
    assert torch.equal(turn.score_slots().values[..., -4:], final.values[..., -4:])
    assert turn.finish() is final
    with pytest.raises(RuntimeError):
        turn.push(wave)


def test_separate_emissions_have_absolute_clocks_and_no_future_content():
    turn = api.Utterance(Listener())
    first = turn.push(np.ones(5120, np.float32))
    second = turn.push(np.full(5120, 3, np.float32))
    assert first.values[0, 0, 0].item() == 1
    assert second.values[0, 0, -4].item() == pytest.approx(0.64)
    assert torch.equal(torch.cat((first.values, second.values), 1), turn.finish().values)


def test_invalid_ticks_and_incomplete_turn_fail_closed():
    turn = api.Utterance(Listener())
    for bad in (np.zeros(9), np.ones((2, 1), np.float32), np.full(1, np.nan, np.float32)):
        with pytest.raises(ValueError):
            turn.push(bad)
    turn.push(np.zeros(1279, np.float32))
    with pytest.raises(ValueError):
        turn.finish()
    for n in (0, 3, 1.1):
        with pytest.raises(ValueError):
            api.pack(torch.ones(1, 2, 960), torch.tensor([n]), torch.ones(1, 2), torch.ones(1, 2))


def test_equal_utterances_under_padding_and_exact_last_summary():
    x = torch.randn(2, 3, 964)
    valid = torch.tensor([[True, False, False], [True, True, True]])
    x[~valid] = float("nan")
    packed = api.Slots(x, valid)
    model = api.SoftPrefix.from_training(packed)
    assert torch.equal(model.center, x[valid].mean(0))
    chunks, mask = model(packed, closed=False)
    soft, ended = model(packed)
    assert torch.equal(mask, valid)
    assert ended.tolist() == [[True, True, False, False], [True, True, True, True]]
    assert torch.equal(chunks[valid], soft[:, :3][valid])
    assert not soft[~ended].any()
    for i, n in enumerate([1, 3]):
        flat = ((x[i, :n] - model.center) / model.scale).clamp(-6, 6)
        summary = model.summary(torch.cat((flat.mean(0), flat[-1])))
        torch.testing.assert_close(soft[i, n], summary, atol=1e-5, rtol=1e-5)
    assert sum(p.numel() for p in model.parameters()) == 635136
    assert not model.noisy_token.requires_grad


def test_one_utterance_replaces_only_valid_pad_embeddings_and_propagates_gradients():
    x = torch.randn(2, 3, 964, requires_grad=True)
    valid = torch.tensor([[True, False, False], [True, True, True]])
    model = api.SoftPrefix()
    ids = torch.tensor([
        [1, api.START, api.AUDIO, api.AUDIO, api.END, 6, 7, api.PAD],
        [1, api.START, *([api.AUDIO] * 4), api.END, 8],
    ])
    base = torch.randn(2, 8, 1024)
    packed = api.Slots(x, valid)
    actual = model.inject(ids, base, packed)
    soft, mask = model(packed)
    assert torch.equal(actual[ids == api.AUDIO], soft[mask])
    assert torch.equal(actual[ids != api.AUDIO], base[ids != api.AUDIO])
    actual.square().sum().backward()
    assert not x.grad[~valid].any() and x.grad[valid].abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for index, value in ((1, 1), (2, 1), (5, api.AUDIO), (7, api.START)):
        wrong = ids.clone()
        wrong[0, index] = value
        with pytest.raises(ValueError):
            model.inject(wrong, base, packed)
    for mask in ([[True, False, True]], [[False, False, False]], [[1, 1, 1]]):
        with pytest.raises(ValueError):
            model(api.Slots(x[:1], torch.tensor(mask)))


def test_full_vocab_greedy_reply_depends_on_audio_with_same_words_and_clock():
    model = api.SoftPrefix().eval()
    with torch.no_grad():
        model.chunk[0].weight.zero_()
        model.chunk[0].weight[0, 0] = 1
        model.chunk[0].bias.zero_()
        model.chunk[-1].weight.zero_()
        model.chunk[-1].weight[0, 0] = 1
        model.summary[-1].weight.zero_()
    lm = TinyLanguage().eval()
    answers = []
    for sign in (1, -1):
        turn = api.Utterance(Listener())
        turn.push(np.full(1280, sign, np.float32))
        answers.append(api.reply(lm, Vocab(), model, turn, system_prompt="Listen.", history=[], user_text="Okay."))
    assert [r.text for r in answers] == ["A", "B"]
    assert all(r.audio_tokens == 2 and r.stopped and r.token_ids[-1] == api.STOP for r in answers)
    assert [x[0] for x in lm.calls] == [None, 1, None, 1]


def test_changed_template_or_manual_marker_rejected():
    class BadTemplate(Vocab):
        def apply_chat_template(self, messages, **kwargs):
            result = super().apply_chat_template(messages, **kwargs)
            return result.replace("<|audio_start|>", "extra<|audio_start|>")

    with pytest.raises(ValueError):
        api.render(BadTemplate(), "Listen.", [], "Okay.", 3)
    with pytest.raises(ValueError):
        api.render(Vocab(), "Listen.", [], "I said <|audio_pad|>.", 3)


def test_checkpoint_authentication_and_no_cross_arm_load(tmp_path):
    path = tmp_path / "test.pt"
    model = api.SoftPrefix()
    torch.save({"state": model.state_dict(), "arm": "g960", "plan": api.PLAN_SHA}, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = api.load_prefix(path, sha)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    assert torch.equal(loaded.chunk[0].weight, model.chunk[0].weight)
    with pytest.raises(ValueError):
        api.load_prefix(path, sha, arm="g8")
    torch.save({"state": model.state_dict(), "arm": "g8", "plan": api.PLAN_SHA}, path)
    control = api.load_prefix(path, hashlib.sha256(path.read_bytes()).hexdigest(), arm="g8")
    with pytest.raises(ValueError, match="native listener"):
        api.reply(TinyLanguage().eval(), Vocab(), control, api.Utterance(Listener()),
                  system_prompt="Listen.", history=[], user_text="Okay.")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        api.load_prefix(path, sha)
