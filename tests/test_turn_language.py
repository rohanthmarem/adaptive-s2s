import numpy as np
import pytest
import torch
from torch import nn

from adaptive_s2s.turn_codes import TurnCodec
from adaptive_s2s.utterance_tokens import ProductVocabulary
from inkling_duplex.turn_language import TurnPrefix, reply_tokens
from inkling_duplex.utterance_bridge import SlotConfig, UtteranceBridge


class FakeText:
    all_special_ids = (0, 1, 10, 11, 12, 13)

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [0] if text == "reserved" else [7] * len(text)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return messages[-1]["content"]


def make(seed=256):
    rng = np.random.default_rng(seed)
    vocab = ProductVocabulary(
        rng.normal(size=16).astype("f"),
        rng.uniform(0.1, 2, 16).astype("f"),
        rng.permutation(16),
        rng.normal(size=(8, 128, 2)).astype("f"),
    )
    data = rng.integers(0, 128, (2, 8, 8), dtype=np.uint8)
    bridge = UtteranceBridge.create(
        SlotConfig(16, 8, 6, 8, 11), torch.from_numpy(data), vocab, 0.02
    ).eval()
    codec = TurnCodec(vocab)
    return TurnPrefix(codec, bridge), [codec.pack(x) for x in data]


def test_separate_prompts_and_values():
    prefix, packets = make()
    prompt = {"tokenizer": FakeText(), "system": "A", "text": "음", "audio_ids": (10, 11, 12)}
    audio = reply_tokens(**prompt, count=8, limit=128)
    text = reply_tokens(**prompt, count=0, limit=128)
    assert audio.tolist() == [[10] + [11] * 8 + [12, 7]]
    assert text.tolist() == [[7]]
    left, right = [prefix.inputs(x, "audio") for x in packets]
    assert not torch.equal(left["slots"], right["slots"])
    assert not torch.equal(left["bridge"](left["slots"]), right["bridge"](right["slots"]))
    for packet in packets:
        assert prefix.inputs(packet, "text") == {"bridge": None, "slots": None, "zero": False}
    zero = [prefix.inputs(x, "zero") for x in packets]
    assert zero[0]["zero"] and not left["zero"]
    assert torch.equal(*[x["bridge"](x["slots"], zero=x["zero"]) for x in zero])


def test_incompatible_weights_and_malformed_packets():
    prefix, packets = make()
    other, _ = make(57)
    with pytest.raises(ValueError, match="vocabulary"):
        TurnPrefix(prefix.codec, other.bridge)
    with pytest.raises(ValueError, match="vocabulary"):
        other.inputs(packets[0], "audio")
    with pytest.raises(ValueError):
        prefix.inputs(packets[0], "extra")
    with pytest.raises(ValueError):
        prefix.inputs(packets[1][:-1], "text")
    with torch.no_grad():
        prefix.bridge.vectors[1, 5, 1] += 1
    with pytest.raises(ValueError, match="vocabulary"):
        TurnPrefix(prefix.codec, prefix.bridge)


@pytest.mark.parametrize(
    "text",
    ["", "  ", "reserved", "<|audio_pad|>", "<|im_end|>", "__PHASE6_AUDIO_SLOT__", "가" * 129],
)
def test_reserved_and_unbounded_words_fail_before_forward(text):
    with pytest.raises(ValueError):
        reply_tokens(FakeText(), "test", text, (10, 11, 12), 8, 128)


def test_native_unconstrained_prefix_matches_embedding_insertion():
    prefix, packets = make()
    tokens = reply_tokens(FakeText(), "x", "안녕", (10, 11, 12), 8, 128)
    record = prefix.inputs(packets[0], "audio")
    model = nn.Embedding(16, 8)
    hidden = model(tokens)
    new = prefix.bridge.inject(tokens, hidden, record["slots"])
    torch.testing.assert_close(new[:, 1:9], prefix.bridge(record["slots"]))
    torch.testing.assert_close(new[:, 9:], hidden[:, 9:])
