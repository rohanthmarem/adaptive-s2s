import numpy as np
import pytest
import torch
from torch import nn

from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from inkling_duplex.qwen_audio_bridge import BridgeConfig, Qwen35AudioBridge
from inkling_duplex.qwen_audio_runtime import (
    EndpointBufferedQwenAudio,
    render_audio_prompt,
)


class Tokenizer:
    def get_vocab(self):
        return {"<|audio_start|>": 131, "<|audio_pad|>": 132, "<|audio_end|>": 133}

    def apply_chat_template(self, messages, **kwargs):
        return "|".join(turn["content"] for turn in messages) + "|reply"

    def encode(self, text, **kwargs):
        return [ord(x) for x in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids)


class MemoryLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(140, 16)

    def get_input_embeddings(self):
        return self.table

    def generate(self, inputs_embeds, attention_mask, **kwargs):
        self.last = inputs_embeds
        assert inputs_embeds.shape[:2] == attention_mask.shape
        return torch.tensor([[111, 107]])


def test_exact_virtual_tokens_from_live_ticks_and_text_only_reset(monkeypatch):
    runtime = AffectRuntime(
        StreamingAffect(EncoderConfig(width=32, layers=2, dropout=0)).eval()
    )
    cfg = BridgeConfig(
        encoder_width=32,
        llm_dim=16,
        projector_hidden=12,
        audio_start_id=131,
        audio_pad_id=132,
        audio_end_id=133,
    )
    stream = runtime.stream()
    audio = np.random.default_rng(33).normal(0, 0.1, 1280 * 9 + 39).astype("f")
    stream.complete(audio)
    lm = MemoryLM()
    bridge = Qwen35AudioBridge(cfg).eval()
    endpoint = EndpointBufferedQwenAudio(lm, Tokenizer(), bridge, system_prompt="s")
    endpoint.push_audio(audio[:512])
    endpoint.push_audio(audio[512:])
    monkeypatch.setattr(runtime.model, "encode", None)
    turn = endpoint.finalize_turn([], "yes", stream=stream)
    assert (
        turn.num_audio_tokens == 3
        and turn.text == "ok"
        and turn.buffered_samples == len(audio)
    )
    expected = bridge.encode_chunks(
        stream.bridge_ticks().hidden[None],
        energy=stream.bridge_ticks().energy[None],
        snr=stream.bridge_ticks().quality[None],
    )[0]
    torch.testing.assert_close(lm.last[:, 3:6], expected)
    endpoint.push_audio(audio[:170])
    short = endpoint.finalize_turn([], "yes", stream=runtime.stream())
    assert short.num_audio_tokens == 0
    plain = endpoint.finalize_turn([], "yes")
    assert plain.buffered_samples == 0 and plain.num_audio_tokens == 0
    torch.testing.assert_close(
        lm.last, lm.table(torch.tensor([list(map(ord, "s|yes|reply"))]))
    )


def test_cannot_put_soft_tokens_in_history_or_mistake_ordinary_text_for_audio():
    tok = Tokenizer()
    kwargs = {
        "system_prompt": "s",
        "history": [{"role": "user", "text": "old"}],
        "user_text": "now",
    }
    prompt = render_audio_prompt(tok, **kwargs, num_audio_tokens=2)
    assert prompt == [*map(ord, "s|old|"), 131, 132, 132, 133, *map(ord, "now|reply")]
    for word in ("__PHASE6_AUDIO_SLOT__", "<|audio_pad|>", "<|audio_end|>"):
        with pytest.raises(ValueError):
            render_audio_prompt(
                tok, **{**kwargs, "user_text": word}, num_audio_tokens=2
            )
        with pytest.raises(ValueError):
            render_audio_prompt(
                tok,
                **{**kwargs, "history": [{"role": "user", "text": word}]},
                num_audio_tokens=2,
            )
