import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
from test_reasoning_softprefix import Listener, Vocab

from inkling_duplex import prefix_reply as api
from inkling_duplex import prefix_reply_apple as apple
from inkling_duplex import reasoning_softprefix as p97
from inkling_duplex import tone_attention_apple as native
from inkling_duplex.endpoint_audio import EndpointAudio
from inkling_duplex.phrase_delivery import speak
from scripts import reasoning_prefix_reply as cli
from scripts.v6_tone_reply import recognize


class Recognizer:
    def __init__(self, text="Any news?"):
        self.text = text
        self.closed = False

    def begin(self):
        self.buffer = []
        return SimpleNamespace(
            push=lambda block: self.buffer.extend(block),
            finish=lambda: SimpleNamespace(status="ok", speech=SimpleNamespace(text=self.text)),
            cancel=self.buffer.clear,
        )

    def close(self):
        self.closed = True


def wave(ticks=5, tail=977):
    return np.linspace(-0.2, 0.5, ticks * p97.SAMPLES + tail, dtype=np.float32)


@pytest.mark.parametrize("ticks,tail", [(1, 0), (3, 71), (4, 0), (5, 1279), (10, 3)])
def test_joint_exact_ticks_tail_and_irregular_replay(ticks, tail):
    reader = Recognizer()
    clock = api.JointInput(Listener()).attach(reader)
    x = wave(ticks, tail)
    turn, timing = recognize(clock, x)
    np.testing.assert_array_equal(reader.buffer, x)
    row = {}
    slots = clock.take(turn, row, audit=True)
    assert row["ticks"] == ticks and row["ignored_tail_samples"] == tail
    assert timing["blocks"] == ticks + bool(tail)
    assert slots.values.shape == (1, (ticks + 3) // 4, 964)
    assert slots.values[0, -1, -4].item() == pytest.approx(0.08 * ticks)
    assert slots.values[0, -1, -3].item() == pytest.approx(0.08 * (ticks % 4 or 4))
    assert row["listener_reset_equal"] and row["input_pcm_sha256"] == hashlib.sha256(x).hexdigest()
    with pytest.raises(ValueError):
        clock.take(turn, {})
    clock.close()
    assert reader.closed


def test_cancel_or_mismatch_consumes_and_cannot_replay_into_new_turn():
    source = api.JointInput(Listener()).attach(Recognizer())
    old = source.begin()
    old.push(wave())
    old.cancel()
    x = wave(1, 5)
    turn, _ = recognize(source, x)
    with pytest.raises(RuntimeError):
        old.finish()
    assert source.take(turn, {}).size(1) == 1
    for data, words in ((-x, turn.text), (x, "replaced")):
        recognize(source, x)
        with pytest.raises(ValueError, match="do not match"):
            source.take(EndpointAudio.capture(data, words, []), {})
        with pytest.raises(ValueError, match="unconsumed"):
            source.take(turn, {})
    with pytest.raises(ValueError, match="complete"):
        recognize(source, wave(0, 1279))
    turn, _ = recognize(source, x)
    source.close()
    with pytest.raises(ValueError):
        source.take(turn, {})


@pytest.mark.parametrize("text", ["", "  ", "<|audio_pad|>", "[AUDIO]", "<audio/>", "<think>x</think>"])
def test_reject_empty_or_reserved_asr(text):
    source = api.JointInput(None).attach(Recognizer(text))
    with pytest.raises(ValueError):
        turn, _ = recognize(source, wave())
        source.take(turn, {})


def arrays():
    return SimpleNamespace(
        array=np.array, float32=np.float32, float16=np.float16, int32=np.int32, clip=np.clip,
        mean=np.mean, concatenate=np.concatenate, eval=lambda *xs: None, isfinite=np.isfinite,
        all=np.all, argmax=np.argmax, rsqrt=lambda x: 1 / np.sqrt(x),
        erf=np.vectorize(math.erf, otypes=[np.float32]),
    )


def synthetic_slots():
    x = torch.linspace(-9, 8, 3 * 964).reshape(1, 3, 964)
    return p97.Slots(x, torch.ones(1, 3, dtype=torch.bool))


def projector():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(107)
        model = p97.SoftPrefix().eval().requires_grad_(False)
        model.center.copy_(torch.linspace(-1, 1, 964))
        model.scale.copy_(torch.linspace(0.05, 2, 964))
    return model


def test_native_projection_mean_last_identity_and_perturbations():
    mx, slots, model = arrays(), synthetic_slots(), projector()
    prompt = [10, p97.START, *([p97.AUDIO] * 4), p97.END, 38]
    pos = apple._span(prompt, slots)
    base = np.full((1, len(prompt), 1024), 0.02, np.float16)
    params = {k: v.numpy() for k, v in model.state_dict().items()}
    values = apple.project(mx, params, slots.values.numpy())
    merged = apple._inject(mx, base, values, pos)
    report = apple.audit_projection(model, slots, prompt, base, values, merged)
    assert report["untouched_rows"] == 4
    assert np.array_equal(merged[:, pos:pos + 4], values.astype(np.float16))
    assert not np.array_equal(values[:, -1], values[:, -2])
    for row in (0, pos, pos + 3, -1):
        wrong = merged.copy()
        wrong[0, row, 0] += 0.5
        with pytest.raises(ValueError, match="mismatch"):
            apple.audit_projection(model, slots, prompt, base, values, wrong)
    with pytest.raises(ValueError, match="mismatch"):
        apple.audit_projection(model, slots, prompt, base, values + 0.01, merged)
    with pytest.raises(ValueError):
        apple._inject(mx, base, values * 0, pos)


def test_no_placeholders_or_padded_empty_and_misaligned_audio():
    slots = synthetic_slots()
    for prompt in ([5], [p97.START, p97.END, 3], [p97.AUDIO, 4],
                   [p97.START, p97.AUDIO, p97.END, 1],
                   [p97.START, p97.AUDIO, 5, p97.AUDIO, p97.AUDIO, p97.AUDIO, p97.END, 4],
                   [*([p97.AUDIO] * 4), p97.END, p97.START], [p97.PAD]):
        with pytest.raises(ValueError):
            apple._span(prompt, slots)
        if prompt != [5]:
            with pytest.raises(ValueError):
                apple._span(prompt, None)
    assert apple._span([5], None) is None
    with pytest.raises(ValueError):
        apple._span([p97.START, p97.AUDIO, p97.AUDIO, p97.AUDIO, p97.END, 1],
                    p97.Slots(slots.values, torch.tensor([[True, True, False]])))


class Decoder:
    def __init__(self, *, corrupt=False, first=None):
        self.calls, self.caches = [], []
        self.corrupt, self.first = corrupt, first
        self.text = SimpleNamespace(make_cache=self.new_cache)
        self.backbone = SimpleNamespace(embed_tokens=lambda ids: np.full((*ids.shape, 1024), 0.1, np.float16))

    def new_cache(self):
        cache = [0]
        self.caches.append(cache)
        return cache

    def advance(self, ids, cache, embeddings):
        self.calls.append((ids.tolist()[0], embeddings is not None))
        continuation = bool(cache[0])
        cache[0] += ids.shape[1]
        if continuation or ids[0, -1] in (65, 66):
            token = 70 if self.corrupt and continuation else p97.STOP
        elif self.first is not None:
            token = self.first
        else:
            token = 65 if embeddings is None else 66
        logits = np.zeros((1, apple.VOCAB), np.float16)
        logits[0, token] = 1
        return logits


def engine(monkeypatch, decoder, audio=True):
    monkeypatch.setattr(native, "require_precision", lambda: None)
    monkeypatch.setattr(native, "_runtime", lambda: (arrays(), None))
    monkeypatch.setattr(native, "_check_decoder", lambda *args: None)
    return apple.PrefixDecoder(decoder, projector() if audio else None)


def test_last_vocabulary_entry_blocked_without_feedback_and_cache_failure(monkeypatch):
    special = Decoder(first=apple.VOCAB - 1)
    output = engine(monkeypatch, special, False).generate([12], None, frozenset())
    assert output.token_ids == (apple.VOCAB - 1,) and len(special.calls) == 1
    assert special.caches == [[]]
    bad = Decoder(corrupt=True)
    with pytest.raises(ValueError, match="full-prefix"):
        engine(monkeypatch, bad, False).generate([12], None, frozenset(), audit=True)
    assert bad.caches[0] == []
    for invalid in (np.zeros((1, 1024), np.float16), np.full((1, apple.VOCAB), np.nan, np.float16)):
        with pytest.raises((ValueError, FloatingPointError)):
            apple._decision(arrays(), invalid)


@pytest.mark.parametrize("changed", [2, 3])
def test_contamination_in_text_bypass_or_audio_replay_aborts_before_speech(changed):
    outputs = iter(apple.Generation((token, p97.STOP), {})
                   for token in ([65, 66, 67, 66] if changed == 2 else [65, 66, 65, 67]))
    generator = SimpleNamespace(generate=lambda *args, **kwargs: next(outputs))
    source = api.JointInput(Listener()).attach(Recognizer())
    turn, _ = recognize(source, wave())
    vocab = Vocab()
    vocab.all_special_ids = list(vocab.markers.values())
    with ThreadPoolExecutor(1) as worker:
        agent = api.PrefixReplies(worker, source, generator, vocab, "Help.", control="audio", audit=True)
        voice = SimpleNamespace(synthesize=lambda _: pytest.fail("contaminated TTS"))
        with pytest.raises(api.AuditMismatch):
            speak(agent, turn, voice, lambda: True, mode="complete")
    assert agent.measurements[0]["audit_failure"]["check"]


@pytest.mark.parametrize("control", ["audio", "text"])
def test_joint_full_chain_and_exact_replay_contract(control, monkeypatch, tmp_path):
    decoder = Decoder()
    use_audio = control == "audio"
    generator = engine(monkeypatch, decoder, use_audio)
    vocab = Vocab()
    vocab.all_special_ids = list(vocab.markers.values())
    source = api.JointInput(Listener() if use_audio else None).attach(Recognizer())
    turn, timing = recognize(source, wave())
    spoken = []

    def synthesize(text):
        spoken.append(text)
        return np.ones(90, dtype=np.float32) / 8

    with ThreadPoolExecutor(1) as worker:
        agent = api.PrefixReplies(worker, source, generator, vocab, "Help.", control=control, audit=True)
        ready = speak(agent, turn, SimpleNamespace(synthesize=synthesize), lambda: True, mode="complete")
    (row,) = agent.measurements
    expected = ord("B" if use_audio else "A")
    assert spoken == [chr(expected)]
    assert row["token_sha256"] == hashlib.sha256(np.array([expected, p97.STOP], dtype="<i8")).hexdigest()
    assert row["cache_steps"] == 2 and row["cache_logit_max_abs"] == 0
    assert row["decoder_reset_equal"] and row["audio_tokens"] == (3 if use_audio else 0)
    assert row["first_token_s"] <= row["first_phrase_s"]
    if use_audio:
        assert row["listener_reset_equal"] and row["text_reset_equal"]
        assert [injected for _, injected in decoder.calls] == [
            False, False, True, True, False, True, False, False, True, False,
        ]
    else:
        assert all(p97.AUDIO not in ids and not flag for ids, flag in decoder.calls)
    timing = dict(timing=timing, delivery=ready.metrics, samples=len(ready.samples), rate=24000)
    sf.write(tmp_path / "reply.wav", ready.samples, 24000, subtype="FLOAT")
    info = dict(cli.CONTRACT, request=row, timing=timing, g960="c" * 64, scientific_gate=False,
                startup_s=0.2, isolated_s=ready.metrics["wall_s"] + 0.2, pins={}, binding="f" * 64,
                pid=os.getpid() + 1, error=None, control=control, audit=True, latency_eligible=False)
    proof = cli.validate(info, tmp_path)
    info.update(audio=proof["audio"], startup_s=1.1)
    (tmp_path / "model.json").write_text(json.dumps(info))
    assert cli.compare(tmp_path, proof)["exact"]
    with pytest.raises(ValueError):
        cli.compare(tmp_path, proof | {"g960": "a" * 64})
    for key in ("token_sha256", "asr_sha256", "input_pcm_sha256", "approved_sha256"):
        changed = proof | {"request": proof["request"] | {key: "f" * 64}}
        with pytest.raises(ValueError):
            cli.compare(tmp_path, changed)
    sf.write(tmp_path / "reply.wav", -ready.samples, 24000, subtype="FLOAT")
    with pytest.raises(ValueError):
        cli.compare(tmp_path, proof)


@pytest.mark.parametrize("tokens", [
    (p97.STOP,), (p97.AUDIO,), (p97.START,), (apple.VOCAB - 1,), (65,) * 40,
    (*map(ord, "<|audio_pad|>"), p97.STOP), (*map(ord, "[audio]"), p97.STOP),
    (*map(ord, "<think>"), p97.STOP), (*map(ord, "    "), p97.STOP),
])
def test_no_tts_on_stop_only_incomplete_or_control_output(tokens):
    model = SimpleNamespace(generate=lambda *a, **k: apple.Generation(tokens, {"decoder_first_s": 0.0}))
    vocab = Vocab()
    vocab.all_special_ids = list(vocab.markers.values())
    source = api.JointInput(None).attach(Recognizer())
    turn, _ = recognize(source, wave())
    voice = SimpleNamespace(synthesize=lambda _: pytest.fail("unapproved TTS"))
    with ThreadPoolExecutor(1) as worker:
        agent = api.PrefixReplies(worker, source, model, vocab, "Help.", control="text", audit=False)
        result = speak(agent, turn, voice, lambda: True, mode="complete")
    assert not result.samples.size and result.metrics["synth_count"] == 0
    assert agent.measurements[0]["status"] in ("blocked", "incomplete")
