from pathlib import Path

import pytest
import torch

from adaptive_s2s.acoustic_tokens import AcousticUnits
from adaptive_s2s.affect_runtime import AffectRuntime
from adaptive_s2s.streaming_affect import EncoderConfig, StreamingAffect
from adaptive_s2s.types import Word


def runtime():
    with torch.random.fork_rng():
        torch.manual_seed(30)
        model = StreamingAffect(EncoderConfig(width=32, layers=2, pool_width=24))
        torch.nn.init.normal_(model.pool.adapter.down.weight, std=0.1)
        units = AcousticUnits(torch.eye(32), torch.zeros(32), lag=2)
        return AffectRuntime(model, {"temperature": 1.5, "listener_weight": 0.3}, units=units)


def test_trailing_affect_uses_only_finished_acoustic_frames():
    encoder = runtime()
    hidden = torch.randn(101, 32)
    words = [Word("a", 0, 0.070), Word("wait", 0.11, 0.64), Word("okay", 2.02, 3.11),
             Word("later", 7.98, 8.2), Word("outside", 8.21, 8.33)]
    data = encoder.timeline(hidden, words, encoder.units)
    assert "affect" not in data["words"][0]
    assert "affect" not in data["words"][-1]
    for i, start, end in [(1, 0, 8), (2, 6, 38), (3, 69, 101)]:
        field = data["words"][i]["affect"]
        assert field["pool_start_ms"] == 80 * start and field["pool_end_ms"] == 80 * end
        assert field["pool_end_ms"] <= 1000 * words[i].end
        expected = encoder.predict(hidden[None, start:end])
        assert field["probs"] == pytest.approx(expected["probs"], abs=1e-6)
    hidden[38:] = 100
    prefix = encoder.timeline(hidden, words[:3], encoder.units)["words"]
    assert prefix[2]["affect"]["probs"] == pytest.approx(data["words"][2]["affect"]["probs"], abs=1e-6)


def test_word_affect_skips_empty_ranges():
    encoder = runtime()
    assert not encoder.timeline(torch.empty((0, 32)), [], encoder.units)["words"]
    words = [Word("a", 0.41, 0.46)]
    no_tick = encoder.timeline(torch.randn(18, 32), words, encoder.units)
    assert "affect" not in no_tick["words"][0]
    with pytest.raises(ValueError):
        encoder.window_probabilities(torch.randn(18, 32), [(5, 5)])


def test_sequences_preserve_the_same_speaker_and_words(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_local_affect import sequences

    rows = [{"id": str(i), "speaker": i // 8, "corpus": "cremad", "text": str(i % 2),
             "label_idx": (i // 2) % 2, "split": "validation"} for i in range(16)]
    rows.append(rows[0] | {"id": "secret", "split": "test"})
    forward = list(sequences(rows, "validation"))
    assert forward == list(sequences(rows, "validation"))
    assert len(forward) == 8
    for seq, reverse in zip(forward[0::2], forward[1::2], strict=True):
        assert reverse == seq[::-1]
        assert len({(rows[i]["speaker"], rows[i]["text"]) for i in seq}) == 1
        assert "secret" not in [rows[i]["id"] for i in seq]


def test_local_replay_does_not_read_after_query_or_use_clip_identity(monkeypatch):
    import numpy as np

    from adaptive_s2s.delivery_model import SAMPLES

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_local_affect import replay

    waveform = np.random.default_rng(423).normal(0, 0.1, SAMPLES * 65).astype(np.float32)
    encoder = runtime()
    wave = waveform.copy()
    wave[10 * SAMPLES:15 * SAMPLES] = 0
    wave[30 * SAMPLES:33 * SAMPLES] = 0
    wave[44 * SAMPLES:] = 0
    reference = replay(encoder, wave[:43 * SAMPLES], [1, 24, 43])
    test = replay(encoder, wave, [1, 24, 43, 65])
    for key in reference:
        torch.testing.assert_close(reference[key], test[key][:3], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(test[key].sum(-1), torch.ones(4))
    for key, start in [("fresh_32", 11), ("fresh_48", 0), ("periodic_32", 16), ("pause_48", 31)]:
        short = encoder.stream().complete(wave[start*SAMPLES:43*SAMPLES])
        expected = short.predict(43 - start)["probs"]
        assert list(expected.values()) == pytest.approx(test[key][2].tolist(), abs=1e-5)


@pytest.mark.parametrize("chunk", [1, 7, 89])
def test_rolling_words_and_units_match_independent_causal_windows(chunk):
    import numpy as np

    from adaptive_s2s.delivery_model import SAMPLES
    from adaptive_s2s.rolling_affect import RollingAffect

    model = runtime()
    stream = RollingAffect(model)
    signal = np.random.default_rng(32).normal(0, 0.1, SAMPLES * 89).astype(np.float32)
    checkpoints = [1, 16, 17, 32, 33, 36, 48, 49, 64, 65, 80, 89]
    words = [Word("test", (t - 1) * 0.08, t * 0.08) for t in checkpoints]
    assert not stream.timeline([], model.units)["tokens"]
    for offset in range(0, len(signal), chunk * SAMPLES):
        stream.push(signal[offset:offset + chunk * SAMPLES])
        assert len(stream.active) <= 2
        assert all(lane.samples <= 32 * SAMPLES for lane in stream.active)
    data = stream.timeline(words, model.units)
    assert [t["available_ms"] for t in data["tokens"]] == [t * 80 for t in range(3, 90)]
    for step, word in zip(checkpoints, data["words"], strict=True):
        start = max(0, (step - 17) // 16 * 16)
        prefix = model.stream().complete(signal[start * SAMPLES:step * SAMPLES])
        wanted = prefix.predict(step - start)
        assert word["affect"]["pool_start_ms"] == start * 80
        assert word["affect"]["pool_end_ms"] == step * 80
        assert word["affect"]["probs"] == pytest.approx(wanted["probs"], abs=2e-5)
        if step > 2:
            tok = data["tokens"][step - 3]
            unit = model.units.decode(prefix.segments[0][0])[-1]
            assert (tok["speech_id"], tok["delivery_id"]) == (unit.speech_id, unit.delivery_id)
            assert tok["delivery_maxprob"] == pytest.approx(unit.delivery_maxprob, abs=2e-5)


def test_rolling_continues_after_reading_partial_transcript():
    import numpy as np

    from adaptive_s2s.delivery_model import SAMPLES
    from adaptive_s2s.rolling_affect import RollingAffect

    model = runtime()
    stream = RollingAffect(model)
    with pytest.raises(ValueError):
        stream.push(np.ones(SAMPLES - 1, dtype=np.float32))
    words = [Word("a", 0.02, 0.07), Word("b", 1.83, 2.56)]
    stream.push(np.zeros(SAMPLES * 32, dtype=np.float32))
    prefix = stream.timeline(words, model.units)
    assert "affect" not in prefix["words"][0]
    stream.push(np.ones(SAMPLES * 16, dtype=np.float32))
    full = stream.timeline(words, model.units)
    assert prefix["words"] == full["words"]
    assert prefix["tokens"] == full["tokens"][:30]


def test_tokenizer_preserves_recognizer_words_and_reports_delayed_tail(monkeypatch):
    import numpy as np

    from adaptive_s2s.delivery_model import SAMPLES
    from adaptive_s2s.types import Transcript

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v6_tokens import tokenize

    model = runtime()
    monkeypatch.setattr(AffectRuntime, "load", lambda path: model)
    transcript = Transcript("Hello", [Word("Hello", 2.02, 2.8, 0.61)], "locked")
    audio = np.random.default_rng(111).normal(0, 0.1, SAMPLES * 47 + SAMPLES // 2).astype(np.float32)
    for context in ["turn", "rolling"]:
        result = tokenize(audio, None, transcript, chunk=19, context=context)
        assert result["uncovered_tail_ms"] == 200
        assert len(result["tokens"]) == 45 and result["text"] == "Hello"
        word = result["words"][0]
        assert word["prob"] == 0.61
        assert word["affect"]["pool_start_ms"] == (16 if context == "rolling" else 3) * 80
        assert word["affect"]["pool_end_ms"] == 2800
        assert any(t["word_index"] == 0 for t in result["tokens"])
    with pytest.raises(ValueError):
        tokenize(audio, None, context="unknown")
