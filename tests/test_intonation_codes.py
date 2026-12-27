import numpy as np
import pytest

from adaptive_s2s.intonation_codes import IntonationCodec, curves
from adaptive_s2s.turn_codes import TurnCodec
from adaptive_s2s.utterance_tokens import ProductVocabulary, equal_time_slots


def vocabulary(seed=3):
    rng = np.random.default_rng(seed)
    return ProductVocabulary(
        rng.normal(size=320).astype("f"),
        rng.uniform(0.1, 1, 320).astype("f"),
        rng.permutation(320),
        rng.normal(size=(8, 128, 40)).astype("f"),
    )


def sample(pitch):
    frames = np.zeros((len(pitch), 42), dtype="f")
    voiced = np.isfinite(pitch)
    frames[voiced, 33] = np.asarray(pitch)[voiced] / 9.0
    frames[:, 36] = np.where(voiced, 1.0, -1.0)
    return frames


def test_relative_contours_are_invariant_to_transpose_and_unvoiced_edges():
    melody = np.r_[np.linspace(-4.0, 3.0, 25), np.nan, np.linspace(6.0, -3.0, 30)]
    x = curves(sample(melody))
    assert x.shape == (8, 4) and x.dtype == np.uint8
    assert np.all((x >= 1) & (x < 128))
    assert x[0, 0] < x[-1, 0] and x[0, 1] > x[-1, 1]
    np.testing.assert_array_equal(x, curves(sample(np.r_[np.nan, melody + 7, np.nan, np.nan])))
    assert not np.array_equal(x, curves(sample(melody[::-1])))


def test_unvoiced_flat_and_octave_errors():
    assert not curves(sample([np.nan] * 24)).any()
    np.testing.assert_array_equal(curves(sample([2.0])), np.full((8, 4), 64))
    line = np.full(27, 3.0)
    line[13] -= 12
    np.testing.assert_array_equal(curves(sample(line)), np.full((8, 4), 64))
    line[13:18] = 15
    assert np.any(curves(sample(line)) > 64)


def test_local_medians_ignore_the_middle_and_preserve_final_movement():
    melody = np.r_[np.zeros(25), np.arange(30) / 4, np.linspace(1, 8, 25)]
    before = curves(sample(melody))
    melody[25:55] = np.linspace(-8, 0, 30)
    after = curves(sample(melody))
    np.testing.assert_array_equal(before[:, :2], after[:, :2])
    assert not np.array_equal(before[:, 2:], after[:, 2:])
    assert before[0, 1] < 64 < before[-1, 1]


@pytest.mark.parametrize(
    "frames", [np.empty((0, 42)), np.ones((6, 41)), np.full((3, 42), np.nan), np.ones(42)]
)
def test_invalid_frontend(frames):
    with pytest.raises(ValueError):
        curves(frames)


def test_preserves_four_learned_blocks_and_separates_wire_formats():
    original = vocabulary()
    codec = IntonationCodec(original)
    baseline = TurnCodec(original)
    hidden = np.random.default_rng(5).standard_normal((12, 320)).astype("f")
    frames = sample(np.linspace(-4, 4, 48))
    packet = codec.encode(hidden, frames)
    assert len(packet) == 64
    codes = codec.unpack(packet)
    old_codes = baseline.unpack(baseline.encode(hidden))
    np.testing.assert_array_equal(codes[:, :4], old_codes[:, :4])
    np.testing.assert_array_equal(codes[:, 4:], curves(frames))
    np.testing.assert_array_equal(codes, codec.combine(old_codes, frames))
    assert codec.pack(codes) == packet
    with pytest.raises(ValueError):
        baseline.unpack(packet)
    with pytest.raises(ValueError):
        IntonationCodec(vocabulary(9)).unpack(packet)
    with pytest.raises(ValueError):
        codec.unpack(packet[:40] + bytes([packet[40] ^ 1]) + packet[41:])
    with pytest.raises(ValueError):
        codec.encode(hidden[:-1], frames)
    with pytest.raises(ValueError):
        codec.encode(hidden, frames[:-1])
    decoded = codec.table.decode(codes)
    recovered = original.decode(old_codes)[:, original.permutation[:160]]
    np.testing.assert_array_equal(decoded[:, :160], recovered)
    assert decoded[:, 160:].any() and np.isfinite(decoded).all()
    assert not codec.table.decode(np.zeros((8, 8), np.uint8))[:, 160:].any()
    unchanged = original.encode(equal_time_slots(hidden, [len(hidden)], 8)[0])
    np.testing.assert_array_equal(old_codes, unchanged)


@pytest.mark.parametrize(
    "codes", [np.zeros((8, 7), "B"), np.full((8, 8), 128, "B"), np.zeros((8, 8), "f")]
)
def test_reject_invalid_input_codes(codes):
    with pytest.raises(ValueError):
        IntonationCodec(vocabulary()).combine(codes, sample([0.0, 1.0, 1.0, 3.0]))


def test_packet_binds_the_exact_source_column_assignment():
    a = vocabulary()
    permutation = a.permutation.copy()
    permutation[:2] = permutation[1::-1]
    b = ProductVocabulary(a.mean, a.scale, permutation, a.vectors)
    same = ProductVocabulary(
        a.mean[permutation][np.argsort(a.permutation)],
        a.scale[permutation][np.argsort(a.permutation)],
        a.permutation,
        a.vectors,
    )
    x, y = IntonationCodec(b), IntonationCodec(same)
    assert np.array_equal(x.table.mean, y.table.mean)
    assert x.wire.identity != y.wire.identity


def test_ragged_microphone_chunks_keep_pitch_and_codes_synchronized():
    from types import SimpleNamespace

    import torch

    from adaptive_s2s.causal_prosody import extract_causal_frames
    from adaptive_s2s.intonation_codes import IntonationStream
    from inkling_duplex.turn_language import TurnPrefix
    from inkling_duplex.utterance_bridge import SlotConfig, UtteranceBridge

    class Echo:
        tick_samples = 1280

        def __init__(self):
            self.audio = []

        def push(self, samples):
            self.audio.append(samples.copy())

        def bridge_ticks(self):
            return SimpleNamespace(hidden=np.concatenate(self.audio).reshape(-1, 1280)[:, :320])

    t = np.arange(13031) / 16000.0
    x = (0.5 * np.sin(2 * np.pi * (138 * t + 50 * t**2))).astype("f")
    codec = IntonationCodec(vocabulary())
    padded = np.pad(x, (0, (-len(x)) % 1280))
    frames, _, _ = extract_causal_frames(padded)
    target = codec.encode(padded.reshape(-1, 1280)[:, :320], frames)
    worker = IntonationStream(SimpleNamespace(stream=Echo), codec)
    for n in (137, 512, 1280, 20000):
        for i in range(0, len(x), n):
            worker.push(x[i : i + n])
        assert worker.pending == len(x) % 1280
        assert worker.finish() == target
        assert not worker.pending
        with pytest.raises(ValueError):
            worker.finish()
    worker.push(x[:1000])
    with pytest.raises(ValueError):
        worker.push(np.array([np.nan]))
    assert not worker.pending
    ids = codec.unpack(target)
    bridge = UtteranceBridge.create(
        SlotConfig(width=320, slots=8, hidden=24, embedding=64, pad=7),
        torch.tensor(ids[None]),
        codec.export(),
        0.02,
    )
    prefix = TurnPrefix(codec.wire, bridge)
    info = prefix.inputs(target, "audio")
    np.testing.assert_array_equal(info["slots"].numpy()[0], ids)
    assert info["bridge"](info["slots"]).shape == (1, 8, 64)
