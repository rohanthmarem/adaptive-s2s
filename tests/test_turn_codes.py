from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_s2s.turn_codes import TurnCodec, TurnStream
from adaptive_s2s.utterance_tokens import ProductVocabulary, equal_time_slots


def vocabulary(seed=4):
    rng = np.random.default_rng(seed)
    return ProductVocabulary(
        np.zeros(16, "f"),
        np.ones(16, "f"),
        rng.permutation(16),
        rng.normal(size=(8, 128, 2)).astype("f"),
    )


class Ticks:
    tick_samples = 1280

    def __init__(self):
        self.frames = []

    def push(self, audio):
        assert audio.shape == (self.tick_samples,)
        self.frames.append(audio.copy())

    def bridge_ticks(self):
        return SimpleNamespace(hidden=np.array(self.frames)[:, ::80])


class Runtime:
    @staticmethod
    def stream():
        return Ticks()


def test_codes_cover_all_seven_bit_values_and_fit_in_a_single_record():
    codec = TurnCodec(vocabulary())
    for offset in (0, 64):
        ids = np.arange(offset, offset + 64, dtype="u1").reshape(8, 8)
        packed = codec.pack(ids)
        assert type(packed) is bytes and len(packed) == 64
        actual = codec.unpack(packed)
        np.testing.assert_array_equal(ids, actual)
        assert actual.flags.c_contiguous and actual.dtype == np.uint8


def test_packet_refuses_a_different_codebook_or_damaged_payload():
    codec = TurnCodec(vocabulary())
    packed = codec.pack(np.zeros((8, 8), "u1"))
    with pytest.raises(ValueError):
        TurnCodec(vocabulary(5)).unpack(packed)
    for pos in range(64):
        bad = bytearray(packed)
        bad[pos] ^= 1
        with pytest.raises(ValueError):
            codec.unpack(bytes(bad))
    for bad in (packed[1:], bytes(65), None, packed.hex()):
        with pytest.raises(ValueError):
            codec.unpack(bad)


def test_ids_must_be_exact_and_match_the_field_layout():
    codec = TurnCodec(vocabulary())
    for bad in (np.zeros((8, 8)), np.zeros(64, "u1"), np.full((8, 8), 128, "u1")):
        with pytest.raises(ValueError):
            codec.pack(bad)
    for bad in (np.ones((1, 14)), np.full((2, 16), np.nan), np.zeros((0, 16))):
        with pytest.raises(ValueError):
            codec.encode(bad)
    v = vocabulary()
    with pytest.raises(ValueError):
        TurnCodec(ProductVocabulary(v.mean, v.scale, v.permutation, v.vectors[:, :64]))


def test_serialization_follows_complete_ticks_and_a_single_final_pad():
    codec = TurnCodec(vocabulary())
    rng = np.random.default_rng(828)
    for n in (1280, 1281, 13921, 40960):
        pcm = rng.normal(size=n).astype("f")
        padded = np.pad(pcm, (0, -n % 1280)).reshape(-1, 1280)
        slots = equal_time_slots(padded[:, ::80], [len(padded)], 8)[0]
        expected = codec.pack(vocabulary().encode(slots))
        for width in (1, 510, 512, 1280, 1600, n + 9):
            stream = TurnStream(Runtime(), codec)
            for begin in range(0, n, width):
                page = pcm[begin : begin + width].copy()
                stream.push(page)
                page.fill(0)
            assert stream.pending == n % 1280
            assert stream.finish() == expected
            assert stream.pending == 0
            with pytest.raises(ValueError):
                stream.finish()


def test_rejection_clears_the_turn_and_never_appends_old_audio():
    codec = TurnCodec(vocabulary())
    stream = TurnStream(Runtime(), codec)
    x = np.linspace(-0.74, 0.73, 4257).astype("f")
    stream.push(x)
    control = stream.finish()
    for invalid in (np.zeros((2, 400)), np.ones(6, "i2"), np.array([np.nan]), np.array([np.inf])):
        stream.push(-x)
        with pytest.raises(ValueError):
            stream.push(invalid)
        assert not stream.pending
        stream.push(x)
        assert stream.finish() == control
    for malformed in (np.zeros(2247, "f"), x[:1279]):
        stream.push(malformed)
        with pytest.raises(ValueError):
            stream.finish()
        stream.push(x)
        assert stream.finish() == control
    stream.push(-x)
    stream.reset()
    stream.push(x)
    assert stream.finish() == control
