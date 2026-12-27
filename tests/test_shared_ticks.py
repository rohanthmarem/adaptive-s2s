from types import SimpleNamespace

import numpy as np
import pytest


class Features:
    def __init__(self, owner):
        self.audio = []
        self.owner = owner

    def push(self, row):
        self.owner.passes += 1
        self.audio.append(row.copy())

    def bridge_ticks(self):
        value = np.array([a.mean() for a in self.audio], dtype=np.float32)
        return SimpleNamespace(hidden=value[:, None], quality=value + 1, energy=value + 2)


class Decoder:
    def __init__(self):
        self.runtime = self
        self.passes = 0
        self.closed = False
        self.status = "ok"

    def stream(self):
        return Features(self)

    def begin(self):
        self.tail = np.empty(0, np.float32)
        self.samples = 0
        self.features = self.stream()
        return self

    def push(self, block):
        self.samples += len(block)
        self.tail = np.concatenate([self.tail, block])
        while len(self.tail) >= 1280:
            self.features.push(self.tail[:1280])
            self.tail = self.tail[1280:]

    def finish_text(self):
        return "Please."

    def finish(self):
        self.cancel()
        return SimpleNamespace(status=self.status, speech=SimpleNamespace(text=self.finish_text()))

    def cancel(self):
        self.tail = None
        self.features = None

    def close(self):
        self.closed = True
        self.runtime = None


def pcm(offset=0):
    return np.linspace(-0.25, 0.7, 4097, dtype=np.float32) + offset


def feed(cache, data, n=512):
    stream = cache.begin()
    for i in range(0, len(data), n):
        stream.push(data[i : i + n])
    assert stream.finish_text() == "Please."
    result = stream.finish()
    stream.cancel()
    return result


def test_reuse_full_turn_once_including_unconsumed_tail():
    from inkling_duplex.shared_ticks import SharedTicks

    decoder = Decoder()
    shared = SharedTicks()
    reader = shared.attach(decoder)
    wave = pcm()
    assert feed(reader, wave).status == "ok"
    ticks, route = shared.read(wave.copy(), "Please.")
    assert route == "shared"
    assert decoder.passes == 3
    np.testing.assert_allclose(ticks.hidden[:, 0], wave[:3840].reshape(-1, 1280).mean(axis=1))
    replay, route = shared.read(wave, "Please.")
    assert route == "fallback"
    assert decoder.passes == 6
    np.testing.assert_array_equal(replay.hidden, ticks.hidden)
    reader.close()
    assert decoder.closed
    with pytest.raises(RuntimeError):
        shared.read(wave, "Please.")


@pytest.mark.parametrize(
    "mismatch",
    [
        "first",
        "last",
        "length",
        "transcript",
        "decline",
        "cancel",
        "supersede",
        "no_features",
        "close",
    ],
)
def test_misses_take_only_the_current_turn(mismatch):
    from inkling_duplex.shared_ticks import SharedTicks

    decoder = Decoder()
    shared = SharedTicks()
    reader = shared.attach(decoder)
    x = pcm()
    if mismatch == "decline":
        decoder.status = "no_alignment"
    if mismatch in ("cancel", "no_features"):
        turn = reader.begin()
        turn.push(x)
        if mismatch == "no_features":
            decoder.features = None
            turn.finish()
        turn.cancel()
    else:
        feed(reader, x)
    if mismatch == "close":
        reader.close()
        reader = shared.attach(Decoder())
    if mismatch == "supersede":
        feed(reader, pcm(0.1))
    if mismatch == "first":
        x[0] += 1
    if mismatch == "last":
        x[-1] += 1
    if mismatch == "length":
        x = x[:-1]
    ticks, route = shared.read(x, "Different." if mismatch == "transcript" else "Please.")
    assert route == "fallback"
    np.testing.assert_allclose(ticks.hidden[:, 0], x[:3840].reshape(-1, 1280).mean(axis=1))
    reader.close()


def test_corrupt_or_incomplete_feature_sequence_cannot_be_shared():
    from inkling_duplex.shared_ticks import SharedTicks

    decoder = Decoder()
    shared = SharedTicks()
    reader = shared.attach(decoder)
    turn = reader.begin()
    turn.push(pcm())
    decoder.features.audio.pop()
    with pytest.raises(ValueError):
        turn.finish()
    turn.cancel()
    with pytest.raises(ValueError):
        shared.read(np.zeros(511, np.float32), "Please.")
    reader.close()


def test_replay_control_has_no_incentive_to_use_memoized_values():
    from inkling_duplex.shared_ticks import SharedTicks

    decoder = Decoder()
    shared = SharedTicks(reuse=False)
    reader = shared.attach(decoder)
    feed(reader, pcm())
    ticks, route = shared.read(pcm(), "Please.")
    assert decoder.passes == 6 and route == "replay" and len(ticks.hidden) == 3
    reader.close()


def test_audio_call_limits_tick_sharing_to_matching_topology():
    from scripts import v6_audio_call as runner

    good = ["--file", "turn.wav", "--share-ticks"]
    assert runner.arguments(good).share_ticks
    for tail in (["--arm", "wide"], ["--asr", "batch"], ["--control", "text"], ["--arm", "fixed"]):
        with pytest.raises(SystemExit):
            runner.arguments(good + tail)


@pytest.mark.parametrize("count", [1, 4, 5, 21])
def test_packed_alignment_ticks_match_training_including_terminal_partial_group(count):
    import torch

    from scripts import v6_reply as reply
    from scripts import v6_reply_data as train

    ticks = SimpleNamespace(
        hidden=torch.linspace(-0.7, 0.9, count * 320).view(count, 320),
        quality=torch.linspace(-0.4, 0.4, count),
        energy=torch.linspace(0.02, 0.2, count),
    )
    batch = {
        "length": np.array([count]),
        "quality": ticks.quality.numpy(),
        "energy": ticks.energy.numpy(),
    }
    slots = reply.streaming_slots(ticks, count * 1280 + 1279)
    assert slots.shape == (1, (count + 3) // 4, 324)
    np.testing.assert_array_equal(slots.numpy(), train.pack(ticks.hidden.numpy(), batch))
    with pytest.raises(ValueError):
        reply.streaming_slots(ticks, 1280 * (count + 1))
    ticks.hidden[0, 0] = float("nan")
    with pytest.raises(ValueError):
        reply.streaming_slots(ticks, 1280 * count)


def test_rejected_alignment_bundle_cannot_load_a_model():
    from pathlib import Path

    from scripts import v6_audio_call as call

    with pytest.raises(ValueError, match="bundle"):
        call.alignment(None, {"bundle": Path("unrelated")}, object())


def test_worker_alignment_and_reply_share_identical_sample_clock():
    from inkling_duplex.shared_ticks import SharedTicks
    from inkling_duplex.speech import RecognizedSpeech
    from inkling_duplex.streaming_asr import StreamingAdapter

    class TimedDecoder(Decoder):
        def finish(self):
            final = super().finish()
            final.speech = RecognizedSpeech("Please.", (("Please.", 0.01, 0.2),))
            return final

    decoder = TimedDecoder()
    cache = SharedTicks()
    adapter = StreamingAdapter(cache.attach(decoder))
    try:
        x = pcm()
        turn = adapter.begin(91)
        for start in range(0, len(x), 512):
            assert turn.push(91 + start, x[start : start + 512])
        speech = turn.stop(91 + len(x), x.copy())
        assert speech.text == "Please."
        assert cache.read(x, speech.text)[1] == "shared"
        assert decoder.passes == 3
        turn = adapter.begin(10100)
        assert turn.push(10100, x)
        assert turn.stop(10100 + len(x), pcm(0.1)) is None
        assert cache.read(pcm(0.1), speech.text)[1] == "fallback"
    finally:
        adapter.close()
    assert decoder.closed
