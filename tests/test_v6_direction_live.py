import numpy as np
import pytest
import torch

from adaptive_s2s.affect_runtime import SAMPLES, BridgeTicks
from scripts import v6_direction_live as live
from scripts import v6_listener_reply_proof as proof
from scripts import v6_reply_stream_call as call


class Signal:
    def __init__(self):
        self.n = 0

    def stream(self):
        return Signal()

    def push(self, pcm):
        self.n += 1

    def last_anchor(self):
        return torch.full((320,), float(self.n))

    def scores(self):
        return torch.eye(8)[:3] * self.n

    def bridge_ticks(self):
        return BridgeTicks(torch.zeros(self.n, 8), torch.arange(self.n).float(), torch.ones(self.n))


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5, 6, 7, 9, 11, 32, 74])
def test_stream_and_replay_retain_all_anchors_and_one_final_posterior(count):
    runtime = live.DirectionSlots(Signal())
    wave = np.ones(SAMPLES * count, np.float32)
    channel = runtime.stream()
    with pytest.raises(ValueError):
        channel.bridge_ticks()
    for tick in wave.reshape(-1, SAMPLES):
        channel.push(tick)
    slots = live.stream.slots(channel.bridge_ticks(), len(wave), live.WIDTH)
    expected = live.stream.group(runtime, wave, live.WIDTH)
    assert torch.equal(slots, expected)
    original = channel.source.bridge_ticks()
    original = BridgeTicks(
        torch.arange(1, count + 1).float()[:, None].expand(-1, 320),
        original.energy,
        original.quality,
    )
    base = live.stream.slots(original, len(wave), 320)
    evidence = live.steering.posterior(channel.source.scores()[:, None, :])
    torch.testing.assert_close(slots, live.steering.condition(base, evidence))
    with pytest.raises(ValueError):
        runtime.stream().bridge_ticks()
    ids = torch.tensor([[248070] + [248076] * slots.shape[1] + [248071]])
    record = proof.checksums(slots, ids, [52, 9], encoder="direction")
    assert record["n"] == (count + 3) // 4
    with pytest.raises(ValueError):
        proof.checksums(slots, ids, [52, 9], encoder="context")


@pytest.mark.parametrize("kind", ["nonfinite", "wrong_precision", "partial", "empty", "stereo"])
def test_corrupt_ticks_rejected_before_encoder(kind):
    x = np.zeros(SAMPLES, np.float32)
    values = {
        "nonfinite": x + np.nan,
        "wrong_precision": x.astype(np.float64),
        "partial": x[1:],
        "empty": x[:0],
        "stereo": x[None, :],
    }
    turn = live.DirectionTurn(Signal())
    with pytest.raises(ValueError):
        turn.push(values[kind])
    assert not turn.rows and turn.source.n == 0


def test_cli_supports_parent_and_audio_modes():
    for mode in ["audio", "text", "original", "disabled"]:
        assert (
            call.arguments(["--mic", "--encoder", "direction", "--control", mode]).control == mode
        )
    args = call.arguments(
        ["--file", "turn.wav", "--out", "demo", "--encoder", "direction", "--slot-proof"]
    )
    assert args.slot_proof
    with pytest.raises(SystemExit):
        call.arguments(["--mic", "--encoder", "direction", "--control", "zero"])


def test_original_and_disabled_response_agreements_both_required():
    sample = {"identical": 110, "error": 1e-5}
    r = {
        "study": live.job.STUDY,
        "plan": "d",
        "design": "d",
        "inputs": "a",
        "legacy_replay": sample,
        "original": sample,
    }
    assert live.check(r, "d", "a") == "a"
    for key in ("original", "legacy_replay"):
        for bad in ({"identical": 109}, {"error": 1.1e-5}, {"error": float("nan")}):
            with pytest.raises(ValueError):
                live.check(r | {key: sample | bad}, "d", "a")
