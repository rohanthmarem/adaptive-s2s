import pytest
import torch

from scripts import v6_listener_reply_proof as proof
from scripts import v6_reply_stream_call as call


def test_only_opt_in_recorded_file_can_expose_slot_checksums():
    base = ["--encoder", "listener", "--file", "sample.wav"]
    assert not call.arguments(base).slot_proof
    flag = ["--slot-proof"]
    out = ["--out", "tape"]
    assert call.arguments(base + out + flag).slot_proof
    assert call.arguments(base + out + flag + ["--replay"]).slot_proof
    for invalid in (
        ["--encoder", "listener", "--mic"],
        base,
        ["--encoder", "small", "--file", "sample.wav"] + out,
        base + out + ["--control", "text"],
        base + out + ["--control", "disabled"],
    ):
        with pytest.raises(SystemExit):
            call.arguments(invalid + flag)


def fixture():
    slots = torch.arange(24).float().reshape(1, 2, 12)
    slots[0, :, -4] = torch.tensor([0.32, 0.48])
    slots[0, :, -3] = torch.tensor([0.32, 0.16])
    ids = torch.tensor([[1, 2, proof.PAD, proof.PAD, 10, 11]])
    return slots, ids, [23, 24, 4]


def test_checksum_uses_values_prompt_and_all_generated_ids():
    x, ids, tokens = fixture()
    original = proof.checksums(x, ids, tokens)
    assert original == proof.checksums(x.clone(), ids.clone(), list(tokens))
    assert set(original) == {"slots", "prompt", "answer", "n", "prefix", "outputs"}
    assert (original["n"], original["prefix"], original["outputs"]) == (2, 6, 3)
    changed = x.clone()
    changed[0, 0, 1] += 0.001
    assert proof.checksums(changed, ids, tokens)["slots"] != original["slots"]
    extra = ids.clone()
    extra[0, 0] += 6
    assert proof.checksums(x, extra, tokens)["prompt"] != original["prompt"]
    assert proof.checksums(x, ids, tokens[:-1])["answer"] != original["answer"]
    assert all(len(original[k]) == 64 for k in ("slots", "prompt", "answer"))


def test_bad_slot_geometry_and_token_counts_fail_closed():
    x, ids, tokens = fixture()
    for args in (
        (x, ids[:, :3], tokens),
        (x, ids, []),
        (x[..., 1:], ids, tokens),
        (x.half(), ids, tokens),
        (x * torch.nan, ids, tokens),
        (x, ids.float(), tokens),
        (x, ids, [True]),
    ):
        with pytest.raises(ValueError):
            proof.checksums(*args)


def test_parity_of_audio_file_and_token_counters_cannot_hide_slot_drift():
    entry = proof.checksums(*fixture())
    request = {
        "audio_tokens": 2,
        "prompt_tokens": 6,
        "generated_count": 3,
        "first_token_seconds": 0.06,
        "forward_seconds": 0.31,
        "encoder_seconds": 0.001,
        "total_seconds": 0.4,
    }
    report = {"requests": [request] * 3, "slot_proof": [entry] * 3}
    result = proof.compare(report, report)
    assert result["equal_slot_sequences"] == 3
    assert result["total_slots"] == 6
    for key in ("slots", "prompt", "answer", "outputs", "prefix", "n"):
        bad = dict(report)
        bad["slot_proof"] = [entry, entry | {key: "e" * 64}, entry]
        with pytest.raises(ValueError):
            proof.compare(report, bad)
    missing = dict(report, slot_proof=[entry])
    wrong = dict(report, requests=[request | {"audio_tokens": 1}] * 3)
    late = dict(report, requests=[request | {"first_token_seconds": 0.42}] * 3)
    broken = dict(report, slot_proof=[entry | {"slots": "x"}] * 3)
    for bad in (missing, wrong, late, broken):
        with pytest.raises(ValueError):
            proof.compare(bad, bad)


def test_proof_uses_actual_reply_path_and_keeps_request_metadata_small(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np

    x, ids, tokens = fixture()
    voice = call.Responder.__new__(call.Responder)
    voice.slot_proof = []
    voice.backend = "mlx"
    voice.control = "audio"
    voice.vocab = SimpleNamespace(decode=lambda *a, **kw: "Ready.", all_special_ids=[4])
    voice.stops = {4}
    voice.weights = SimpleNamespace(name="listener", digest="a" * 64, width=8, bridge=object())
    voice.source = Mock()
    voice.source.take.return_value = (Mock(), "stream")
    voice.model = Mock()
    voice.model.generate.return_value = (tokens, 0.11, 0.20)
    voice.render = Mock(return_value=ids[0].tolist())
    monkeypatch.setattr(call.stream, "slots", lambda *args: x)
    wave = np.full(7680, 0.1, dtype=np.float32)
    result = voice(wave, "Are you ready?", "Hello there.")
    assert result["text"] == "Ready."
    assert result["generated_count"] == 3
    assert result["audio_tokens"] == 2
    assert "slot_proof" not in result
    assert voice.slot_proof == [proof.checksums(x, ids, tokens)]
    assert voice.model.generate.call_args.kwargs["slots"] is x
    torch.testing.assert_close(voice.model.generate.call_args.args[0], ids)
    assert voice.render.call_args.kwargs["history"] == [
        {"role": "assistant", "text": "Hello there."}
    ]
    assert voice.render.call_args.kwargs["num_audio_tokens"] == 2
