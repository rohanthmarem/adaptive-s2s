from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from inkling_duplex.affect_tokens import AffectTokens
from inkling_duplex.apple_generation import audio_span
from scripts import v6_listener_reply_proof as proof
from scripts import v6_native_code_live as live
from scripts import v6_reply_stream_call as call


def render(system_prompt, history, user_text, num_audio_tokens):
    assert user_text == "Okay."
    assert history == [{"role": "assistant", "text": "Finished?"}]
    assert system_prompt == call.reply.SYSTEM
    assert num_audio_tokens in (0, 8)
    return [15, 16] + ([248070] + [248076] * 8 + [248071] if num_audio_tokens else []) + [18, 19]


def reader(index):
    z = torch.zeros(3, 8)
    z[0, index] = 2
    z[1, index] = 4
    z[2, 1 if index != 1 else 2] = 5
    return SimpleNamespace(scores=Mock(return_value=z))


def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(521)
        return AffectTokens(1024, 0.03).eval().requires_grad_(False)


@pytest.mark.parametrize("name", ["native-wide", "native-gated"])
def test_only_the_frozen_table_is_served_with_either_frontend(name):
    for flags in (["--file", "cue.wav"], ["--mic"]):
        for control in ("audio", "zero", "text"):
            args = call.arguments([*flags, "--encoder", name, "--control", control])
            assert args.encoder == name and args.control == control and args.backend == "mlx"
    good = ["--file", "x.wav", "--encoder", name, "--slot-proof", "--out", "tape"]
    assert call.arguments(good + ["--replay"]).slot_proof
    for bad in (["--control", "disabled"], ["--control", "original"], ["--backend", "folded"]):
        with pytest.raises(SystemExit):
            call.arguments(["--mic", "--encoder", name] + bad)
    for bad in (["--control", "zero"], ["--control", "text"]):
        with pytest.raises(SystemExit):
            call.arguments(good + bad)
    with pytest.raises(SystemExit):
        call.arguments(["--mic", "--encoder", "small", "--control", "zero"])


@pytest.mark.parametrize("column,expect", list(enumerate((3, 0, 4, 1, 0, 2, 0, 0))))
def test_same_three_reader_decision_and_actual_fp16_embedding_span(column, expect):
    table = model()
    turn = reader(column)
    weights = live.Weights("native-wide", "a" * 64, live.Table(table))
    ids, features, values = weights.prepare(render, "Okay.", "Finished?", turn, "audio")
    turn.scores.assert_called_once_with()
    assert features["slots"].tolist() == [expect]
    expected = table(torch.tensor([expect]))
    assert torch.equal(values, expected)
    offset, speech = audio_span(ids, 1024, **features)
    assert offset == 3
    np.testing.assert_array_equal(speech, expected.half().numpy())
    row = proof.checksums(values, ids, [7, 3], encoder="native-wide")
    assert row["n"] == 8 and row["prefix"] == 14 and row["outputs"] == 2
    for corrupted in (
        values[:, :7],
        values.to(torch.float16),
        values * torch.nan,
        torch.zeros_like(values),
    ):
        with pytest.raises(ValueError):
            proof.checksums(corrupted, ids, [7, 3], encoder="native-wide")
    word = ids.clone()
    word[0, 2] = 13
    with pytest.raises(ValueError):
        proof.checksums(values, word, [7, 3], encoder="native-wide")


def test_controls_have_no_delivery_information_and_text_has_no_audio_markers():
    weights = live.Weights("native-gated", "d" * 64, live.Table(model()))
    prompt, settings, none = weights.prepare(render, "Okay.", "Finished?", None, "text")
    assert none is None and audio_span(prompt, 1024, **settings) is None
    for index in (0, 3, 6):
        ids, features, values = weights.prepare(render, "Okay.", "Finished?", reader(index), "zero")
        assert values.shape == (1, 8, 1024) and torch.count_nonzero(values) == 0
        assert not audio_span(ids, 1024, **features)[1].any()
    with pytest.raises(ValueError):
        weights.prepare(render, "Okay.", "Finished?", None, "audio")
    with pytest.raises(ValueError):
        weights.prepare(render, "Okay.", "Finished?", reader(3), "text")
    with pytest.raises(ValueError):
        weights.prepare(render, "Okay.", "Finished?", reader(0), "disabled")
    with pytest.raises(ValueError):
        weights.prepare(lambda **kwargs: [4, 248076, 3], "Okay.", "Finished?", reader(2), "audio")


@pytest.mark.parametrize("shape", [(1, 8), (3, 1, 8), (3, 9), (8, 3)])
def test_rejects_wrong_vote_shapes(shape):
    weights = live.Weights("native-wide", "c" * 64, live.Table(model()))
    broken = SimpleNamespace(scores=lambda: torch.zeros(shape))
    with pytest.raises(ValueError):
        weights.prepare(render, "Okay.", "Finished?", broken, "audio")


def test_table_checkpoint_identity_before_unpickling(tmp_path):
    path = tmp_path / "direct.pt"
    torch.save(model().export(), path)
    digest = live.ps.digest(path)
    record = {
        "plan": "d",
        "inputs": "i",
        "study": "native_affect_tokens",
        "outputs": {"direct.pt": digest},
        "arms": {"direct": {"parameters": 40960, "greedy_identical": True, "replay_error": 0}},
    }
    assert live.check(path, record, "d", "i") == digest
    for key in ("plan", "inputs", "study"):
        with pytest.raises(ValueError):
            live.check(path, record | {key: "x"}, "d", "i")
    other = tmp_path / "original.pt"
    other.write_bytes(path.read_bytes())
    with pytest.raises(ValueError):
        live.check(other, record, "d", "i")
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError):
        live.check(path, record, "d", "i")


@pytest.mark.parametrize("name", ["native-wide", "native-gated"])
def test_full_responder_takes_complete_ticks_once_and_never_installs_decoder_adapters(
    monkeypatch, name
):
    wave = np.arange(2827, dtype=np.float32) / 10000
    table = live.Weights(name, "a" * 64, live.Table(model()))
    turn = reader(0)
    turn.push = Mock()
    runtime = Mock()
    runtime.stream.return_value = turn
    setup = Mock(return_value=(table, runtime))
    monkeypatch.setattr(live, "load", setup)
    monkeypatch.setattr(call.stream, "verified", lambda: "stamp")
    monkeypatch.setattr(call.stream, "language", lambda stamp: (render, None, [3, 0]))
    monkeypatch.setattr(call.stream, "lease", lambda backend: nullcontext())
    monkeypatch.setattr(call.reply, "load_decoder", lambda engine: object())

    def infer(model, ids, features, stops, engine):
        assert engine == "mlx" and stops == [3, 0] and model is not None
        assert features["slots"].tolist() == [3]
        assert audio_span(ids, 1024, **features)[1].shape == (1, 8, 1024)
        return [7, 3], {"first_token_seconds": 0.02, "forward_seconds": 0.03}

    monkeypatch.setattr(call.reply, "generate", infer)
    monkeypatch.setattr(call.reply, "decode", lambda *args: {"status": "spoken_candidate"})
    args = call.arguments(
        ["--encoder", name, "--file", "test.wav", "--out", "trial", "--slot-proof"]
    )
    with ExitStack() as stack:
        responder = call.Responder(args, stack)
        result = responder(wave, "Okay.", "Finished?")
        assert result["arm"] == name and result["audio_tokens"] == 8
        assert result["tick_source"] == "replay" and result["bridge_sha"] == "a" * 64
        assert responder.slot_proof[0]["n"] == 8
        setup.assert_called_once_with(name, "stamp", True)
        turn.scores.assert_called_once_with()
        turn.push.assert_called_once()
        np.testing.assert_array_equal(turn.push.call_args.args[0], wave[:2560])
    assert responder.model is None
