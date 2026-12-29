from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from scripts import v6_context_reply_live as live
from scripts import v6_reply_stream_call as call


def test_opt_in_context_file_or_mic_keeps_control_and_existing_modes():
    for source in (["--file", "voice.wav"], ["--mic"]):
        args = call.arguments(["--encoder", "context", *source])
        assert (args.encoder, args.control, args.backend, args.replay) == (
            "context",
            "audio",
            "mlx",
            False,
        )
    assert call.arguments(["--mic", "--encoder", "small"]).encoder == "small"
    with pytest.raises(SystemExit):
        call.arguments(["--mic", "--encoder", "context", "--control", "text", "--replay"])


def test_checkpoint_requires_the_registered_wide_experiment(tmp_path):
    path = tmp_path / "wide.pt"
    path.write_bytes(b"fixture")
    receipt = {
        "study": live.job.STUDY,
        "plan": "a" * 64,
        "design": "a" * 64,
        "inputs": "b" * 64,
        "outputs": {"wide.pt": live.ps.digest(path)},
    }
    assert live.check(path, receipt, "a" * 64, "b" * 64) == live.ps.digest(path)
    for k in ("study", "plan", "design", "inputs"):
        with pytest.raises(ValueError):
            live.check(path, receipt | {k: "unknown"}, "a" * 64, "b" * 64)
    other = tmp_path / "timing.pt"
    other.write_bytes(path.read_bytes())
    with pytest.raises(ValueError):
        live.check(other, receipt, "a" * 64, "b" * 64)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        live.check(path, receipt, "a" * 64, "b" * 64)


def test_metadata_and_source_validation_happen_before_build(monkeypatch):
    build = Mock(return_value="stream")
    monkeypatch.setattr(live.slots, "setup", lambda: ("stamp", {"input": "locked"}))
    monkeypatch.setattr(live.slots, "build", build)
    for stamp, meta in (("different", {"input": "locked"}), ("stamp", {})):
        with pytest.raises(ValueError):
            live.runtime(stamp, meta)
    build.assert_not_called()
    assert live.runtime("stamp", {"input": "locked"}) == "stream"


@pytest.mark.parametrize("mode", ["audio", "disabled", "text", "original"])
def test_session_uses_context_once_and_restores_the_backend(monkeypatch, mode):
    stamp = object()
    model = object()
    weights = Mock()
    weights.connect.return_value = nullcontext()
    setup = Mock(return_value=(weights, None if mode == "text" else object()))
    monkeypatch.setattr(live, "load", setup)
    monkeypatch.setattr(call.stream, "verified", lambda: stamp)
    monkeypatch.setattr(call.stream, "language", lambda _: (None, None, {0}))
    monkeypatch.setattr(call.stream, "lease", lambda _: nullcontext())
    monkeypatch.setattr(call.reply, "load_decoder", lambda _: model)
    args = SimpleNamespace(control=mode, encoder="context", backend="mlx")
    with ExitStack() as stack:
        handle = call.Responder(args, stack)
        setup.assert_called_once_with(stamp, mode != "text")
        assert handle.model is model
        assert (handle.source is None) == (mode == "text")
        if mode == "disabled":
            weights.connect.assert_not_called()
        else:
            weights.connect.assert_called_once_with(model, "mlx")
    assert handle.model is None


def payload(tmp_path, monkeypatch):
    from test_context_bridge import sample

    from inkling_duplex.context_bridge import Correction
    from inkling_duplex.timed_bridge import TimedBridge
    from inkling_duplex.utterance_bridge import SlotConfig

    x = sample()
    raw = torch.cat((x[..., :320], x[..., -4:]), dim=-1)
    anchor = TimedBridge.from_chunks(SlotConfig(324, 1, 32, 16, 248076), raw, 0.13)
    correction = Correction.create(anchor, x)
    with torch.no_grad():
        correction.adjust[-2].weight.fill_(0.02)
        correction.adjust[-2].weight[:, 0].fill_(0.7)
    parent = tmp_path / "paired.pt"
    adapters = {"names": [f"target.{j}" for j in range(96)]}
    torch.save({"bridge": anchor.export(), "adapters": adapters}, parent)
    path = tmp_path / "wide.pt"
    torch.save(correction.export(), path)
    record = {
        "study": live.job.STUDY,
        "plan": "d",
        "design": "d",
        "inputs": "i",
        "job": "mock",
        "outputs": {"wide.pt": live.ps.digest(path)},
        "targets": adapters["names"],
    }
    hashes = {live.slots.LOCK: "i", live.slots.DESIGN: "d", live.job.PREDICTIONS: "p"}
    monkeypatch.setattr(live.ps, "committed", hashes.__getitem__)
    monkeypatch.setattr(
        live.ps, "checked", lambda path, sha: record if sha == "p" else {"metadata": {"trial": 1}}
    )
    monkeypatch.setattr(live.slots, "design", lambda: live.job.PLAN)
    monkeypatch.setattr(live.job, "checkpoint", lambda: parent)
    monkeypatch.setattr(live.job, "folder", lambda _: tmp_path)
    return x, raw, anchor, correction, adapters, record


def test_real_slot_embeddings_restore_in_the_apple_prefix_with_same_parent(tmp_path, monkeypatch):
    from inkling_duplex.apple_generation import audio_span

    x, raw, anchor, correction, adapters, record = payload(tmp_path, monkeypatch)
    runtime = Mock(return_value="ready")
    monkeypatch.setattr(live, "runtime", runtime)
    weights, source = live.load(None, False)
    assert source is None
    runtime.assert_not_called()
    weights, source = live.load("stamp", True)
    assert source == "ready"
    runtime.assert_called_once_with("stamp", {"trial": 1})
    assert weights.width == 1280 and weights.name == "context"
    assert weights.adapters == adapters
    assert weights.digest == record["outputs"]["wide.pt"]
    assert not any(p.requires_grad for p in weights.bridge.parameters())
    ids = torch.tensor([[1, 248070, *([248076] * 5), 248071, 2]])
    start, features = audio_span(ids, 16, weights.bridge, x[:1])
    assert start == 2
    assert torch.equal(torch.from_numpy(features), correction(x[:1]).half())
    first, origin = audio_span(ids, 16, weights.bridge, x[:1], zero=True)
    assert first == start and torch.equal(torch.from_numpy(origin), anchor(raw[:1]).half())
    assert not torch.equal(torch.from_numpy(origin), torch.from_numpy(features))
    record["targets"] = record["targets"][1:]
    with pytest.raises(ValueError):
        live.load(None, False)


def test_disabled_correction_keeps_native_audio_slots(monkeypatch):
    from test_context_bridge import sample

    chosen = ["--encoder", "context", "--file", "x.wav"]
    assert call.arguments(chosen + ["--control", "original"]).control == "original"
    assert call.arguments(chosen + ["--slot-proof", "--out", "tape"]).slot_proof
    for invalid in (
        ["--mic", "--encoder", "small", "--control", "original"],
        chosen + ["--slot-proof"],
        chosen + ["--slot-proof", "--out", "folder", "--control", "original"],
    ):
        with pytest.raises(SystemExit):
            call.arguments(invalid)
    from scripts import v6_listener_reply_proof as proof

    x = sample()[:1]
    ids = torch.tensor([[1] + [248076] * 5 + [2]])
    assert proof.checksums(x, ids, [5], encoder="context")["n"] == 5
    with pytest.raises(ValueError):
        proof.checksums(x, ids, [5])
    with pytest.raises(ValueError):
        proof.checksums(x[:, :, :12], ids, [5], encoder="context")


@pytest.mark.parametrize("mode,zero", [("audio", False), ("original", True), ("disabled", False)])
def test_control_keeps_prompt_and_switches_projection_only(monkeypatch, mode, zero):
    import numpy as np
    from test_context_bridge import sample

    x = sample()[:1]
    handler = call.Responder.__new__(call.Responder)
    handler.backend = "mlx"
    handler.control = mode
    handler.vocab = SimpleNamespace(decode=lambda *a, **kw: "Wait.", all_special_ids=[4])
    handler.stops = {4}
    handler.weights = SimpleNamespace(name="context", digest="e" * 64, width=1280, bridge=object())
    handler.source = Mock()
    handler.source.take.return_value = (Mock(), "stream")
    handler.model = Mock()
    handler.model.generate.return_value = ([87, 3, 4], 0.09, 0.18)
    handler.render = Mock(return_value=[2, 248070, *([248076] * 5), 248071, 3])
    monkeypatch.setattr(call.stream, "slots", lambda *args: x)
    result = handler(np.full(1280 * 20, 0.3, np.float32), "What time?", "Are you ready?")
    assert result["arm"] == "context"
    assert result["audio_tokens"] == 5
    assert handler.model.generate.call_args.kwargs["slots"] is x
    assert handler.model.generate.call_args.kwargs["zero"] is zero
    assert handler.render.call_args.kwargs["num_audio_tokens"] == 5
    assert handler.render.call_args.kwargs["history"] == [
        {"role": "assistant", "text": "Are you ready?"}
    ]
