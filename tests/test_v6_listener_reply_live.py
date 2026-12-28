from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import v6_listener_reply_live as live
from scripts import v6_reply_stream_call as call


def test_opt_in_listener_file_or_mic_keeps_control_and_existing_modes():
    for source in (["--file", "voice.wav"], ["--mic"]):
        args = call.arguments(["--encoder", "listener", *source])
        assert (args.encoder, args.control, args.backend, args.replay) == (
            "listener",
            "audio",
            "mlx",
            False,
        )
    assert call.arguments(["--mic", "--encoder", "small"]).encoder == "small"
    with pytest.raises(SystemExit):
        call.arguments(["--mic", "--encoder", "listener", "--control", "text", "--replay"])


def test_checkpoint_requires_the_registered_compact_experiment(tmp_path):
    path = tmp_path / "compact.pt"
    path.write_bytes(b"fixture")
    receipt = {
        "study": live.job.STUDY,
        "plan": "a" * 64,
        "design": "a" * 64,
        "inputs": "b" * 64,
        "outputs": {"compact.pt": live.ps.digest(path)},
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


def test_metadata_must_match_the_frozen_reply_inputs(monkeypatch):
    item = object()
    block = {"weights": {"adapted_fused": ["h"] * 3}}
    monkeypatch.setattr(live.slots, "setup", lambda: (42, block, {"adapted_fused": item}))
    build = Mock(return_value="model")
    monkeypatch.setattr(live.slots.live, "build", build)
    monkeypatch.setattr(live, "ListenerSlots", lambda model, heads: (model, heads))
    with pytest.raises(ValueError):
        live.runtime(43, block)
    with pytest.raises(ValueError):
        live.runtime(42, block | {"anchor": "drift"})
    build.assert_not_called()
    assert live.runtime(42, block) == ("model", item)


@pytest.mark.parametrize("mode", ["audio", "disabled", "text"])
def test_session_uses_listener_once_and_restores_the_backend(monkeypatch, mode):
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
    args = SimpleNamespace(control=mode, encoder="listener", backend="mlx")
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


def test_only_eight_cues_with_four_statistics_and_all_decoder_sites():
    bridge = SimpleNamespace(cfg=SimpleNamespace(width=12))
    state = {"names": [str(i) for i in range(96)]}
    ckpt = live.checkpoint(bridge, state, "a" * 64)
    assert ckpt.width == 8
    assert ckpt.name == "listener"
    assert ckpt.options == live.job.base.PLAN["train"]
    with pytest.raises(ValueError):
        live.checkpoint(bridge, {"names": state["names"][1:]}, "a" * 64)
    with pytest.raises(ValueError):
        live.checkpoint(bridge, {"names": ["x"] * 96}, "a" * 64)
    bridge.cfg.width = 8
    with pytest.raises(ValueError):
        live.checkpoint(bridge, state, "a" * 64)


def test_text_replay_restores_same_adapter_without_opening_speech_inputs(monkeypatch, tmp_path):
    import torch

    from inkling_duplex.timed_bridge import TimedBridge

    plan = live.job.PLAN
    folder = tmp_path / "out"
    folder.mkdir()
    adapters = {"names": [f"layer.{i}" for i in range(96)]}
    file = folder / "compact.pt"
    torch.save({"adapters": adapters, "bridge": {"width": 12}}, file)
    pins = {live.slots.LOCK: "d" * 64, live.slots.DESIGN: "3" * 64, live.job.PREDICTIONS: "0" * 64}
    receipt = {
        "study": live.job.STUDY,
        "plan": pins[live.slots.DESIGN],
        "design": pins[live.slots.DESIGN],
        "inputs": pins[live.slots.LOCK],
        "job": "test",
        "outputs": {"compact.pt": live.ps.digest(file)},
    }
    reader = Mock(return_value=receipt)
    bridge = Mock()
    bridge.eval.return_value.requires_grad_.return_value = bridge
    bridge.cfg.width = 12
    monkeypatch.setattr(TimedBridge, "restore", lambda cfg: bridge)
    monkeypatch.setattr(live.slots, "design", lambda: plan)
    monkeypatch.setattr(live.ps, "committed", pins.__getitem__)
    monkeypatch.setattr(live.ps, "checked", reader)
    monkeypatch.setattr(live.job, "folder", lambda name: folder)
    speech = Mock(side_effect=AssertionError("Unexpected encoder load"))
    monkeypatch.setattr(live, "runtime", speech)
    weights, source = live.load(None, False)
    assert source is None and weights.bridge is bridge
    assert weights.adapters == adapters
    assert weights.digest == receipt["outputs"]["compact.pt"]
    bridge.eval.return_value.requires_grad_.assert_called_once_with(False)
    reader.assert_called_once_with(live.job.PREDICTIONS, pins[live.job.PREDICTIONS])
    speech.assert_not_called()
    file.write_bytes(b"unknown weights")
    with pytest.raises(ValueError):
        live.load(None, False)
