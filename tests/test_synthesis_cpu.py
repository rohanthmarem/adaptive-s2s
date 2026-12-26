import os
import runpy
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from inkling_duplex.speech import KokoroOnnxVoice, OUTPUT_RATE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_synthesis_cpu import ROOT, build, model_class, partition_stft, stage_headers


@pytest.mark.parametrize("backend,default_voice", [("mlx", "MlxVoice"), ("onnx", "TorchVoice")])
def test_live_voice_bundle_selects_only_the_synthesizer(tmp_path, monkeypatch, backend, default_voice):
    path = str(ROOT / "src/inkling_duplex/speech.py")
    monkeypatch.setenv("INKLING_SPEECH", backend)
    monkeypatch.delenv("INKLING_KOKORO_CPU", raising=False)
    original = runpy.run_path(path)
    assert original["Voice"] is original[default_voice]
    monkeypatch.setenv("INKLING_KOKORO_CPU", str(tmp_path))
    selected = runpy.run_path(path)
    for name in ("Recognizer", "TurnEnd"):
        assert selected[name].__name__ == original[name].__name__
    assert selected["Voice"] is selected["KokoroOnnxVoice"]
    assert selected["Voice"]().tts.cpu_bundle == tmp_path.resolve()


def test_optional_cpu_selection_does_not_override_an_explicit_model(tmp_path, monkeypatch):
    monkeypatch.setenv("INKLING_KOKORO_CPU", str(tmp_path))
    monkeypatch.setattr("inkling_duplex.speech.os.cpu_count", lambda: 10)
    native = KokoroOnnxVoice()
    assert native.tts.cpu_bundle == tmp_path.resolve()
    assert native.tts.cpu_threads == KokoroOnnxVoice(cpu_bundle="").tts.cpu_threads == 4
    assert KokoroOnnxVoice(cpu_bundle="").tts.cpu_bundle is None
    assert KokoroOnnxVoice(model_path="another.onnx").tts.cpu_bundle is None
    with pytest.raises(ValueError, match="either"):
        KokoroOnnxVoice(cpu_bundle=tmp_path, model_path="another.onnx")
    with pytest.raises(RuntimeError, match="build_synthesis_cpu"):
        native.warm()


def test_incompatible_graph_rejected_before_build_or_network(tmp_path):
    model = tmp_path / "other.onnx"
    model.write_bytes(b"unsupported")
    with pytest.raises(ValueError, match="float32 Kokoro v1.0"):
        build(model, tmp_path / "bundle", None)
    assert not (tmp_path / "bundle").exists()


def test_pinned_header_integrity_is_checked_offline(tmp_path):
    offline = tmp_path / "local"
    offline.mkdir()
    (offline / "onnxruntime_c_api.h").write_text("incomplete")
    with pytest.raises(ValueError, match="onnxruntime_c_api.h"):
        stage_headers(tmp_path, offline)
    assert not (tmp_path / "onnxruntime_c_api.h").exists()


@pytest.fixture(scope="module")
def bundle():
    path = os.environ.get("INKLING_KOKORO_CPU")
    if not path:
        pytest.skip("Set INKLING_KOKORO_CPU to the locally built synthesis bundle")
    return Path(path).resolve()


@pytest.mark.slow
def test_native_voice_preserves_speed_and_waveform(bundle, monkeypatch):
    monkeypatch.setenv("ONNX_PROVIDER", "CPUExecutionProvider")
    from adaptive_s2s.causal_prosody import StyleDirective

    original = KokoroOnnxVoice(cpu_bundle="")
    accelerated = KokoroOnnxVoice(cpu_bundle=bundle)
    lengths = []
    for speed in (0.85, 1.0, 1.15):
        text = "Sounds good, let's plan on Friday."
        style = StyleDirective(speed=speed)
        reference = original.synthesize(text, style)
        candidate = accelerated.synthesize(text, style)
        lengths.append(len(candidate))
        assert reference.shape == candidate.shape
        assert candidate.dtype == np.float32 and len(candidate) > OUTPUT_RATE
        np.testing.assert_allclose(candidate, reference, atol=3e-5, rtol=1e-4)
    assert lengths[0] > lengths[1] > lengths[2]
    text = "Second, practice answering common questions out loud with a friend."
    style = StyleDirective(speed=0.94)
    np.testing.assert_allclose(
        accelerated.synthesize(text, style), original.synthesize(text, style), atol=3e-5, rtol=1e-4,
    )
    session = accelerated.tts._load().sess
    assert session.get_providers() == ["CPUExecutionProvider"]
    assert session.get_session_options().get_session_config_entry("session.intra_op.allow_spinning") == "0"


def empty_model(tmp_path):
    if not find_spec("onnx"):
        headers = ROOT / "out/synthesis/pinned"
        if not (headers / "onnx.proto").is_file():
            pytest.skip("Install onnx or keep the offline headers in out/synthesis/pinned")
        stage_headers(tmp_path, headers)
    proto = model_class(tmp_path)
    model = proto(ir_version=9)
    model.opset_import.add(version=20)
    model.graph.name = "synthesis"
    return model


def tensor_specs(collection, tensors):
    for name, dims in tensors:
        spec = collection.add(name=name).type.tensor_type
        spec.elem_type = 1
        for dim in dims:
            if isinstance(dim, int):
                spec.shape.dim.add(dim_value=dim)
            else:
                spec.shape.dim.add(dim_param=dim)


def test_partitioned_stft_preserves_spectra_for_short_and_unaligned_signals(tmp_path):
    import onnxruntime as ort

    model = empty_model(tmp_path)
    graph = model.graph
    tensor_specs(graph.input, [("audio", [1, "samples"])])
    tensor_specs(graph.output, [("spectrum", [1, "frames", 11, 2])])
    graph.initializer.add(name="hop", data_type=7, int64_data=[5])
    graph.initializer.add(name="length", data_type=7, int64_data=[20])
    window = np.hanning(21).astype(np.float32)[:-1]
    graph.initializer.add(name="window", dims=[20], data_type=1, raw_data=window.tobytes())
    stft = graph.node.add(name="test", op_type="STFT", input=["audio", "hop", "window", "length"], output=["spectrum"])
    stft.attribute.add(name="onesided", type=2, i=1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    original = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    partition_stft(model)
    candidate = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(6720)
    for size in (20, 21, 24, 25, 29, 30, 31, 39, 40, 59, 60, 61, 65, 128, 600, 601, 605, 622, 1703, 2400):
        signal = rng.standard_normal((1, size), dtype=np.float32)
        impulse = np.zeros_like(signal)
        impulse[0, size // 2] = 1.0
        for audio in (signal, impulse, np.zeros_like(signal)):
            expected = original.run(None, {"audio": audio})[0]
            result = candidate.run(None, {"audio": audio})[0]
            assert result.shape == expected.shape and result.tobytes() == expected.tobytes()


def operator_model(tmp_path):
    model = empty_model(tmp_path)
    model.opset_import.add(domain="adaptive.speech", version=1)
    graph = model.graph
    tensor_specs(graph.input, [
        ("x", [1, "c", "t"]), ("w", ["c", "c", "k"]), ("b", ["c"]),
        ("alpha", [1, "c", 1]), ("inverse", [1, "c", 1]),
    ])
    tensor_specs(graph.output, [("y", [1, "c", "t"]), ("z", [1, "c", "t"])])
    conv = graph.node.add(op_type="SpeechConv", domain="adaptive.speech", input=["x", "w", "b"], output=["y"])
    dilation = conv.attribute.add(name="dilations", type=7)
    graph.node.add(op_type="SpeechSnake", domain="adaptive.speech", input=["x", "alpha", "inverse"], output=["z"])
    return model, dilation


@pytest.mark.slow
def test_native_operators_match_float64_at_padding_and_tile_edges(bundle, tmp_path):
    import onnxruntime as ort

    model, dilation = operator_model(tmp_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.register_custom_ops_library(str(bundle / "synthesis.dylib"))
    rng = np.random.default_rng(931)
    for step in (1, 3, 5):
        dilation.ints[:] = [step]
        session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        for channels, taps, frames in ((8, 11, 1), (8, 3, 4), (16, 7, 383), (16, 3, 384), (128, 11, 385), (256, 7, 777)):
            x = rng.standard_normal((1, channels, frames), dtype=np.float32)
            w = rng.standard_normal((channels, channels, taps), dtype=np.float32) / np.float32(np.sqrt(channels * taps))
            b = rng.standard_normal(channels, dtype=np.float32)
            alpha = rng.uniform(0.1, 4.0, (1, channels, 1)).astype(np.float32)
            inverse = 1.0 / alpha
            y, z = session.run(None, dict(x=x, w=w, b=b, alpha=alpha, inverse=inverse))
            pad = step * (taps // 2)
            padded = np.pad(x[0].astype(np.float64), ((0, 0), (pad, pad)))
            expected = sum(
                w[:, :, i].astype(np.float64) @ padded[:, step * i:step * i + frames] for i in range(taps)
            ) + b[:, None]
            np.testing.assert_allclose(y[0], expected, atol=1.5e-5, rtol=1e-5)
            np.testing.assert_allclose(z, x + np.sin(x.astype(np.float64) * alpha) ** 2 * inverse, atol=1e-6, rtol=1e-6)
