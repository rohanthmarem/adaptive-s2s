import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
onnx = pytest.importorskip("onnx")

from onnx import TensorProto as T, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

import synthesis_focus_graph as graph
from inkling_duplex.synthesis_focus import WordSpan
from inkling_duplex.synthesis_focus_native import NativeShape, controls


def test_pitch_envelope_is_smooth_voiced_and_anchored_to_the_modified_clock():
    def vector(name, kind, size):
        return helper.make_tensor_value_info(name, kind, size)

    signals = [vector(k, T.FLOAT, [1, 1, "frames"]) for k in ("raw_pitch", "raw_norm")]
    results = [vector(k, T.FLOAT, [1, 1, "frames"]) for k in ("pitch", "norm")]
    patch = helper.make_graph([], "arithmetic", [vector("cumulative", T.INT64, ["sequence_length"]), *signals], results)
    patch.node.extend(graph.controls(patch, "cumulative", "raw_pitch", "raw_norm", "pitch", "norm"))
    model = helper.make_model(patch, opset_imports=[helper.make_opsetid("", 20)])
    onnx.checker.check_model(model)
    arithmetic = ReferenceEvaluator(model)
    at = WordSpan("test", 1, 4, 2, 3)
    for k in (0, 1, 2):
        values = controls(6, at, NativeShape(4.0, 3.0, k))
        cumulative = np.cumsum(np.full(8, 4, np.int64) + values["focus_frames"])
        left, right = 2 * cumulative[at.start], 2 * cumulative[at.end]
        raw = np.full((1, 1, 2 * cumulative[-1]), 180.0, np.float32)
        raw[..., left + 5] = 12.0
        feed = values | dict(cumulative=cumulative, raw_pitch=raw, raw_norm=np.zeros_like(raw))
        f0, norm = (arr.ravel() for arr in arithmetic.run(None, feed))
        assert f0[left + 5] == 12
        assert f0.max() == pytest.approx(180 * 2 ** (4 / 12))
        assert norm.max() == pytest.approx(3 * np.log(10) / 20)
        assert np.array_equal(f0[:left], raw.ravel()[:left]) and np.array_equal(f0[right:], raw.ravel()[right:])
        assert np.all(norm[left:right] > 0) and not np.any(norm[:left]) and not np.any(norm[right:])
        assert norm[left] < norm[left + 1] < norm[left + 2]
        assert norm[right - 1] < norm[right - 2] < norm[right - 3]
        off = controls(6, None, NativeShape(4, 3, k))
        neutral, quiet = arithmetic.run(None, feed | off)
        assert np.array_equal(raw, neutral) and not np.any(quiet)


def toy_model():
    inputs = [
        helper.make_tensor_value_info("tokens", T.INT64, [1, "sequence_length"]),
        helper.make_tensor_value_info("style", T.FLOAT, [1, "frames"]),
        helper.make_tensor_value_info("speed", T.FLOAT, [1, "frames"]),
    ]
    outputs = [helper.make_tensor_value_info("audio", T.FLOAT, [1, 1, "frames"])]
    constants = [
        numpy_helper.from_array(np.array(0, np.int64), "zero"),
        numpy_helper.from_array(np.array([1], np.int64), "axis"),
    ]
    nodes = [
        helper.make_node("Gather", ["tokens", "zero"], ["original"], name=graph.DURATION),
        helper.make_node("CumSum", ["original", "zero"], ["sum"], name=graph.SUM),
        helper.make_node("Unsqueeze", ["style", "axis"], ["f0"], name=graph.PITCH),
        helper.make_node("Unsqueeze", ["speed", "axis"], ["norm"], name=graph.NORM),
        helper.make_node("Identity", ["f0"], ["a"], name="/decoder/decoder/F0_conv/Conv"),
        helper.make_node("Identity", ["f0"], ["b"], name="/decoder/decoder/generator/f0_upsamp/Resize"),
        helper.make_node("Identity", ["norm"], ["c"], name="/decoder/decoder/N_conv/Conv"),
        helper.make_node("Sum", ["a", "b", "c"], ["audio"], name="sum"),
    ]
    return helper.make_model(
        helper.make_graph(nodes, "test", inputs, outputs, initializer=constants),
        opset_imports=[helper.make_opsetid("", 20)],
    )


def test_streamed_rewrite_preserves_parameters_and_controls_both_pitch_branches(tmp_path):
    inp = toy_model()
    original, target = tmp_path / "before.onnx", tmp_path / "after.onnx"
    original.write_bytes(inp.SerializeToString())
    result = graph.transform(original, target)
    assert result["initializers_copied"] == 2 and original.read_bytes() == inp.SerializeToString()
    after = onnx.load(target)
    onnx.checker.check_model(after)
    assert list(after.graph.initializer)[-2:] == list(inp.graph.initializer)
    base = dict(
        tokens=np.array([[2, 4, 4, 2]], dtype=np.int64),
        style=np.full((1, 28), 120.0, np.float32), speed=np.zeros((1, 28), np.float32),
    )
    chosen = WordSpan("a", 0, 2, 1, 2)
    modified = controls(2, chosen, NativeShape(4, 0, 2))
    wave, clock = ReferenceEvaluator(after).run(None, base | modified)
    assert clock.tolist() == [2, 4, 6, 2]
    assert wave.max() == pytest.approx(240 * 2 ** (4 / 12))
    assert np.all(wave[..., :4] == 240) and np.all(wave[..., 24:] == 240)
    with pytest.raises(ValueError, match="original Kokoro"):
        graph.inject(after.graph)


def test_rewrite_rejects_unexpected_decoder_consumers():
    inp = toy_model()
    inp.graph.node.append(helper.make_node("Identity", ["f0"], ["extra"], name="extra"))
    with pytest.raises(ValueError, match="consumers"):
        graph.inject(inp.graph)
