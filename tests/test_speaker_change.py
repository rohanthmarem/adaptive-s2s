import hashlib

import pytest
import torch


def test_cached_stream_and_batched_shift_projection_are_equivalent():
    from adaptive_s2s.speaker_change import SpeakerChange, shift_features

    torch.manual_seed(7)
    hidden = torch.randn(4, 100, 5)
    lengths = torch.tensor([13, 31, 49, 100])
    weights = torch.randn(20)
    head = SpeakerChange({"weight": weights.tolist(), "bias": 0.35}, 5)
    prediction = torch.sigmoid(shift_features(hidden, lengths) @ weights + 0.35)
    for i, n in enumerate(lengths):
        chunks = hidden[i:i + 1, :n].split(7, 1)
        assert head.probability(chunks) == pytest.approx(float(prediction[i]), abs=1e-6)
    assert head.probability([]) is None
    assert head.probability([hidden[:1], hidden[:1, :1]]) is None


def test_shift_probe_matches_both_source_and_exported_graph(tmp_path):
    from adaptive_s2s.speaker_change import SpeakerChange

    source = tmp_path / "model.pt"
    graph = tmp_path / "ticks.onnx"
    source.write_bytes(b"first checkpoint")
    graph.write_bytes(b"first graph")
    probe = {"encoder": hashlib.sha256(source.read_bytes()).hexdigest(),
             "coefficients": {"weight": [1.0] * 8, "bias": 0.0}}
    bound = SpeakerChange.bind(probe, source, graph, 2)
    assert SpeakerChange.load(bound, graph, 2).probability([torch.ones(1, 4, 2)]) > 0.5
    source.write_bytes(b"other checkpoint")
    with pytest.raises(ValueError):
        SpeakerChange.bind(probe, source, graph, 2)
    graph.write_bytes(b"other graph")
    with pytest.raises(ValueError):
        SpeakerChange.load(bound, graph, 2)


@pytest.mark.parametrize("size, bias", [(6, 0), (8, float("inf"))])
def test_no_malformed_shift_readout(size, bias):
    from adaptive_s2s.speaker_change import SpeakerChange

    with pytest.raises(ValueError):
        SpeakerChange({"weight": [1.0] * size, "bias": bias}, 2)
