import hashlib

import pytest
import torch

from adaptive_s2s.acoustic_tokens import AcousticUnits, matching_words
from adaptive_s2s.types import Word


def vocabulary(lag):
    return AcousticUnits(torch.tensor([[2, 0], [-2, 0], [0, -1], [0, 1]]), torch.zeros(4), lag)


@pytest.mark.parametrize("lag", [0, 1, 2])
def test_target_times_and_real_availability_are_distinct(lag):
    units = vocabulary(lag)
    x = torch.tensor([[1, 1], [-2, 3], [3, -4], [2, 1]])
    full = units.decode(x)
    incremental = [t for i, frame in enumerate(x) for t in units.decode(frame[None], i)]
    assert incremental == full
    assert len(full) == 4 - lag
    assert full[0].start_ms == 0 and full[-1].end_ms == (4 - lag) * 80
    assert full[0].available_ms == (1 + lag) * 80 and full[-1].available_ms == 320
    assert full[-2].speech_id == 0 and full[-2].delivery_id == 0
    assert full[-1].speech_id == 0 and full[-1].delivery_id == 1


def test_matching_uses_the_largest_overlap_and_preserves_gaps():
    tokens = vocabulary(0).decode(torch.ones(4, 2))
    words = [Word("yes", 0, 0.09), Word("wait", 0.11, 0.16), Word("no", 0.24, 0.3)]
    assert matching_words(tokens, words) == [0, 1, None, 2]
    with pytest.raises(ValueError):
        matching_words(tokens, [Word("bad", 0.9, 0.2)])
    with pytest.raises(ValueError):
        matching_words(tokens[::-1], words)


def test_histograms_ignore_pre_span_and_post_endpoint_states():
    role = vocabulary(2)
    hidden = torch.tensor([[[0, 0], [-1, 2], [-2, 3], [2, 1], [2, -1], [-2, 4]]])
    valid = torch.tensor([[False, True, True, True, True, False]])
    torch.testing.assert_close(role.histograms(hidden, valid), torch.tensor([[[1.0, 0.0], [0.5, 0.5]]]))
    assert role.histograms(hidden[:, :1], valid[:, :1]).sum().item() == 0


def test_units_require_the_exact_encoder_that_trained_the_projection(tmp_path):
    encoder = tmp_path / "pretrained.pt"
    encoder.write_bytes(b"one")
    role = vocabulary(2)
    torch.save({"units": {"weight": role.weight, "bias": role.bias}, "lag": 2,
                    "encoder_sha": hashlib.sha256(b"one").hexdigest()}, tmp_path / "units.pt")
    assert AcousticUnits.load(encoder).lag == 2
    encoder.write_bytes(b"two")
    with pytest.raises(ValueError, match="same pretraining"):
        AcousticUnits.load(encoder)


def test_local_event_alignment_handles_cold_start_and_unspoken_gaps(tmp_path):
    from adaptive_s2s.acoustic_tokens import LOCAL_EVENTS, LocalEvents

    source = tmp_path / "source"
    source.write_bytes(b"encoder")
    sha = hashlib.sha256(b"encoder").hexdigest()
    probe = {"encoder": sha, "lag": 2, "events": list(LOCAL_EVENTS), "burn_in": 8,
                 "weight": torch.eye(5, 2), "bias": torch.zeros(5)}
    units = vocabulary(2)
    units.events = LocalEvents(probe, sha, units)
    hidden = torch.zeros(15, 2)
    hidden[10, 0] = 1.0
    hidden[11, 0] = 2.0
    hidden[12, 0] = 3.0
    words = [Word("a", 0, 0.5), Word("b", 0.64, 0.80), Word("c", 1.1, 1.2)]
    trace = units.timeline(hidden, words)
    tokens = trace["tokens"]
    assert len(tokens) == 13
    assert all("event_scores" not in t for t in tokens[:8])
    assert tokens[8]["start_ms"] == 640 and tokens[8]["available_ms"] == 880
    assert tokens[8]["event_scores"]["laugh"] == pytest.approx(0.7310586)
    assert tokens[10]["word_index"] is None and tokens[10]["event_scores"]["laugh"] > 0.94
    assert "event_peaks" not in trace["words"][0] and "event_peaks" not in trace["words"][2]
    assert trace["words"][1]["event_peaks"]["laugh"] == pytest.approx(0.880797)
    assert units.timeline(hidden[:11], words)["tokens"] == tokens[:9]
    assert units.timeline(hidden[:1], words)["tokens"] == []
    for diff in [{"lag": 0}, {"events": list(reversed(LOCAL_EVENTS))}, {"encoder": "no"},
                 {"weight": torch.eye(5, 3)}, {"burn_in": -1}, {"bias": torch.full((5,), torch.nan)}]:
        with pytest.raises(ValueError):
            LocalEvents(probe | diff, sha, units)


def test_tone_ids_round_trip_without_reaching_forward(tmp_path):
    from adaptive_s2s.acoustic_tokens import ToneVocabulary

    encoder = tmp_path / "network"
    encoder.write_bytes(b"frozen")
    sha = hashlib.sha256(b"frozen").hexdigest()
    units = vocabulary(2)
    centers = torch.arange(256).float().view(-1, 1).expand(-1, 14)
    head = {"weight": torch.arange(256).float().view(-1, 1).expand(-1, 2),
            "bias": torch.zeros(256), "values": centers, "encoder_sha": sha, "lag": 2}
    data = {"encoder_sha": sha, "lag": 2, "units": {"weight": units.weight, "bias": units.bias},
            "tone_codes": head}
    units = AcousticUnits.from_bound_projection(encoder, data)
    hidden = torch.tensor([[1, 1], [1, 1], [-1, -1], [0, 3], [1, 2], [-2, -2]])
    trace = units.timeline(hidden, [Word("hey", 0.0, 0.16)])
    assert [row["tone_id"] for row in trace["tokens"]] == [0, 255, 255, 0]
    assert trace["tokens"][0]["available_ms"] == 240
    assert units.timeline(hidden[:4], [])["tokens"][0]["tone_id"] == 0
    assert units.timeline(hidden[:2], [])["tokens"] == []
    ids = units.tone.encode(hidden[2:])
    assert ids.dtype == torch.uint8
    torch.testing.assert_close(units.tone.decode(ids), centers[[0, 255, 255, 0]])
    with pytest.raises(ValueError):
        units.tone.decode(ids.long())
    for change in ({"encoder_sha": "other"}, {"lag": 0}, {"weight": torch.eye(256, 3)},
                   {"values": centers[:, :12]}, {"bias": torch.full((256,), torch.inf)}):
        with pytest.raises(ValueError):
            ToneVocabulary(head | change, sha, units)


def test_tone_bytes_support_causal_decoding_without_hidden_states_or_future_words():
    from adaptive_s2s.acoustic_tokens import ToneVocabulary

    units = vocabulary(2)
    decoder = torch.zeros(256, 8)
    decoder[0, 0], decoder[255, 1] = 6, 9
    head = {"weight": torch.arange(256).float().view(-1, 1).expand(-1, 2),
            "bias": torch.zeros(256), "values": torch.zeros(256, 14), "encoder_sha": "fixed", "lag": 2,
            "window": 2, "decoder": decoder}
    units.tone = ToneVocabulary(head, "fixed", units)
    h = torch.tensor([[-1, -1], [-1, -1], [-1, -1], [0, 1], [0, 3], [2, 2]]).float()
    ids = units.tone.encode(h[2:])
    assert ids.tolist() == [0, 0, 255, 255]
    expected = decoder[[0, 0, 255, 255]].mean(0).softmax(0)
    torch.testing.assert_close(units.tone.probabilities(ids)[-1], expected)
    torch.testing.assert_close(units.tone.probabilities(ids[:2]), units.tone.probabilities(ids)[:2])
    assert units.tone.probabilities(ids[:0]).shape == (0, 8)
    long = torch.cat([ids, torch.full((32,), 255, dtype=torch.uint8)])
    torch.testing.assert_close(units.tone.probabilities(long)[-1], decoder[255].softmax(0))
    for change in ({"window": 0}, {"window": True}, {"window": 999},
                   {"decoder": torch.ones(256, 7)}, {"decoder": decoder * float("nan")}):
        with pytest.raises(ValueError):
            ToneVocabulary(head | change, "fixed", units)
    with pytest.raises(ValueError):
        units.tone.probabilities(ids.long())
    with pytest.raises(ValueError):
        units.tone.probabilities(ids[None])
    words = [Word("too", 0.0, .16), Word("now", .16, .32), Word("later", .32, .48)]
    trace = units.timeline(h, words)
    before, now, later = trace["words"]
    assert "tone_prefix" not in before
    assert now["tone_prefix"] == units.timeline(h[:4], words[:2])["words"][1]["tone_prefix"]
    assert now["tone_prefix"]["available_ms"] == 320
    assert now["tone_prefix"]["target_end_ms"] == 160
    assert now["tone_prefix"]["count"] == 2
    assert now["tone_prefix"]["probs"]["angry"] == pytest.approx(float(decoder[0].softmax(0)[0]))
    assert later["tone_prefix"]["probs"]["disgusted"] == pytest.approx(float(expected[1]))
