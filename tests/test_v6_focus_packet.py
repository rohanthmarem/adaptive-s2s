from pathlib import Path

import pytest


@pytest.fixture
def packet(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v6_focus_packet

    return v6_focus_packet


def test_fold_key_prevents_actor_or_calibration_scope_mixing(packet):
    assert packet.fold_key({"ex03", "ex01"}) == "ex01+ex03"
    for actors in [set(), {"../x"}, {"ex01+ex03"}, {"ex01", "ex02", "ex03"}, {"ex05"}]:
        with pytest.raises(ValueError):
            packet.fold_key(actors)


def test_projection_uses_only_decoded_bytes_and_keeps_uncovered_words_missing(packet):
    rows = [
        {"text": "so", "focus_id": 100},
        {"text": "so", "focus_id": 201},
        {"text": "far", "affect": {"value": 1.}, "prob": 1.0},
        {"text": "away", "focus_id": 1},
    ]
    assert packet.byte_scores(rows) == {"so": 200 / 254, "away": 0.}
    with pytest.raises(ValueError):
        packet.byte_scores([{"text": "so", "focus_id": 0}])


def test_clipping_never_creates_a_reference_word(packet):
    transcript = packet.as_transcript([["hey", 7, 8], ["wait", 8.5, 10]])
    assert transcript.text == "hey wait"
    assert [(w.start, w.end) for w in transcript.words] == [(.14, .16), (.17, .2)]
    assert packet.as_transcript([]).words == []
    for invalid in [("hey", 0, float("inf")), ("hey", 4, 4), ("", 1, 2), ("me", -1, 0)]:
        with pytest.raises(ValueError):
            packet.as_transcript([invalid])


def test_displayed_number_retains_one_shared_code_and_unknown_tokens_are_not_words(packet):
    rows = [{"text": "Then", "focus_id": 128}, {"text": "8,000.", "focus_id": 234},
            {"text": "A27", "focus_id": 100}, {"text": "now"}]
    assert packet.spoken_scores(rows) == {"then": .5, "eight": 233 / 254, "thousand": 233 / 254}
    assert packet.spoken_scores(rows, split_numbers=False) == {"then": .5}
