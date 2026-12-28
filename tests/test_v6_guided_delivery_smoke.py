import copy

import pytest

from scripts import v6_guided_delivery_smoke as check


def valid():
    return {
        "heard": "A",
        "samples": 320,
        "ignored": 77,
        "input_sha": "a" * 64,
        "readout": "c" * 64,
        "received": 3917,
        "generated": 8,
        "reply": "B",
        "bridge": "d" * 64,
        "tone_slots": 8,
        "start_sample": 1240,
        "active_sha": "e" * 64,
        "decoder": "steered",
    }


def test_require_same_decoding_path_with_or_without_a_neutral_audio_slot():
    for tokens in (0, 8):
        x = valid() | {"tone_slots": tokens}
        branches = [x | {"origin": kind} for kind in ("stream", "replay")]
        assert check.match(*branches)["stream"] == branches[0]
        for key, bad in (
            ("tone_slots", 8 - tokens),
            ("origin", "stream"),
            ("decoder", "direct"),
            ("samples", 319),
            ("reply", "C"),
            ("active_sha", "a" * 64),
            ("readout", "b" * 64),
        ):
            wrong = copy.deepcopy(branches)
            wrong[1][key] = bad
            with pytest.raises(ValueError):
                check.match(*wrong)


def test_reject_incompatible_models_before_comparing_audio():
    for decoder, slots in (("steered", 2), ("direct", 0), ("arbitrary", 8), ("steered", False)):
        seed = valid() | {"decoder": decoder, "tone_slots": slots}
        with pytest.raises(ValueError):
            check.match(seed | {"origin": "stream"}, seed | {"origin": "replay"})
    seed = valid() | {"decoder": "direct"}
    assert (
        check.match(seed | {"origin": "stream"}, seed | {"origin": "replay"})["replay"]["decoder"]
        == "direct"
    )
