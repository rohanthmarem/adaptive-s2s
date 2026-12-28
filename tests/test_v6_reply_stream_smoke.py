from copy import deepcopy

import pytest

from scripts import v6_reply_stream_smoke as smoke


def pair(origin):
    return {
        "encoder": "small",
        "fallback": "whisper",
        "backend": "mlx",
        "scenario": "spaced",
        "origin": origin,
        "turns": [{**{k: i for k in smoke.FIXED}, "first_audio_s": 0.41} for i in range(3)],
    }


def test_separates_render_schedule_from_pcm():
    stream, replay = pair("stream"), pair("replay")
    replay["turns"][0]["first_audio_s"] = 0.9
    assert smoke.parity(stream, replay) == 3


@pytest.mark.parametrize(
    "key",
    [
        "input_samples",
        "start",
        "heard",
        "answer",
        "audio_tokens",
        "pcm",
        "bridge_sha",
        "generated_count",
    ],
)
def test_rejects_mismatched_turns(key):
    stream, replay = pair("stream"), pair("replay")
    replay["turns"][2][key] += 1
    with pytest.raises(ValueError):
        smoke.parity(stream, replay)


def test_forbids_self_comparison_and_missing_edges():
    stream, replay = pair("stream"), pair("replay")
    with pytest.raises(ValueError):
        smoke.parity(stream, deepcopy(stream))
    replay["turns"].pop()
    with pytest.raises(ValueError):
        smoke.parity(stream, replay)


def test_tick_group_counts():
    assert [smoke.slot_count(n) for n in (1280, 5119, 5120, 6399, 6400, 31425, 35009)] == [
        1,
        1,
        1,
        1,
        2,
        6,
        7,
    ]
    for n in (1279, 0, -1, 6400.5):
        with pytest.raises(ValueError):
            smoke.slot_count(n)
