import array
import copy
import wave

import pytest

from scripts import v6_dialogue_smoke as proof


def write_pcm(path, samples, rate=24000):
    with wave.open(str(path), "wb") as sound:
        sound.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        sound.writeframes(array.array("h", samples).tobytes())


@pytest.mark.parametrize("lead", [1, 145])
def test_shifted_playout_keeps_every_internal_zero(tmp_path, lead):
    path = tmp_path / "sample.wav"
    unit = [0] * lead + [2, 0, 3] + [0] * 9
    write_pcm(path, unit * 3)
    edges = [0, len(unit), 2 * len(unit)]
    pieces = proof.segments(path, edges)
    assert len(pieces) == 3
    assert {p["samples"] for p in pieces} == {3}
    assert {p["peak"] for p in pieces} == {3}
    assert {p["leading"] for p in pieces} == {lead}
    assert pieces[0]["sha256"] == pieces[2]["sha256"]
    write_pcm(path, unit * 2 + [0] * lead + [2, 1, 3])
    assert proof.segments(path, edges)[-1]["sha256"] != pieces[0]["sha256"]


@pytest.mark.parametrize("edges", [[0, 1], [2, 1], [1, 6], [3, 7], [0, 0], [0, 9], [0], [-1, 2]])
def test_ambiguous_or_missing_boundaries_are_refused(tmp_path, edges):
    path = tmp_path / "sample.wav"
    write_pcm(path, [0, 0, 1, 1, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        proof.segments(path, edges)


def test_warm_history_controls_and_interruptions():
    assert proof.layout("audio", False) == [(0, 8), (1, 16), (2, 24)]
    assert proof.layout("audio", True) == [(0, 8), (0, 8), (1, 16)]
    assert proof.layout("words", False) == [(0, 8), (1, 8), (2, 8)]
    assert proof.layout("off", False) == [(0, 8)] * 3
    with pytest.raises(ValueError):
        proof.layout("text", True)


def test_equality_requires_matching_input_and_output_per_turn():
    info = {k: 1 for k in proof.SAME}
    left = {"origin": "stream", "turns": [info] * 3}
    right = copy.deepcopy(left)
    right["origin"] = "replay"
    proof.verify_pair(left, right)
    for key in (
        "pcm",
        "heard",
        "answer",
        "input_samples",
        "bridge_sha",
        "start",
        "generated_count",
        "history_exchanges",
        "prompt_tokens",
        "audio_tokens",
    ):
        bad = copy.deepcopy(right)
        bad["turns"][1][key] = 2
        with pytest.raises(ValueError):
            proof.verify_pair(left, bad)
    with pytest.raises(ValueError):
        proof.verify_pair(left, left)
    right["turns"].pop()
    with pytest.raises(ValueError):
        proof.verify_pair(left, right)


def test_barge_lag_does_not_reassign_stale_audio_to_the_new_turn():
    edges = proof.split_samples([{"t": 2.016, "wall": 2.022}, {"t": 6.304, "wall": 8.276}])
    result = proof.after_cut(
        edges[1], {"trailing": round(1.276 * proof.RATE)}, {"t": 4.736, "wall": 8.27}
    )
    assert edges[1] == round(8.276 * proof.RATE)
    assert result["detection_lag_s"] == pytest.approx(3.534)
    assert result["overrun_s"] == pytest.approx(2.264)
    assert result["ended_before_detection"] is True
    with pytest.raises(ValueError):
        proof.split_samples([{"t": 1.0, "wall": 1.025}, {"t": 2.0, "wall": float("nan")}])


def test_retry_playback_uses_first_eligible_vad_clock_and_actual_cut():
    from scripts import v6_dialogue_smoke as smoke

    endpoint = {"type": "endpoint", "t": 2.0, "wall": 2.05}
    skip = {"type": "overlap_ignored", "t": 4.736, "wall": 4.82}
    cut = {"type": "barge_in", "t": 5.056, "wall": 5.176}
    b = {"type": "endpoint", "t": 6.304, "wall": 6.31}
    c = {"type": "endpoint", "t": 19.104, "wall": 19.11}
    seq = [endpoint, skip, cut, b, c]
    times = smoke.interruption(
        seq, round(6.31 * smoke.RATE), {"trailing": round((6.31 - 5.152) * smoke.RATE)}
    )
    assert times["first_check_s"] == 4.736
    assert times["overrun_s"] == pytest.approx(0.096)
    assert times["from_first_check_s"] == pytest.approx(0.416)
    assert times["rechecks"] == 1 and times["ended_before_detection"] is False
    for bad in (
        [endpoint, cut, skip, b, c],
        [endpoint, skip, b, cut, c],
        [endpoint, b, c],
        seq + [skip],
        [endpoint, skip, skip, cut, b, c],
        [endpoint, skip, dict(cut, wall=5.0), b, c],
    ):
        with pytest.raises(ValueError):
            smoke.interruption(bad, round(6.31 * smoke.RATE), {"trailing": 3000})


def test_compare_playback_needs_identical_inputs_and_final_recognition():
    turn = {"heard": "same final words", "start": 128, "input_samples": 640}
    old = {
        "fallback": "whisper",
        "turns": [dict(turn) for _ in range(3)],
        "interruption": {"first_check_s": 4.736, "from_first_check_s": 2.496},
    }
    current = copy.deepcopy(old)
    current["fallback"] = "bounded"
    current["interruption"]["from_first_check_s"] = 0.416
    assert proof.pair_cut(old, current) == pytest.approx(-2.08)
    for key, value in (("heard", "no"), ("start", 16), ("input_samples", 0)):
        candidate = copy.deepcopy(current)
        candidate["turns"][1][key] = value
        with pytest.raises(ValueError):
            proof.pair_cut(old, candidate)
    with pytest.raises(ValueError):
        proof.pair_cut(old, old)
    current["interruption"]["first_check_s"] = 4.80
    with pytest.raises(ValueError):
        proof.pair_cut(old, current)
