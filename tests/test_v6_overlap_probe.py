from types import SimpleNamespace

import numpy as np
import pytest

from inkling_duplex.speech import recognize_speech
from scripts import v6_dialogue_asr as asr
from scripts import v6_overlap_probe as p


class Stub:
    def __init__(self):
        self.calls = []

    def transcribe(self, wave, **kwargs):
        self.calls.append((len(wave), kwargs))
        return iter([SimpleNamespace(text=" I wonder "), SimpleNamespace(text=" why.")]), None


def test_single_pass_bounded_decode():
    model = Stub()
    fallback = asr.Bounded(model)
    result = recognize_speech(fallback, np.zeros(10432, np.float32))
    assert result.text == "I wonder why." and not result.words
    assert len(model.calls) == 1
    length, params = model.calls[0]
    assert length == 10432 and params["beam_size"] == 1
    assert params["condition_on_previous_text"] is False
    assert params["temperature"] == 0
    assert params["without_timestamps"] and not params["word_timestamps"]
    assert params["max_new_tokens"] == 16
    fallback.transcribe(np.ones(16000 * 90, np.float32))
    assert model.calls[-1][1]["max_new_tokens"] == 440
    assert not fallback.transcribe(np.ones(128, np.float32))
    assert len(model.calls) == 2


@pytest.mark.parametrize(
    "bad", [np.array([[0.0]], np.float32), np.array([np.nan], np.float32), np.zeros(1200, np.uint8)]
)
def test_bad_audio_does_not_reach_recognizer(bad):
    model = Stub()
    with pytest.raises(ValueError):
        asr.Bounded(model).transcribe(bad)
    assert not model.calls


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Yes.", (False, False)),
        ("uh-huh", (False, False)),
        ("", (False, False)),
        ("Forget a jacket", (True, False)),
        ("Change the plan", (True, True)),
        ("Jacket", (True, False)),
    ],
)
def test_same_utterance_uses_live_taker_for_echo(text, expected):
    assert p.decisions(text, "Don't forget a jacket.") == expected


def test_utterance_groups_are_independent_of_peeking_at_transcriptions():
    assert p.group([(0, 6080, "a", "yeah")]) == "ack"
    assert p.group([(0, 4000, "a", "hi")]) is None
    assert p.group([(0, 7000, "a", "okay"), (7100, 10600, "b", "indeed")]) is None
    assert p.group([(0, 6400, "a", "perfect"), (6900, 11840, "a", "idea")]) is None
    assert (
        p.group([(0, 6400, "a", "i"), (6900, 17200, "a", "wonder"), (17200, 19900, "a", "why")])
        == "speech"
    )
    assert (
        p.group([(0, 6400, "a", "yeah"), (6900, 17200, "a", ""), (17200, 19900, "a", "really")])
        is None
    )


def test_exact_probe_slot_includes_prefix_but_excludes_future():
    src = np.arange(6 * 16000, dtype=np.float32)
    probe = p.prefix(src, 16000)
    assert len(probe) == 10432
    assert probe[0] == 11200
    assert probe[-1] == 21631
    with pytest.raises(ValueError):
        p.prefix(src, 0)
    with pytest.raises(ValueError):
        p.prefix(src, len(src) - 5631)


def test_lag_summary_keeps_every_miss_and_false_interruption():
    rows = [
        {"kind": "ack", "cut": True, "echo": False, "blank": False, "seconds": 0.1},
        {"kind": "speech", "cut": True, "echo": True, "blank": False, "seconds": 0.2},
        {"kind": "speech", "cut": False, "echo": False, "blank": True, "seconds": 0.3},
    ]
    result = p.summary(rows)
    assert result["speech"] == {"n": 2, "cut": 1, "echo_cut": 1, "blank": 1}
    assert result["ack"]["cut"] == 1
    assert result["median_ms"] == pytest.approx(200)
    assert result["p95_ms"] == pytest.approx(300)
    with pytest.raises(ValueError):
        p.summary(rows + [dict(rows[0], seconds=float("nan"))])


def test_one_case_records_both_decisions_even_in_silence():
    stub = Stub()
    row = p.measure(asr.Bounded(stub), np.zeros(10432, np.float32), "I wonder why", "speech")
    assert row["kind"] == "speech" and row["cut"] and not row["echo"] and not row["blank"]
    assert row["seconds"] >= 0 and len(stub.calls) == 1
    quiet = SimpleNamespace(transcribe=lambda audio: "")
    missed = p.measure(quiet, np.zeros(10432, np.float32), "I wonder why", "speech")
    assert missed["blank"] and not missed["cut"] and not missed["echo"]
    assert all(k not in row for k in ("text", "heard", "reference", "pcm"))


def test_deterministic_balanced_by_speaker_selection():
    pool = [("a", x, y, 5) for x in ("sp1", "sp2", "sp3") for y in ("ack", "speech")]
    pool += [("b", "sp1", "speech", 6)]
    assert p.choose(pool, 2) == p.choose(list(reversed(pool)), 2)
    chosen = p.choose(pool, 3)
    assert len(chosen) == 6 and len({x[1:3] for x in chosen}) == 6
    with pytest.raises(ValueError):
        p.choose(pool, 4)


@pytest.mark.parametrize("mode", ["bounded", "moonshine", "whisper"])
def test_dialogue_keeps_primary_asr_and_memory_when_overlap_changes(mode):
    from scripts import v6_dialogue_call as call

    args = call.arguments(["--file", "clip.wav", "--fallback", mode])
    assert args.fallback == mode
    assert args.asr == "stream" and args.memory == "audio"


def test_default_preserves_existing_asr():
    from scripts import v6_dialogue_call as call

    assert call.arguments(["--mic"]).fallback == "whisper"
    with pytest.raises(SystemExit):
        call.arguments(["--mic", "--fallback", "random"])


def test_single_pass_preserves_original_features_and_rejects_repetition():
    model = Stub()
    fallback = asr.SinglePass(model)
    assert recognize_speech(fallback, np.ones(10432, np.float32)).text == "I wonder why."
    opts = model.calls[0][1]
    assert (
        opts["beam_size"] == 5 and opts["no_repeat_ngram_size"] == 3 and opts["temperature"] == 0.0
    )
    assert opts["max_new_tokens"] == 16 and not opts["word_timestamps"]
    assert not opts["condition_on_previous_text"]
    from scripts import v6_dialogue_call as call

    assert call.arguments(["--mic", "--fallback", "single"]).fallback == "single"
