import json
import queue
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from adaptive_s2s.types import Transcript, Word
from inkling_duplex.engine import DuplexEngine, Settings
from inkling_duplex.live import SharedASR
from inkling_duplex.speech import MlxRecognizer, WhisperWordRecognizer, recognize_speech, restore_numeric_spacing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from format_spoken_reasoning import numeric_spacing
from spoken_reasoning import OUT, PROTOCOL

SEGMENT = "Is 0.08 greater than 0.75?"
JOINED = "Is 0 .08 greater than 0 .75?"
TIMED = [(piece, i / 10, (i + 1) / 10) for i, piece in enumerate(JOINED.split())]
TRACE = {"joined": JOINED, "segment": SEGMENT}


def whisper(segment=SEGMENT, words=TIMED):
    recognizer = WhisperWordRecognizer()
    calls = []

    def transcribe(audio):
        calls.append(len(audio))
        return Transcript(segment, [Word(*w, prob=0.9) for w in words])

    recognizer.asr = SimpleNamespace(transcribe=transcribe)
    return recognizer, calls


def test_default_keeps_previous_joined_transcript_and_opt_in_retains_each_timing():
    samples = np.zeros(16000, np.float32)
    recognizer, calls = whisper()
    default = recognize_speech(recognizer, samples)
    assert default.text == JOINED and list(default.words) == TIMED
    assert default.trace() is None
    formatted = recognize_speech(recognizer, samples, numeric_spacing=True)
    assert formatted.text == SEGMENT and formatted.trace() == TRACE
    assert list(formatted.words) == TIMED and calls == [16000, 16000]
    assert recognizer.words(samples) == TIMED


def test_disabled_or_unmatched_surfaces_do_not_change_recognition():
    samples = np.zeros(16000, np.float32)
    recognizer, calls = whisper("Is 0.8 greater than 0.75?")
    result = recognize_speech(recognizer, samples, numeric_spacing=True)
    assert result.text == JOINED and result.trace()["segment"] != SEGMENT
    assert len(calls) == 1
    assert recognize_speech(recognizer, samples[:100], numeric_spacing=True).text == ""
    assert len(calls) == 1
    recognizer, calls = whisper(words=[])
    empty = recognize_speech(recognizer, samples, numeric_spacing=True)
    assert empty.text == SEGMENT and not empty.words and len(calls) == 1
    fallback = SimpleNamespace(words=lambda audio: TIMED, transcribe=lambda audio: pytest.fail("second decode"))
    unchanged = recognize_speech(fallback, samples, numeric_spacing=True)
    assert unchanged.text == JOINED and unchanged.trace() is None


def test_timestamped_non_whisper_recognizer_does_not_switch_backends():
    samples = np.zeros(16000, np.float32)
    recognizer = MlxRecognizer.__new__(MlxRecognizer)
    tokens = [SimpleNamespace(text=" " + w, start=s, end=e) for w, s, e in TIMED]
    recognizer._result = lambda audio: SimpleNamespace(text=SEGMENT, sentences=[SimpleNamespace(tokens=tokens)])
    assert recognize_speech(recognizer, samples).text == JOINED
    result = recognize_speech(recognizer, samples, numeric_spacing=True)
    assert result.text == SEGMENT and result.trace() == TRACE and list(result.words) == TIMED


def test_prefetch_shares_both_surfaces_without_inventing_timestamps_or_reusing_stale_text():
    recognizer, calls = whisper()
    shared = SharedASR(recognizer, numeric_spacing=True)
    samples = np.zeros(16000, np.float32)
    try:
        assert shared.prefetch(0, 1, samples)
        text, copied = shared.recognize(0, 1, samples.copy())
        assert text == SEGMENT and copied == TIMED
        copied.clear()
        cached = shared.recognition(0, 1, samples)
        assert cached.trace() == TRACE and list(cached.words) == TIMED
        assert calls == [16000] and shared.prefetch_hits == 1 and shared.cache_hits == 1
        recognizer.asr = whisper("Changed.", [("Changed.", 0, 1)])[0].asr
        new = shared.recognition(0, 1, samples + 0.01)
        assert new.text == "Changed." and new.trace()["joined"] == "Changed."
        assert cached.trace() == TRACE and shared.calls == 2
    finally:
        shared.close()


def test_offline_engine_keeps_the_raw_asr_trace_out_of_prompt_and_history():
    recognizer, calls = whisper()
    settings = Settings(asr_numeric_spacing=True, use_reasoning=True, use_grounding=True, backchannel=False)
    voice = SimpleNamespace(synthesize=lambda text: np.ones(240, dtype=np.float32))
    components = DuplexEngine(recognizer, None, None, voice, None, settings=settings)
    prepared = components._prepare(np.zeros(16000, np.float32), 1.0, [])
    assert prepared["text"] == SEGMENT and prepared["costs"]["asr_text"] == TRACE
    assert prepared["costs"]["decision"]["source"] == "reasoning"
    assert calls == [16000]


@pytest.mark.parametrize("enabled,speculate,resume", [
    (True, False, False), (True, True, False), (True, True, True), (False, True, False),
])
def test_live_only_commits_the_current_endpoint_and_preserves_word_alignment(enabled, speculate, resume):
    from inkling_duplex.live import LiveComponents, converse
    from inkling_duplex.speech import EnergyVoiceActivity, StaticTurnEnd, VAD_FRAME

    class Source:
        def __init__(self):
            self.frames = queue.Queue()

        def start(self, player, recorder):
            for i in range(80):
                speaking = i < 20 or (resume and 29 <= i < 43)
                self.frames.put(np.full(VAD_FRAME, 0.1 if speaking else 0, np.float32))
            self.frames.put(None)

    recognizer, calls = whisper()
    current = recognizer.asr.transcribe

    def recognize(audio):
        first = resume and not calls
        result = current(audio)
        if first:
            return Transcript("Old.", [Word("Old.", 0, 0.23)])
        return result

    recognizer.asr = SimpleNamespace(transcribe=recognize)
    aligned = []

    def analyze(audio, text, words):
        aligned.append((text, words))
        return SimpleNamespace(formatted="", style=None)

    settings = Settings(
        asr_numeric_spacing=enabled, speculate=speculate, question_silence_s=0.55, statement_silence_s=0.55,
    )
    voice = SimpleNamespace(synthesize=lambda text: np.ones(240, dtype=np.float32))
    llm = SimpleNamespace(stream=lambda prompt, stats: iter(()))
    components = LiveComponents(
        recognizer, EnergyVoiceActivity(), StaticTurnEnd(), voice, llm, prosody=SimpleNamespace(analyze=analyze),
    )
    data = converse(Source(), settings, "unused", components=components)
    committed = [event for event in data["events"] if event["type"] == "endpoint"]
    assert len(committed) == 1
    expected = SEGMENT if enabled else JOINED
    assert committed[0]["heard"] == expected
    assert data["history"][0]["text"] == expected and aligned[-1] == (expected, TIMED)
    assert [e for e in data["events"] if "asr_text" in e] == (committed if enabled else [])
    if enabled:
        assert committed[0]["asr_text"] == TRACE
    assert len(calls) == 1 + resume


def test_runtime_spacing_changes_only_attested_numeric_punctuation():
    cases = [
        ("0 .08", "0.08", "0.08"),
        ("4 ,500 meters", "4,500 meters", "4,500 meters"),
        ("twenty -one", "twenty-one", "twenty-one"),
        ("9 .05 a .m.", "9.05 a.m.", "9.05 a.m."),
        ("9 .05 a .m.", "9:05 a.m.", "9 .05 a .m."),
        ("9 .05 a .m.", "9.05 p.m.", "9 .05 a .m."),
        ("Don't answer 0 .8", "Answer 0.8", "Don't answer 0 .8"),
        ("0 .8", "0 .8", "0 .8"),
    ]
    for joined, segment, selected in cases:
        assert restore_numeric_spacing(joined, segment) == selected


def test_saved_whisper_decodes_keep_all_word_times_and_reproduce_the_study():
    files = [OUT / split / "asr.jsonl" for split in ("calibration", "held")]
    if not all(path.is_file() for path in files):
        pytest.skip("Requires the local spoken reasoning study")
    samples = np.zeros(1600, dtype=np.float32)
    n = 0
    for path in files:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            words = [(w["text"], w["start"], w["end"]) for w in record["words"]]
            recognizer, calls = whisper(record["segment"], words)
            before = recognize_speech(recognizer, samples)
            assert before.text == record["heard"]
            calls.clear()
            after = recognize_speech(recognizer, samples, numeric_spacing=True)
            assert after.text == numeric_spacing(record["heard"], record["segment"])
            assert list(before.words) == list(after.words) == words
            assert after.trace()["segment"] == record["segment"].strip()
            assert len(calls) == 1
            n += 1
    assert n == json.loads(PROTOCOL.read_text())["records"]


def test_live_cli_applies_the_explicit_flag_over_json_without_enabling_it_by_default(monkeypatch):
    from inkling_duplex import live

    seen = []
    monkeypatch.setattr(live, "MicSource", object)

    def capture(_, settings, *args):
        seen.append((settings.asr_numeric_spacing, settings.use_grounding))
        return {"latency": {}}

    monkeypatch.setattr(live, "converse", capture)
    for options in (
        [], ["--asr-numeric-spacing", "--use-grounding"],
        ["--settings", '{"asr_numeric_spacing":true}', "--no-asr-numeric-spacing"],
    ):
        monkeypatch.setattr(sys, "argv", ["live", *options])
        live.main()
    assert seen == [(False, False), (True, True), (False, False)]
    with pytest.raises(TypeError):
        Settings(asr_numeric_spacing="false")
