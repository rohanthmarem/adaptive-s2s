import sys
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_synthesis_stream import Measure, trial
from benchmark_synthesis_pacing import MAX_SKIP, MARGIN, Pacing, SILENT_PEAK, quiet_head
from build_synthesis_stream import FEATURES, SOURCE_WAVE, dependencies
from evaluate_synthesis_stream import measure, playback, positioned, voice_anchor
from spoken_reasoning import digest, write_json
from summarize_synthesis_stream import (
    DESTINATION, asr_regressions, callback_sensitivity, paired, read, select_opening,
)
from synthesis_schedule import anchor, event_stream, schedule
from synthesis_windows import FRAME, PAD, RATE, WINDOWS, WindowSession, overlap
from inkling_duplex.engine import Settings, generate_reply
from inkling_duplex.llm import Turn


@pytest.mark.parametrize(("text", "skip"), [
    ("Got it, we'll wait.", 2), ("Oh, that's rough.", 2), ("Oh, okay. Three weeks.", 2),
    ("Sounds good, Italian for dinner.", 2), ("No, don't book it.", 0),
    ("Yes, there is time.", 0), ("Got it.", 0), ("Well-being matters.", 0),
])
def test_generic_acknowledgements_cannot_count_as_content(text, skip):
    assert anchor(text) == skip


def trace(pieces, reply):
    times = [0.25 + i * 0.04 for i in range(len(pieces))]
    return dict(
        id="example", text=reply, pieces=pieces, token_times=times, first_token_s=times[0],
        total_s=times[-1] + 0.08, speed=0.94, suite="control",
    )


@pytest.mark.parametrize(("pieces", "text"), [
    (["Got", " it", ",", " wait", " here", "."], "Got it, wait here."),
    (["<|content_think", "ing|>", "private", "<|content_text|>", "Safe", " answer", "."], "Safe answer."),
    (["It costs ", "25", ".", "09", " dollars.", " Wait."], "It costs 25.09 dollars. Wait."),
    (["The meeting ", "ends", " at ", "4", ":", "30", "."], "The meeting ends at 4:30."),
    (["Wait", " a ", "minute", "!", "!"], "Wait a minute!!"),
])
def test_replay_uses_the_runtime_preview_and_confirmation_sequence(pieces, text):
    events = []
    stream = SimpleNamespace(stream=lambda prompt, stats: iter(pieces))
    generate_reply(
        stream, Settings(preview_speech=True), [Turn("user", "")],
        lambda text, at: events.append(("confirm", text)),
        on_preview=lambda text: events.append(("preview", text)),
    )
    row = trace(pieces, text)
    assert [(action, phrase) for _, action, phrase in event_stream(row) if action != "end"] == events
    assert " ".join(p["text"] for p in schedule(row)) == text


def test_causal_clock_preserves_end_of_stream_and_does_not_anticipate_confirmation():
    row = trace(["Got", " it", ",", " Next", " week", "."], "Got it, Next week.")
    first, second = schedule(row)
    assert first["preview_s"] == row["token_times"][2]
    assert first["confirmed_s"] == row["token_times"][3]
    assert second["preview_s"] == row["token_times"][-1]
    assert second["confirmed_s"] == row["total_s"]


def test_partition_stops_at_selected_outputs_and_refuses_missing_model_inputs():
    graph = SimpleNamespace(
        node=[
            SimpleNamespace(output=["states"], input=["source"]),
            SimpleNamespace(output=["audio"], input=["states", "scale", ""]),
        ],
        initializer=[SimpleNamespace(name="scale")],
    )
    assert list(dependencies(graph, ["audio"], {"states"})) == [graph.node[-1]]
    with pytest.raises(ValueError, match="source"):
        list(dependencies(graph, ["audio"], set()))


def test_identical_source_frames_have_no_shift_at_overlap():
    rng = np.random.default_rng(21)
    signal = rng.normal(size=150 * FRAME).astype(np.float32)
    joined = overlap(signal[:80 * FRAME], signal[50 * FRAME:], 50, 65, 4)
    np.testing.assert_allclose(joined, signal, rtol=1e-6)
    np.testing.assert_array_equal(joined[:65 * FRAME], signal[:65 * FRAME])
    np.testing.assert_array_equal(joined[69 * FRAME:], signal[69 * FRAME:])


@pytest.mark.parametrize("mode", WINDOWS)
def test_stream_preserves_duration_source_phase_style_and_run_options(mode):
    pytest.importorskip("kokoro_onnx.trim")
    frames = 200
    states = np.ones((1, 512, frames), np.float32)
    signal = np.cos(np.arange(frames * FRAME + PAD) * 0.04).astype(np.float32)
    durations = np.array([4, 25, 1, 65, 5])
    style = np.zeros((1, 256), np.float32)
    speed = np.array([0.94], np.float32)
    inputs = dict(style=style, speed=speed, tokens=np.array([[0, 41, 16, 30, 0]]))
    options = object()
    calls, leading = [], []

    def encode(names, feed, opt):
        assert feed is inputs and opt is options
        return states, signal[None], durations

    def decode(names, feed, opt):
        assert opt is options and feed["style"] is style
        length = feed[FEATURES].shape[-1] * FRAME
        assert feed[SOURCE_WAVE].shape == (1, length + PAD)
        calls.append(length)
        return [feed[SOURCE_WAVE][0, :length]]

    session = WindowSession(SimpleNamespace(run=encode, _model_path=""), SimpleNamespace(run=decode))
    session.space = 16
    session.reset(mode, lambda audio: leading.append((len(calls), audio)))
    result, = session.run(None, inputs, options)
    np.testing.assert_allclose(result, signal[:-PAD], rtol=1e-6)
    if mode == "full":
        assert len(calls) == 1 and not leading
    else:
        assert len(calls) == 2 and leading[0][0] == 1
        np.testing.assert_array_equal(leading[0][1], result[:len(leading[0][1])])
    assert session.events[0]["durations"] == durations.tolist()


class StagedVoice:
    def __init__(self):
        self.partial_ready = Event()
        self.finish = Event()
        self.cancelled = Event()
        self.calls = []

    def reset(self, mode, on_audio):
        self.on_audio = on_audio
        self.events = [dict(trim_head=0, lead_head=0)]

    def synthesize(self, phrase, style):
        self.calls.append((phrase, style.speed))
        signal = np.full(2 * RATE, len(self.calls) * 0.1, np.float32)
        self.on_audio(signal[:RATE])
        self.partial_ready.set()
        assert self.finish.wait(timeout=2)
        return signal

    def cancel(self):
        self.cancelled.set()
        self.finish.set()


def test_exact_preview_sends_one_confirmed_prefix_before_tail_without_repeating_pcm():
    voice = StagedVoice()
    with ThreadPoolExecutor(max_workers=1) as pool:
        speech = Measure(pool, voice, voice, "quick", 0.94)
        speech.preview("Confirmed words.")
        try:
            assert voice.partial_ready.wait(timeout=1)
            assert not speech.blocks
            assert speech.submit("Confirmed words.")
            assert len(speech.blocks) == 1 and not speech.completed
        finally:
            voice.finish.set()
        speech.finish()
    assert voice.calls == [("Confirmed words.", 0.94)]
    assert [len(pcm) for _, index, pcm in speech.blocks] == [RATE, RATE]
    assert speech.completed == ["Confirmed words."]
    assert not voice.cancelled.is_set()


def test_superseded_preview_cannot_publish_a_prefix():
    voice = StagedVoice()
    with ThreadPoolExecutor(max_workers=1) as pool:
        speech = Measure(pool, voice, voice, "quick", 1)
        speech.preview("Earlier answer.")
        assert voice.partial_ready.wait(timeout=1)
        assert speech.submit("Correct answer.")
        speech.finish()
    assert voice.cancelled.is_set()
    assert speech.completed == ["Correct answer."]
    assert len(speech.blocks) == 2
    assert all((pcm == np.float32(0.2)).all() for _, index, pcm in speech.blocks)


def test_interrupted_confirmed_phrase_never_publishes_trailing_audio():
    voice = StagedVoice()
    with ThreadPoolExecutor(max_workers=1) as pool:
        current = Event()
        current.set()
        speech = Measure(pool, voice, voice, "quick", 1, current=current.is_set)
        assert speech.submit("Start here.")
        assert voice.partial_ready.wait(timeout=1)
        current.clear()
        voice.finish.set()
        speech.finish()
    assert len(speech.blocks) == 1
    assert not speech.completed


def test_software_playout_tracks_underflows_and_ignores_initial_filler():
    record = dict(
        text="Got it, wait here.", wall_s=0.642, cpu_s=0.4, max_lag_ms=0,
        schedule=[dict(text="Got it,", preview_s=0.03), dict(text="wait here.")],
        blocks=[
            dict(index=0, ready_s=0.063, samples=RATE // 4),
            dict(index=1, ready_s=0.385, samples=RATE // 8),
            dict(index=1, ready_s=0.641, samples=RATE // 8),
        ],
    )
    signal = np.ones(RATE // 2, np.float32)
    frames = list(positioned(record))
    played = playback(signal, frames)
    expected = measure(record, signal)
    assert expected["onset_ms"] == 64
    assert expected["content_phrase_ms"] == 416
    assert expected["gap_ms"] == 102 + 131
    assert expected["internal_gap_ms"] == 131
    assert len(played) == len(signal) + 233 * 24
    assert np.count_nonzero(played) == len(signal)
    paced = measure(record, signal, hold_ms=96)
    assert paced["content_phrase_ms"] == 416
    assert paced["gap_ms"] == expected["gap_ms"] - 96


@pytest.mark.parametrize("phase", [0, 96, 384, 767])
def test_callback_model_matches_the_live_player_on_frames_and_empty_periods(phase):
    from inkling_duplex.live import FRAME_S, Player

    rng = np.random.default_rng(471)
    block = int(RATE * FRAME_S)
    reports = [
        dict(ready_s=s, samples=n, index=i) for i, (s, n) in enumerate((
            (0.003, 1800), (0.006, 200), (0.133, 3169), (0.29, 780), (0.320, 2200), (0.72, 29),
        ))
    ]
    audio = rng.normal(size=sum(r["samples"] for r in reports)).astype(np.float32)
    plan = list(positioned(dict(blocks=reports), phase=phase))
    player = Player()
    rendered, cursor, incoming = [], 0, 0
    for sample in range(phase, plan[-1]["stop"] + block, block):
        while incoming < len(reports) and reports[incoming]["ready_s"] * RATE <= sample:
            end = cursor + reports[incoming]["samples"]
            player.enqueue(audio[cursor:end], str(incoming))
            incoming += 1
            cursor = end
        rendered.append(player.pull(block))
    output = np.concatenate(rendered)
    assert not player.active
    assert player.spoken_text() == "0 1 2 3 4 5"
    padded = np.zeros_like(output)
    padded[plan[0]["start"] - phase:plan[-1]["stop"] - phase] = playback(audio, plan)
    np.testing.assert_array_equal(output, padded)


def test_word_alignment_skips_openers_and_leaves_missing_anchors_unscored():
    sample = dict(text="Oh, that's rough. What happened?")
    transcript = dict(words=[dict(text=w, start=i * 0.25) for i, w in enumerate(sample["text"].split())])
    assert voice_anchor(sample, transcript) == 500
    del transcript["words"][2]
    assert voice_anchor(sample, transcript) is None


def test_complete_direct_reply_roundtrips_ordered_blocks_and_target_speed(tmp_path):
    voice = StagedVoice()
    voice.finish.set()
    row = dict(id="trial", text="First phrase.", suite="phase5", speed=1.05)
    with ThreadPoolExecutor(max_workers=1) as pool:
        record = trial(row, "context", voice, voice, pool, tmp_path / "render.wav")
    assert voice.calls == [("First phrase.", 1.05)]
    assert sum(b["samples"] for b in record["blocks"]) == 2 * RATE
    assert all(b["ready_s"] >= record["confirmations"][0][0] for b in record["blocks"])


@pytest.mark.parametrize("count", [0, 2, MARGIN, MARGIN + 10, 2 * MARGIN, MAX_SKIP + MARGIN + 30])
def test_quiet_head_never_removes_audible_samples_or_the_safety_margin(count):
    audio = np.full(RATE, 0.25, np.float32)
    audio[:count] = np.linspace(-0.0005, 0.0004, count, dtype=np.float32)
    drop = quiet_head(audio)
    assert 0 <= drop <= min(MAX_SKIP, max(0, count - MARGIN))
    assert np.abs(audio[:drop]).max(initial=0) < SILENT_PEAK
    if count > MAX_SKIP + MARGIN:
        assert drop >= MAX_SKIP - 24
    assert quiet_head(np.zeros(RATE, np.float32)) == 0


def test_cache_accepts_only_confirmed_phrases_and_distinguishes_style_voice_and_punctuation():
    calls = []

    def render(text, style):
        calls.append((text, style.speed))
        return np.ones(RATE, np.float32)

    voice = SimpleNamespace(voice="af_heart", speed=1.0, synthesize=render, cancel=lambda: None)
    cache = OrderedDict()
    with ThreadPoolExecutor(max_workers=1) as pool:
        stale = Pacing(pool, voice, cache, "combined", 1.0)
        stale.preview("Wrong answer.")
        stale.pending[1].result(timeout=1)
        stale.finish()
        assert not cache and not stale.blocks
        for text, speed in (("Good.", 1.0), ("Good.", 1.0), ("Good!", 1.0), ("Good.", 0.94)):
            run = Pacing(pool, voice, cache, "combined", speed)
            assert run.submit(text)
            run.finish()
        voice.voice = "af_bella"
        changed = Pacing(pool, voice, cache, "combined", 1.0)
        changed.submit("Good.")
        changed.finish()
    assert calls == [("Wrong answer.", 1.0), ("Good.", 1.0), ("Good!", 1.0), ("Good.", 0.94), ("Good.", 1.0)]


def test_trim_is_bounded_once_and_keeps_the_full_filler_budget_in_the_queue():
    samples = np.ones(RATE, np.float32)
    samples[:RATE // 10] = 0
    voice = SimpleNamespace(voice="af_heart", speed=1.0, synthesize=lambda text, style: samples, cancel=lambda: None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        run = Pacing(pool, voice, OrderedDict(), "trim", 1.0)
        for text in ("Got it,", "Monday works.", "What time?"):
            run.submit(text)
        run.finish()
    sizes = [len(audio) for at, index, audio in run.blocks]
    assert sizes[0] == sizes[2] == RATE
    assert RATE - MAX_SKIP <= sizes[1] <= RATE - MAX_SKIP + 24


def paired_trial(folder, arm, first, block, tail):
    path = folder / arm / "demo.wav"
    path.parent.mkdir(exist_ok=True)
    sf.write(path, np.concatenate((block, tail)), RATE, subtype="FLOAT")
    write_json(path.with_suffix(".json"), dict(
        id="demo", arm=arm, speed=1.0, text=first + " Here's why.", pcm_sha256=digest(path),
        blocks=[dict(index=0, samples=len(block), ready_s=0.1), dict(index=1, samples=len(tail), ready_s=0.42)],
        schedule=[dict(text=first), dict(text="Here's why.")],
    ))
    return dict(id="demo", arm=arm, source=arm)


@pytest.mark.parametrize("first", ["Got it,", "Sounds good.", "Oh, okay.", "Monday works."])
def test_policy_estimate_selects_one_intact_trial_from_the_first_phrase_only(tmp_path, first):
    audio = np.full(RATE, -0.1, np.float32)
    audio[:2 * MARGIN] = 0
    drop = quiet_head(audio)
    baseline = paired_trial(tmp_path, "current", first, audio, audio)
    take = first == "Monday works."
    trial_row = paired_trial(tmp_path, "trim", first, audio[drop:] if take else audio, audio if take else audio[drop:])
    selection, (_, eligible, removed) = select_opening(tmp_path, baseline, trial_row)
    assert eligible == take and removed == (drop if take else 0)
    assert selection["source"] == ("trim" if take else "current")
    if take:
        changed = audio.copy()
        changed[-1] = 0
        paired_trial(tmp_path, "trim", first, audio[drop:], changed)
        with pytest.raises(ValueError, match="opening-only"):
            select_opening(tmp_path, baseline, trial_row)


def test_unchanged_release_sensitivity_detects_new_underflows_for_a_shortened_first_block():
    record = dict(blocks=[
        dict(ready_s=0.0, samples=int(0.35 * RATE), index=0),
        dict(ready_s=0.41, samples=RATE, index=1),
    ])
    summary = callback_sensitivity([(record, True, MAX_SKIP)])
    assert summary["new"] == [0, 1]
    assert summary["baseline"] == [0, 0] and summary["opening_only"] == [0, 1]
    assert summary["max_added_ms"] == [40.0, 40.0]


def test_unmatched_content_words_do_not_become_zeros_or_shift_scenario_pairing():
    def observation(id, group, time):
        return dict(id=id, group=group, metrics={"start": time})

    before = [observation("a", 1, 100), observation("b", 1, 200), observation("c", 2, None)]
    after = [observation("a", 1, 90), observation("b", 1, 230), observation("c", 2, 250)]
    result = paired(before, after, "start")
    assert result["n"] == 2 and result["groups"] == 1
    assert result["mean"] == 10 and result["mean_ci95"] == [10, 10]
    with pytest.raises(ValueError, match="Unpaired"):
        paired(before, after[::-1], "start")


def test_error_audit_keeps_trailing_repetition_and_missing_words_as_regressions():
    before = [dict(id=i, asr={"number_normalized_errors": 0}) for i in range(2)]
    after = [
        dict(asr=dict(number_normalized_errors=1, transcript="Try 3 bags. Bags.")),
        dict(asr=dict(number_normalized_errors=1, transcript="Try bags.")),
    ]
    result = asr_regressions(before, after, [(dict(text="Try three bags."), True, 1)] * 2)
    assert [r["extra_errors"] for r in result] == [1, 1]
    assert [r["full_target_then_insertions"] for r in result] == [True, False]


def test_archived_report_marks_rejected_candidates_and_separates_the_narrower_shipping_rule():
    report = read(DESTINATION)
    assert not report["post_hoc_opening_only_estimate"]["fresh_runtime_measurement"]
    runs = report["runs"]
    for arm in ("quick", "context", "restore"):
        assert {"drift", "asr"} <= set(runs["probe4"]["arms"][arm]["failures"])
    assert "gap" in runs["pacedheld4"]["arms"]["combined"]["failures"]
    for name in ("paceddev4", "pacedheld4", "pacedreference4_phase5", "pacedreference4_v5_direct"):
        original = runs[name]["arms"]["current"]
        estimate = runs[name]["post_hoc_opening_only_estimate"]
        comparison = estimate["opening_only"]
        assert comparison["n"] == original["n"] == comparison["quality"]["retained_exact"]
        assert 0 < estimate["adjusted"] <= estimate["eligible"] < original["n"]
        assert comparison["quality"]["max_removed_peak"] < SILENT_PEAK
        assert len(estimate["asr_regressions"]) == comparison["asr"]["new_error_turns"]
    phase5 = runs["pacedreference4_phase5"]
    before = phase5["arms"]["current"]["asr"]
    after = phase5["post_hoc_opening_only_estimate"]["opening_only"]["asr"]
    assert after["words"] == before["words"] and after["number_normalized_errors"] > before["number_normalized_errors"]
