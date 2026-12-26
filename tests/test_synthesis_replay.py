import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from inkling_duplex.speech import OUTPUT_RATE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark_synthesis
import benchmark_synthesis_cancel
from benchmark_synthesis import compare, inspect_schedule, measure
from benchmark_synthesis_cancel import interrupt
from check_synthesis import compare_clip, metrics, timing_control, unpack
from check_synthesis_playback import check_recording


class WaveVoice:
    def synthesize(self, text, style):
        assert style.speed == 1.06
        return (0.1 * np.sin(np.arange(960, dtype=np.float32) * 0.06)).astype(np.float32)

    def cancel(self):
        pytest.fail("An exact preview should be accepted")


def test_replay_can_include_decoder_startup_for_real_time_playback(monkeypatch):
    row = dict(first_token_s=2.5, pieces=["Thank", " you."], token_times=[2.5, 2.7], total_s=2.9)
    clock = SimpleNamespace(now=0.0)

    def advance(delay):
        clock.now += delay

    monkeypatch.setattr(benchmark_synthesis, "perf_counter", lambda: clock.now)
    for include, expected in ((False, [0, 0.2, 0.4]), (True, [2.5, 2.7, 2.9])):
        replay = benchmark_synthesis.Replay(row, include_first_token=include)
        replay.timer = SimpleNamespace(wait=advance)
        observed = [clock.now - replay.origin for _ in replay.stream("", None)]
        observed.append(clock.now - replay.origin)
        assert observed == pytest.approx(expected)


def test_recorded_playback_rejects_leaked_audio_and_truncation(tmp_path):
    path = tmp_path / "speech.wav"
    first = np.full(512, 0.12345, np.float32)
    second = np.full(237, -0.37, np.float32)
    clips = [("First.", first), ("Second.", second)]
    silence = np.zeros(100, np.float32)
    joined = np.concatenate((silence, first, silence, second))
    sf.write(path, joined, OUTPUT_RATE)
    offsets, onset = check_recording(path, clips)
    assert offsets == [100, 712] and onset == pytest.approx(100 / OUTPUT_RATE)
    for broken in (joined[:-1], np.concatenate((first, joined)), np.concatenate((joined, second))):
        sf.write(path, broken, OUTPUT_RATE)
        with pytest.raises(AssertionError):
            check_recording(path, clips)


def test_interruption_records_worker_release_and_rejects_stale_samples():
    cancelled = Event()
    session = SimpleNamespace()
    voice = SimpleNamespace(
        tts=SimpleNamespace(_load=lambda: SimpleNamespace(sess=session)),
        synthesize=lambda text, style: session.run(text),
        cancel=cancelled.set,
    )

    def generate(text):
        if text != "Reference":
            assert cancelled.wait(1)
        return np.zeros(0, np.float32) if text == "Cancelled" else np.ones(100, np.float32)

    session.run = generate
    _, result = interrupt(voice, "Cancelled", 1)
    assert session.run is generate
    assert result["samples"] == 0 and result["cancel_to_idle_ms"] >= result["caller_ms"]
    cancelled.clear()
    with pytest.raises(RuntimeError, match="got 100 samples"):
        interrupt(voice, "Stale", 1)
    assert session.run is generate
    _, result = interrupt(voice, "Reference", None)
    assert result["samples"] == 100 and result["cancel_to_idle_ms"] is None


def test_cancellation_sweep_rotates_order_and_compares_intact_references(monkeypatch, tmp_path):
    def interrupt_fake(voice, text, delay):
        samples = np.ones(8, np.float32) * voice if delay is None else np.empty(0, np.float32)
        return samples, dict(delay_s=delay, cancel_to_idle_ms=1)

    monkeypatch.setattr(benchmark_synthesis_cancel, "interrupt", interrupt_fake)
    voices = {"control": 1.0, "candidate": 1.0}
    benchmark_synthesis_cancel.benchmark(voices, [[1], [2]], tmp_path)
    rows = json.loads((tmp_path / "timings.json").read_text())
    assert [r["arm"] for r in rows[:4]] == ["control", "candidate", "candidate", "control"]
    assert [r["arm"] for r in rows[6:10]] == ["candidate", "control", "control", "candidate"]
    voices["candidate"] = 0.5
    with pytest.raises(AssertionError):
        benchmark_synthesis_cancel.benchmark(voices, [[1], [2]], tmp_path)


def test_schedule_only_counts_superseded_candidates_and_respects_eos_without_a_voice(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark_synthesis, "KokoroOnnxVoice", lambda **kw: pytest.fail("model loaded"))
    monkeypatch.setattr("sys.argv", [
        "benchmark_synthesis", "--traces", str(benchmark_synthesis.ROOT / "experiments/synthesis/misses.jsonl"),
        "--out", str(tmp_path), "--schedule-only",
    ])
    benchmark_synthesis.main()
    schedule = json.loads((tmp_path / "schedule.json").read_text())
    assert (schedule["phrases"], schedule["previews"], schedule["rejected"]) == (6, 9, 4)
    assert schedule["first_eligible"] == schedule["needs_eos"] == 5
    cases = {row["id"]: row for row in schedule["decisions"]}
    assert cases["domain"]["first_lead_ms"] == 150
    assert cases["trailing_quote"]["rejected"] == cases["decimal"]["rejected"] == 0
    assert cases["question_exclamation"]["rejected"] == 1
    assert cases["question_exclamation"]["first_confirmed_ms"] == 540
    assert cases["question_exclamation"]["first_lead_ms"] == 120


def test_first_boundary_at_eos_timestamp_can_still_be_confirmed_by_a_token():
    row = inspect_schedule(dict(
        id="tied", text="That's fine, Friday works.", first_token_s=2.0, total_s=2.28,
        pieces=["That's", " fine", ",", " Friday works."], token_times=[2.0, 2.05, 2.11, 2.28],
    ))
    assert row["first_confirmed_ms"] == 280 and row["first_lead_ms"] == 170
    assert row["needs_eos"] is False


def test_replay_reconstructs_first_token_does_not_publish_before_confirmation_and_saves_pcm(tmp_path):
    trace = dict(
        id="turn", text="That's fine, Friday works.", first_token_s=1.0, total_s=1.005,
        pieces=["That's", " fine", ",", " Friday", " works", "."], token_times=[1.0] * 6,
    )
    path = tmp_path / "test.wav"
    with ThreadPoolExecutor(max_workers=1) as pool:
        row = measure(trace, WaveVoice(), 1.06, True, pool, path)
    assert row["completion_to_first_ms"] == pytest.approx(row["first_ms"] + 1000)
    assert [p["text"] for p in row["phrases"]] == ["That's fine,", "Friday works."]
    assert row["last_ready_ms"] >= 4.9
    assert all(p["ready_ms"] >= p["confirmed_ms"] for p in row["phrases"])
    playback, clips = unpack(tmp_path, row)
    assert len(clips) == 2 and len(playback) >= 1920
    playback[0] = 1
    sf.write(path, playback, OUTPUT_RATE, subtype="FLOAT")
    with pytest.raises(AssertionError):
        unpack(tmp_path, row)


def test_replay_distinguishes_finished_and_aborted_discards_from_published_audio():
    base = dict(
        id="one", speed=1.0, round=0, arm="bounded", first_ms=120, onset_ms=140,
        first_after_confirm_ms=20, completion_to_first_ms=230, last_ready_ms=120, last_played_ms=1120,
        cancel_ms=[], cpu_ms=130, synthesized_ms=20, max_replay_lag_ms=0.2, gap_ms=0,
        phrases=[dict(text="Hello.", samples=OUTPUT_RATE, pcm_sha256="same")],
        renders=[dict(start_ms=100, end_ms=120, samples=OUTPUT_RATE)],
    )
    candidate = {
        **base, "arm": "preview", "cancel_ms": [60], "first_ms": 125,
        "renders": [
            dict(start_ms=0, end_ms=20, samples=900),
            dict(start_ms=50, end_ms=61.8, samples=0),
            dict(start_ms=100, end_ms=125, samples=OUTPUT_RATE),
        ],
    }
    result = compare([base, candidate], ["bounded", "preview"])["preview"]
    assert result["discarded_renders"] == 2 and result["delivered"] == 1
    assert result["aborted_syntheses"] == 1 and result["abort_latency_ms"]["max"] == 1.8
    paired = result["relative_to"]["bounded"]
    assert paired["identical_pcm"] == 1 and paired["discarded_first_delta_ms"]["maximum"] == 5


def test_waveform_checks_surface_sample_count_differences_and_exclude_exact_pairs_from_snr():
    x = np.sin(np.arange(8000, dtype=np.float32) * 0.06) * 0.1
    clips = [compare_clip("Hello.", x, other) for other in (x, x[:-1], x * 0.99)]
    report = metrics([{"clips": clips}])
    assert report["identical"] == report["length_changes"] == report["max_abs_delta_samples"] == 1
    assert report["snr_db"]["n"] == 1
    assert report["snr_db"]["minimum"] == pytest.approx(40, abs=0.01)


def test_counterfactuals_exchange_only_the_scheduling_gaps():
    def layout(gap):
        return dict(phrases=[dict(gap_samples=0, samples=3), dict(gap_samples=gap, samples=3)])

    observed = []

    def recognize(audio):
        observed.append(audio.tolist())
        return "Pause." if len(audio) == 8 else "Go!"

    a, b = [np.full(3, 1, np.float32)] * 2, [np.full(3, 2, np.float32)] * 2
    control = timing_control(recognize, dict(baseline="pause", candidate="go"), layout(2), layout(0), a, b)
    assert observed == [[2, 2, 2, 0, 0, 2, 2, 2], [1, 1, 1, 1, 1, 1]]
    assert control["matches_baseline_timing"] and control["matches_candidate_timing"]


@pytest.mark.parametrize("native", [True, False])
def test_benchmark_interleaves_matching_cases_across_multiple_trace_files(tmp_path, monkeypatch, native):
    arms = ["accelerate", "accelerate_repeat", "accelerate_preview"] if native else ["runtime", "bounded", "preview"]
    created_threads = []

    class Voice(WaveVoice):
        def __init__(self, cpu_threads, cpu_bundle):
            assert cpu_bundle == (tmp_path if native else None)
            threads = 4 if cpu_threads is None else cpu_threads
            created_threads.append(threads)
            session = SimpleNamespace(
                get_providers=lambda: ["CPUExecutionProvider"],
                get_session_options=lambda: SimpleNamespace(intra_op_num_threads=threads),
            )
            self.tts = SimpleNamespace(cpu_threads=threads, _load=lambda: SimpleNamespace(sess=session))

        def warm(self):
            pass

    files = [tmp_path / f"part{i}.jsonl" for i in (1, 2)]
    for i, path in enumerate(files):
        row = dict(
            id=str(i), text="All right.", first_token_s=0, total_s=0.005,
            pieces=["All", " right", "."], token_times=[0.0] * 3,
        )
        path.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(benchmark_synthesis, "KokoroOnnxVoice", Voice)
    monkeypatch.setenv("INKLING_KOKORO_CPU", str(tmp_path))
    monkeypatch.setenv("ONNX_PROVIDER", "CPUExecutionProvider")
    (tmp_path / "manifest.json").write_text("{}")
    monkeypatch.setattr("sys.argv", [
        "benchmark_synthesis", "--traces", *map(str, files), "--out", str(tmp_path),
        "--arms", *arms, "--cpu-bundle", str(tmp_path), "--rounds", "1", "--speeds", "1.06",
    ])
    benchmark_synthesis.main()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert created_threads == ([4] if native else [0, 4])
    assert summary["threads"] == ({"accelerate": 4} if native else {"bounded": 4, "runtime": 0})
    assert summary["arms"][arms[-1]]["relative_to"][arms[0]]["identical_pcm"] == 2
    records = [json.loads(s) for s in (tmp_path / "measurements.jsonl").read_text().splitlines()]
    assert [r["case"] for r in records] == [0, 0, 0, 1, 1, 1]
    assert [r["arm"] for r in records] == arms + arms[1:] + arms[:1]
