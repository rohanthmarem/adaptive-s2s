from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from threading import Event
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_s2s.acoustic import HOP_MS, frame_levels_db, speech_mask
from inkling_duplex.engine import Settings, generate_reply, synthesize_with_style
from inkling_duplex.llm import Turn
from inkling_duplex.phrases import speakable
from inkling_duplex.speech import KokoroOnnxVoice, OUTPUT_RATE, PhraseSynthesis


class Replay:
    def __init__(self, row, realtime=True, *, include_first_token=False):
        self.row = row
        self.skip_s = 0 if include_first_token else row["first_token_s"]
        self.timer = Event() if realtime else None

    def stream(self, prompt, stats):
        self.origin = perf_counter()
        self.max_lag = 0.0
        self.eos = False
        for piece, at in zip(self.row["pieces"], self.row["token_times"], strict=True):
            self.wait_until(at)
            yield piece
        self.eos = True
        self.wait_until(self.row["total_s"])

    def wait_until(self, at):
        self.at = at
        if self.timer is None:
            return
        deadline = self.origin + at - self.skip_s
        delay = deadline - perf_counter()
        if delay > 0.015:
            self.timer.wait(delay - 0.012)
            delay = deadline - perf_counter()
        if delay > 0:
            self.timer.wait(delay)
        self.max_lag = max(self.max_lag, perf_counter() - deadline)


def inspect_schedule(row):
    decoder = Replay(row, realtime=False)
    phrases, previews = [], []
    active = None

    def propose(text):
        nonlocal active
        if active and active["text"] == text:
            return
        active = None
        if text:
            active = dict(text=text, at=decoder.at, accepted=False)
            previews.append(active)

    def confirm(text, _):
        nonlocal active
        lead = 0.0
        if active and active["text"] == text:
            active["accepted"] = True
            lead = decoder.at - active["at"]
        phrases.append(dict(text=text, at=decoder.at, lead=lead, eos=decoder.eos))
        active = None

    generate_reply(decoder, Settings(preview_speech=True), [Turn("user", "")], confirm, on_preview=propose)
    assert " ".join(p["text"] for p in phrases) == speakable(row["text"])
    first = phrases[0]
    return dict(
        id=row["id"], phrases=len(phrases), previews=len(previews),
        rejected=sum(not p["accepted"] for p in previews),
        first_confirmed_ms=round(1000 * (first["at"] - row["first_token_s"]), 3),
        first_lead_ms=round(1000 * first["lead"], 3), needs_eos=first["eos"],
    )


def measure(row, voice, speed, preview, pool, path):
    decoder = Replay(row)
    style = SimpleNamespace(speed=speed)
    submitted, rendered, delivered, cancellations = [], [], [], []

    def elapsed():
        return round((perf_counter() - decoder.origin) * 1000, 3)

    def synthesize(text):
        start = elapsed()
        cpu = process_time()
        audio = synthesize_with_style(voice, text, style)
        rendered.append(dict(
            text=text, start_ms=start, end_ms=elapsed(), cpu_ms=round((process_time() - cpu) * 1000, 3),
            samples=len(audio),
        ))
        return audio

    def publish(text, audio):
        delivered.append((text, elapsed(), audio))

    def cancel():
        cancellations.append(elapsed())
        voice.cancel()

    queue = PhraseSynthesis(pool, synthesize, publish, lambda: True, cancel=cancel)

    def confirm(text, _):
        submitted.append((text, elapsed()))
        return queue.submit(text)

    cpu = process_time()
    generate_reply(decoder, Settings(preview_speech=preview), [Turn("user", "")], confirm, on_preview=queue.preview if preview else None)
    queue.finish()
    cpu_ms = round((process_time() - cpu) * 1000, 3)
    assert [p for p, _ in submitted] == [p for p, _, _ in delivered]
    assert " ".join(p for p, _ in submitted) == speakable(row["text"])
    first_ms = delivered[0][1]
    position = 0
    clips, phrases = [], []
    for (text, ready, audio), (_, confirmed) in zip(delivered, submitted, strict=True):
        assert ready >= confirmed and audio.dtype == np.float32 and audio.ndim == 1
        assert len(audio) and np.isfinite(audio).all() and np.max(np.abs(audio)) > 1e-3
        gap = max(0, round((ready - first_ms) * OUTPUT_RATE / 1000) - position)
        position += gap
        clips.extend((np.zeros(gap, np.float32), audio))
        active = np.flatnonzero(speech_mask(frame_levels_db(audio, OUTPUT_RATE)))
        assert active.size
        phrases.append(dict(
            text=text, confirmed_ms=confirmed, ready_ms=ready, gap_ms=round(gap * 1000 / OUTPUT_RATE, 3),
            offset=position, gap_samples=gap,
            onset_ms=int(active[0]) * HOP_MS, samples=len(audio),
            pcm_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
        ))
        position += len(audio)
    sf.write(path, np.concatenate(clips), OUTPUT_RATE, subtype="FLOAT")
    return dict(
        id=row["id"], speed=speed, file=path.name, phrases=phrases, renders=rendered,
        first_token_s=row["first_token_s"], total_s=row["total_s"],
        cancel_ms=cancellations, first_ms=first_ms, first_confirmed_ms=phrases[0]["confirmed_ms"],
        first_after_confirm_ms=round(first_ms - phrases[0]["confirmed_ms"], 3),
        max_replay_lag_ms=round(decoder.max_lag * 1000, 3),
        onset_ms=round(first_ms + phrases[0]["onset_ms"], 3),
        completion_to_first_ms=round(1000 * row["first_token_s"] + first_ms, 3),
        last_ready_ms=delivered[-1][1], gap_ms=round(sum(p["gap_ms"] for p in phrases), 3),
        elapsed_playback_ms=round(position * 1000 / OUTPUT_RATE, 3), cpu_ms=cpu_ms,
        last_played_ms=round(first_ms + position * 1000 / OUTPUT_RATE, 3),
        synthesized_ms=round(sum(x["end_ms"] - x["start_ms"] for x in rendered), 3),
    )


METRICS = (
    "first_ms", "first_after_confirm_ms", "onset_ms", "completion_to_first_ms", "last_ready_ms",
    "last_played_ms", "gap_ms", "cpu_ms", "synthesized_ms", "max_replay_lag_ms",
)


def percentiles(values):
    return {f"p{p}": round(float(np.percentile(values, p)), 3) for p in (50, 90, 95)}


def compare(records, arms):
    results = {}
    grouped = {arm: [row for row in records if row["arm"] == arm] for arm in arms}
    for arm, rows in grouped.items():
        metrics = {key: percentiles([row[key] for row in rows]) for key in METRICS}
        metrics["renders"] = sum(len(row["renders"]) for row in rows)
        metrics["delivered"] = sum(len(row["phrases"]) for row in rows)
        metrics["discarded_renders"] = metrics["renders"] - metrics["delivered"]
        metrics["cancelled"] = sum(len(row["cancel_ms"]) for row in rows)
        metrics["gap_count"] = sum(row["gap_ms"] > 0 for row in rows)
        metrics["gap_total_ms"] = round(sum(row["gap_ms"] for row in rows), 3)
        delays = [
            render["end_ms"] - at for row in rows for at in row["cancel_ms"] for render in row["renders"]
            if render["start_ms"] <= at <= render["end_ms"] and not render["samples"]
        ]
        metrics["aborted_syntheses"] = len(delays)
        if delays:
            metrics["abort_latency_ms"] = {**percentiles(delays), "max": round(max(delays), 3)}
        total_frames = sum(p["samples"] for row in rows for p in row["phrases"])
        metrics["synthesis_rtf"] = round(sum(r["synthesized_ms"] for r in rows) * OUTPUT_RATE / (1000 * total_frames), 5)
        metrics["pairs"] = len(rows)
        metrics["relative_to"] = {}
        for base in arms[:arms.index(arm)]:
            pairs = list(zip(rows, grouped[base], strict=True))
            assert all((a["id"], a["speed"], a["round"]) == (b["id"], b["speed"], b["round"]) for a, b in pairs)
            diffs = {key: percentiles([a[key] - b[key] for a, b in pairs]) for key in METRICS}
            diffs["first_earlier"] = sum(a["first_ms"] < b["first_ms"] for a, b in pairs)
            diffs["max_first_delay_ms"] = round(max(0, max(a["first_ms"] - b["first_ms"] for a, b in pairs)), 3)
            misses = [a["first_ms"] - b["first_ms"] for a, b in pairs if len(a["renders"]) > len(a["phrases"])]
            if misses:
                diffs["discarded_first_delta_ms"] = dict(n=len(misses), **percentiles(misses), maximum=round(max(misses), 3))
            for key in ("cpu_ms", "synthesized_ms"):
                diffs[key + "_ratio"] = round(sum(a[key] for a, b in pairs) / sum(b[key] for a, b in pairs), 5)
            phrase_pairs = [pair for a, b in pairs for pair in zip(a["phrases"], b["phrases"], strict=True)]
            assert all(a["text"] == b["text"] for a, b in phrase_pairs)
            diffs["phrases"] = len(phrase_pairs)
            diffs["same_samples"] = sum(a["samples"] == b["samples"] for a, b in phrase_pairs)
            diffs["identical_pcm"] = sum(a["pcm_sha256"] == b["pcm_sha256"] for a, b in phrase_pairs)
            metrics["relative_to"][base] = diffs
        results[arm] = metrics
    return results


def main():
    parser = argparse.ArgumentParser(description="Interleave Kokoro voices on captured token and end-of-stream timestamps")
    parser.add_argument("--traces", type=Path, nargs="+", default=[ROOT / "experiments/synthesis/replay.jsonl"])
    parser.add_argument("--out", type=Path, default=ROOT / "out/synthesis/replay")
    parser.add_argument("--schedule-only", action="store_true", help="Check recorded preview decisions without running synthesis")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--threads", type=int, help="Set a matching CPU cap across all non-runtime arms")
    parser.add_argument("--cpu-bundle", type=Path, default=ROOT / "out/synthesis/accelerate")
    parser.add_argument(
        "--arms", nargs="+", default=["bounded", "preview"],
        choices=["runtime", "bounded", "preview", "accelerate", "accelerate_repeat", "accelerate_preview"],
        help="runtime selects automatic ORT threads, bounded uses --threads, accelerate uses --cpu-bundle, "
             "accelerate_repeat repeats the same non-preview voice to measure timing noise",
    )
    parser.add_argument("--speeds", nargs="+", type=float, default=[0.94, 1.0, 1.06])
    args = parser.parse_args()
    if (args.threads is not None and args.threads < 1) or args.rounds < 1:
        parser.error("positive thread and round counts required")
    if len(set(args.arms)) != len(args.arms):
        parser.error("each arm can only be selected once")
    if not all(0.85 <= speed <= 1.15 for speed in args.speeds):
        parser.error("speeds must fit the live voice limits 0.85 to 1.15")
    args.out.mkdir(parents=True, exist_ok=True)
    schedules = [path.read_bytes() for path in args.traces]
    traces = [json.loads(s) for data in schedules for s in data.splitlines() if s.strip()]
    if not traces:
        parser.error("no token schedules to replay")
    for row in traces:
        assert len(row["token_times"]) == len(row["pieces"]) > 0
        assert row["token_times"][0] == row["first_token_s"]
        assert row["token_times"] == sorted(row["token_times"]) and row["token_times"][-1] <= row["total_s"]
        assert "".join(row["pieces"]) == row["text"]
    decisions = [inspect_schedule(row) for row in traces]
    schedule = dict(
        trace_sha256=hashlib.sha256(b"".join(schedules)).hexdigest(), traces=len(traces),
        **{key: sum(row[key] for row in decisions) for key in ("phrases", "previews", "rejected", "needs_eos")},
        first_eligible=sum(row["first_lead_ms"] > 0 for row in decisions),
        **{key: percentiles([row[key] for row in decisions]) for key in ("first_lead_ms", "first_confirmed_ms")},
    )
    (args.out / "schedule.json").write_text(json.dumps(dict(**schedule, decisions=decisions), indent=2) + "\n")
    if args.schedule_only:
        print(json.dumps(schedule, indent=2))
        return
    os.environ["ONNX_PROVIDER"] = "CPUExecutionProvider"
    os.environ.pop("INKLING_KOKORO_CPU", None)
    voices, setup, arms = {}, {}, {}
    bundle_info = None
    for arm in args.arms:
        threads = 0 if arm == "runtime" else args.threads
        bundle = args.cpu_bundle if arm.startswith("accelerate") else None
        variant = "accelerate" if bundle else "runtime" if arm == "runtime" else "bounded"
        arms[arm] = (variant, arm.endswith("preview"))
        if variant in voices:
            continue
        if bundle:
            bundle_info = json.loads((bundle / "manifest.json").read_text())
        start = perf_counter()
        voice = KokoroOnnxVoice(cpu_threads=threads, cpu_bundle=bundle)
        voice.warm()
        setup[variant] = round((perf_counter() - start) * 1000, 3)
        session = voice.tts._load().sess
        assert session.get_providers() == ["CPUExecutionProvider"]
        assert session.get_session_options().intra_op_num_threads == voice.tts.cpu_threads
        voices[variant] = voice
    names = list(arms)
    results = []
    with ThreadPoolExecutor(max_workers=1) as pool, (args.out / "measurements.jsonl").open("w") as log:
        for repeat in range(args.rounds):
            for i, row in enumerate(traces):
                speed = args.speeds[(i // len(arms) + repeat) % len(args.speeds)]
                shift = (i + repeat) % len(arms)
                for arm in names[shift:] + names[:shift]:
                    variant, preview = arms[arm]
                    path = args.out / f"{i:02d}-{repeat}-{arm}.wav"
                    rec = measure(row, voices[variant], speed, preview, pool, path)
                    rec.update(arm=arm, round=repeat, case=i)
                    results.append(rec)
                    print(json.dumps(rec), file=log, flush=True)
                    print(repeat, row["id"], arm, speed, rec["first_ms"], rec["gap_ms"], flush=True)
    summary = dict(
        host=platform.platform(), platform=platform.machine(), cpus=os.cpu_count(),
        threads={name: v.tts.cpu_threads for name, v in voices.items()},
        thread_limits={key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        versions={p: version(p) for p in ("kokoro-onnx", "onnxruntime", "numpy")},
        trace_sha256=schedule["trace_sha256"],
        trace_count=len(traces), unique_replies=len({r["text"] for r in traces}),
        speeds=args.speeds, rounds=args.rounds, warmup_ms=setup, arms=compare(results, names),
    )
    if bundle_info:
        summary["bundle"] = bundle_info
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["arms"][names[-1]]["relative_to"], indent=2))


if __name__ == "__main__":
    main()
