from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import fmean
from threading import current_thread
from time import perf_counter, process_time

from scripts import v6_phrase_timing as d27


D27_SHA = "d2eb576f696b51ddbad15982d5d733afadbb47ebbfb5a976327c096fe7797add"
ARMS = ("fresh", "persistent")
RATE = 24000
THRESHOLD = 1e-4


def schedule(panel):
    if len(panel) != 10 or len({c.id for c in panel}) != 10:
        raise ValueError("Expected ten distinct D27 turns")
    blocks = []
    for half, order in enumerate((ARMS, ARMS[::-1])):
        turns = panel[5 * half:5 * half + 5]
        if tuple(c.team for c in turns) != d27.TEAMS:
            raise ValueError("Changed D27 team order")
        turns = turns[half:] + turns[:half]
        blocks.extend((arm, turns) for arm in order)
    return blocks


class Probe:
    def __init__(self, voice):
        self.voice = voice
        self.warmer = None
        self.threads = set()
        self.calls = []

    @property
    def _ready(self):
        return self.voice._ready

    def warm(self):
        self.warmer = current_thread()
        self.voice.warm()
        if not self._ready:
            raise RuntimeError("Voice warmup returned no audio")

    def cancel(self):
        self.voice.cancel()

    def synthesize(self, text):
        start = perf_counter()
        samples = self.voice.synthesize(text)
        elapsed = perf_counter() - start
        self.calls.append((current_thread(), samples, elapsed))
        return samples

    def measure(self, row, arm):
        import numpy as np

        calls, self.calls = self.calls, []
        first_index = first_time = None
        frames = 0
        cursor = 0.0
        parts = row.get("audio", {}).get("voice", [])
        row["backend_calls"] = len(calls)
        if row.get("delivery", {}).get("cancelled"):
            row.update(nonquiet_index=None, estimated_nonquiet_s=None)
            for part in parts:
                part["nonquiet_index"] = None
            return
        for (_, raw, elapsed), part in zip(calls, parts, strict=True):
            if len(raw) != part["frames"] or d27.digest(raw, "<f4") != part["pcm_sha256"]:
                raise ValueError("Backend and delivery returned different PCM")
            active = np.abs(raw) > THRESHOLD
            index = int(active.argmax()) if active.any() else None
            part.update(backend_s=elapsed, nonquiet_index=index)
            cursor = max(cursor, part["pcm_s"])
            if first_index is None and index is not None:
                first_index = frames + index
                first_time = cursor + index / RATE
            cursor += len(raw) / RATE
            frames += len(raw)
        if calls:
            owners = {thread for thread, _, _ in calls}
            if len(owners) != 1:
                raise RuntimeError("An utterance crossed voice threads")
            owner = next(iter(owners))
            if arm == "fresh" and (owner is self.warmer or owner in self.threads or owner.is_alive()):
                raise RuntimeError("The fresh arm must retire its voice thread after every turn")
            if arm == "persistent" and (owner is not self.warmer or not owner.is_alive()):
                raise RuntimeError("The persistent arm must synthesize on the warmup thread")
            self.threads.add(owner)
        row.update(nonquiet_index=first_index, estimated_nonquiet_s=first_time)


def issues(clip, pair):
    problems = set()
    for arm, row in pair.items():
        if row["status"] != "candidate":
            problems.add(arm + "/" + row["status"])
        delivery = row.get("delivery", {})
        if delivery.get("cancelled") or delivery.get("backpressure"):
            problems.add(arm + "/interrupted")
            if row.get("audio", {}).get("frames", 0):
                problems.add(arm + "/stale_pcm")
        if "request" not in row:
            problems.add(arm + "/no_request")
            continue
        req, language = row["request"], row["language"]
        if req["limited"] or req["incomplete"]:
            problems.add(arm + "/truncated")
        if req["tick_source"] != "stream" or req["control"] != "audio":
            problems.add(arm + "/route")
        if row["input_sha256"] != clip.pcm or req.get("input_samples") != clip.stop - clip.start:
            problems.add(arm + "/input")
        for flag in ("natural", "verified_ids", "causal_prefixes", "offers_match", "exact_text"):
            if not language[flag]:
                problems.add(arm + "/" + flag)
        if not row["audio"]["usable"] or delivery["sample_rate"] != RATE or row["nonquiet_index"] is None:
            problems.add(arm + "/pcm")
    if any("request" not in r for r in pair.values()):
        return problems
    a, b = (pair[arm] for arm in ARMS)
    for group, fields in (
        (None, ("asr_sha256", "nonquiet_index")),
        ("request", ("speech_sha256", "code")),
        ("language", ("prompt_ids", "token_ids", "offer_positions", "decoded_sha256", "rendered_sha256")),
        ("audio", ("pcm_sha256", "frames")),
    ):
        left, right = (row[group] if group else row for row in (a, b))
        for field in fields:
            if left.get(field) is None or left.get(field) != right.get(field):
                problems.add("identity/" + field)
    for field in ("text_sha256", "frames", "pcm_sha256", "leading_zero_frames", "nonquiet_index"):
        if [p[field] for p in a["audio"]["voice"]] != [p[field] for p in b["audio"]["voice"]]:
            problems.add("phrase/" + field)
    return problems


def clocks(row, startup):
    parts = row["audio"]["voice"]
    onset = row["asr_s"] + row["estimated_nonquiet_s"]
    handoff = parts[0]["pcm_s"] - parts[0]["entry_s"]
    return d27.clocks(row) | {
        "charged_ready": startup + row["asr_s"] + row["audio"]["ready_s"],
        "estimated_nonquiet": row["estimated_nonquiet_s"],
        "recognition_to_nonquiet": onset,
        "charged_nonquiet": startup + onset,
        "backend_first": parts[0]["backend_s"],
        "backend_all": sum(part["backend_s"] for part in parts),
        "first_call_including_handoff": handoff,
        "first_call_overhead": handoff - parts[0]["backend_s"],
    }


def contrast(pairs):
    def stats(values):
        return d27.statistics(values) | {"mean": fmean(values)}

    result = {}
    if not pairs:
        return result
    for key in pairs[0]["fresh"]:
        baseline, candidate = ([1000 * pair[arm][key] for pair in pairs] for arm in ARMS)
        delta = [b - a for a, b in zip(baseline, candidate, strict=True)]
        result[key] = {
            "fresh": stats(baseline), "persistent": stats(candidate),
            "delta": stats(delta), "lower": sum(x < 0 for x in delta),
            "ties": delta.count(0.0), "higher": sum(x > 0 for x in delta),
        }
    return result


def summarize(panel, blocks):
    strata = {"first": [], "repeat": []}
    outcomes = {arm: Counter() for arm in ARMS}
    coverage = []
    setup = []
    expected = schedule(panel)
    for (arm, turns), block in zip(expected, blocks, strict=True):
        trials = [(r["arm"], r["clip"]) for r in block["rows"]]
        if block["arm"] != arm or trials != [(arm, c.id) for c in turns]:
            raise ValueError("Unexpected trial order or incomplete block")
    for i in (0, 2):
        by_arm = {b["arm"]: b for b in blocks[i:i + 2]}
        setup.append({
            arm: {key: b[key + "_s"] for key in ("startup", "warm", "startup_cpu", "close")}
            for arm, b in by_arm.items()
        })
        for position, clip in enumerate(expected[i][1]):
            pair = {arm: block["rows"][position] for arm, block in by_arm.items()}
            phase = "first" if position == 0 else "repeat"
            failures = issues(clip, pair)
            coverage.append({
                "id": clip.id, "team": clip.team, "order": list(pair), "phase": phase, "issues": sorted(failures),
            })
            for arm, row in pair.items():
                counts = outcomes[arm]
                counts["trials"] += 1
                counts["status_" + row["status"]] += 1
                counts["no_onset"] += int(row["nonquiet_index"] is None)
                counts["limited"] += int(row.get("request", {}).get("limited", False))
                counts["cancelled"] += int(row.get("delivery", {}).get("cancelled", False))
                counts["stale_pcm"] += int(arm + "/stale_pcm" in failures)
                counts["noncandidate_with_pcm"] += int(
                    row["status"] != "candidate" and row.get("audio", {}).get("frames", 0) > 0
                )
            if not failures:
                strata[phase].append({
                    arm: clocks(row, by_arm[arm]["startup_s"] if position == 0 else 0)
                    for arm, row in pair.items()
                })
    matched = strata["first"] + strata["repeat"]
    return {
        "coverage": coverage, "planned": len(panel), "matched": len(matched), "outcomes": outcomes,
        "all_pairs_matched": len(matched) == len(panel),
        "units": "ms", "delta": "persistent_minus_fresh", "startup": contrast(setup),
        "all": contrast(matched), "first": contrast(strata["first"]), "repeat": contrast(strata["repeat"]),
        "device_playback": False, "automatic_promotion": False,
    }


def block(folder, index, arm, turns, factory, trial, guard):
    from inkling_duplex.voice_worker import VoiceWorker

    guard()
    d27._write(folder / f"{index}.open.json", {"arm": arm, "turns": [clip.id for clip in turns]})
    started = perf_counter()
    cpu = process_time()
    probe = Probe(factory())
    if probe._ready:
        raise ValueError("Expected one fresh Kokoro voice per block")
    context = VoiceWorker(probe) if arm == "persistent" else nullcontext(probe)
    rows = []
    with context as voice:
        before = perf_counter()
        voice.warm()
        warm = perf_counter() - before
        info = {
            "arm": arm, "startup_s": perf_counter() - started, "warm_s": warm,
            "startup_cpu_s": process_time() - cpu,
        }
        d27._write(folder / f"{index}.warm.json", info)
        for j, clip in enumerate(turns):
            guard()
            step = f"{index}.{j}"
            request = {"arm": arm, "clip": clip.id}
            link = d27._write(folder / f"{step}.begin.json", request)
            try:
                row = trial(clip, voice)
                probe.measure(row, arm)
            except BaseException as exc:
                d27._write(folder / f"{step}.error.json", {"begin_sha256": link, "exception": type(exc).__name__})
                raise
            row = row | request | {"begin_sha256": link}
            d27._write(folder / f"{step}.result.json", row)
            rows.append(row)
        closing = perf_counter()
    if arm == "persistent" and probe.warmer.is_alive():
        raise RuntimeError("Voice owner survived close")
    info.update(close_s=perf_counter() - closing, voice_threads=len(probe.threads))
    d27._write(folder / f"{index}.closed.json", info)
    return info | {"rows": rows}


def compare(folder, panel, factory, trial, guard):
    blocks = []
    for i, (arm, turns) in enumerate(schedule(panel)):
        blocks.append(block(folder, i, arm, turns, factory, trial, guard))
        gc.collect()
    report = summarize(panel, blocks)
    report["blocks_s"] = [{k: v for k, v in b.items() if k != "rows"} for b in blocks]
    return report


def versions():
    result = {name: version(name) for name in (
        "numpy", "onnxruntime", "mlx", "torch", "transformers", "soundfile", "kokoro-onnx",
    )}
    for name in ("phonemizer", "phonemizer-fork", "espeakng-loader"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def run(folder):
    d27.fresh_precision(os.environ, sys.modules)
    started = perf_counter()
    cpu = process_time()
    os.chdir(d27.ROOT)
    sys.path[:0] = [
        str(d27.ROOT / p) for p in (
            "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
        )
    ]
    spec = d27.protocol(D27_SHA)
    from guard_spoken_reasoning import environment, preflight, pressure

    preflight()
    os.environ.update(environment())

    def guard():
        if pressure() != 1:
            raise SystemExit("Host pressure elevated")

    _, panel = d27.load_panel()
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {
        "d27": D27_SHA, "source": {
            name: d27.sha((d27.ROOT / name).read_bytes()) for name in (
                "scripts/v6_voice_timing.py", "src/inkling_duplex/voice_worker.py",
            )
        },
        "versions": versions(), "python": sys.version, "manifest_sha256": d27.MANIFEST_SHA,
        "clips": [asdict(clip) for clip in panel],
        "blocks": [{"arm": arm, "order": [c.id for c in turns]} for arm, turns in schedule(panel)],
        "delivery": "early", "encoder": "gated", "control": "audio", "precision": "MLX_ENABLE_TF32=0",
        "voice": "af_heart", "speed": 1.0, "cpu_threads": 1, "rate": RATE,
        "nonquiet_absolute_amplitude_above": THRESHOLD,
        "origin": "before_speak_after_offline_recognition", "primary": "first_nonzero_pcm_return",
        "estimated_nonquiet": "buffer_return_or_previous_end_whichever_later_plus_local_frame_offset",
        "charged_ready": "recognition_plus_first_nonzero_pcm_plus_voice_startup_on_block_first_only",
        "charged_nonquiet": "recognition_plus_estimated_nonquiet_plus_voice_startup_on_block_first_only",
        "shared_process": True, "new_voice_per_block": True, "fresh_warm_on_same_caller_across_blocks": True,
        "pilot_only": True, "resume": False,
    }
    link = d27._write(folder / "schedule.json", manifest)
    guard()
    import torch
    from decode_live_asr_gamma.pipeline import StreamingASR

    from inkling_duplex.speech import KokoroOnnxVoice
    from scripts import v6_audio_call as call
    from scripts import v6_prosem as ps
    from scripts import v6_tone_reply as runtime

    torch.set_num_threads(1)
    args = argparse.Namespace(encoder="gated", control="audio", audit=True, replay=False, asr="stream")
    path = call.calls.RUNTIME.relative_to(d27.ROOT)
    record = ps.checked(path, spec["sources"][str(path)])
    with call.calls.speech_environment():
        call.verify_assets(args, record)
    runtime.precision(os.environ, sys.modules)
    guard()
    with runtime.serving(args) as (agent, source, readout), call.calls.speech_environment():
        if readout != spec["readout_sha256"]:
            raise ValueError("Unexpected contextual readout")
        guard()
        backend = StreamingASR.load(**call.streams(args, record))
        clock = backend
        try:
            clock = source.attach(backend)
            shared = {
                "schedule_sha256": link, "readout_sha256": readout,
                "setup_s": perf_counter() - started, "setup_cpu_s": process_time() - cpu,
            }
            d27._write(folder / "shared.json", shared)

            def factory():
                return KokoroOnnxVoice(voice="af_heart", speed=1.0, cpu_threads=1)

            def trial(clip, voice):
                return d27.measure(agent, clock, voice, d27.load_pcm(clip), "early")

            report = compare(folder, panel, factory, trial, guard)
        finally:
            clock.close()
    report["shared"] = shared
    report["elapsed_s"] = perf_counter() - started
    report["process_cpu_s"] = process_time() - cpu
    d27._write(folder / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.out.resolve()), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
