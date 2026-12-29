from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter, process_time


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/decode/phrase_delivery/plan.json"
MANIFEST = ROOT / "out/encoder_v6/alignment/clips.json"
MANIFEST_SHA = "3f7f0e88cb32739c71f13e8178b2732c0e12292f4649e54d1a3ce71d9f55107e"
AMI = ROOT / "data/conversation/ami_scenario/audio_samples"
TEAMS = ("team_03", "team_07", "team_09", "team_21", "team_33")
MODES = ("early", "delayed", "complete")
ORDERS = ("EDC", "DCE", "CED", "DEC", "CDE")
STOP_IDS = (248046, 248044)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(values, dtype):
    import numpy as np

    return sha(np.ascontiguousarray(values, dtype=dtype).tobytes())


@dataclass(frozen=True)
class Clip:
    id: str
    team: str
    meeting: str
    start: int
    stop: int
    pcm: str


def select(rows):
    clips = [Clip(*(r[key] for key in Clip.__annotations__)) for r in rows
             if r["kind"] == "ami" and r["split"] == "validation"]
    if Counter(c.team for c in clips) != {t: 24 for t in TEAMS} or len({c.id for c in clips}) != 120:
        raise ValueError("Changed AMI validation roster")
    ranked = sorted(clips, key=lambda c: sha(("D27.ami.v1:" + c.id).encode()))
    chosen = []

    def take(team=None):
        for clip in ranked:
            if team is not None and clip.team != team:
                continue
            if any(c.pcm == clip.pcm or (
                c.meeting == clip.meeting and c.start < clip.stop and clip.start < c.stop
            ) for c in chosen):
                continue
            chosen.append(clip)
            return clip
        raise ValueError("Insufficient independent AMI intervals")

    panel = tuple(take(team) for team in TEAMS * 2)
    return take(), panel


def load_panel():
    raw = MANIFEST.read_bytes()
    if sha(raw) != MANIFEST_SHA:
        raise ValueError("Changed alignment clips manifest")
    return select(json.loads(raw)["rows"])


def load_pcm(clip):
    import numpy as np
    import soundfile as sf

    path = AMI / f"{clip.meeting}.Mix-Headset.wav"
    data, rate = sf.read(path, start=clip.start, stop=clip.stop, dtype="float32", always_2d=True)
    pcm = data.mean(axis=1)
    if (
        rate != 16000 or not 1280 <= len(pcm) == clip.stop - clip.start <= 480000
        or not np.isfinite(pcm).all() or digest(pcm, "<f4") != clip.pcm
    ):
        raise ValueError("Changed AMI waveform")
    return pcm


def write_smoke(path):
    import soundfile as sf

    clip, _ = load_panel()
    pcm = load_pcm(clip)
    with sf.SoundFile(path, mode="x", samplerate=16000, channels=1, format="WAV", subtype="FLOAT") as file:
        file.write(pcm)
    return clip


def order(index):
    code = ORDERS[index % len(TEAMS)]
    lookup = dict(zip("EDC", MODES, strict=True))
    return tuple(lookup[letter] for letter in (code if index < len(TEAMS) else code[::-1]))


class Decisions:
    def __init__(self, generator):
        self.generator = generator
        self.prompt = []
        self.events = []

    @contextmanager
    def stream(self, prompt, tone, stops, cap):
        if self.prompt or tuple(stops) != STOP_IDS or cap != 192:
            raise ValueError("Unexpected decoder request")
        self.prompt = list(map(int, prompt))
        with self.generator.stream(prompt, tone, stops, cap) as events:
            yield self._record(events)

    def _record(self, events):
        for event in events:
            self.events.append(event)
            yield event


class ObservedReply:
    def __init__(self, agent):
        from inkling_duplex.tone_reply import ToneReplies

        self.decisions = Decisions(agent.generator)
        self.offers = []
        self.agent = ToneReplies(
            agent.worker, agent.source, self.decisions, agent.render, agent.vocab,
            agent.stops, agent.system, control=agent.control, audit=True,
        )

    def __call__(self, turn, current):
        text = self.agent(turn, current)
        if text is not None:
            self.offers.append((text, len(self.decisions.events)))
        return text

    def deliver_phrases(self, turn, current, submit):
        def offer(text, elapsed):
            at = len(self.decisions.events)
            if not submit(text, elapsed):
                return False
            self.offers.append((text, at))
            return True

        self.agent.deliver_phrases(turn, current, offer)


class ObservedVoice:
    def __init__(self, voice):
        self.voice = voice
        self.calls = []

    def synthesize(self, phrase):
        began = perf_counter()
        samples = self.voice.synthesize(phrase)
        ended = perf_counter()
        self.calls.append((phrase, samples, began, ended))
        return samples

    def cancel(self):
        self.voice.cancel()


def canonical(text):
    return " ".join(text.split())


def text_hash(text):
    return sha(canonical(text).encode())


def decode(vocab, tokens):
    if tokens and tokens[-1] in STOP_IDS:
        tokens = tokens[:-1]
    return canonical(vocab.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False))


def language_audit(decisions, offers, calls, request, vocab):
    prompt, events = decisions.prompt, decisions.events
    tokens = [int(e.token_id) for e in events]
    count = request["generated_count"]
    used = tokens[:count]
    stop = bool(used and used[-1] in STOP_IDS)
    valid = (
        count == len(events)
        and 1 <= count <= 192
        and 1 <= len(prompt) <= 224
        and request.get("prompt_tokens") == len(prompt)
        and request.get("prompt_sha256") == digest(prompt, "<i8")
        and request.get("token_sha256") == digest(used, "<i8")
        and not set(used[:-1]).intersection(STOP_IDS)
        and all(e.index == i and e.is_stop == (e.token_id in STOP_IDS) for i, e in enumerate(events))
    )
    terminal = events[-1].finish_reason if events else None
    full = decode(vocab, used) if used else ""
    assembled = canonical(" ".join(text for text, *_ in calls))
    prefix = not assembled or assembled == full or full.startswith(assembled + " ")
    stable = True
    spoken = ""
    for phrase, seen in offers:
        spoken = canonical(spoken + " " + phrase)
        snapshot = decode(vocab, used[:seen])
        stable &= 0 < seen <= count and (snapshot == spoken or snapshot.startswith(spoken + " "))
    return {
        "prompt_ids": prompt,
        "token_ids": tokens,
        "terminal": terminal,
        "token_wall_s": events[-1].elapsed_s if events else None,
        "token_active_s": events[-1].active_s if events else None,
        "verified_ids": valid,
        "natural": stop and terminal == "stop" and not request["limited"],
        "offer_positions": [seen for _, seen in offers],
        "offers_match": request["phrases"] == len(offers) and [p for p, _ in offers] == [p for p, *_ in calls],
        "causal_prefixes": stable,
        "decoded_sha256": text_hash(full),
        "rendered_sha256": text_hash(assembled),
        "decoded_words": len(full.split()),
        "rendered_words": len(assembled.split()),
        "exact_text": bool(full) and full == assembled,
        "tail_words": len(full.split()) - len(assembled.split()) if prefix else None,
    }


def audio_audit(ready, calls, start, returned):
    import numpy as np

    samples = ready.samples
    metrics = ready.metrics
    cursor = 0
    ready_at = None
    parts = []
    for text, raw, began, ended in calls:
        size = len(raw)
        chunk = samples[cursor:cursor + size]
        cursor += size
        nonzero = bool(np.isfinite(raw).all() and raw.any())
        assembled = bool(np.array_equal(chunk, raw))
        if ready_at is None and nonzero:
            ready_at = ended - start
        parts.append({
            "text_sha256": sha(text.encode()), "words": len(text.split()),
            "frames": size, "entry_s": began - start, "pcm_s": ended - start,
            "nonzero": nonzero, "assembled": assembled, "pcm_sha256": digest(raw, "<f4"),
            "leading_zero_frames": int(np.argmax(raw != 0)) if nonzero else size,
        })
    observed = metrics["first_nonzero_pcm_s"]
    generation = metrics["generation_s"]
    signal = samples[samples != 0]
    usable = (
        not metrics["cancelled"] and not metrics["backpressure"]
        and metrics["sample_rate"] == 24000 and len(samples) == cursor
        and len(calls) == metrics["phrase_count"] == metrics["synth_count"] > 0
        and all(p["nonzero"] and p["assembled"] for p in parts)
        and observed is not None and ready_at is not None and generation is not None
        and 0 <= ready_at <= returned - start
        and 0 <= metrics["first_submit_s"] <= metrics["first_synth_s"] <= observed <= metrics["wall_s"]
    )
    return {
        "voice": parts,
        "frames": len(samples),
        "pcm_sha256": digest(samples, "<f4"),
        "nonzero_frames": len(signal),
        "nonzero_sha256": digest(signal, "<f4"),
        "usable": usable,
        "ready_s": ready_at,
        "recording_s": returned - start,
        "ready_minus_generation_s": None if observed is None or generation is None else observed - generation,
        "held_after_ready_s": None if ready_at is None else returned - start - ready_at,
    }


def measure(agent, clock, voice, pcm, mode, current=lambda: True):
    from inkling_duplex.phrase_delivery import speak
    from scripts.v6_tone_reply import recognize

    reply, speaker = ObservedReply(agent), ObservedVoice(voice)
    waveform = digest(pcm, "<f4")
    cpu = process_time()
    start = perf_counter()
    try:
        turn, asr = recognize(clock, pcm)
    except ValueError as exc:
        if str(exc) != "No usable recognition for the recording":
            raise
        return {
            "status": "no_recognition", "input_sha256": waveform,
            "asr_s": perf_counter() - start, "cpu_s": process_time() - cpu,
        }
    dispatch = perf_counter()
    ready = speak(reply, turn, speaker, current, mode=mode)
    returned = perf_counter()
    elapsed_cpu = process_time() - cpu
    if waveform != digest(turn.samples, "<f4"):
        raise ValueError("Recognition changed the input")
    record = {
        "input_sha256": waveform,
        "asr_sha256": sha(turn.text.encode()),
        "asr": asr, "asr_s": dispatch - start, "cpu_s": elapsed_cpu,
        "delivery": ready.metrics,
        "audio": audio_audit(ready, speaker.calls, dispatch, returned),
    }
    logs = reply.agent.measurements
    if not logs and ready.metrics["cancelled"]:
        return record | {"status": "revoked"}
    request, = logs
    return record | {
        "status": request["status"],
        "request": request,
        "language": language_audit(reply.decisions, reply.offers, speaker.calls, request, agent.vocab),
    }


def _write(path, value):
    body = encode(value)
    raw = encode({"sha256": sha(body), "value": value}) + b"\n"
    with path.open("xb") as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())
    return sha(raw)


def _read(path):
    raw = path.read_bytes()
    packet = json.loads(raw)
    if raw != encode(packet) + b"\n" or packet["sha256"] != sha(encode(packet["value"])):
        raise ValueError(f"Changed receipt {path.name}")
    return packet["value"], sha(raw)


class Journal:
    def __init__(self, folder, identity, clips, *, resume):
        self.folder = folder
        self.clips = clips
        self.rows = []
        self.sessions = []
        self.started = False
        header = {
            "identity": identity,
            "schedule": [{"clip": asdict(c), "modes": list(order(i))} for i, c in enumerate(clips)],
        }
        path = folder / "schedule.json"
        if not resume:
            folder.mkdir(parents=True, exist_ok=False)
            self.head = _write(path, header)
            return
        original, self.head = _read(path)
        if original != header:
            raise ValueError("Changed runtime or schedule")
        files = {item.name for item in folder.iterdir()} - {path.name}
        session_start = 0
        while files and len(self.rows) < 3 * len(clips):
            step = len(self.rows)
            begin, result = self.paths(step)
            if not {begin.name, result.name}.issubset(files):
                raise ValueError("Unfinished request or missing receipt")
            files -= {begin.name, result.name}
            attempt, link = _read(begin)
            completed, final = _read(result)
            if attempt["session_start"] != session_start:
                if step % 3 or attempt["session_start"] != step:
                    raise ValueError("Session boundary inside a triple")
                session_start = step
            if (
                attempt["request"] != self.request(step)
                or completed["attempt_sha256"] != link
                or completed["row"]["status"] == "error"
                or completed["row"]["session_start"] != session_start
            ):
                raise ValueError("Changed or failed request")
            if session_start == step:
                self.sessions.append({"ordinal": step, "setup_s": attempt["setup_s"]})
            self.rows.append(completed["row"])
            self.head = final
        if files or len(self.rows) % 3 or not self.rows:
            raise ValueError("Resume only at a complete triple boundary")

    def paths(self, step):
        return self.folder / f"{step:02}.begin.json", self.folder / f"{step:02}.result.json"

    def request(self, step):
        index, position = divmod(step, 3)
        return {
            "previous_sha256": self.head, "ordinal": step, "clip": self.clips[index].id,
            "mode": order(index)[position],
        }

    def collect(self, run, guard, setup_s):
        if self.started or len(self.rows) == 3 * len(self.clips):
            raise ValueError("Create a verified session at the next complete triple")
        self.started = True
        session_start = len(self.rows)
        self.sessions.append({"ordinal": session_start, "setup_s": setup_s})
        for step in range(session_start, 3 * len(self.clips)):
            guard()
            begin, result = self.paths(step)
            request = self.request(step)
            link = _write(begin, {
                "request": request, "session_start": session_start,
                "setup_s": setup_s if step == session_start else None,
                "utc": datetime.now(UTC).isoformat(),
            })
            try:
                row = run(self.clips[step // 3], request["mode"])
            except BaseException as exc:
                failure = {"status": "error", "exception": type(exc).__name__}
                _write(result, {"attempt_sha256": link, "row": failure})
                raise
            row["session_start"] = session_start
            self.head = _write(result, {"attempt_sha256": link, "row": row})
            self.rows.append(row)

    def finish(self):
        summary = summarize(self.clips, self.rows)
        summary["sessions"] = self.sessions
        summary["last_result_sha256"] = self.head
        _write(self.folder / "summary.json", summary)
        return summary


def issues(clip, triple):
    problems = set()
    for mode, row in triple.items():
        if row["status"] != "candidate":
            problems.add(mode + "/" + row["status"])
        if row.get("delivery", {}).get("cancelled"):
            problems.add(mode + "/cancelled")
        if "request" not in row:
            problems.add(mode + "/no_request")
            continue
        request, language, audio = row["request"], row["language"], row["audio"]
        if row["input_sha256"] != clip.pcm or request.get("input_samples") != clip.stop - clip.start:
            problems.add(mode + "/input")
        if request["tick_source"] != "stream" or request["control"] != "audio":
            problems.add(mode + "/speech")
        if request["limited"] or request["incomplete"]:
            problems.add(mode + "/truncated")
        for check in ("verified_ids", "natural", "offers_match", "causal_prefixes", "exact_text"):
            if not language[check]:
                problems.add(mode + "/" + check)
        if not audio["usable"]:
            problems.add(mode + "/pcm")
        if mode == "complete" and len(audio["voice"]) != 1:
            problems.add("complete/not_one_call")
        timing = row["delivery"]
        if (
            mode != "early" and timing["first_submit_s"] is not None
            and timing["generation_s"] is not None and timing["first_submit_s"] < timing["generation_s"]
        ):
            problems.add(mode + "/premature")
    if any("request" not in row for row in triple.values()):
        return problems
    for group, fields in (
        (None, ("input_sha256", "asr_sha256")),
        ("request", ("speech_sha256", "code")),
        ("language", ("prompt_ids", "token_ids", "decoded_sha256")),
    ):
        for key in fields:
            values = [(r[group] if group else r).get(key) for r in triple.values()]
            if values[0] is None or any(v != values[0] for v in values[1:]):
                problems.add("identity/" + key)
    first, held = triple["early"], triple["delayed"]
    if first["language"]["offer_positions"] != held["language"]["offer_positions"]:
        problems.add("identity/offer_positions")
    for key in ("text_sha256", "frames", "pcm_sha256"):
        if [c[key] for c in first["audio"]["voice"]] != [c[key] for c in held["audio"]["voice"]]:
            problems.add("chunks/" + key)
    if first["audio"]["pcm_sha256"] != held["audio"]["pcm_sha256"]:
        problems.add("identity/assembled_pcm")
    return problems


def statistics(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "p50": None, "p95": None, "max": None}
    return {
        "n": len(values), "p50": median(values),
        "p95": values[math.ceil(0.95 * len(values)) - 1], "max": values[-1],
    }


def clocks(row):
    audio, delivery = row["audio"], row["delivery"]
    return {
        "offer": delivery["first_offer_s"], "first_token": row["request"]["first_token_s"],
        "token_wall": row["language"]["token_wall_s"], "token_active": row["language"]["token_active_s"],
        "submit": delivery["first_submit_s"], "synth_entry": delivery["first_synth_s"],
        "ready": audio["ready_s"], "recording": audio["recording_s"],
        "ready_minus_generation": audio["ready_minus_generation_s"],
        "held_after_ready": audio["held_after_ready_s"],
        "generation": delivery["generation_s"], "synthesis": delivery["synthesis_s"],
        "recognition": row["asr_s"], "with_recognition": row["asr_s"] + audio["ready_s"],
        "process_cpu": row["cpu_s"], "output_duration": audio["frames"] / 24000,
    }


def comparisons(matched):
    summary = {}
    for control in ("delayed", "complete"):
        contrasts = {}
        for item in matched:
            early, other = item["times"]["early"], item["times"][control]
            for name in early:
                contrasts.setdefault(name, []).append(1000 * (early[name] - other[name]))
        summary[control] = {
            name: statistics(values) | {
                "lower": sum(d < 0 for d in values), "ties": values.count(0.0),
                "higher": sum(d > 0 for d in values),
            }
            for name, values in contrasts.items()
        }
    return summary


def summarize(clips, rows):
    if not clips or len(rows) != 3 * len(clips):
        raise ValueError("Require every planned trial")
    matched, coverage = [], []
    outcomes = {mode: Counter() for mode in MODES}
    for i, clip in enumerate(clips):
        triple = dict(zip(order(i), rows[3 * i:3 * i + 3], strict=True))
        sessions = {r["session_start"] for r in triple.values()}
        if len(sessions) != 1:
            raise ValueError("Cannot match across sessions")
        first = sessions.pop() == 3 * i
        problems = issues(clip, triple)
        coverage.append({
            "id": clip.id, "team": clip.team, "session_first": first,
            "issues": sorted(problems), "order": list(triple),
            "modes": {
                name: {
                    "status": row["status"], "frames": row.get("audio", {}).get("frames"),
                    "decoded_words": row.get("language", {}).get("decoded_words"),
                    "rendered_words": row.get("language", {}).get("rendered_words"),
                    "tail_words": row.get("language", {}).get("tail_words"),
                }
                for name, row in triple.items()
            },
        })
        for mode, row in triple.items():
            counts = outcomes[mode]
            counts["trials"] += 1
            counts["status_" + row["status"]] += 1
            for field in ("limited", "incomplete"):
                counts[field] += int(row.get("request", {}).get(field, False))
            for field in ("cancelled", "backpressure"):
                counts[field] += int(row.get("delivery", {}).get(field, False))
            audio = row.get("audio", {})
            frames = audio.get("frames", 0)
            counts["noncandidate_with_pcm"] += int(row["status"] != "candidate" and frames > 0)
            counts["cancelled_with_pcm"] += int(row.get("delivery", {}).get("cancelled", False) and frames > 0)
            counts["zero_frames"] += int(frames == 0)
            counts["unusable_pcm"] += int(not audio.get("usable", False))
            counts["text_mismatch"] += int("language" in row and not row["language"]["exact_text"])
            counts["matched_pcm_before_generation_end"] += int(
                not problems and audio["ready_minus_generation_s"] < 0
            )
        if not problems:
            early, complete = (triple[mode]["audio"] for mode in ("early", "complete"))
            coverage[-1]["complete_same_nonzero_sequence"] = early["nonzero_sha256"] == complete["nonzero_sha256"]
            coverage[-1]["complete_same_pcm"] = early["pcm_sha256"] == complete["pcm_sha256"]
            matched.append({
                "team": clip.team, "first": first,
                "times": {mode: clocks(row) for mode, row in triple.items()},
            })
    return {
        "planned_turns": len(clips), "matched_turns": len(matched), "coverage": coverage,
        "outcomes": outcomes, "latency_units": "ms", "contrast": "early_minus_named_mode",
        "complete_same_nonzero_sequence": sum(c.get("complete_same_nonzero_sequence", False) for c in coverage),
        "absolute_matched": {
            mode: {name: statistics([1000 * item["times"][mode][name] for item in matched])
                   for name in matched[0]["times"][mode]} if matched else {}
            for mode in MODES
        },
        "paired": comparisons(matched),
        "excluding_session_first": comparisons([item for item in matched if not item["first"]]),
        "ready_by_team": {
            team: {key: data.get("ready") for key, data in comparisons(
                [item for item in matched if item["team"] == team]
            ).items()}
            for team in sorted({clip.team for clip in clips})
        },
        "playback_measured": False, "automatic_promotion": False,
    }


def fresh_precision(env, modules):
    if env.get("MLX_ENABLE_TF32") != "0" or any(m == "mlx" or m.startswith("mlx.") for m in modules):
        raise RuntimeError("Launch a fresh process with MLX_ENABLE_TF32=0 before imports")


def protocol(expected):
    raw = PLAN.read_bytes()
    if sha(raw) != expected:
        raise ValueError("Unexpected D27 plan")
    spec = json.loads(raw)
    for name, pin in spec["sources"].items():
        if sha((ROOT / name).read_bytes()) != pin:
            raise ValueError(f"Changed D27 input {name}")
    return spec


def run(folder, expected, resume):
    fresh_precision(os.environ, sys.modules)
    start = perf_counter()
    os.chdir(ROOT)
    sys.path[:0] = [
        str(ROOT / p) for p in (
            "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib",
            "out/encoder_v6/apple_inference/lib",
        )
    ]
    spec = protocol(expected)
    from guard_spoken_reasoning import environment, preflight, pressure

    preflight()
    os.environ.update(environment())
    smoke, panel = load_panel()
    identity = {
        "plan_sha256": expected, "smoke": asdict(smoke), "manifest_sha256": MANIFEST_SHA,
        "python": sys.version, "system": platform.platform(),
        "versions": {pkg: version(pkg) for pkg in (
            "mlx", "onnxruntime", "numpy", "torch", "transformers", "soundfile",
        )},
    }
    journal = Journal(folder, identity, panel, resume=resume)
    if len(journal.rows) == 3 * len(panel):
        return journal.finish()

    def guard():
        if pressure() != 1:
            raise SystemExit("Host pressure elevated")

    guard()
    import torch
    from decode_live_asr_gamma.pipeline import StreamingASR

    from inkling_duplex.speech import KokoroOnnxVoice
    from scripts import v6_audio_call as call
    from scripts import v6_prosem as ps
    from scripts import v6_tone_reply as runtime

    torch.set_num_threads(1)
    args = argparse.Namespace(encoder="gated", control="audio", audit=True, replay=False, asr="stream")
    path = call.calls.RUNTIME.relative_to(ROOT)
    record = ps.checked(path, spec["sources"][str(path)])
    with call.calls.speech_environment():
        call.verify_assets(args, record)
    guard()
    runtime.precision(os.environ, sys.modules)
    with runtime.serving(args) as (agent, source, readout), call.calls.speech_environment():
        if readout != spec["readout_sha256"]:
            raise ValueError("Unexpected contextual readout")
        guard()
        voice = KokoroOnnxVoice(voice="af_heart", speed=1.0, cpu_threads=1)
        voice.warm()
        backend = StreamingASR.load(**call.streams(args, record))
        clock = backend
        try:
            clock = source.attach(backend)

            def trial(clip, mode):
                return measure(agent, clock, voice, load_pcm(clip), mode)

            journal.collect(trial, guard, perf_counter() - start)
        finally:
            clock.close()
    return Journal(folder, identity, panel, resume=True).finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    summary = run(args.out.resolve(), args.plan_sha256, args.resume)
    print(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
