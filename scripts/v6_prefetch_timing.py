from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from threading import current_thread
from time import perf_counter, process_time

from scripts import v6_phrase_timing as d27
from scripts import v6_voice_timing as voice


PLAN_SHA = "d2eb576f696b51ddbad15982d5d733afadbb47ebbfb5a976327c096fe7797add"
SOURCE_BLOBS = {
    "scripts/v6_phrase_timing.py": "a01071d7f9e913344a2a772d3fd5b5afd5ef6c0f",
    "scripts/v6_voice_timing.py": "d9aca443e71873d469f0b0528227ac038bfe059c",
    "scripts/v6_tone_generate.py": "91ab41e9bab9a9a5f961d855d64caa8dfa2e0729",
    "scripts/v6_tone_prefetch.py": "e46a413430238a121e088be25d4d7164b4a57daf",
    "scripts/v6_tone_reply.py": "942ad0c61c3c68dc9113da7ef2b1152f39f504b7",
    "scripts/v6_reply.py": "86e44298609449a526776791d291990a67282a9e",
    "src/adaptive_s2s/tts.py": "5d4d6cb7ace7d110eb6ece7e15fe05387eeb98b9",
    "src/inkling_duplex/apple_generation.py": "5c62565ba3b026c489b6c05072b8f85666eeeb60",
    "src/inkling_duplex/phrase_delivery.py": "26c44bbc332256a273146d3f6b37cf091bc07fc2",
    "src/inkling_duplex/speech.py": "3dc7ce3d067e7fb29bc5bcdad84e350f223dcba2",
    "src/inkling_duplex/spoken_reply.py": "90d2f4599ed6d01b8c5d94e5add291ef41269532",
    "src/inkling_duplex/tone_mlx.py": "ac1aeabea6688e47455ca7a39edb1d0d277f15f1",
    "src/inkling_duplex/tone_reply.py": "0ea3917ace5fadbdc92356e72a2a9e94610ea288",
}
ARMS = ("reference", "prefetch")
ABBA = ARMS + ARMS[::-1]
CUTS = (0, 5)


def sources(root, expected):
    result = {}
    for name, oid in expected.items():
        path = root / name
        raw = path.read_bytes()
        blob = b"blob %d\0" % len(raw) + raw
        if path.is_symlink() or hashlib.sha1(blob, usedforsecurity=False).hexdigest() != oid:
            raise ValueError(f"Changed D28 source {name}")
        result[name] = d27.sha(raw)
    return result


@dataclass(frozen=True, slots=True)
class Trial:
    clip: d27.Clip
    arm: str
    cancel: bool


def schedule(panel):
    if (
        tuple(c.team for c in panel) != d27.TEAMS * 2
        or len({c.id for c in panel}) != 10
        or len({c.pcm for c in panel}) != 10
    ):
        raise ValueError("Expected the ten distinct ordered D27 validation turns")
    for i, clip in enumerate(panel):
        if clip.start < 0 or not 1280 <= clip.stop - clip.start <= 480000 or any(
            clip.meeting == prev.meeting and clip.start < prev.stop and clip.stop > prev.start
            for prev in panel[:i]
        ):
            raise ValueError("Invalid or overlapping recording intervals")
    full = [Trial(clip, arm, False) for clip in panel for arm in ABBA]
    return full + [Trial(panel[CUTS[i // 2]], arm, True) for i, arm in enumerate(ABBA)]


class _Events:
    def __init__(self, trace, stream):
        self.trace = trace
        self.stream = stream

    @property
    def _current(self):
        return self.stream._current

    @_current.setter
    def _current(self, check):
        self.stream._current = check

    @property
    def metrics(self):
        return self.stream.metrics

    def close(self):
        self.stream.close()

    def __iter__(self):
        trace = self.trace
        for event in self.stream:
            trace.events.append(event)
            yield event
            if trace.trial.cancel and event.index == 0:
                submitted = self.metrics["submitted"] if trace.trial.arm == "prefetch" else len(trace.events)
                trace.cut = (perf_counter(), process_time(), submitted)


class _Trace(d27.Decisions):
    def __init__(self, generator, trial, owner):
        super().__init__(generator)
        self.trial = trial
        self.owner = owner
        self.cut = None

    @property
    def base(self):
        return self.generator.base

    def stream(self, *args, **kwargs):
        if current_thread() is not self.owner:
            raise RuntimeError("Decoder moved off its serving thread")
        return super().stream(*args, **kwargs)

    def _record(self, stream):
        return _Events(self, stream)

    def current(self):
        return self.cut is None


class _Reply(d27.ObservedReply):
    def __init__(self, agent, trial, owner):
        from scripts.v6_tone_prefetch import PrefetchReplies

        if trial.arm == "prefetch":
            self.agent = PrefetchReplies(agent)
            self.offers = []
            generator = self.agent.generator
        elif trial.arm == "reference":
            super().__init__(agent)
            generator = agent.generator
        else:
            raise ValueError("Invalid timing arm")
        self.decisions = _Trace(generator, trial, owner)
        self.agent.generator = self.decisions


def measure(agent, owner, clock, probe, trial, pcm, recognize):
    from inkling_duplex.phrase_delivery import speak

    if len(pcm) != trial.clip.stop - trial.clip.start or d27.digest(pcm, "<f4") != trial.clip.pcm:
        raise ValueError("Changed trial waveform")
    reply = _Reply(agent, trial, owner)
    trace = reply.decisions
    speaker = d27.ObservedVoice(probe)
    cpu, start = process_time(), perf_counter()
    try:
        turn, asr = recognize(clock, pcm)
    except ValueError as exc:
        if str(exc) != "No usable recognition for the recording":
            raise
        return {
            "status": "no_recognition", "input_sha256": trial.clip.pcm,
            "asr_s": perf_counter() - start, "cpu_s": process_time() - cpu,
        }
    dispatch = perf_counter()
    delivered = speak(reply, turn, speaker, trace.current, mode="early")
    returned, cpu_end = perf_counter(), process_time()
    if d27.digest(turn.samples, "<f4") != trial.clip.pcm:
        raise ValueError("Recognition altered the waveform")
    request, = reply.agent.measurements
    row = {
        "status": request["status"], "input_sha256": trial.clip.pcm, "request": request,
        "asr_sha256": d27.sha(turn.text.encode()), "asr": asr, "asr_s": dispatch - start,
        "elapsed_s": returned - start, "cpu_s": cpu_end - cpu,
        "delivery": delivered.metrics, "audio": d27.audio_audit(delivered, speaker.calls, dispatch, returned),
        "language": d27.language_audit(trace, reply.offers, speaker.calls, request, agent.vocab),
        "events": [asdict(event) for event in trace.events],
    }
    if trace.cut is not None:
        wall, active, submitted = trace.cut
        row["cut"] = {
            "submitted": submitted, "to_return_s": returned - wall, "cpu_to_return_s": cpu_end - active,
        }
    probe.measure(row, "fresh")
    return row


def work(row):
    stream = row["request"].get("prefetch")
    return stream["submitted"] if stream is not None else len(row["events"])


def _check_buffers(row):
    audio = row["audio"]
    frames = 0
    cursor = previous = 0.0
    ready = index = onset = None
    for part in audio["voice"]:
        size = part["frames"]
        if (
            not previous <= part["entry_s"] <= part["pcm_s"] <= audio["recording_s"]
            or not part["assembled"] or size < 1 or not 0 <= part["leading_zero_frames"] <= size
            or part["nonzero"] != (part["leading_zero_frames"] < size)
        ):
            raise ValueError("Invalid assembled phrase or buffer timing")
        previous = part["pcm_s"]
        cursor = max(cursor, previous)
        if part["nonzero"] and ready is None:
            ready = previous
        offset = part["nonquiet_index"]
        if offset is not None:
            if not part["leading_zero_frames"] <= offset < size:
                raise ValueError("Invalid nonquiet sample offset")
            if index is None:
                index, onset = frames + offset, cursor + offset / voice.RATE
        frames += size
        cursor += size / voice.RATE
    if (
        frames != audio["frames"] or ready != audio["ready_s"]
        or index != row["nonquiet_index"] or onset != row["estimated_nonquiet_s"]
        or len(audio["voice"]) != row["backend_calls"]
    ):
        raise ValueError("Inconsistent waveform, onset or call count")


def _validate(trial, row):
    if row["input_sha256"] != trial.clip.pcm:
        raise ValueError("Input digest mismatch")
    if row["status"] == "no_recognition":
        if any(k in row for k in ("request", "delivery", "audio", "events", "cut")):
            raise ValueError("Unexpected generation after failed recognition")
        return
    req, lang, events = row["request"], row["language"], row["events"]
    delivery, audio = row["delivery"], row["audio"]
    ids, accepted = lang["token_ids"], req["generated_count"]
    if (
        req["status"] != row["status"] or req["control"] != "audio" or req["tick_source"] != "stream"
        or req["input_samples"] != trial.clip.stop - trial.clip.start
        or not req["speech_sha256"] or req["code"] not in range(4)
        or req["prompt_tokens"] != len(lang["prompt_ids"]) or not 1 <= req["prompt_tokens"] <= 224
        or req["prompt_sha256"] != d27.digest(lang["prompt_ids"], "<i8")
        or not 1 <= accepted <= len(ids) <= 192
        or req["token_sha256"] != d27.digest(ids[:accepted], "<i8")
        or ids != [event["token_id"] for event in events]
    ):
        raise ValueError("Unverified request or decision sequence")
    previous = 0.0
    active = events[0]["setup_s"]
    for i, event in enumerate(events):
        stop = ids[i] in d27.STOP_IDS
        reason = "stop" if stop else "length" if i == 191 else None
        active += event["step_s"]
        if (
            event["index"] != i or event["is_stop"] != stop or event["finish_reason"] != reason
            or (reason and i + 1 != len(ids)) or not 0 <= event["step_s"] <= event["elapsed_s"]
            or not 0 <= event["setup_s"] == events[0]["setup_s"]
            or not previous <= event["elapsed_s"] <= req["elapsed_s"]
            or not math.isclose(event["active_s"], active, abs_tol=1e-8)
            or event["active_s"] > event["elapsed_s"] + 1e-8
        ):
            raise ValueError("Invalid token or event timing")
        previous = event["elapsed_s"]
    if (
        delivery["sample_rate"] != voice.RATE or delivery["backpressure"]
        or not math.isclose(row["asr_s"] + audio["recording_s"], row["elapsed_s"], abs_tol=1e-8)
        or not 0 <= row["asr_s"] <= row["elapsed_s"] or not 0 <= row["cpu_s"]
        or not 0 <= req["elapsed_s"] <= audio["recording_s"]
        or lang["token_wall_s"] != events[-1]["elapsed_s"] or lang["token_active_s"] != events[-1]["active_s"]
        or lang["terminal"] != events[-1]["finish_reason"]
        or row["backend_calls"] != delivery["synth_count"]
    ):
        raise ValueError("Delivery timing, call count or backpressure failure")
    if trial.arm == "prefetch":
        c = req["prefetch"]
        if (
            not c["closed"] or c["pending"] or c["published"] != len(ids)
            or c["submitted"] != min(192, len(ids) + 1)
            or c["drained"] != c["discarded"] or c["discarded"] != c["submitted"] - len(ids)
            or c["peak_pending"] != 2 or not 0 <= c["drain_s"] <= req["elapsed_s"]
            or c["cancelled"] != ("cut" in row) or (not c["drained"] and c["drain_s"])
            or (lang["terminal"] and "cut" not in row and c["drain_s"] > events[-1]["step_s"])
        ):
            raise ValueError("Invalid prefetch, publication or residual work accounting")
    elif "prefetch" in req:
        raise ValueError("Reference used the candidate path")
    if "cut" in row:
        if (
            not trial.cancel or accepted != 1 or row["status"] != "revoked" or not delivery["cancelled"]
            or audio["frames"] or audio["pcm_sha256"] != d27.sha(b"") or row["backend_calls"]
            or delivery["phrase_count"] or req["phrases"] or row["nonquiet_index"] is not None
            or len(ids) != (1 if trial.arm == "prefetch" else 2)
            or row["cut"]["submitted"] != (2 if trial.arm == "prefetch" else 1)
            or not 0 <= row["cut"]["to_return_s"] <= audio["recording_s"]
            or not 0 <= row["cut"]["cpu_to_return_s"] <= row["cpu_s"]
        ):
            raise ValueError("Incorrect publication or audio after cancellation")
    elif delivery["cancelled"] or accepted != len(ids) or not lang["verified_ids"]:
        raise ValueError("Unexpected revocation or unmatched token counts")
    _check_buffers(row)


def _input(row):
    if row["status"] == "no_recognition":
        return (row["input_sha256"],)
    req = row["request"]
    return (
        row["input_sha256"], row["asr_sha256"], req["speech_sha256"], req["code"],
        row["language"]["prompt_ids"],
    )


def _identity(row):
    if row["status"] == "no_recognition":
        return {"input": _input(row)}
    req, lang, audio = row["request"], row["language"], row["audio"]
    return {
        "input": _input(row), "status": row["status"], "token_ids": lang["token_ids"],
        "terminal": (lang["terminal"], req["limited"], req["incomplete"]),
        "text": (lang["decoded_sha256"], lang["rendered_sha256"]),
        "offers": lang["offer_positions"],
        "phrases": [
            (p["text_sha256"], p["frames"], p["pcm_sha256"], p["leading_zero_frames"], p["nonquiet_index"])
            for p in audio["voice"]
        ],
        "assembled": (audio["pcm_sha256"], audio["frames"], row["nonquiet_index"]),
        "quality": (
            lang["offers_match"], lang["causal_prefixes"], lang["exact_text"], lang["natural"], audio["usable"],
        ),
    }


def _require_parity(clip, expected, row):
    actual = _identity(row)
    changed = [key for key in expected.keys() | actual.keys() if actual.get(key) != expected.get(key)]
    if changed:
        raise ValueError(f"D28 parity failed on {clip.id} for {sorted(changed)}")


def _eligible(row):
    if row["status"] != "candidate":
        return False
    return (
        all(_identity(row)["quality"]) and not row["request"]["incomplete"]
        and not row["request"]["limited"] and row["nonquiet_index"] is not None
    )


def clocks(row):
    first, last = row["events"][0], row["events"][-1]
    return d27.clocks(row) | {
        "full": row["elapsed_s"],
        "generation_request": row["request"]["elapsed_s"],
        "asr_max_push": row["asr"]["max_push_s"],
        "buffer_onset_estimate": row["estimated_nonquiet_s"],
        "with_asr_buffer_onset_estimate": row["asr_s"] + row["estimated_nonquiet_s"],
        "with_asr_return_onset_estimate": row["elapsed_s"] + row["nonquiet_index"] / voice.RATE,
        "first_step": first["step_s"], "setup": first["setup_s"], "terminal_step": last["step_s"],
        "residual_drain": row["request"].get("prefetch", {}).get("drain_s", 0.0),
    }


def _contrast(points):
    if not points:
        return {}
    reference = [1000 * a for _, a, _ in points]
    prefetch = [1000 * b for _, _, b in points]
    deltas = [b - a for a, b in zip(reference, prefetch, strict=True)]
    slower = sorted((delta, i) for i, delta in enumerate(deltas) if delta > 0)
    return {
        "reference": d27.statistics(reference), "prefetch": d27.statistics(prefetch),
        "delta": d27.statistics(deltas) | {"mean": fmean(deltas)},
        "higher": len(slower), "lower": sum(d < 0 for d in deltas), "ties": deltas.count(0.0),
        "largest_regressions": [
            points[i][0] | {"delta_ms": delta, "reference_ms": reference[i], "prefetch_ms": prefetch[i]}
            for delta, i in slower[:-4:-1]
        ],
    }


def compare(pairs):
    clocks_by_turn = []
    steps, intervals = [], []
    for label, ref, candidate in pairs:
        clocks_by_turn.append((label, clocks(ref), clocks(candidate)))
        a, b = ref["events"], candidate["events"]
        for i in range(1, len(a) - 1):
            at = label | {"token_index": i}
            steps.append((at, a[i]["step_s"], b[i]["step_s"]))
            intervals.append((
                at, a[i]["elapsed_s"] - a[i - 1]["elapsed_s"],
                b[i]["elapsed_s"] - b[i - 1]["elapsed_s"],
            ))
    if not clocks_by_turn:
        return {}
    return {
        name: _contrast([(label, a[name], b[name]) for label, a, b in clocks_by_turn])
        for name in clocks_by_turn[0][1]
    } | {"steady_step": _contrast(steps), "steady_intertoken": _contrast(intervals)}


def balanced(pairs):
    points = {}
    for i in range(0, len(pairs), 2):
        (a, ref1, opt1), (b, ref2, opt2) = pairs[i:i + 2]
        if a["clip"] != b["clip"] or (a["order"], b["order"]) != ("AB", "BA"):
            raise ValueError("Only complete ABBA blocks can be averaged")
        first_ref, first_opt, last_opt, last_ref = map(clocks, (ref1, opt1, opt2, ref2))
        label = {"clip": a["clip"], "team": a["team"]}
        for key in first_ref:
            points.setdefault(key, []).append((
                label, (first_ref[key] + last_ref[key]) / 2, (first_opt[key] + last_opt[key]) / 2,
            ))
    return {key: _contrast(values) for key, values in points.items()}


def _cancellation(trial, cut, complete):
    label = {"clip": trial.clip.id, "arm": trial.arm}
    if _input(cut) != _input(complete):
        raise ValueError("Changed input on cancellation")
    if "cut" not in cut:
        if _identity(cut) != _identity(complete) or len(complete.get("events", [])) > 1:
            raise ValueError("Required cancellation did not occur")
        return label | {"triggered": False}
    emitted = cut["language"]["token_ids"]
    if emitted != complete["language"]["token_ids"][:len(emitted)] or work(cut) > work(complete):
        raise ValueError("Cancellation diverged from the full trajectory")
    mark = cut["cut"]
    return label | {
        "triggered": True, "submitted_at_cut": mark["submitted"],
        "submitted_after_cut": work(cut) - mark["submitted"],
        "returned_events_after_cut": len(emitted) - 1,
        "accepted_after_cut": cut["request"]["generated_count"] - 1,
        "output_frames": cut["audio"]["frames"], "complete_submissions": work(complete),
        "skipped_submissions": work(complete) - work(cut),
        "skipped_accepted_tokens": complete["request"]["generated_count"] - cut["request"]["generated_count"],
        "discarded_submissions": work(cut) - cut["request"]["generated_count"],
        "to_return_ms": mark["to_return_s"] * 1000, "cpu_to_return_ms": mark["cpu_to_return_s"] * 1000,
        "drain_ms": cut["request"].get("prefetch", {}).get("drain_s", 0) * 1000,
    }


def summarize(panel, rows):
    plan = schedule(panel)
    counts = {arm: Counter() for arm in ARMS}
    for trial, row in zip(plan, rows, strict=True):
        if row["trial"] != asdict(trial):
            raise ValueError("Changed timing trial order")
        _validate(trial, row)
        if not trial.cancel:
            counts[trial.arm][row["status"]] += 1
            counts[trial.arm]["submissions"] += work(row) if "events" in row else 0
            counts[trial.arm]["backpressure"] += int(row.get("delivery", {}).get("backpressure", False))
    first, warm, coverage = [], [], []
    full = {}
    first_decode = None
    for i, clip in enumerate(panel):
        block = rows[4 * i:4 * i + 4]
        control = _identity(block[0])
        for row in block[1:]:
            _require_parity(clip, control, row)
        full[clip.id] = dict(zip(ARMS, block[:2], strict=True))
        if first_decode is None and block[0].get("events"):
            first_decode = i
        eligible = _eligible(block[0])
        coverage.append({"clip": clip.id, "team": clip.team, "status": block[0]["status"], "eligible": eligible})
        if eligible:
            label = {"clip": clip.id, "team": clip.team}
            (first if i == first_decode else warm).append((label | {"order": "AB"}, block[0], block[1]))
            warm.append((label | {"order": "BA"}, block[3], block[2]))
    cancellations = [
        _cancellation(t, row, full[t.clip.id][t.arm]) for t, row in zip(plan, rows, strict=True) if t.cancel
    ]
    balanced_pairs = warm[1:] if first else warm
    return {
        "units": "ms", "contrast": "prefetch_minus_reference", "planned_inputs": len(panel),
        "elapsed_origin": "before_recognition", "buffer_origin": "before_speak_after_recognition",
        "complete_trials": 4 * len(panel), "outcomes": counts, "coverage": coverage,
        "eligible_inputs": sum(item["eligible"] for item in coverage),
        "first_decoded_input": first_decode, "first_use": compare(first),
        "warm_pairs": len(warm), "warm": compare(warm),
        "warm_abba_inputs": len(balanced_pairs) // 2, "warm_abba_means": balanced(balanced_pairs),
        "cancellations": cancellations, "all_full_outcomes_match": True,
        "device_playback": False, "automatic_promotion": False,
    }


def begin(root, panel, identity):
    plan = schedule(panel)
    root.mkdir(parents=True, exist_ok=False)
    return d27._write(root / "schedule.json", {
        "identity": identity, "trials": [asdict(t) for t in plan],
        "order": "ABBA", "arms": list(ARMS), "first_use": "first_decoded_AB", "shared_startup_charged_to": 0,
        "one_language_model": True, "early_delivery": True, "voice": "af_heart",
        "rate": voice.RATE, "speed": 1, "voice_cpu_threads": 1, "voice_warm_on_caller": True,
        "nonquiet_absolute_amplitude_above": voice.THRESHOLD,
        "buffer_onset": "estimated_contiguous_playback_from_buffer_arrivals_and_first_nonquiet_sample",
        "return_onset": "estimated_playback_from_speak_return_and_first_nonquiet_sample",
        "steady": "exclude_prompt_and_terminal_step", "cancel_after_accepted": 1,
        "work_units": "greedy_decisions_including_discarded_lookahead",
        "reference_work": "one_synchronous_decision_per_returned_event",
        "prefetch_work": "successful_async_submissions",
        "tail": "nearest_rank_p95",
        "cancel_positions": list(CUTS), "resume": False,
    })


def collect(root, panel, seal, startup, trial_fn, guard):
    previous = d27._write(root / "startup.json", {"schedule_sha256": seal, "shared": startup})
    control = None
    for index, trial in enumerate(schedule(panel)):
        guard()
        attempt = {
            "ordinal": index, "trial": asdict(trial), "previous_sha256": previous,
        }
        link = d27._write(root / f"{index:02}.begin.json", attempt)
        try:
            row = trial_fn(trial)
            previous = d27._write(root / f"{index:02}.result.json", {
                "attempt_sha256": link, "row": row,
            })
            _validate(trial, row)
            if not trial.cancel:
                if index % len(ABBA) == 0:
                    control = _identity(row)
                else:
                    _require_parity(trial.clip, control, row)
        except BaseException as exc:
            d27._write(root / f"{index:02}.failure.json", {
                "attempt_sha256": link, "exception": type(exc).__name__,
            })
            raise
    return previous


def verify(root, panel, seal, final):
    plan = schedule(panel)
    manifest, digest = d27._read(root / "schedule.json")
    if seal != digest or manifest["trials"] != [asdict(t) for t in plan]:
        raise ValueError("Changed timing schedule")
    setup, previous = d27._read(root / "startup.json")
    if setup["schedule_sha256"] != seal:
        raise ValueError("Unexpected session")
    rows = []
    for index, trial in enumerate(plan):
        attempt, link = d27._read(root / f"{index:02}.begin.json")
        result, digest = d27._read(root / f"{index:02}.result.json")
        if (
            attempt != {"ordinal": index, "trial": asdict(trial), "previous_sha256": previous}
            or result["attempt_sha256"] != link or (root / f"{index:02}.failure.json").exists()
        ):
            raise ValueError("Broken or failed timing receipt")
        rows.append(result["row"] | {"trial": attempt["trial"]})
        previous = digest
    if previous != final or any(
        len(list(root.glob(f"*.{kind}.json"))) != expected
        for kind, expected in (("begin", len(plan)), ("result", len(plan)), ("failure", 0))
    ):
        raise ValueError("Incomplete or extended comparison")
    report = summarize(panel, rows)
    shared = setup["shared"]
    if _eligible(rows[0]):
        first = clocks(rows[0])
        report["first_reference_with_shared_setup_ms"] = {
            key: 1000 * (first[key] + shared["setup_s"]) for key in (
                "full", "with_asr_buffer_onset_estimate", "with_asr_return_onset_estimate",
            )
        }
    return report | {
        "shared": shared, "schedule_sha256": seal, "last_result_sha256": final,
    }


def run(root):
    d27.fresh_precision(os.environ, sys.modules)
    started, cpu = perf_counter(), process_time()
    os.chdir(d27.ROOT)
    sys.path[:0] = [
        str(d27.ROOT / p) for p in (
            "src", "scripts", "out/e2v_study/lib", "out/encoder_v6/lib", "out/encoder_v6/apple_inference/lib",
        )
    ]
    pins = sources(d27.ROOT, SOURCE_BLOBS)
    spec = d27.protocol(PLAN_SHA)
    from guard_spoken_reasoning import environment, preflight, pressure

    preflight()
    os.environ.update(environment())

    def guard():
        if pressure() != 1:
            raise SystemExit("Host pressure elevated")

    _, panel = d27.load_panel()
    runner = Path(__file__)
    identity = {
        "d27": PLAN_SHA, "source": pins, "runner_sha256": d27.sha(runner.read_bytes()),
        "manifest_sha256": d27.MANIFEST_SHA, "readout_sha256": spec["readout_sha256"],
        "python": sys.version, "versions": voice.versions(), "precision": "MLX_ENABLE_TF32=0",
        "control": "audio", "encoder": "gated", "asr": "stream", "audit": True,
    }
    seal = begin(root, panel, identity)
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
    guard()
    runtime.precision(os.environ, sys.modules)
    with runtime.serving(args) as (agent, source, readout), call.calls.speech_environment():
        if readout != spec["readout_sha256"] or agent.source is not source:
            raise ValueError("Unexpected decoder or listener")
        owner = agent.worker.submit(current_thread).result()
        guard()
        before = perf_counter()
        probe = voice.Probe(KokoroOnnxVoice(voice="af_heart", speed=1.0, cpu_threads=1))
        probe.warm()
        voice_setup = perf_counter() - before
        guard()
        backend = StreamingASR.load(**call.streams(args, record))
        clock = backend
        try:
            clock = source.attach(backend)
            startup = {
                "setup_s": perf_counter() - started, "setup_cpu_s": process_time() - cpu,
                "voice_setup_s": voice_setup, "owner": owner.name,
            }

            def trial_fn(trial):
                return measure(agent, owner, clock, probe, trial, d27.load_pcm(trial.clip), runtime.recognize)

            final = collect(root, panel, seal, startup, trial_fn, guard)
        finally:
            clock.close()
    elapsed, used = perf_counter() - started, process_time() - cpu
    if sources(d27.ROOT, SOURCE_BLOBS) != pins or d27.sha(runner.read_bytes()) != identity["runner_sha256"]:
        raise ValueError("Timing source changed mid-run")
    report = verify(root, panel, seal, final)
    report.update(process_wall_s=elapsed, process_cpu_s=used)
    d27._write(root / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.out.resolve())
    print(json.dumps({k: report[k] for k in (
        "eligible_inputs", "warm_pairs", "outcomes", "cancellations", "last_result_sha256",
    )}, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
