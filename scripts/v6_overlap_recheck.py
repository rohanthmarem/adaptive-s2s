from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from inkling_duplex.speech import INPUT_RATE, recognize_speech
from inkling_duplex.turns import BACKCHANNEL_WORDS, TurnSettings, TurnTaker, word_list
from scripts import v6_overlap_probe as probe
from scripts.v6_cache import digest
from scripts.v6_dialogue_asr import FALLBACKS, warmed

STEP = 512
FIRST = probe.VOICED
SECOND = FIRST + 10 * STEP
RECORD = Path("experiments/encoder_v6/overlap_recheck.json")
ROOT = Path("out/encoder_v6/delivery/dialogue/recheck")
SIZE = 12


def windows(audio, seq):
    first = seq[0][0]
    span = max(end for _, end, _, _ in seq) - first
    if span < FIRST:
        raise ValueError("Shorter than the first check")
    for n in (FIRST, SECOND):
        if span < n:
            return
        stop = probe.PAST + n
        if audio.ndim != 1 or len(audio) < stop:
            raise ValueError("Missing causal prefix")
        yield audio[:stop], [w for a, _, _, w in seq if a < first + n]


def pass_result(text, reference, seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid recognition timing")
    content = Counter(w for w in word_list(text) if w not in BACKCHANNEL_WORDS)
    heard = Counter(word_list(" ".join(reference)))
    return {"text": text, "seconds": seconds, "support": bool(content) and content <= heard}


def cut(rows, echo):
    calls = []

    def read(a, b):
        n = len(calls)
        if (
            n >= len(rows)
            or abs(a) > 1e-7
            or abs(b * INPUT_RATE - (probe.PAST + (FIRST, SECOND)[n])) > 1e-6
        ):
            raise ValueError("Changed floor check clock")
        calls.append(b)
        return rows[n]["text"]

    controller = TurnTaker(TurnSettings(), read, lambda a, b: 1.0, lambda: echo)
    finish = (FIRST, SECOND)[len(rows) - 1]
    for n in range(STEP, finish + 1, STEP):
        events = controller.step((n + probe.PAST) / INPUT_RATE, 1.0, STEP / INPUT_RATE, True, 2.0)
        if any(e.kind == "barge_in" for e in events):
            return len(calls)
    if len(calls) != len(rows):
        raise ValueError("Missing expected recheck")
    return 0


def trial(kind, rows, reference):
    if kind not in probe.KINDS or len(rows) not in (1, 2):
        raise ValueError("Missing or unknown observation")
    check = cut(rows, "")
    cost = [r["seconds"] for r in rows]
    return {
        "kind": kind,
        "check": check,
        "echo_check": cut(rows, reference),
        "supported": bool(check and rows[check - 1]["support"]),
        "yield_s": timeline(cost, check),
        "cost": cost,
    }


def latency(values):
    times = sorted(x * 1000 for x in values)
    return {
        "n": len(times),
        "median_ms": statistics.median(times) if times else None,
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1] if times else None,
    }


def aggregate(rows, count):
    if count < 1 or Counter(r["kind"] for r in rows) != {k: count for k in probe.KINDS}:
        raise ValueError("Expected balanced paired speakers")
    result = {
        stage: latency(r["cost"][i] for r in rows if len(r["cost"]) > i)
        for i, stage in enumerate(("first", "second"))
    }
    for kind in probe.KINDS:
        trials = [r for r in rows if r["kind"] == kind]
        times = [r["yield_s"] for r in trials if r["check"]]
        stats = latency(times)
        result[kind] = {
            "n": count,
            "eligible_for_second": sum(len(r["cost"]) == 2 for r in trials),
            "cut_first": sum(r["check"] == 1 for r in trials),
            "cut_second_only": sum(r["check"] == 2 for r in trials),
            "never_cut": count - len(times),
            "echo_cut": sum(bool(r["echo_check"]) for r in trials),
            "supported_cut": sum(r["supported"] for r in trials),
            "cut_by_one_second": sum(v <= 1 for v in times),
            "yield_median_ms": stats["median_ms"],
            "yield_p95_ms": stats["p95_ms"],
        }
    return result


def capture(mode):
    sys.path[:0] = [
        str(Path(p).resolve())
        for p in (
            "scripts",
            "out/e2v_study/lib",
            "out/encoder_v6/lib",
            "out/encoder_v6/apple_inference/lib",
        )
    ]
    from scripts import decode_live_asr_panel as panel
    from scripts import v6_call as call

    selection, identity = probe.select_sequences(SIZE)
    if identity != PANEL:
        raise ValueError("Unregistered panel")
    items = []
    for (meeting, _, kind, start), seq in selection:
        length = SECOND if seq[-1][1] - start >= SECOND else FIRST
        raw = panel.pcm({"meeting": meeting, "start": start - probe.PAST, "stop": start + length})
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        items.append((kind, seq, list(windows(audio, seq))))
    rows = []
    with call.speech_environment():
        if mode == "moonshine":
            from scripts.decode_live_asr_assets import verify

            verify()
        with warmed(mode) as model:
            for kind, seq, parts in items:
                observed = []
                for wave, prefix in parts:
                    begin = time.perf_counter()
                    result = recognize_speech(model, wave)
                    observed.append(pass_result(result.text, prefix, time.perf_counter() - begin))
                rows.append(trial(kind, observed, " ".join(w for *_, w in seq)))
    return {
        "mode": mode,
        "selection": identity,
        "rows": rows,
        "result": aggregate(rows, SIZE),
        "program": sources(),
    }


def sources():
    return {
        str(p): digest(p)
        for p in (
            Path(__file__).relative_to(Path.cwd()),
            Path("scripts/v6_overlap_probe.py"),
            Path("scripts/v6_dialogue_asr.py"),
            Path("src/inkling_duplex/turns.py"),
            Path("src/inkling_duplex/speech.py"),
        )
    }


def timeline(cost, check):
    if (
        not isinstance(cost, list)
        or len(cost) not in (1, 2)
        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in cost)
        or type(check) != int
        or not 0 <= check <= len(cost)
    ):
        raise ValueError("Invalid recognition pass")
    clock = 0.0
    for at, duration in zip((FIRST, SECOND), cost[:check]):
        clock = max(at / INPUT_RATE, clock) + duration
    return clock if check else None


def layout(rows):
    for row in rows:
        cost = row["cost"]
        timeline(cost, row["echo_check"])
        if (
            row["yield_s"] != timeline(cost, row["check"])
            or type(row["supported"]) != bool
            or row["supported"]
            and not row["check"]
        ):
            raise ValueError("Unverifiable cutoff")
    return [(row["kind"], len(row["cost"])) for row in rows]


def comparison(captures, identity, program, count):
    if set(captures) != set(FALLBACKS):
        raise ValueError("Incomplete comparison")
    reference = captures["whisper"]["rows"]
    order = layout(reference)
    summaries = {}
    versus = {}
    for mode, sample in captures.items():
        rows = sample["rows"]
        result = aggregate(rows, count)
        if (
            mode != sample["mode"]
            or sample["program"] != program
            or sample["selection"] != identity
            or layout(rows) != order
            or sample["result"] != result
        ):
            raise ValueError("Unmatched captures")
        summaries[mode] = result
        if mode == "whisper":
            continue
        versus[mode] = {}
        for kind in probe.KINDS:
            changes = [
                int(bool(b["check"])) - int(bool(a["check"]))
                for a, b in zip(reference, rows, strict=True)
                if a["kind"] == kind
            ]
            versus[mode][kind] = {
                "gained": changes.count(1),
                "lost": changes.count(-1),
                "unchanged": changes.count(0),
            }
    return {
        "selection": identity,
        "program": program,
        "conditions": summaries,
        "versus_whisper": versus,
    }


PANEL = "101afb678ee13e91c34620ce20359ae57b943d8480dc0c04340b8ab388a67844"


def run(mode):
    paths = {key: ROOT / f"{key}.json" for key in FALLBACKS}
    if mode in paths:
        ROOT.mkdir(parents=True, exist_ok=True)
        if paths[mode].exists():
            raise FileExistsError(paths[mode])
        sample = capture(mode)
        with paths[mode].open("x") as handle:
            json.dump(sample, handle, allow_nan=False)
        print(json.dumps(sample["result"]), flush=True)
        return
    captures = {key: json.loads(p.read_bytes()) for key, p in paths.items()}
    result = comparison(captures, PANEL, sources(), SIZE)
    result.update(
        {
            "artifacts": {k: digest(p) for k, p in paths.items()},
            "study": "ami_development_prefixes",
            "preroll_samples": probe.PAST,
            "voiced_samples": [FIRST, SECOND],
            "yield_clock": "serialized_asr_wall_seconds_from_annotated_onset",
            "echo_control": "reference_as_active_assistant",
            "support": "nonempty_content_multiset_in_words_started_before_cutoff",
            "labels": "lexical_ack_and_longer_speech_proxies",
            "audio": "isolated_recordings_no_speaker_output_or_vad",
        }
    )
    if mode == "verify" or RECORD.exists():
        if json.loads(RECORD.read_bytes()) != result:
            raise ValueError("Modified comparison")
    else:
        with RECORD.open("x") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")
    print(json.dumps(result["versus_whisper"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=(*FALLBACKS, "score", "verify"))
    run(parser.parse_args().mode)
