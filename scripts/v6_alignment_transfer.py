import argparse
import json
import time
from pathlib import Path

import numpy as np
from v6_alignment_data import PROTOCOL, SPEC, SR, WORK, load_clips, save, sha
from v6_alignment_data import audio as meeting_audio
from v6_alignment_fit import Arrays, measure
from v6_stress_asr import ROOT, audio, clips
from v6_stress_decode import ENCODER, FOCUS, TIMES, force

from adaptive_s2s.focus_cue import peak
from adaptive_s2s.tick_alignment import TickAlignment
from adaptive_s2s.word_focus import WordFocus, encoder_digest

REPORT = SPEC.with_name("alignment.json")
SCORE = WORK / "transfer.json"
DECODE = WORK / "decoded.json"


def selected():
    data = json.loads(REPORT.read_text())
    graph, winner = data["identity"]["graph"], data["selected"]
    head = WORK / ("fit_" + ENCODER.name) / (winner + ".npz")
    if (graph != encoder_digest(ENCODER) or data["identity"]["source"] != sha(SPEC)
            or data["systems"][winner]["sha"] != sha(head) or data["identity"]["selection"] != sha(WORK / "clips.json")
            or data["identity"]["runtime"] != sha(Path("src/adaptive_s2s/tick_alignment.py"))):
        raise ValueError("Timing model or comparison changed")
    return TickAlignment.load(head, graph)


def verify(raw, rows):
    def check(items):
        return [(row["id"], [w["text"] for w in row["words"]]) for row in items]

    if check(raw) != check(rows):
        raise ValueError("Timing comparison requires identical transcripts and coverage")


def refine(raw, aligner, hidden, duration):
    spans = aligner.align(hidden, [w["text"] for w in raw], duration)
    if spans is None:
        return [{k: w[k] for k in ("text", "start", "end")} for w in raw], False
    return [{"text": w["text"], "start": a, "end": b} for (a, b), w in zip(spans, raw, strict=True)], True


def clustered(groups, score, reference):
    _, ids = np.unique(groups, return_inverse=True)
    delta = np.subtract(score, reference)
    sums = np.bincount(ids, weights=delta)
    counts = np.bincount(ids)
    sample = np.random.default_rng(PROTOCOL["seed"]).integers(len(sums), size=(10000, len(sums)))
    diffs = sums[sample].sum(1) / counts[sample].sum(1)
    return {"clusters": len(sums), "delta": float(delta.mean()), "ci95": np.quantile(diffs, [.025, .975]).tolist()}


def baseline(view):
    expected = json.loads((ROOT / "delivery.json").read_text())["variants"][view]
    path = ROOT / f"v6_{view}.jsonl"
    if sha(path) != expected["sha256"]:
        raise ValueError("The first delivery must stay frozen")
    return [json.loads(line) for line in path.read_text().splitlines()]


def signature():
    return {"model_selection": sha(REPORT), "implementation": sha(Path(__file__)), "raw": sha(ROOT / "delivery.json"),
            "focus": sha(FOCUS), "gate": sha(FOCUS.with_name("gate.json"))}


def predict():
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime

    torch.set_num_threads(1)
    runtime = AffectRuntime.load(ENCODER)
    focus = WordFocus.load(FOCUS, ENCODER)
    aligner = selected()
    raw = baseline("raw")
    results, durations, status = [], [], []
    for clip, row in zip(clips("stress"), raw, strict=True):
        if clip["id"] != row["id"]:
            raise ValueError("Clip ordering changed")
        wave = audio(clip)
        stream = runtime.stream().complete(wave)
        states = torch.cat(stream.segments, dim=1)[0].float().numpy()
        start = time.perf_counter_ns()
        words, moved = refine(row["words"], aligner, states, len(wave) / SR)
        durations.append((time.perf_counter_ns() - start) / 1e6)
        status.append(moved)
        trace = {"audio_ms": len(wave) / 16, "words": words, "delay_ms": runtime.units.lag * 80}
        focus.attach(trace, states)
        results.append({"id": row["id"], "words": trace["words"]})
    verify(raw, results)
    save(DECODE, {"signature": signature(), "rows": results, "timing": durations, "moved": status})
    print("timing", len(results), sum(status), np.percentile(durations, [50, 95]))


def metrics(rows, questions, gap):
    from scripts.stress_understanding_eval import Input, project, project_all

    by_id = {r["id"]: Input.measured(r) for r in rows}
    if len(by_id) != len(rows) or set(by_id) != {q.id for q in questions}:
        raise ValueError("Missing diagnostic recordings")
    _, report, hits = project_all(questions, by_id)
    called, first = [], []
    for q in questions:
        item = by_id[q.id]
        if item.focus:
            focused = Input(item.words, (item.focus[0],), item.eligible)
            result = project(focused, tuple(q.text.split()))[0]
            first.append(float(bool(set(q.positions).intersection(result.focus))))
        else:
            first.append(0.)
        top = peak(n or 0 for n in item.codes)
        if top and top[1] > gap:
            called.append(hits[q.id])
    report.update(first_max=float(np.mean(first)), called=len(called), correct_calls=sum(called),
                  conditional=float(np.mean(called)) if called else None)
    return report, first


def score():
    from scripts.stress_understanding_source import stress_test

    decoded = json.loads(DECODE.read_text())
    if signature() != decoded["signature"]:
        raise ValueError("Run predictions before reading diagnostic answers")
    streams = {"raw": baseline("raw"), "teacher": baseline("realigned"), "student": decoded["rows"]}
    for rows in streams.values():
        verify(streams["raw"], rows)
    gate = json.loads(FOCUS.with_name("gate.json").read_text())
    if gate["projection"] != sha(FOCUS):
        raise ValueError("Changed profile")
    questions = stress_test()
    report, first = {}, {}
    for key, rows in streams.items():
        report[key], first[key] = metrics(rows, questions, gate["min_gap_exclusive"])
    times = [json.loads((TIMES / "stress" / (r["sha256"] + ".json")).read_text())["seconds"] * 1000
             for r in clips("stress")]
    transcript = [q.text.casefold() for q in questions]
    comparison = {k: clustered(transcript, first["student"], first[k]) for k in ("raw", "teacher")}
    result = {"identity": signature(), "predictions": sha(DECODE), "stress": report, "student_minus": comparison,
              "student_fallbacks": len(questions) - sum(decoded["moved"]), "gap_exclusive": gate["min_gap_exclusive"],
              "teacher_cached_ms": np.percentile(times, [50, 95]).tolist(),
              "student_ms": np.percentile(decoded["timing"], [50, 95]).tolist()}
    SCORE.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, system in report.items():
        print(name, system["first_max"], system["top1_accuracy"], system["called"], system["correct_calls"])
    print(comparison)


def ami():
    from functools import partial

    from benchmark_policy_check_asr import recognizer

    from adaptive_s2s.delivery_words import refine_times

    aligner = selected()
    rows = load_clips()
    features = Arrays(ENCODER.name, {"graph": encoder_digest(ENCODER)}, rows)
    model, inverse = recognizer()
    teacher = partial(refine_times, aligner=(model, {k: v for v, k in inverse.items()}))
    times = {"teacher": [], "student": []}
    estimates = {key: [] for key in times}
    items = [r for r in rows if r["split"] == "validation"]
    for r in items:
        wave = meeting_audio(r)
        states = features(r)
        start = time.perf_counter_ns()
        reference = force(" ".join(r["words"]), wave, teacher).words
        times["teacher"].append((time.perf_counter_ns() - start) / 1e6)
        estimates["teacher"].append([(w.start, w.end) for w in reference] or None)
        start = time.perf_counter_ns()
        target = aligner.align(states, r["words"], len(wave) / SR)
        times["student"].append((time.perf_counter_ns() - start) / 1e6)
        estimates["student"].append(target)
    rows = {k: measure(items, v) | {"ms": np.percentile(times[k], [50, 95]).tolist()} for k, v in estimates.items()}
    locked = json.loads(REPORT.read_text())
    if rows["student"]["mean_ms"] != locked["systems"][locked["selected"]]["best"]["mean_ms"]:
        raise ValueError("Evaluation mismatch")
    target = WORK / "matched.json"
    target.write_text(json.dumps({"identity": signature(), "ami": rows}, allow_nan=False, indent=2) + "\n")
    for name in rows:
        print(name, rows[name]["failed"], rows[name]["mean_ms"], rows[name]["ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("predict", "score", "ami"))
    {"predict": predict, "score": score, "ami": ami}[parser.parse_args().mode]()
