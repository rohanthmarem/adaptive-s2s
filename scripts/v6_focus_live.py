import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from v6_alignment_data import WORK, sha
from v6_alignment_transfer import DECODE, REPORT, signature
from v6_stress_asr import ROOT, audio, clips, read
from v6_stress_decode import ENCODER, FOCUS

from adaptive_s2s import focus_cue
from adaptive_s2s.focus_cue import mark, peak
from inkling_duplex.engine import DuplexEngine, Settings
from inkling_duplex.policy import final_cue

STEP = 1280


class EndpointProbe:
    def __init__(self, head):
        self.head = head
        self.calls = []

    def render(self, observation, stream, samples):
        start = time.perf_counter_ns()
        result = self.head.render(observation, stream, samples)
        self.calls.append((observation, (time.perf_counter_ns() - start) / 1e6))
        return result


class Replay:
    def __init__(self, transcript):
        self.transcript = transcript
        self.prompts = []
        self.spoken = []

    def words(self, wave):
        return [(w.text, w.start, w.end) for w in self.transcript.words]

    def transcribe(self, wave):
        return self.transcript.text

    def stream(self, prompt, stats):
        self.prompts.append(prompt)
        yield "Okay."

    def synthesize(self, text, style):
        self.spoken.append((text, style))
        return np.zeros(240, np.float32)


def check(turn, replay, prepared, expected, gap):
    rows = turn.acoustic_units["words"]
    seen = replay.words(None)
    if seen != [(w["text"], w["start"], w["end"]) for w in rows]:
        raise ValueError("ASR words or their original timestamps changed")
    text = " ".join(w[0] for w in seen)
    if prepared["text"] != text or [w["text"] for w in expected] != [w[0] for w in seen]:
        raise ValueError("Inconsistent transcription")
    if replay.spoken != [("Okay.", turn.style)]:
        raise ValueError("The cue changed the spoken text or voice directive")
    cue = prepared["cue_suffix"]
    if len(replay.prompts) != 1 or cue not in replay.prompts[0]:
        raise ValueError("Delivery did not reach the reply prompt")
    codes = [w.get("focus_id", 0) for w in rows]
    original = [w.get("focus_id", 0) for w in expected]
    top = peak(codes)
    if codes != original:
        raise ValueError("Live emphasis codes drifted from the independent readout")
    passes = bool(top and top[1] > gap)
    exposed = cue != turn.formatted
    if exposed:
        markers = cue.removeprefix(turn.formatted).split()
        if not passes or len(markers) != 1 or not markers[0].startswith(f"emphasis=w{top[0] + 1}("):
            raise ValueError("Invalid cue exposure")
        previous = final_cue(text, turn.formatted)
        current = final_cue(text, cue)
        current.pop("emphasis", None)
        if previous != current:
            raise ValueError("Emphasis changed interpretation of the existing final cue")
    return {"turns": 1, "words": len(seen), "codes": sum(n > 0 for n in codes),
            "gap_passes": int(passes), "cues": int(exposed),
            "aligned": int(turn.acoustic_units["focus"].get("timing") == "tick_ctc")}


def exposure(hits, gated, covered, pairs=None):
    if not covered <= gated <= hits.keys():
        raise ValueError("Non-monotone or unknown emphasis exposure")
    report = {"span_only": len(covered), "span_correct": sum(hits[k] for k in covered),
              "added": len(gated - covered), "added_correct": sum(hits[k] for k in gated - covered),
              "correct": sum(hits[k] for k in gated)}
    if pairs is not None:
        if hits.keys() != pairs.keys() or any(a == b or pairs.get(b) != a for a, b in pairs.items()):
            raise ValueError("Inconsistent paired prompts")
        keys = [(a, b) for a, b in pairs.items() if a < b]
        solved = [(a, b) for a, b in keys if hits[a] == hits[b] == 1]
        report.update(pairs=len(keys),
                      both_exposed=sum(a in gated and b in gated for a, b in keys),
                      both_correct=sum(a in gated and b in gated for a, b in solved),
                      span_both_correct=sum(a in covered and b in covered for a, b in solved))
    return report


def inventory(source):
    if source == "epd":
        from v6_epd import ASR, PRED, inputs

        from scripts.stress_understanding_epd_predict import EXPERIMENTS, checked

        path = PRED / "incremental.jsonl"
        lock = json.loads((EXPERIMENTS / "stress_epd_lock.json").read_bytes())
        lines = checked(path, lock["inputs"]["incremental"]).splitlines()
        return path, [r for r, _ in inputs()], ASR, [json.loads(line) for line in lines]
    results = json.loads(DECODE.read_text())
    if results["signature"] != signature():
        raise ValueError("Stale independent predictions")
    return DECODE, clips("stress"), ROOT / "asr" / "stress", results["rows"]


def score(source, rows, gated, covered):
    from scripts.stress_understanding_eval import Input, project_all

    if source == "epd":
        from scripts.stress_understanding_epd_predict import (
            EPD,
            EXPERIMENTS,
            FILES,
            PRIVATE,
            SOURCE,
            checked,
            parse_rows,
            prompts,
            read_input,
        )
        from scripts.stress_understanding_epd_score import check_pairs
        from scripts.stress_understanding_eval import project

        lock = json.loads((EXPERIMENTS / "stress_epd_lock.json").read_bytes())
        matches = parse_rows(checked(PRIVATE / "pairs.jsonl", lock["blind"]["pairs"]))
        pairs = {k: v["other"] for k, v in matches.items()}
        answers = parse_rows(checked(EPD / FILES[3], SOURCE["fingerprints"][FILES[3]]))
        queries = prompts()
        check_pairs(queries, pairs, answers)
        hits = {}
        for row in rows:
            k = row["id"]
            item = read_input(row)
            projected = project(item, queries[k][0])[0]
            hits[k] = int(len(item.focus) == 1 and len(projected.focus) == 1
                          and projected.focus[0] in answers[k]["positions"])
        return exposure(hits, gated, covered, pairs)
    from scripts.stress_understanding_source import stress_test

    inputs = {row["id"]: Input.measured(row) for row in rows}
    questions = stress_test()
    if len(inputs) != len(questions):
        raise ValueError("Incomplete stress inventory")
    _, _, hits = project_all(questions, inputs)
    return exposure(hits, gated, covered)


def run(output, source):
    import torch

    torch.set_num_threads(1)
    path, turns, asr, rows = inventory(source)
    report = json.loads(REPORT.read_text())
    name = report["selected"]
    projection = WORK / ("fit_" + ENCODER.name) / (name + ".npz")
    if sha(projection) != report["systems"][name]["sha"]:
        raise ValueError("Timing projection changed")
    settings = Settings(affect_encoder=str(ENCODER), word_focus=str(FOCUS.with_name("gate.json")),
                        word_timing=str(projection), backchannel=False)
    capture = EndpointProbe(settings.focus)
    settings.focus = capture
    engine = DuplexEngine(None, None, None, None, None, settings)
    counters, elapsed = Counter(), []
    gated, covered = set(), set()
    for clip, expected in zip(turns, rows, strict=True):
        if clip["id"] != expected["id"]:
            raise ValueError("Missing diagnostic clips")
        engine.prosody.reset()
        wave = audio(clip)
        replay = Replay(read(asr, clip))
        engine.recognizer = engine.voice = engine.llm = replay
        stream = engine.prosody.affect.stream()
        for i in range(0, max(0, len(wave) // STEP - 1) * STEP, STEP):
            stream.push(wave[i:i + STEP])
        prepared = engine._prepare(wave, len(wave) / 16000, [], affect_stream=stream)
        if prepared is None or len(capture.calls) != 1 or stream.samples != len(wave) // STEP * STEP:
            raise ValueError("Incomplete turn")
        turn, latency = capture.calls.pop()
        exp = check(turn, replay, prepared, expected["words"], capture.head.threshold)
        counters.update(exp)
        if exp["cues"]:
            gated.add(clip["id"])
        if mark(turn.transcript, turn.acoustic_units["words"], turn.spans, capture.head.threshold):
            covered.add(clip["id"])
        elapsed.append(latency)
    if counters["turns"] != len({r["id"] for r in rows}) or counters["cues"] != len(gated):
        raise ValueError("Incomplete or inconsistent cue replay")
    proof = {"code": sha(Path(__file__)), "gate_code": sha(Path(focus_cue.__file__)),
             "predictions": sha(path), "model": signature(), **score(source, rows, gated, covered),
             "source": source, "recognizer": "cached_base.en", "replies": "stub", "tts": "stub",
             "step_ms": 80, "timing_and_emphasis_ms": np.percentile(elapsed, [50, 95]).tolist(), **counters}
    output.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")
    print(counters, proof["timing_and_emphasis_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["stress", "epd"], default="stress")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    name = "endpoints.json" if args.source == "stress" else "epd_endpoints.json"
    run(args.out or WORK / name, args.source)
