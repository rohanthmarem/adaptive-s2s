import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

IDS = ("speech_id", "delivery_id", "tone_id", "event_id")


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(live, reference, cue):
    if any(key in cue for key in IDS):
        raise ValueError("Untrained code IDs must stay out of the prompt")
    if any(trace["tick_ms"] != 80 or trace["delay_ms"] != 160 for trace in (live, reference)):
        raise ValueError("Unexpected tick or delay")
    items = list(zip(live["tokens"], reference["tokens"], strict=True))
    if not items:
        raise ValueError("Expected emitted codes")
    for i, (row, target) in enumerate(items):
        for k, expected in (("start_ms", 80*i), ("end_ms", 80*(i+1)), ("available_ms", 80*(i+3))):
            if row[k] != expected or target[k] != expected:
                raise ValueError("Invalid timeline")
        if row["word_index"] != target["word_index"]:
            raise ValueError("Mismatched word alignment")
        for key in IDS:
            if key == "event_id" and i < 8:
                if key in row or key in target or "event_scores" in row or "event_scores" in target:
                    raise ValueError("Event history too short")
                continue
            value = row.get(key)
            if type(value) is not int or not 0 <= value < 256 or value != target.get(key):
                raise ValueError(f"Invalid replay at tick {i} in {key}")
        if i >= 8:
            a, b = row["event_scores"], target["event_scores"]
            if a.keys() != b.keys() or not np.allclose(list(a.values()), [b[k] for k in a], rtol=2e-5, atol=2e-6):
                raise ValueError("Mismatched event probabilities")
    for left, right in zip(live["words"], reference["words"], strict=True):
        if any(left[k] != right[k] for k in ("start", "end", "text")):
            raise ValueError("Different transcript or word timestamps")
        if ("affect" in left) != ("affect" in right):
            raise ValueError("Mismatched word tone coverage")
        if "affect" in left:
            for k in ("pool_start_ms", "pool_end_ms"):
                if left["affect"][k] != right["affect"][k]:
                    raise ValueError("Different tone context")
            a, b = left["affect"]["probs"], right["affect"]["probs"]
            if a.keys() != b.keys() or not np.allclose(list(a.values()), [b[k] for k in a], rtol=2e-5, atol=2e-6):
                raise ValueError("Different word tone probabilities")


def word_stats(words):
    count = 0
    for word in words:
        if "affect" not in word:
            continue
        a, b = word["affect"]["pool_start_ms"], word["affect"]["pool_end_ms"]
        if (a % 80 or b % 80 or not 0 <= a < b <= word["end"] * 1000 + 1e-6
                or b <= word["start"] * 1000 or b - a > 2560):
            raise ValueError("Word context used unavailable frames")
        count += 1
    return count


def run(path, out):
    import soundfile as sf
    import torch
    from phase5_dataset import verify_ranking_clips
    from v6_tokens import tokenize

    from adaptive_s2s.asr import WhisperASR
    from adaptive_s2s.causal_prosody import CausalProsodyAnalyzer
    from adaptive_s2s.delivery_model import RATE, SAMPLES

    torch.set_num_threads(1)
    model = CausalProsodyAnalyzer.from_checkpoint(affect_path=path)
    asr = WhisperASR("base.en")
    clips = verify_ranking_clips(affect_path=path)
    rows = []
    for c in clips:
        audio, rate = sf.read(c["path"], dtype="float32")
        if rate != RATE or audio.ndim != 1:
            raise ValueError("Expected mono Phase 5 audio")
        transcript = asr.transcribe(audio)
        timing = [(w.text, w.start, w.end) for w in transcript.words]
        model.reset()
        stream = model.affect.stream()
        for start in range(0, len(audio) - SAMPLES + 1, SAMPLES):
            stream.push(audio[start:start+SAMPLES])
        turn = model.analyze(audio, transcript.text, timing, affect_stream=stream)
        live = turn.to_dict()["acoustic_units"]
        reference = tokenize(audio, path, transcript, chunk=3)
        compare(live, reference, turn.formatted)
        if c["rank_probe"] + "=high" not in turn.formatted:
            raise ValueError("Missing expected ranking cue during replay")
        rows.append({"audio": fingerprint(Path(c["path"])), "corpus": c["corpus"], "axis": c["rank_probe"],
                     "tokens": len(live["tokens"]), "events": sum("event_id" in token for token in live["tokens"]),
                     "aligned": sum(t["word_index"] is not None for t in live["tokens"]), "words": len(timing),
                     "word_affect": word_stats(live["words"]), "tail_ms": reference["uncovered_tail_ms"]})
    result = {"graph": fingerprint(path / "ticks.onnx"), "readout": fingerprint(path / "readout.pt"),
              "chunks": [1, 3], "controls": "Phase 5 single-axis activation probes", "asr": "base.en", "rows": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(len(rows), {k: sum(r[k] for r in rows) for k in ("tokens", "events", "aligned", "words", "word_affect")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("encoder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.encoder, args.out)
