import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from rapidfuzz.distance import Levenshtein
from score_transcript import matching, reference

from adaptive_s2s.conversation import agent_input, annotated_text
from adaptive_s2s.conversation_model import JOINT_MODEL, load_conversation
from adaptive_s2s.delivery import decode
from adaptive_s2s.delivery_model import RATE
from adaptive_s2s.delivery_words import TURBO, refine_times
from adaptive_s2s.types import Transcript, Word, to_dict

SECONDS = 600
PILOT = "IN1005"
MODELS = {"base": ("", "base.en"), "turbo": (".turbo", TURBO), "ctc": (".ctc", TURBO)}


def tokens(words, left, right):
    items = []
    for a, b, text in words:
        if b < left or a > right:
            continue
        for t in re.findall(r"[a-z0-9']+", text.lower().replace("’", "'")):
            value = t.replace("'", "")
            if value and value not in {"uh", "um"}:
                items.append((value, (a + b) / 2))
    return items


def compare_words(manual, automatic):
    spoken = [(a, b, t) for a, b, k, _, t in manual if k == "word" and a < SECONDS]
    left, right = min(a for a, _, _ in spoken), min(SECONDS, max(b for _, b, _ in spoken))
    expected = tokens(spoken, left, right)
    actual = tokens(((w["start"], w["end"], w["text"]) for w in automatic), left, right)
    words = [t for t, _ in expected]
    guess = [t for t, _ in actual]
    offsets = []
    for op, a, b, c, d in Levenshtein.opcodes(words, guess):
        if op == "equal":
            offsets.extend(abs(x[1] - y[1]) for x, y in zip(expected[a:b], actual[c:d], strict=True))
    return {"reference": len(words), "edits": Levenshtein.distance(words, guess), "offsets": offsets}


def summarize_words(rows):
    n = sum(r["reference"] for r in rows)
    edits = sum(r["edits"] for r in rows)
    offsets = np.array([x for r in rows for x in r["offsets"]])
    return {
        "reference": n,
        "edits": edits,
        "rate": edits / n,
        "matched": len(offsets),
        "median_ms": float(np.median(offsets) * 1000) if len(offsets) else None,
        "within_200ms": float(np.mean(offsets <= 0.2 + 1e-8)) if len(offsets) else None,
    }


def collect(data, root, meeting, option):
    root.mkdir(parents=True, exist_ok=True)
    y, sr = sf.read(data / "audio" / f"{meeting}.Mix-Headset.wav", frames=RATE * SECONDS, dtype="int16")
    if sr != RATE or len(y) != RATE * SECONDS:
        raise ValueError("Expected a complete 10 minute excerpt")
    source = root / f"{meeting}.wav"
    if not source.is_file():
        sf.write(source, y, sr)
    clip, rate = sf.read(source, dtype="int16")
    if rate != sr or not np.array_equal(clip, y):
        raise ValueError(f"Existing file does not match source audio at {source}")
    prefix = meeting + MODELS[option][0]
    command = [sys.executable, "-m", "adaptive_s2s.cli"]
    flags = ["--mlx-turbo"] if option == "turbo" else []
    target = root / f"{prefix}.tokens.json"
    if not target.exists() and option == "ctc":
        packet = json.loads((root / f"{meeting}.turbo.tokens.json").read_text())
        raw = packet["transcript"]
        if raw["model"] != TURBO or packet["samples_16k"] != len(clip):
            raise ValueError("Wrong recognizer output for refinement")
        words = [Word(**w) for w in raw["words"]]
        transcript = Transcript(**{**raw, "words": words})
        packet["transcript"] = to_dict(refine_times(clip.astype(np.float32) / 32768, transcript))
        target.write_text(json.dumps(packet, allow_nan=False) + "\n")
    elif not target.exists():
        subprocess.run([*command, "encode", source, "--joint", *flags, "-o", target], check=True)
    subprocess.run(
        [
            *command,
            "decode",
            target,
            "-o",
            root / f"{prefix}.reading.json",
            "--agent-input",
            root / f"{prefix}.agent.json",
            "--annotated-text",
            root / f"{prefix}.annotated.txt",
        ],
        check=True,
    )


def inspect(data, root, meeting, model):
    manual = [json.loads(s) for s in (data / f"{meeting}.jsonl").read_text().splitlines()]
    with np.load(data / f"{meeting}.npz") as f:
        spans = reference(f["labels"][: SECONDS * 1000 // 80, 1])
    previous = None
    text = None
    record, raw = {}, {}
    for option, (suffix, expected) in MODELS.items():
        prefix = meeting + suffix
        packet = json.loads((root / f"{prefix}.tokens.json").read_text())
        result = decode(packet, model)
        assert result == json.loads((root / f"{prefix}.reading.json").read_text())
        assert packet["transcript"]["model"] == expected
        if option == "turbo":
            text = result["text"]
        if option == "ctc":
            assert result["text"] == text
        assert result["duration_s"] == SECONDS
        assert sum(len(s["ids"]) for s in packet["segments"]) == 7500
        agent = agent_input(result)
        assert agent == json.loads((root / f"{prefix}.agent.json").read_text())
        marked = (root / f"{prefix}.annotated.txt").read_text().removesuffix("\n")
        assert marked == annotated_text(result)
        export = [(c["start"], c["end"]) for c in agent["audible_cues"] if c["cue"] == "possible um or uh"]
        unchanged = (packet["segments"], result["events"], result["pauses"], export)
        if previous is not None and previous != unchanged:
            raise ValueError("Recognizing words changed delivery codes or timed cues")
        previous = unchanged
        raw[option] = compare_words(manual, result["words"])
        record[option] = {
            **summarize_words([raw[option]]),
            "words": len(result["words"]),
            "phrases": len(result["phrases"]),
        }
    record["cues"] = {
        "reference": len(spans),
        "predicted": len(export),
        "hits": len(matching(spans, export, "iou")),
    }
    return raw, record


def run(args):
    entries = json.loads((args.data / "manifest.json").read_text())
    meetings = [row["meeting"] for row in entries if row["split"] == "test"]
    if args.collect:
        for name in meetings:
            collect(args.data, args.out, name, args.collect)
        return
    model = load_conversation(JOINT_MODEL)
    report = {"pilot": PILOT, "meetings": {}}
    raw = {}
    for name in meetings:
        raw[name], info = inspect(args.data, args.out, name, model)
        report["meetings"][name] = info
        print(name, info)
    for group, selected in (("other_meetings", [n for n in meetings if n != PILOT]), ("all", meetings)):
        report[group] = {option: summarize_words([raw[m][option] for m in selected]) for option in MODELS}
        print(group, report[group])
    (args.out / "words.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/conversation"))
    p.add_argument("--out", type=Path, default=Path("out/conversation/longform"))
    p.add_argument("--collect", choices=MODELS)
    run(p.parse_args())
