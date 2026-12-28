from __future__ import annotations

import argparse
import hashlib
import math
import statistics
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from inkling_duplex.speech import INPUT_RATE, recognize_speech
from inkling_duplex.turns import TurnSettings, TurnTaker, is_backchannel
from scripts.v6_dialogue_asr import FALLBACKS, warmed

PAST = 4800
VOICED = 5632
KINDS = ("speech", "ack")


def prefix(src, start):
    if start < PAST or start + VOICED > len(src):
        raise ValueError("Incomplete causal window")
    return src[start - PAST : start + VOICED]


def decisions(text, reference):
    def barge(echo):
        taker = TurnTaker(TurnSettings(), lambda a, b: text, lambda a, b: 1.0, lambda: echo)
        events = taker.step((PAST + VOICED) / INPUT_RATE, 1.0, VOICED / INPUT_RATE, True)
        return any(e.kind == "barge_in" for e in events)

    return barge(""), barge(reference)


def group(seq):
    if (
        not seq
        or len({s for a, b, s, w in seq}) != 1
        or any(not w or not w.strip() for a, b, s, w in seq)
    ):
        return None
    if not VOICED <= seq[-1][1] - seq[0][0] <= int(4.2 * INPUT_RATE):
        return None
    if is_backchannel(" ".join(w for a, b, s, w in seq)):
        return "ack"
    if len(seq) >= 3:
        return "speech"


def measure(model, wave, reference, kind):
    start = time.perf_counter()
    text = recognize_speech(model, wave).text
    seconds = time.perf_counter() - start
    cut, echo = decisions(text, reference)
    return {"kind": kind, "cut": cut, "echo": echo, "blank": not text.strip(), "seconds": seconds}


def summary(rows):
    times = sorted(row["seconds"] * 1000 for row in rows)
    if (
        not times
        or not all(math.isfinite(t) and t >= 0 for t in times)
        or {row["kind"] for row in rows} != set(KINDS)
    ):
        raise ValueError("Invalid development measurements")
    result = {
        "median_ms": statistics.median(times),
        "p95_ms": times[math.ceil(len(times) * 0.95) - 1],
        "max_ms": max(times),
    }
    for kind in KINDS:
        trials = [r for r in rows if r["kind"] == kind]
        result[kind] = {
            "n": len(trials),
            "cut": sum(r["cut"] for r in trials),
            "echo_cut": sum(r["echo"] for r in trials),
            "blank": sum(r["blank"] for r in trials),
        }
    return result


def choose(pool, count):
    if count < 1:
        raise ValueError("At least one example per category")

    def rank(k):
        return hashlib.sha256(repr(k).encode("utf8")).digest()

    by_pair = {}
    for key in sorted(pool, key=rank):
        by_pair.setdefault(key[1:3], key)
    speakers = sorted({s for s, k in by_pair if all((s, t) in by_pair for t in KINDS)}, key=rank)
    if len(speakers) < count:
        raise ValueError(f"Only {len(speakers)} eligible speakers")
    return sorted([by_pair[s, k] for s in speakers[:count] for k in KINDS], key=rank)


def select_sequences(count):
    from scripts import decode_live_asr_panel as panel

    candidates = {}
    with ZipFile(panel.MANUAL) as bank:
        for meeting in panel.split()["development"]:
            for seq in panel.sequences(panel.events(bank, meeting)):
                kind = group(seq)
                start, _, speaker, _ = seq[0]
                if kind and start >= PAST and start + VOICED <= meeting["samples"]:
                    key = (meeting["meeting"], speaker, kind, start)
                    candidates[key] = seq
    selected = choose(candidates, count)
    return [(key, candidates[key]) for key in selected], panel.signature(selected)


def development(count):
    from scripts import decode_live_asr_panel as panel

    selected, identity = select_sequences(count)
    items = []
    for (meeting, speaker, kind, start), seq in selected:
        data = panel.pcm({"meeting": meeting, "start": start - PAST, "stop": start + VOICED})
        probe = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
        items.append((probe, " ".join(t[3] for t in seq), kind))
    return items, identity


def run(args):
    import sys

    from scripts import v6_call as call

    sys.path[:0] = [
        str(Path(p).resolve())
        for p in (
            "scripts",
            "out/e2v_study/lib",
            "out/encoder_v6/lib",
            "out/encoder_v6/apple_inference/lib",
        )
    ]
    from scripts.v6_dialogue_smoke import ROOT, pcm

    items, identity = development(args.count)
    print(len(items), identity, flush=True)
    conversation = np.array(pcm(ROOT / "barge.wav", INPUT_RATE), dtype=np.float32) / 32768
    snippet = prefix(conversation, 70144)
    with call.speech_environment():
        from scripts.decode_live_asr_assets import verify

        if args.mode == "moonshine":
            verify()
        with warmed(args.mode) as model:
            incident = measure(model, snippet, "The surface is slick.", "speech")
            print(args.mode, "incident", incident, flush=True)
            rows = [measure(model, *item) for item in items]
    print(args.mode, identity, summary(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=FALLBACKS)
    parser.add_argument("--count", type=int, default=12)
    run(parser.parse_args())
