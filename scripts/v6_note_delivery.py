import hashlib
import json
from pathlib import Path

import numpy as np

from adaptive_s2s.note_highlights import positions
from adaptive_s2s.word_focus import phrases
from scripts.v6_focus_release import EVIDENCE, calibrated

PLAN = EVIDENCE / "note_delivery_protocol.json"
SPEC = json.loads(PLAN.read_bytes())
ROOT = Path("out/encoder_v6")
ENCODER = ROOT / "gamma232"
HEADS = ROOT / "libri_prom/profiles/gamma232"
EVENTS = ROOT / "continuous/heads/event_head.json"
NAMES = ("acoustic", "timing", "length", "rotated")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rotate(trace):
    rows = trace["words"]
    scores = [w.get("focus_id", 0) for w in rows]
    stop = 0.08 * ((trace["audio_ms"] // 80) - trace["delay_ms"] // 80)
    for ids, _, _ in phrases(rows, stop):
        for i, j in zip(ids, ids[1:] + ids[:1], strict=True):
            scores[i] = rows[j].get("focus_id", 0)
    return scores


def select(trace, timings, threshold):
    words = trace["words"]
    if len(words) != len(timings):
        raise ValueError("Missing timing predictions")
    calls = []
    for peak in positions(trace, threshold):
        members = peak.members
        calls.append(
            {
                "acoustic": peak.index,
                "timing": max(members, key=timings.__getitem__),
                "length": max(
                    members, key=lambda i: words[i]["end"] - words[i]["start"]
                ),
                "rotated": members[(members.index(peak.index) + 1) % len(members)],
            }
        )
    return calls


def coverage(spans, choices, marks):
    p = np.asarray(marks)
    hit = np.zeros_like(p, dtype=bool)
    inside = near = 0
    for i in choices:
        start, end = spans[i]
        this = (p >= start) & (p < end)
        inside += int(this.any())
        near += int(((p >= start - 0.08) & (p < end + 0.08)).any())
        hit |= this
    return {"hits": inside, "near": near, "covered": int(hit.sum())}


def predict(samples, transcript, runtime, detector, heads):
    from adaptive_s2s.note_codec import NoteCodec
    from scripts.v6_event_note import encode_note
    from scripts.v6_recorded_note import check_words

    class Paired:
        def attach(self, trace, hidden):
            heads["timing"].attach(trace, hidden)
            self.timing = [w.get("focus_id", 0) for w in trace["words"]]
            heads["listeners"].attach(trace, hidden)

    both = Paired()
    trace = encode_note(samples, runtime, detector, transcript, chunk=32, focus=both)
    codec = NoteCodec.from_units(runtime.units)
    raw = codec.pack(trace)
    note = NoteCodec.load(codec.serialize()).unpack(raw)
    if [w.get("focus_id", 0) for w in trace["words"]] != [
        w.get("focus_id", 0) for w in note["words"]
    ]:
        raise ValueError("Packed scores changed")
    check_words(note["text"], note["words"])
    return note, both.timing, hashlib.sha256(raw).hexdigest()


def evaluate(trace, timing, marks):
    from v6_ivie_bench import measures, word_labels

    spans = [(r["start"], r["end"]) for r in trace["words"]]
    sounds = [r.get("focus_id", 0) for r in trace["words"]]
    predicted = {
        "acoustic": sounds,
        "timing": timing,
        "length": [b - a for a, b in spans],
        "rotated": rotate(trace),
    }
    plans = {
        name: select(trace, timing, cut) for name, cut in SPEC["thresholds"].items()
    }
    y, _, mask = word_labels([(a * 50, b * 50) for a, b in spans], marks)
    summary = measures(y[mask], {k: np.asarray(v)[mask] for k, v in predicted.items()})
    labels = marks["P"]
    gates = {}
    for name, calls in plans.items():
        gates[name] = {
            "n": len(calls),
            **{k: coverage(spans, [c[k] for c in calls], labels) for k in NAMES},
        }
    return {
        "words": len(spans),
        "marked": len(labels),
        "scored": int(mask.sum()),
        "covered": coverage(spans, range(len(spans)), labels)["covered"],
        "active_with_p": int(y[mask].sum()),
        "with_prediction": sum(int(v > 0) for v in sounds),
        "word_ap": summary,
        "emitted": gates,
    }


def aggregate(rows):
    from v6_ivie_bench import CFG, summary

    fields = (
        "words",
        "marked",
        "scored",
        "covered",
        "active_with_p",
        "with_prediction",
    )
    totals = {k: sum(row[k] for row in rows.values()) for k in fields}
    ap = summary({k: r["word_ap"] for k, r in rows.items()}, "timing")
    if ap["n"] != len(rows):
        raise ValueError("Incomplete evaluation")
    groups = sorted({k[0] for k in rows})
    rng = np.random.default_rng(CFG["bootstrap"]["seed"])
    draws = rng.integers(len(groups), size=(CFG["bootstrap"]["draws"], len(groups)))
    profiles = {}
    for profile in SPEC["thresholds"]:
        calls = [r["emitted"][profile] for r in rows.values()]
        table = np.zeros((len(groups), len(NAMES) + 1), dtype=int)
        for key, entry in zip(rows, calls, strict=True):
            table[groups.index(key[0])] += [
                entry["n"],
                *(entry[k]["hits"] for k in NAMES),
            ]
        n = int(table[:, 0].sum())
        boot = table[draws].sum(1)
        keep = boot[boot[:, 0] > 0]
        delta = (keep[:, 1] - keep[:, 2]) / keep[:, 0]
        varieties = int((table[:, 0] > 0).sum())
        profiles[profile] = {
            "n": n,
            "varieties": varieties,
            "valid_draws": len(keep),
            "hit_rate_delta_vs_timing": float((table[:, 1] - table[:, 2]).sum() / n)
            if n
            else None,
            "ci95": np.quantile(delta, [0.025, 0.975]).tolist()
            if varieties > 1
            else None,
            "counts": {
                name: {
                    stat: sum(c[name][stat] for c in calls)
                    for stat in ("hits", "near", "covered")
                }
                for name in NAMES
            },
        }
    return {"totals": totals, "word_ap": ap, "profiles": profiles, "recordings": rows}


def run():
    import torch
    from v6_ivie import WORK, points, verify
    from v6_ivie_bench import audio

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.event_stream import EventProfile
    from adaptive_s2s.note_asr import NoteASR
    from adaptive_s2s.types import Transcript, Word
    from scripts.v6_listener_conversation import CLOCK, free, timings

    torch.set_num_threads(1)
    changes = {
        name for name, expected in SPEC["pins"].items() if sha(Path(name)) != expected
    }
    if changes - {"scripts/v6_recorded_note.py"}:
        raise ValueError("Changed benchmark dependency")
    baseline = EVIDENCE / "note_delivery.json"
    if (
        sha(baseline)
        != "2b2b9b16b5362f921925a4760185e03346267c8cbf776710db9cdcb41880a5d2"
    ):
        raise ValueError("Changed original predictions")
    heads, profiles = calibrated(ENCODER, HEADS, EVIDENCE / "gamma232_focus.json")
    if {k: v.threshold for k, v in profiles.items()} != SPEC["thresholds"]:
        raise ValueError("Changed emphasis thresholds")
    keys = free(verify(WORK))
    words = timings(keys, generate=False)
    if (
        len(keys) != 13
        or sha(CLOCK)
        != json.loads((EVIDENCE / "ivie_gamma232.json").read_bytes())["timings"]
    ):
        raise ValueError("Unexpected clock")
    asr = NoteASR("base.en")
    runtime = AffectRuntime.load(ENCODER)
    detector = EventProfile.load(EVENTS, ENCODER)
    systems = {name: {} for name in SPEC["words"]}
    for k in keys:
        pcm = audio(WORK, k)
        tokens = [Word(s, a / 50, b / 50) for s, a, b in words[k]]
        systems_input = {
            SPEC["primary"]: asr.transcribe(pcm),
            "cached_ctc": Transcript(" ".join(w.text for w in tokens), tokens),
        }
        decoded = {
            n: predict(pcm, t, runtime, detector, heads)
            for n, t in systems_input.items()
        }
        marks = points((WORK / f"labels/{k}.pms").read_bytes())
        for name, (trace, timing, signature) in decoded.items():
            systems[name][k] = evaluate(trace, timing, marks) | {"sha256": signature}
        print(len(systems[SPEC["primary"]]), flush=True)
    result = {
        "protocol": sha(PLAN),
        "implementation": sha(Path(__file__)),
        "asr": {k: sha(Path(f"src/adaptive_s2s/{k}.py")) for k in ("asr", "note_asr")},
        "clocks": {n: aggregate(rows) for n, rows in systems.items()},
    }

    reference = json.loads(baseline.read_bytes())
    if any(result[k] != reference[k] for k in ("protocol", "asr", "clocks")):
        raise ValueError("Replay differs from frozen predictions")
    return result | {
        "note_cli": sha(Path("scripts/v6_recorded_note.py")),
        "reproduced": sha(baseline),
    }


if __name__ == "__main__":
    output = run()
    (ROOT / "note_delivery_replay.json").write_text(
        json.dumps(output, allow_nan=False, indent=2) + "\n"
    )
    for name, scores in output["clocks"].items():
        print(
            name,
            scores["totals"],
            scores["word_ap"]["models"]["acoustic"],
            scores["profiles"]["expanded"],
        )
