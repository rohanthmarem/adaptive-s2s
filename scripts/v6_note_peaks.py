import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from adaptive_s2s.note_highlights import positions

ROOT = Path("experiments/encoder_v6")
DESIGN = ROOT / "note_peak_protocol.json"
SPEC = json.loads(DESIGN.read_bytes())
NAMES = ("listeners", *SPEC["secondary"]["controls"])


def choices(trace, threshold, controls):
    words = trace["words"]
    if set(controls) != {"timing", "expresso"} or any(
        len(x) != len(words) for x in controls.values()
    ):
        raise ValueError("Missing matched controls")
    values = {**controls, "duration": [w["end"] - w["start"] for w in words]}
    out = []
    for decision in positions(trace, threshold):
        members, winner = decision.members, decision.index
        row = {
            name: max(members, key=scores.__getitem__)
            for name, scores in values.items()
        }
        index = members.index(winner)
        out.append(
            {
                **row,
                "members": members,
                "gap": decision.gap,
                "listeners": winner,
                "rotated": members[(index + 1) % len(members)],
            }
        )
    return out


def stats(data):
    groups = sorted({key[0] for key in data})
    n = len(groups)
    counts = np.zeros((n, len(NAMES) + 1), int)
    outside, unmarked = 0, 0
    for key, (trials, y, active) in data.items():
        totals = counts[groups.index(key[0])]
        for record in trials:
            outside += int(not active[record["listeners"]])
            unmarked += int(not any(y[i] for i in record["members"]))
            totals[0] += 1
            totals[1:] += [int(y[record[name]]) for name in NAMES]
    calls = int(counts[:, 0].sum())
    info = {
        "recordings": len(data),
        "calls": calls,
        "outside": outside,
        "unmarked": unmarked,
        "recordings_with_calls": sum(bool(x[0]) for x in data.values()),
        "varieties_with_calls": int((counts[:, 0] > 0).sum()),
        "models": {},
    }
    if not calls:
        return info
    bootstrap = SPEC["bootstrap"]
    indices = np.random.default_rng(bootstrap["seed"]).integers(
        n, size=(bootstrap["draws"], n)
    )
    table = counts[indices].sum(1)
    keep = table[table[:, 0] > 0]
    info["valid_draws"] = len(keep)
    reference = 1 + NAMES.index("timing")
    for j, name in enumerate(NAMES, 1):
        hits = int(counts[:, j].sum())
        delta = (keep[:, j] - keep[:, reference]) / keep[:, 0]
        info["models"][name] = {
            "correct": hits,
            "rate": hits / calls,
            "delta_timing": (hits - int(counts[:, reference].sum())) / calls,
            "ci95": np.quantile(delta, [0.025, 0.975]).tolist()
            if info["varieties_with_calls"] > 1
            else None,
        }
    return info


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    import torch
    from v6_ivie import WORK, points, verify
    from v6_ivie_bench import audio, encode, word_labels

    from adaptive_s2s.affect_runtime import AffectRuntime
    from adaptive_s2s.word_focus import phrases
    from scripts.v6_libri_features import TICKS
    from scripts.v6_listener_calibrate import read_heads
    from scripts.v6_listener_conversation import CLOCK, free, timings

    torch.set_num_threads(1)
    for root, names, suffix in [
        (ROOT, SPEC["pinned"], ".json"),
        (Path("src/adaptive_s2s"), SPEC["runtime"], ".py"),
    ]:
        if any(digest(root / (name + suffix)) != sha for name, sha in names.items()):
            raise ValueError("Different starting point")
    previous = json.loads((ROOT / "listener_transfer.json").read_bytes())
    keys = free(verify(WORK))
    words = timings(keys, generate=False)
    if digest(CLOCK) != previous["timings"] or len(keys) != previous["matched"]:
        raise ValueError("Changed word clock")
    heads, profiles = read_heads()
    runtime = AffectRuntime.load(TICKS)
    data = {k: {} for k in profiles}
    total = 0
    for key in keys:
        with torch.inference_mode():
            states, _ = encode(audio(WORK, key), {"alpha157": runtime})
        hidden = states["alpha157"]
        decoded = words[key]
        rows = [
            {"text": word, "start": a / 50, "end": b / 50} for word, a, b in decoded
        ]
        trace = {"words": rows, "audio_ms": 80 * len(hidden), "delay_ms": 160}
        total += sum(
            len(ids) >= 2 for ids, _, _ in phrases(rows, (len(hidden) - 2) * 0.08)
        )
        controls = {}
        for name in ("timing", "expresso"):
            heads[name].attach(trace, hidden)
            controls[name] = [r.get("focus_id", 0) for r in rows]
        locked = {}
        for name, cue in profiles.items():
            cue.annotate(trace, hidden)
            locked[name] = choices(trace, cue.threshold, controls)
        marks = points((WORK / f"labels/{key}.pms").read_bytes())
        y, _, active = word_labels([(a, b) for _, a, b in decoded], marks)
        for name, local in locked.items():
            data[name][key] = (local, y, active)
    record = {}
    for name, table in data.items():
        single = {
            key: (sorted(r, key=lambda v: -v["gap"])[:1], y, a)
            for key, (r, y, a) in table.items()
        }
        record[name] = {
            "threshold": profiles[name].threshold,
            "phrase": stats(table),
            "one_per_note": stats(single),
        }
    return {
        "protocol": digest(DESIGN),
        "script": digest(Path(__file__)),
        "decoder": digest(Path("src/adaptive_s2s/note_highlights.py")),
        "clock": digest(CLOCK),
        "phrases": total,
        "results": record,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    doc = run()
    args.out.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    for label, entry in doc["results"].items():
        print(
            label,
            doc["phrases"],
            entry["phrase"]["calls"],
            entry["phrase"]["models"].get("listeners"),
            flush=True,
        )
