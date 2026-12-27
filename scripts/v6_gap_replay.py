import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.v6_live_audit import (
    BASE,
    compare,
    matched_latency,
    pcm_identity,
    read,
    signature,
)
from scripts.v6_pause_pairs import tally

PLAN = Path("experiments/encoder_v6/gap_live_plan.json")
CONFIG = read(PLAN)
CLOCK = BASE / "gap_clock.json"
ARM = CONFIG["arm"]
CAP = 1000 * CONFIG["fallback_seconds"]


def voice_steps(probabilities):
    count = stop = 0
    for i, p in enumerate(probabilities, 1):
        if not 0 <= p <= 1:
            raise ValueError("Invalid probability")
        if p >= (0.35 if stop and i == stop + 1 else 0.5):
            count += 1
            stop = i
        candidate = i - stop == 7 and count >= 4
        if i - stop == 7:
            count = 0
        yield i * 32, stop * 32, candidate
    if count >= 4:
        raise ValueError("Incomplete speech block")


def last_voiced(probabilities):
    end = max(
        (stop for _, stop, candidate in voice_steps(probabilities) if candidate),
        default=0,
    )
    if not end:
        raise ValueError("No closed speech block")
    return end


def verify_decisions(probabilities, decisions):
    stream = iter(decisions)
    releases = set()
    pending = None
    for now, stop, candidate in voice_steps(probabilities):
        cancel = pending if stop == now else None
        if cancel is None and not candidate and pending != now:
            continue
        record = next(stream, None)
        if record is None:
            raise ValueError("Missing live decision")
        delay = record["wait_ms"] if candidate else None
        if candidate:
            if type(delay) is not int or delay < 224 or delay > 3008 or delay % 32:
                raise ValueError("Invalid quiet interval")
            pending = stop + delay
        if cancel is not None:
            pending = None
        release = now if pending == now else None
        if record != {
            "time_ms": now,
            "voice_end_ms": stop,
            "wait_ms": delay,
            "deadline_ms": pending,
            "cancelled_ms": cancel,
            "release_ms": release,
        }:
            raise ValueError("Mismatched voice activity or deadline")
        if release is not None:
            releases.add(release)
            pending = None
    if pending is not None or next(stream, None) is not None:
        raise ValueError("Incomplete or spurious decisions")
    return releases


def outcome(signal, rate, last_ms, *, valid, barge, endpoints):
    if not (
        signal.ndim == 1 and np.all(np.isfinite(signal)) and rate > 0 and last_ms > 0
    ):
        raise ValueError("Invalid recording")
    audible = np.flatnonzero(np.abs(signal) > 0.001)
    if valid and not audible.size:
        raise ValueError("Claimed delivery without playback")
    index = np.searchsorted(audible, math.ceil(last_ms * rate / 1000))
    after = (
        float(audible[index] * 1000 / rate - last_ms) if index < len(audible) else None
    )
    early = bool(index)
    clean = bool(valid and endpoints == 1 and barge == 0)
    return {
        "valid": bool(valid),
        "clean": clean,
        "early": early,
        "miss": after is None,
        "after_ms": after,
        "cost_ms": min(after, CAP)
        if clean and not early and after is not None
        else CAP,
    }


def totals(rows):
    return {k: sum(r[k] for r in rows) for k in ("valid", "clean", "early", "miss")} | {
        "mean_capped_ms": statistics.mean(r["cost_ms"] for r in rows)
    }


def discordant(control, candidate):
    pairs = list(zip(control, candidate, strict=True))
    if (
        any(a["id"] != b["id"] for a, b in pairs)
        or len({a["id"] for a, b in pairs}) != len(pairs)
        or not pairs
    ):
        raise ValueError("Unpaired replay")
    return {
        "both": sum(a["clean"] and b["clean"] for a, b in pairs),
        "only_baseline": sum(a["clean"] and not b["clean"] for a, b in pairs),
        "only_candidate": sum(not a["clean"] and b["clean"] for a, b in pairs),
        "neither": sum(not a["clean"] and not b["clean"] for a, b in pairs),
        "delta_mean_cost_ms": statistics.mean(
            b["cost_ms"] - a["cost_ms"] for a, b in pairs
        ),
    }


def clips(path):
    records = read(path / "inputs/panel.json")
    if [pcm_identity(c)["pcm"] for c in records] != CONFIG["pcm"]:
        raise ValueError("Unmatched live audio")
    return records


def clock():
    import torch

    from inkling_duplex.live import FileSource
    from inkling_duplex.speech import SileroStream

    torch.set_num_threads(1)
    marks = []
    for c in clips(BASE / "pause_wall"):
        audio = FileSource(Path(c["path"]), tail_s=CONFIG["tail_seconds"]).audio
        vad = SileroStream()
        scores = [
            float(vad.feed(audio[i : i + 512])) for i in range(0, len(audio) - 511, 512)
        ]
        marks.append(
            {
                "id": c["id"],
                "stop_ms": last_voiced(scores),
                "n_frames": len(scores),
                "probabilities": scores,
            }
        )
    CLOCK.write_text(json.dumps(marks, allow_nan=False) + "\n")
    print([m["stop_ms"] for m in marks])


def recount(name, marks, baseline):
    ref = name == CONFIG["reference"]
    path = BASE / ("pause_wall" if ref else "pause_" + name)
    panel = clips(path)
    if not ref and [pcm_identity(c) for c in panel] != baseline:
        raise ValueError("Changed labels or clip order")
    rows = [r for r in read(path / "replay.json") if r["arm"] == ARM]
    if [r["id"] for r in rows] != [c["id"] for c in panel]:
        raise ValueError("Changed replay order")
    report = compare(path, ("v5", "recent-events", ARM) if ref else (ARM,), len(panel))
    if report["model"] != CONFIG["model"]:
        raise ValueError("Changed model")
    if ref and report["files"] != {
        k: v
        for k, v in read(PLAN.with_name("live_wiring.json"))["pauses"]["files"].items()
        if k != "panel.json"
    }:
        raise ValueError("Changed source data")
    counts = tally(panel, rows)
    if read(path / "delivery.json")[ARM] != counts:
        raise ValueError("Different event localization")
    decisions = []
    timings = []
    for i, (r, mark) in enumerate(zip(rows, marks, strict=True)):
        stem = path / f"{ARM}_{i}"
        trace = read(stem.with_suffix(".trace.json"))
        state = read(stem.with_suffix(".json"))
        events = state["events"]
        if (
            name != trace["endpoint"]
            or name != r["endpoint"]
            or mark["id"] != r["id"]
            or mark["stop_ms"] != last_voiced(mark["probabilities"])
        ):
            raise ValueError("Changed operating point or input")
        audio, rate = sf.read(stem.with_suffix(".wav"), dtype="float32")
        if len(audio) * 1000 != rate * 32 * mark["n_frames"]:
            raise ValueError("Mismatched output sample clock")
        endpoints = [e for e in events if e["type"] == "endpoint"]
        barge = sum(e["type"] == "barge_in" for e in events)
        d = outcome(
            audio,
            rate,
            mark["stop_ms"],
            valid=r["valid"],
            barge=barge,
            endpoints=len(endpoints),
        )
        d.update(
            id=r["id"],
            endpoints=len(endpoints),
            barge=barge,
            candidates=sum(e["type"] == "candidate" for e in events),
            empty=sum(s["complete"] and not s["tokens"] for s in trace["streams"]),
        )
        if name.startswith("adaptive"):
            g = trace["adaptive"]
            if len(g["vad_and_encoder_ms"]) != mark["n_frames"]:
                raise ValueError("Lost a VAD callback")
            timings.extend(g["vad_and_encoder_ms"])
            releases = verify_decisions(mark["probabilities"], g["decisions"])
            d.update(
                releases=len(releases),
                cancelled=sum(t["cancelled_ms"] is not None for t in g["decisions"]),
                fallback=sum(round(e["t"] * 1000) not in releases for e in endpoints),
            )
        decisions.append(d)
    stats = totals(decisions)
    stats.update(
        {
            k: sum(row[k] for row in decisions)
            for k in ("endpoints", "barge", "candidates", "empty")
        }
    )
    if timings:
        stats.update(
            callbacks=len(timings),
            callback_ms=np.percentile(timings, [50, 95, 99, 100]).tolist(),
        )
    return {
        "checksums": report["files"],
        "evidence": report["arms"][ARM],
        "stats": stats,
        "events": counts,
        "files": decisions,
    }


def audit():
    if any(signature(Path(k)) != s for k, s in CONFIG["pinned"].items()):
        raise ValueError("Changed code or weights")
    marks = read(CLOCK)
    baseline = [pcm_identity(c) for c in clips(BASE / "pause_wall")]
    reports = {name: recount(name, marks, baseline) for name in CONFIG["turn_mode"]}
    matched = matched_latency(
        {
            arm: {
                r["id"]: r["after_ms"] if r["clean"] and not r["early"] else None
                for r in report["files"]
            }
            for arm, report in reports.items()
        }
    )
    for key, value in reports.items():
        print(key, value["stats"], value["events"])
    print(matched)
    result = {
        "plan": signature(PLAN),
        "clock": signature(CLOCK),
        "code": signature(Path(__file__)),
        "vs_reference": {
            k: discordant(reports[CONFIG["reference"]]["files"], v["files"])
            for k, v in reports.items()
            if k != CONFIG["reference"]
        },
        "matched_ms": matched,
        "modes": reports,
    }
    (BASE / "gap_live.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["clock", "audit"])
    args = parser.parse_args()
    (clock if args.action == "clock" else audit)()
