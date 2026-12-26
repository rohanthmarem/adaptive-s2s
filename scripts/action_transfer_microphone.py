import hashlib
import json
import re
import subprocess
import time
from collections import Counter, defaultdict
from zipfile import ZipFile

from action_transfer import (
    CACHE,
    DATA,
    PILOT,
    analyze,
    checked,
    collect,
    contrast_pairs,
)
from action_transfer_icsi import (
    SPEC,
    Reference,
    choose,
    covered_ms,
    read_meeting,
)
from action_transfer_stream import (
    CUE_FRAMES,
    FRAME_MS,
    RATE,
    SILENCE_MS,
    TICK,
    events,
    fixed_rms,
)


def inspect_header(header):
    fields = dict(
        re.findall(r"^(\w+) -[si]\d* (.+)$", header.split(b"end_head")[0].decode("ascii"), re.MULTILINE)
    )
    if (
        fields["sample_coding"],
        fields["sample_rate"],
        fields["channel_count"],
        fields["sample_n_bytes"],
    ) != ("pcm,embedded-shorten-v2.00", str(RATE), "1", "2"):
        raise ValueError("Unexpected microphone format")
    return int(fields["sample_count"])


def channel_files():
    path = checked(CACHE / "headsets/manifest.json", SPEC["source"]["available_headset_manifest_sha256"])
    entries = json.loads(path.read_text())["files"]
    for rel in entries:
        m, filename = rel.split("/")
        if m not in PILOT or not re.fullmatch(r"chan[0-9A-F]\.sph", filename):
            raise ValueError("Unregistered pilot channel")
    return entries


def decode(path, size, check):
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-threads",
        "1",
        "-f",
        "s16le",
        "-",
    ]
    trace = bytearray()
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as process:
        try:
            received = 0
            while data := process.stdout.read(2 * TICK * 512):
                received += len(data)
                check(process.pid)
                for i in range(0, len(data) - 2 * TICK + 1, 2 * TICK):
                    trace.append(int(200 * fixed_rms(data[i : i + 2 * TICK])))
            if process.wait(timeout=5) or received != size * 2 or len(trace) != size // TICK:
                raise ValueError("Incomplete SPHERE stream")
        finally:
            if process.poll() is None:
                process.kill()
    return bytes(trace)


def capture_all(check):
    frozen = {}
    sha = hashlib.sha256()
    for rel, record in sorted(channel_files().items()):
        check()
        path = checked(CACHE / "channels" / rel, record["sha256"])
        with path.open("rb") as stream:
            size = inspect_header(stream.read(1024))
        levels = decode(path, size, check)
        sha.update(record["sha256"].encode())
        sha.update(levels)
        frozen[rel] = size, levels
    return frozen, sha.hexdigest()


def leakage(ref, actor, decisions, counts):
    for event in decisions:
        stop = event.cut - SILENCE_MS
        start = stop - CUE_FRAMES * FRAME_MS
        spans = ref.between(start, stop)
        if any(x.uncertain for x in spans):
            counts["uncertain"] += 1
            continue
        own = covered_ms(((x.start, x.end) for x in spans if x.actor == actor), start, stop)
        other = covered_ms(((x.start, x.end) for x in spans if x.actor != actor), start, stop)
        if not own and other >= 160:
            counts["other_only_ge160"] += 1
        counts["both" if own and other else "own_only" if own else "other_only" if other else "neither"] += 1


def task_report(rows, clean, stable, projected):
    result = {}
    for task in ["target", "manual_contrast"]:
        summary = analyze(rows, task)
        pairs = contrast_pairs(rows, task)
        tight = [
            (p, n) for p, n in pairs if max(abs(p.duration - n.duration), abs(p.gap - n.gap)) <= FRAME_MS
        ]
        summary["within_frame"] = {
            "pairs": len(tight),
            "people": len({p.cue.actor for p, _ in tight}),
            "recordings": len({p.meeting for p, _ in tight}),
            "no_other_in_cue": sum(p in clean and n in clean for p, n in tight),
            "stable_one_frame_jitter": sum(p in stable and n in stable for p, n in tight),
        }
        if not projected:
            summary["within_frame"]["also_burst"] = sum(
                abs(p.event.burst - n.event.burst) <= FRAME_MS for p, n in tight
            )
        result[task] = summary
    return result


def score(frozen, check):
    source = SPEC["source"]
    nxt = checked(DATA / "ICSI_plus_NXT.zip", source["nxt"]["sha256"])
    mrt = checked(CACHE / "original.zip", source["mrt"]["sha256"])
    tally = defaultdict(Counter)
    rows = {"projected": [], "observed": []}
    clean, stable = set(), set()
    with ZipFile(nxt) as z, ZipFile(mrt) as original:
        for m in sorted(PILOT):
            check()
            ref = read_meeting(z, original, m, Counter())
            for key in [k for k in frozen if k.startswith(m + "/")]:
                size, levels = frozen[key]
                (actor,) = [p for p, c in ref.channel.items() if key == f"{m}/{c}"]
                channel = Reference([x for x in ref.spans if not x.actor or x.actor == actor], {})
                decisions = list(events(levels, None))
                leakage(ref, actor, decisions, tally["leakage"])
                duration = size * 1000 // RATE
                for mode, ev in [("projected", None), ("observed", decisions)]:
                    items = collect(m, channel, duration, tally[mode], ev, True)
                    rows[mode].extend(items)
                    for r in items:
                        cut = r.cue.end + r.gap
                        end = cut - SILENCE_MS
                        window = ref.between(end - CUE_FRAMES * FRAME_MS, end)
                        if all(x is r.cue for x in window):
                            clean.add(r)
                        if all(
                            choose(channel, r.cue, cut + offset, duration, True).target == r.result.target
                            for offset in (-FRAME_MS, FRAME_MS)
                        ):
                            stable.add(r)
                check()
            del ref
    return {
        "coverage": dict(tally),
        "views": {k: task_report(v, clean, stable, k == "projected") for k, v in rows.items()},
    }


def run(check=lambda pid=None: None):
    start = time.monotonic()
    frozen, signature = capture_all(check)
    elapsed = time.monotonic() - start
    check()
    result = score(frozen, check)
    return result | {
        "channels": len(frozen),
        "seconds": sum(n for n, _ in frozen.values()) / RATE,
        "sha256": signature,
        "replay_seconds": round(elapsed, 4),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
