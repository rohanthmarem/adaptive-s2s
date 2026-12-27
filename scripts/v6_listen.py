import argparse
import base64
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from scripts import v6_spoken_ledger as ledger
from scripts import v6_spoken_panel as panel
from scripts import v6_spoken_score as scoring
from scripts.policy_spoken_data import file_hash, metadata, read

REGIONS = tuple(panel.PLAN["regions"])
ARMS = (scoring.MAIN["candidate"], scoring.MAIN["baseline"])
RATE = 24000
QUESTIONS = sum(panel.PLAN["selection"]["quota"].values())
TEMPLATE = Path(__file__).with_suffix(".html")
DEST = panel.BASE / "listen"
LABELS = {"literal_stream": "Stream · separate", "batch": "Batch · guarded"}


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def sample(jobs, seed):
    pool = defaultdict(dict)
    for job in jobs:
        if job["arm"] not in ARMS:
            continue
        pair = pool[job["key"]]
        if job["arm"] in pair:
            raise ValueError("Repeated arm")
        pair[job["arm"]] = job
    qids = sorted({key.split("/")[0] for key in pool})
    if len(qids) != QUESTIONS or len(pool) != QUESTIONS * len(REGIONS):
        raise ValueError("Expected the complete recorded panel")
    for qid in qids:
        if any(set(pool[f"{qid}/{region}"]) != set(ARMS) for region in REGIONS):
            raise ValueError("Missing response")
    cycle, offset = divmod(seed, len(REGIONS))
    random.Random(f"sdqa-readers-{cycle}").shuffle(qids)
    keys = [f"{q}/{REGIONS[(i + offset) % len(REGIONS)]}" for i, q in enumerate(qids)]
    rng = random.Random(f"sdqa-presentation-{seed}")
    rng.shuffle(keys)
    sides = [(i + seed) % 2 for i in range(len(keys))]
    rng.shuffle(sides)
    return [
        (pool[key][ARMS[side]], pool[key][ARMS[1 - side]])
        for key, side in zip(keys, sides, strict=True)
    ]


def mix(question, response):
    caller = soxr.resample(question, 16000, RATE)
    active = np.flatnonzero(np.abs(response) > 0.001)
    end = len(response) if not len(active) else min(len(response), active[-1] + 1 + RATE // 4)
    merged = np.zeros(max(len(caller), end), np.float32)
    merged[: len(caller)] = caller
    merged[:end] += response[:end]
    peak = np.abs(merged).max()
    if peak > 1:
        merged *= 0.99 / peak
    out = io.BytesIO()
    sf.write(out, merged, RATE, subtype="PCM_16", format="WAV")
    return base64.b64encode(out.getvalue()).decode("ascii")


def mono(path, expected):
    pcm, rate = sf.read(path, dtype="float32")
    if pcm.ndim != 1 or rate != expected or not len(pcm) or not np.isfinite(pcm).all():
        raise ValueError("Not a finite mono recording with expected sample rate")
    return pcm


def clip(job, scores):
    key = job["key"]
    files = ledger.Files(ledger.OUTPUT, job)
    result = read(files.record)["result"]
    trace = read(files.log)
    score = scores[key, job["arm"]]
    heard = " ".join(t["text"] for t in trace["history"] if t["role"] == "user")
    return {
        "name": LABELS[job["arm"]],
        "input": heard,
        "played": " ".join(result["played"]),
        "reheard": read(scoring.HEARD / f"{job['ordinal']:04d}.json")["text"],
        "wait": score["pcm_delay_last_vad_s"],
        "valid": score["valid"],
        "hit": score["played_first_hit"],
        "barge": score["barge"],
        "pcm": mix(mono(panel.path_for(key), 16000), mono(files.pcm, RATE)),
    }


def items(jobs, seed, scores, sources):
    for a, b in sample(jobs, seed):
        name = a["key"]
        row, locale = name.split("/")
        entry = sources[int(row)]
        yield {
            "id": name,
            "locale": locale,
            "question": entry["prompt"],
            "reference": entry["reference"],
            "choices": [clip(a, scores), clip(b, scores)],
        }


def verify():
    cohort = panel.verify()
    jobs = ledger.jobs(cohort["recordings"])
    if ledger.seal(ledger.OUTPUT, jobs, file_hash(ledger.LOCK)) != read(ledger.SEALED):
        raise ValueError("Trial archive has changed")
    if scoring.audio_seal(jobs) != read(scoring.HEARD_LOCK) or panel.build(False) != cohort:
        raise ValueError("Reading or reference changed")
    rows = scoring.join(cohort, jobs)
    if scoring.report(rows) != read(scoring.REPORT):
        raise ValueError("Outcome mismatch")
    return jobs, {(r["key"], r["arm"]): r for r in rows}


def identity(jobs, seed):
    ids = [[a["ordinal"], b["ordinal"]] for a, b in sample(jobs, seed)]
    hashes = [
        file_hash(path) for path in (ledger.SEALED, scoring.HEARD_LOCK, scoring.REPORT, TEMPLATE)
    ]
    return hashlib.sha256(encode([hashes, seed, ids]).encode()).hexdigest()


def build(seed, jobs, scores, sources):
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / f"set-{seed}.html"
    page = TEMPLATE.read_text(encoding="utf-8")
    start, end = page.split("__STUDY__")
    temporary = path.with_suffix(".part")
    with temporary.open("w", encoding="utf-8") as out:
        out.write(start + encode({"study": identity(jobs, seed), "seed": seed})[:-1] + ',"pairs":[')
        for i, pair in enumerate(items(jobs, seed, scores, sources)):
            out.write(("," if i else "") + encode(pair))
        out.write("]}" + end)
    temporary.replace(path)
    return path


def tally(data, jobs):
    if not isinstance(data, dict) or set(data) != {"seed", "study", "ratings"}:
        raise ValueError("Expected one listening form")
    seed = data["seed"]
    if type(seed) is not int or data["study"] != identity(jobs, seed):
        raise ValueError("Ratings belong to another form")
    if not isinstance(data["ratings"], list) or len(data["ratings"]) > QUESTIONS:
        raise ValueError("Malformed ratings")
    remaining = {a["key"]: {"A": a["arm"], "B": b["arm"]} for a, b in sample(jobs, seed)}
    counts = dict.fromkeys((*ARMS, "tie", "neither", "skip"), 0)
    for row in data["ratings"]:
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "value"}
            or not isinstance(row["id"], str)
            or row["id"] not in remaining
            or row["value"] not in ("A", "B", "tie", "neither", "skip")
        ):
            raise ValueError("Unknown or repeated listening entry")
        sides = remaining.pop(row["id"])
        counts[sides.get(row["value"], row["value"])] += 1
    return counts | {"unseen": len(remaining)}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("seeds", nargs="*", type=int)
    cli.add_argument("--ratings", type=Path)
    opts = cli.parse_args()
    if opts.ratings:
        if opts.seeds:
            cli.error("The ratings file already specifies the listening set")
        jobs = ledger.jobs(read(panel.PANEL)["recordings"])
        print(json.dumps(tally(read(opts.ratings), jobs)))
        return
    trials, metrics = verify()
    source = metadata()
    for seed in opts.seeds or range(len(REGIONS)):
        if not 0 <= seed <= 2**32 - 1:
            cli.error("Set numbers must be unsigned 32-bit integers")
        print(build(seed, trials, metrics, source), flush=True)


if __name__ == "__main__":
    main()
