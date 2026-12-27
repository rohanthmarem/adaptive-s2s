import argparse
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts import policy_spoken_data as source

DESIGN = Path("experiments/encoder_v6/spoken_plan.json")
PLAN = source.read(DESIGN)
PANEL = DESIGN.with_name("spoken_panel.json")
BASE = Path("out/encoder_v6/spoken")
INPUTS = BASE / "inputs"


def freeze(path, item):
    if path.exists():
        if source.read(path) != item:
            raise ValueError(f"Changed record {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(item, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
        + "\n"
    )
    with path.open("x") as f:
        f.write(payload)


def select(rows, inputs, excluded, rules):
    index, speakers, _, anon = inputs
    available = defaultdict(list)
    for i, row in enumerate(rows):
        if str(i) in excluded:
            continue
        q = row["prompt"]
        split, qid = index[q]
        if split != "test":
            continue
        k = source.category(q, row["reference"])
        if k not in rules["quota"]:
            continue
        readers = [speakers.get((split, qid, r), []) for r in source.REGIONS]
        if any(len(a) != 1 or not a[0][1] for a in readers):
            continue
        available[k].append(
            {
                "row": i,
                "group": k,
                "question": source.digest(rules["salt"] + q),
                "speakers": {
                    r: anon[a[0]] for r, a in zip(source.REGIONS, readers, strict=True)
                },
            }
        )

    result = []
    for k, n in rules["quota"].items():
        if len(available[k]) < n:
            raise ValueError(f"Insufficient fresh {k} recordings")
        result.extend(sorted(available[k], key=lambda it: it["question"])[:n])
    return result


def order(questions):
    arms = list(PLAN["arms"])
    if len(questions) % len(arms) or len({q["row"] for q in questions}) != len(
        questions
    ):
        raise ValueError("Expected a balanced question cohort")
    rng = random.Random(PLAN["order"]["seed"])
    rows = []
    for region in source.REGIONS:
        group = questions.copy()
        rng.shuffle(group)
        for i, q in enumerate(group):
            n = i % len(arms)
            if n == 0:
                rng.shuffle(arms)
            rows.append({"key": f"{q['row']}/{region}", "arms": arms[n:] + arms[:n]})
    rng.shuffle(rows)
    return rows


def path_for(key):
    return INPUTS / (key.replace("/", "_") + ".wav")


def inventory(questions, extract):
    import soundfile as sf

    entries = {}
    if extract:
        INPUTS.mkdir(exist_ok=True, parents=True)
    for key, payload in source.recordings(questions):
        if key in entries:
            raise ValueError("Duplicate recording")
        info = sf.info(io.BytesIO(payload))
        if info.channels != 1 or info.frames <= 0 or info.samplerate < 8000:
            raise ValueError("Invalid input recording")
        entries[key] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "frames": info.frames,
            "rate": info.samplerate,
        }
        path = path_for(key)
        if extract and not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(payload)
            tmp.replace(path)
        if not path.is_file() or source.file_hash(path) != entries[key]["sha256"]:
            raise ValueError(f"Unverified recording {key}")
    return entries


def verify_files(paths):
    return {str(path): source.file_hash(path) for path in paths}


def build(extract):
    spec = source.read(source.PROTOCOL)
    if source.REGIONS != tuple(PLAN["regions"]):
        raise ValueError("Changed regions")
    source.acquire(source.DATA, spec["files"])
    previous, rows = source.locked_panel(spec)
    excluded = set(spec["selection"]["exclude"]) | {str(it["row"]) for it in previous}
    questions = select(
        rows, source.source_index(source.DATA), excluded, PLAN["selection"]
    )
    entries = inventory(questions, extract)
    recordings = order(questions)
    if set(entries) != {x["key"] for x in recordings} or len(
        {x["sha256"] for x in entries.values()}
    ) != len(entries):
        raise ValueError("Missing or identical recordings")
    for item in recordings:
        item.update(entries[item["key"]])
    return {
        "questions": questions,
        "recordings": recordings,
        "inputs": verify_files(
            [
                DESIGN,
                Path(PLAN["source"]),
                Path(PLAN["excluded"]),
                Path(__file__).relative_to(source.ROOT),
                Path(source.__file__).relative_to(source.ROOT),
            ]
        ),
    }


def verify():
    panel = source.read(PANEL)
    if panel["inputs"] != verify_files(map(Path, panel["inputs"])):
        raise ValueError("Panel inputs changed")
    if order(panel["questions"]) != [
        {k: r[k] for k in ("key", "arms")} for r in panel["recordings"]
    ]:
        raise ValueError("Changed playback order")
    for rec in panel["recordings"]:
        if source.file_hash(path_for(rec["key"])) != rec["sha256"]:
            raise ValueError("Changed input recording")
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    cohort = build(args.freeze)
    if args.freeze:
        freeze(PANEL, cohort)
    if verify() != cohort:
        raise ValueError("Selection drift")
    q = cohort["questions"]
    audio = cohort["recordings"]
    print(
        Counter(x["group"] for x in q),
        len(audio),
        len({s for x in q for s in x["speakers"].values()}),
        round(sum(r["frames"] / r["rate"] for r in audio), 2),
    )
