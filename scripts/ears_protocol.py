import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from scripts.v6_cache import digest

BASE = Path("experiments/ears")
PLAN_FILE = BASE / "plan.json"
PLAN = json.loads(PLAN_FILE.read_bytes())
WORK = Path("out/encoder_v6/ears")
FOLDERS = {"voice": WORK / "predictions", "focus": Path("out/ears_focus")}
SEAL = BASE / "prediction_lock.json"


@dataclass(frozen=True)
class Trial:
    name: str
    row: int
    task: str
    question: str
    options: tuple[str, ...]
    clips: tuple[str, ...]

    @property
    def key(self):
        return self.name, self.row


def path(name):
    file = WORK / f"{name}.parquet"
    if digest(file) != PLAN["source"][name]:
        raise ValueError(f"Archive changed: {name}")
    return file


def questions(name):
    import pyarrow.parquet as pq

    source = pq.ParquetFile(path(name), memory_map=False, pre_buffer=False)
    keys = ["audio_1"] + (["audio_2"] if name == "compare_delivery" else [])
    fields = ["task_type", "question", "options", "context", *keys]
    count = Counter()
    for batch in source.iter_batches(batch_size=4, columns=fields, use_threads=False):
        for record in batch.to_pylist():
            task = record["task_type"]
            order = [part["audio"] for part in record["context"] if part["audio"]]
            if not order or order != [key for key in keys if record[key] is not None]:
                raise ValueError("Ambiguous playback order")
            audio = tuple(record[key]["bytes"] for key in order)
            if not all(audio) or len(set(record["options"])) != len(record["options"]):
                raise ValueError("Bad audio or options")
            trial = Trial(
                name,
                count.total(),
                task,
                record["question"],
                tuple(record["options"]),
                tuple(hashlib.sha256(blob).hexdigest() for blob in audio),
            )
            yield trial, audio
            count[task] += 1
    if count != PLAN["counts"][name]:
        raise ValueError(f"Unexpected tasks for {name}")


def subset(rows, tag):
    return [row for row in rows if row.task in PLAN["parts"][tag]]


def inventory():
    rows = [q for name in PLAN["source"] for q, _ in questions(name)]
    keys = [q.key for tag in FOLDERS for q in subset(rows, tag)]
    if len(keys) != 1200 or len(set(keys)) != 1200:
        raise ValueError("Overlapping or incomplete scopes")
    return rows


def clusters(rows):
    parent = list(range(len(rows)))
    seen = {}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, row in enumerate(rows):
        if not row.clips or not all(row.clips):
            raise ValueError("No clip identity")
        for clip in row.clips:
            parent[root(i)] = root(seen.setdefault(clip, i))
    groups = {}
    return [groups.setdefault(root(i), len(groups)) for i in range(len(rows))]


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    return obj


def parse(stream, rows):
    expected = {q.key: len(q.options) for q in rows}
    answers = {}
    for line in stream:
        record = json.loads(line, object_pairs_hook=unique)
        if not isinstance(record, dict) or record.keys() != {"set", "row", "choice"}:
            raise ValueError("Expected set, row and choice only")
        key = record["set"], record["row"]
        value = record["choice"]
        if (
            not isinstance(key[0], str)
            or type(key[1]) is not int
            or key not in expected
            or key in answers
            or type(value) is not int
            or not 0 <= value < expected[key]
        ):
            raise ValueError(f"Invalid prediction for {key}")
        answers[key] = value
    if answers.keys() != expected.keys() or len(answers) != len(rows):
        raise ValueError("Incomplete predictions")
    return [answers[q.key] for q in rows]


def part(directory, rows, variants):
    if not set(PLAN["paired"]).issubset(variants) or len(variants) != len(
        set(variants)
    ):
        raise ValueError("Missing or duplicate arm")
    hashes, values = {}, {}
    for tag in sorted(variants):
        if not re.fullmatch("[A-Za-z0-9_-]+", tag):
            raise ValueError("Unexpected arm")
        file = directory / f"{tag}.jsonl"
        with file.open(encoding="utf-8") as stream:
            values[tag] = parse(stream, rows)
        hashes[tag] = digest(file)
    return {"rows": len(rows), "sha256": hashes}, values


def verify(rows, roles):
    receipt = {
        "protocol": digest(PLAN_FILE),
        "reader": digest(Path(__file__)),
        "scorer": digest(Path(__file__).with_name("ears_results.py")),
        "clusters": len(set(clusters(rows))),
        "parts": {},
    }
    values = {}
    for label, directory in FOLDERS.items():
        seal, values[label] = part(directory, subset(rows, label), roles[label])
        receipt["parts"][label] = seal
    return receipt, values


def write(path, value):
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != data:
            raise ValueError(f"Existing record differs: {path}")
    else:
        with path.open("x") as handle:
            handle.write(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["inventory", "lock"])
    for tag in FOLDERS:
        parser.add_argument("--" + tag, nargs="+", default=PLAN["paired"])
    args = parser.parse_args()
    rows = inventory()
    print(
        len(rows), len(set(clusters(rows))), {t: len(subset(rows, t)) for t in FOLDERS}
    )
    if args.action == "lock":
        receipt, _ = verify(rows, vars(args))
        write(SEAL, receipt)
        print(SEAL, digest(SEAL))


if __name__ == "__main__":
    main()
