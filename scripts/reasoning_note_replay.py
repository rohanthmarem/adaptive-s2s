import argparse
import json
import subprocess
import time
from statistics import median

from reasoning_note_archive import (
    OUT,
    RECORD,
    ROOT,
    SPLITS,
    encode,
    require,
    sha,
    write,
)
from reasoning_note_data import BLIND, DEMO_ID, checksum, input_path, open_input
from reasoning_note_retrieve import BASIC, MIXES, Corpus
from reasoning_note_units import header

BUDGETS = (512, 1536)
VIEWS = ("attributed", "anonymous", "half")
COSTS = OUT / "costs"
FREEZE = RECORD / "note_freeze.json"
LOCK = RECORD / "note_predictions.json"
PROTOCOL = RECORD / "note_protocol.json"
LEXICAL = ("keyword", "bm25", "passage")


def methods():
    return (*BASIC, *MIXES)


def committed(path):
    cmd = ["git", "show", f"HEAD:{path.relative_to(ROOT)}"]
    data = subprocess.check_output(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, timeout=4)
    require(data == path.read_bytes(), f"Uncommitted {path.name}")
    return json.loads(data)


def codes(files):
    return {n: sha(ROOT / "scripts" / f"reasoning_note_{n}.py") for n in files}


def cell_key():
    return checksum(codes(("replay", "retrieve", "units", "data")))


def freeze_check():
    freeze = committed(FREEZE)
    require(
        freeze["protocol"] == sha(PROTOCOL)
        and freeze["scripts"] == codes(freeze["scripts"]),
        "Study configuration changed",
    )
    require(
        freeze["inputs"] == artifacts("test") and freeze["methods"] == list(methods()),
        "Prediction inputs changed",
    )
    require(
        freeze["comparison"] in LEXICAL and freeze["candidate"] in MIXES,
        "Unexpected selection",
    )
    return freeze


def artifacts(split):
    data = {
        "costs": sha(COSTS / (split + ".json")),
        "vocabulary": sha(COSTS / "vocabulary.json"),
    }
    if split != "demo":
        data["input_manifest"] = sha(OUT / (split + "_inputs.json"))
    return data


def paths(split):
    manifest = json.loads((COSTS / (split + ".json")).read_bytes())
    inputs = (
        json.loads((OUT / (split + "_inputs.json")).read_bytes())
        if split != "demo"
        else None
    )
    identity = sha(COSTS / "vocabulary.json")
    require(len(manifest) == SPLITS.get(split, 1), "Incomplete cost manifest")
    for key, expected in sorted(manifest.items()):
        source = BLIND / split / (key + ".json")
        file = COSTS / split / (key + ".json")
        require(sha(file) == expected, "Changed cost table")
        record = json.loads(file.read_bytes())
        require(
            record["meter"] == identity and record["input"] == sha(source),
            "Stale input or tokenizer",
        )
        if inputs is not None:
            require(record["input"] == inputs[key], "Question or transcript changed")
        yield source, record["costs"]


def costs_for(path):
    record = json.loads((COSTS / path.parent.name / path.name).read_bytes())
    require(
        record["input"] == sha(path)
        and record["meter"] == sha(COSTS / "vocabulary.json"),
        "Changed input",
    )
    return record["costs"]


def select(query, counts, base, method, budget):
    ids = query.pack(method, counts, budget - base)
    require(
        ids == tuple(sorted(set(ids))) and all(0 <= i < len(counts) for i in ids),
        "Invalid sequence",
    )
    require(not ids or base + sum(counts[i] for i in ids) <= budget, "Over budget")
    return ids


def view_rows(view, units, costs):
    stop = len(units) // 2 if view == "half" else len(units)
    counts = costs["anonymous" if view == "anonymous" else "attributed"][:stop]
    require(
        len(counts) == stop and all(type(x) is int and x > 0 for x in counts),
        "Bad unit costs",
    )
    return units[:stop], counts


def evaluate(units, questions, costs, view, arms):
    visible, counts = view_rows(view, units, costs)
    start = time.process_time_ns()
    corpus = Corpus(visible, anonymous=view == "anonymous")
    built = time.process_time_ns() - start
    start = time.process_time_ns()
    if "passage" in arms:
        _ = corpus.passages
    passage_index = time.process_time_ns() - start
    results = []
    for question, base in zip(questions, costs["header"], strict=True):
        query = corpus.query(question)
        rows = {
            key: [select(query, counts, base, key, budget) for budget in BUDGETS]
            for key in arms
        }
        results.append({"confidence": query.context[2], "rows": rows})
    return results, {"index_cpu_ns": built, "passage_index_cpu_ns": passage_index}


def timed(units, questions, costs, arms):
    corpus = Corpus(units)
    if "passage" in arms:
        _ = corpus.passages
    lines = tuple(unit.render(i) for i, unit in enumerate(units))
    timing = {}
    for method in arms:
        samples = []
        for q, base in zip(questions, costs["header"], strict=True):
            for budget in BUDGETS:
                started = time.perf_counter_ns()
                cpu = time.process_time_ns()
                query = corpus.query(q)
                ids = select(query, costs["attributed"], base, method, budget)
                if method in MIXES:
                    _ = query.context
                elapsed = time.process_time_ns() - cpu
                content = header(q, timed=units[0].start_ms is not None) + "".join(
                    lines[i] for i in ids
                )
                total = time.process_time_ns() - cpu
                duration = time.perf_counter_ns() - started
                require("<|" not in content, "Unsafe rendered literal")
                samples.append([elapsed, total, duration])
        timing[method] = samples
    return timing


def location(split):
    return OUT / "predictions" / cell_key() / split


def predict(source, costs, arms, views, profile):
    begin = time.process_time_ns()
    units, questions = open_input(source)
    read = time.process_time_ns() - begin
    result = {"sha256": sha(source), "views": {}}
    trace = {"read_cpu_ns": read, "build": {}}
    for key in views:
        result["views"][key], trace["build"][key] = evaluate(
            units, questions, costs, key, arms
        )
    if profile:
        trace["samples"] = timed(units, questions, costs, arms)
    return result, trace


def run(split, *, pilot=False):
    require(not pilot or split == "train", "Pilot is train only")
    if split == "test":
        freeze_check()
    folder = location(split)
    if pilot:
        folder = folder / "pilot"
        demo = input_path(split, DEMO_ID)
        selected = [(demo, costs_for(demo))]
    else:
        selected = paths(split)
    signatures = {}
    timing = {}
    for source, costs in selected:
        key = source.stem
        target = folder / (key + ".json")
        trace = folder / (key + ".time")
        if not target.exists() or not trace.exists():
            result, measurements = predict(
                source,
                costs,
                methods(),
                VIEWS if split != "demo" else ("attributed",),
                split in ("test", "demo") or pilot,
            )
            write(target, encode(result))
            write(trace, encode(measurements))
        signatures[key] = sha(target)
        timing[key] = sha(trace)
        if pilot:
            data = json.loads(trace.read_bytes())
            print(
                len(costs["attributed"]),
                len(costs["query"]),
                data["build"]["attributed"],
                {k: median(i[1] for i in v) for k, v in data["samples"].items()},
            )
    require(
        len(signatures) == (1 if pilot else SPLITS.get(split, 1)),
        "Incomplete predictions",
    )
    record = {
        "split": split,
        "arms": list(methods()),
        "algorithm": cell_key(),
        "inputs": artifacts(split),
        "outputs": checksum(signatures),
        "timings": checksum(timing),
        "meetings": len(signatures),
    }
    write(folder / "lock.json", encode(record))
    if split == "test":
        write(LOCK, encode({"freeze": sha(FREEZE), "test": record}))
    print(split, len(signatures), checksum(record), flush=True)


def verify(split):
    folder = location(split)
    record = json.loads((folder / "lock.json").read_bytes())
    if split == "test":
        freeze_check()
        require(
            committed(LOCK) == {"freeze": sha(FREEZE), "test": record},
            "Unsealed predictions",
        )
    require(
        record["algorithm"] == cell_key() and record["inputs"] == artifacts(split),
        "Replay changed",
    )
    files = [source.stem for source, _ in paths(split)]
    require(
        record["outputs"]
        == checksum({key: sha(folder / (key + ".json")) for key in files}),
        "Different predictions",
    )
    require(
        record["timings"]
        == checksum({key: sha(folder / (key + ".time")) for key in files}),
        "Different timings",
    )
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=(*SPLITS, "demo"))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.split, pilot=args.pilot)


if __name__ == "__main__":
    main()
