from __future__ import annotations

import io
import math
import sqlite3
import subprocess
import time
from collections import Counter, defaultdict, deque
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from statistics import median

from reasoning_coverage_ranges import STORE, metadata, selected_rows
from reasoning_coverage_search import DATABASE, prepare, score, search, tokenizer, verify_index
from reasoning_direct_groups import features, similar
from reasoning_direct_store import (
    REPORTS, ROOT, committed, digest, file_hash, read, require, save, save_bytes, sha, timestamp,
)

DESIGN = REPORTS / "selective_spoken_evidence_design.json"
PLAN = REPORTS / "coverage_protocol.json"
COUNTS = {"hard": 12, "easy": 6}


def protocol():
    config = read(PLAN)
    for path in (DESIGN, PLAN, *(ROOT / key for key in config["sources"])):
        committed(path)
    require(config["study"] == "selective_spoken_evidence_v1" and config["n"] == 18, "Wrong study")
    expected = subprocess.check_output(
        ["git", "show", f"{config['design_commit']}:{DESIGN.relative_to(ROOT)}"],
        cwd=ROOT, stdin=subprocess.DEVNULL, timeout=5,
    )
    require(expected == DESIGN.read_bytes(), "Changed design")
    require(all(version(k) == v for k, v in config["libraries"].items()), "Projection or tokenizer drift")
    return read(DESIGN)


def fingerprint():
    return digest({key: file_hash(ROOT / key) for key in read(PLAN)["sources"]} | {
        "protocol": file_hash(PLAN), "design": file_hash(DESIGN),
    })


def local(stage):
    return STORE / f"{stage}.json"


def public(stage):
    return REPORTS / f"coverage_{stage}.json"


def seal(stage, data, summary, previous=None):
    save(local(stage), data)
    lock = {
        "stage": stage, "implementation": fingerprint(), "artifact_sha256": digest(data),
        "parent": file_hash(public(previous)) if previous else None, "aggregate": summary,
    }
    save(public(stage), lock)
    print("sealed", stage, file_hash(public(stage)), flush=True)


def check(stage, previous=None):
    committed(public(stage))
    record = read(public(stage))
    require(
        record["stage"] == stage and record["implementation"] == fingerprint()
        and record["parent"] == (file_hash(public(previous)) if previous else None)
        and record["artifact_sha256"] == file_hash(local(stage)),
        "Commitment mismatch",
    )
    return record["aggregate"]


def rank(group, identifier):
    require(isinstance(identifier, str) and identifier and "\0" not in identifier, "Missing identifier")
    return sha(f"selective_spoken_evidence_v1\0{group}\0{identifier}".encode())


class Components:
    def __init__(self, n):
        self.roots = list(range(n))

    def find(self, index):
        while self.roots[index] != index:
            self.roots[index] = self.roots[self.roots[index]]
            index = self.roots[index]
        return index

    def link(self, first, second):
        a, b = self.find(first), self.find(second)
        self.roots[max(a, b)] = min(a, b)


def components(rows):
    families = Components(len(rows))
    seen = {}
    bigrams = []
    for i, row in enumerate(rows):
        tokens, _, masked = features(row["raw_question_text"])
        for key in (row["question_id"], tokens):
            families.link(i, seen.setdefault(key, i))
        bigrams.append(masked)
    for i, j in combinations(range(len(rows)), 2):
        if similar(bigrams[i], bigrams[j], 60):
            families.link(i, j)
    return [families.find(i) for i in range(len(rows))]


def candidates(rows, spec):
    readers = sorted({rank("reader", row["question_speaker_id"]) for row in rows})
    require(len(readers) == spec["reported_counts"]["readers"] and len(rows) == spec["reported_counts"]["validation"],
            "Unexpected validation population")
    groups = components(rows)
    assignment = {r: i for i, r in enumerate(readers)}
    partitions = defaultdict(set)
    output = []
    mix = Counter()
    for i, row in enumerate(rows):
        reader = rank("reader", row["question_speaker_id"])
        position = assignment[reader]
        family = groups[i]
        source = row["question_id"].split("-", 1)[0]
        eligible = source + "-" in spec["eligible"] and "-" in row["question_id"]
        mix[source if eligible else "excluded"] += 1
        partitions[family].add(0 if position < 6 else 1 if position < 15 else 2)
        if not eligible:
            partitions[family].add(-1)
        if eligible and position < 6:
            key = rank("clip", f"{row['shard']}/{row['row']}")
            output.append({
                "key": key, "order": rank("question", row["question_id"]), "reader": reader, "source": source,
                "question": row["raw_question_text"], "family": family, "shard": row["shard"], "row": row["row"],
            })
    usable = [r for r in output if partitions[r["family"]] == {0}]
    flow = {
        "rows": len(rows), "readers": len(readers), "reader_partitions_sha256": digest(readers),
        "sources": dict(mix), "coverage_readers": 6, "coverage_eligible": len(output),
        "quarantined": len(output) - len(usable), "masked_review": len(usable),
        "families_before_review": len({r["family"] for r in usable}),
    }
    return sorted(usable, key=lambda r: (r["order"], r["key"])), flow


def packet(rows):
    return [[i, row["question"]] for i, row in enumerate(rows, 1)]


def select(rows, labels, links):
    require(len(labels) == len(rows) and set(labels) <= set("hepx"), "Supply a masked decision per row")
    groups = Components(len(rows))
    names = {}
    for i, row in enumerate(rows):
        groups.link(i, names.setdefault(row["family"], i))
    for indices in links:
        require(len(set(indices)) >= 2 and all(1 <= n <= len(rows) for n in indices), "Invalid review edges")
        for n in indices:
            groups.link(indices[0] - 1, n - 1)
    family_labels = defaultdict(set)
    for i, label in enumerate(labels):
        family_labels[groups.find(i)].add(label)
    buckets = {name: defaultdict(deque) for name in COUNTS}
    used = set()
    for i in sorted(range(len(rows)), key=lambda i: (rows[i]["order"], rows[i]["key"])):
        root = groups.find(i)
        if root in used or family_labels[root] not in ({"h"}, {"e"}):
            continue
        used.add(root)
        name = "hard" if labels[i] == "h" else "easy"
        buckets[name][rows[i]["reader"]].append(rows[i] | {"difficulty": name})
    selected = []
    for name, target in COUNTS.items():
        readers = buckets[name]
        count = 0
        while count < target and any(readers.values()):
            for reader in sorted(readers):
                if readers[reader] and count < target:
                    selected.append(readers[reader].popleft())
                    count += 1
    report = {
        "labels": dict(Counter(labels)), "families": len(family_labels), "eligible_families": len(used),
        "excluded_families": len(family_labels) - len(used),
        "prior_exposure_families": sum("p" in v for v in family_labels.values()),
        "scheduled": dict(Counter(r["difficulty"] for r in selected)), "readers": len({r["reader"] for r in selected}),
        "source_mix": dict(Counter(r["source"] for r in selected)), "shortfall": len(selected) < 18,
    }
    return sorted(selected, key=lambda r: r["key"]), report


def review(plan):
    index = prepare(plan)
    if not local("review").exists():
        rows, flow = candidates(metadata(plan["questions"]), plan["questions"])
        save(local("review"), {
            "implementation": fingerprint(), "flow": flow, "rows": rows, "index": digest(index),
            "shards": file_hash(local("shards")),
        })
        save(local("packet"), packet(rows))
    entry = read(local("review"))
    require(entry["implementation"] == fingerprint() and entry["index"] == digest(index), "Review drift")
    require(read(local("packet")) == packet(entry["rows"]), "Masked packet drift")
    print("packet", file_hash(local("packet")), entry["flow"], flush=True)


def selection(args):
    require(not public("selection").exists(), "Selection retired")
    entry = read(local("review"))
    require(
        entry["implementation"] == fingerprint() and entry["index"] == file_hash(local("index"))
        and entry["shards"] == file_hash(local("shards")) and args.packet == digest(packet(entry["rows"])),
        "Unreviewed packet",
    )
    labels = "".join(args.labels.split()).lower()
    links = [[int(x) for x in group.split(",")] for group in args.same]
    selected, report = select(entry["rows"], labels, links)
    audit = {"packet": args.packet, "labels": labels, "links": links, "review": digest(entry)}
    save(local("decisions"), audit)
    summary = {
        "flow": entry["flow"], "sampling": report, "shards": entry["shards"], "index": read(local("index")),
        "decisions": digest(audit), "packet": args.packet, "keys_sha256": digest(sorted(r["key"] for r in selected)),
        "utc": timestamp(),
    }
    seal("selection", selected, summary)
    print(report, flush=True)


def authorized():
    lock = check("selection")
    require(not lock["sampling"]["shortfall"] and lock["shards"] == file_hash(local("shards"))
            and lock["index"] == read(local("index")), "Shortfall or input drift")
    rows = read(local("selection"))
    require(len(rows) == 18 and Counter(r["difficulty"] for r in rows) == COUNTS, "Wrong partition")
    return rows


def decode(data):
    import numpy as np
    import soundfile as sf
    import soxr

    samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    audio = samples.mean(axis=1)
    if rate != 16000:
        audio = soxr.resample(audio, rate, 16000, quality="HQ")
    require(len(audio) and np.isfinite(audio).all() and audio.any(), "Invalid selected waveform")
    return np.ascontiguousarray(audio, dtype="<f4").tobytes()


def extract(plan):
    require(not public("predictions").exists(), "Predictions retired")
    rows = authorized()
    parent = file_hash(public("selection"))
    items = {}
    for choice in rows:
        key = choice["key"]
        cache = STORE / "audio" / f"{key}.json"
        if cache.exists():
            item = read(cache)
            require(item["parent"] == parent and item["pcm_sha256"] == file_hash(STORE / "pcm" / key),
                    "Unmatched partial audio")
            items[key] = item
    for key, row in selected_rows(plan["questions"], rows, "audio", set(items)):
        raw = row["question_audio"]["bytes"]
        pcm = decode(raw)
        save_bytes(STORE / "pcm" / key, pcm)
        items[key] = {"audio_sha256": sha(raw), "pcm_sha256": sha(pcm), "samples": len(pcm) // 4, "parent": parent}
        save(STORE / "audio" / f"{key}.json", items[key])
    require(len(items) == len({v["pcm_sha256"] for v in items.values()}) == 18, "PCM duplicates, stop")
    save(local("pcm"), items)
    print("distinct PCM", len(items), flush=True)


def recognize(model, pcm):
    import numpy as np

    start = time.perf_counter()
    segments, _ = model.transcribe(
        np.frombuffer(pcm, dtype="<f4").copy(), language="en", beam_size=5, temperature=0.0,
        word_timestamps=True, condition_on_previous_text=False,
    )
    segments = list(segments)
    probabilities = []
    for segment in segments:
        for word in segment.words or ():
            if word.word.strip():
                prob = word.probability
                probabilities.append([word.word.strip(), float(prob) if prob is not None and math.isfinite(prob) else None])
    text = " ".join(w for w, _ in probabilities) or " ".join(s.text.strip() for s in segments).strip()
    return {"text": text, "words": probabilities, "ms": 1000 * (time.perf_counter() - start)}


def predict():
    from faster_whisper import WhisperModel

    selection_lock = check("selection")
    items = read(local("pcm"))
    require(len(items) == 18 and len({item["pcm_sha256"] for item in items.values()}) == 18, "Bad PCM lock")
    require(not selection_lock["sampling"]["shortfall"] and digest(sorted(items)) == selection_lock["keys_sha256"],
            "Unexpected recognition selection")
    require(selection_lock["index"] == verify_index(), "Index changed")
    prior = read(PLAN)["asr"]
    weights = Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots" / prior["revision"]
    require(all(file_hash(weights / k) == v for k, v in prior["sha256"].items()), "ASR cache mismatch")
    require(all(version(k) == v for k, v in prior["packages"].items()), "Unexpected ASR package version")
    started = time.perf_counter()
    model = WhisperModel(str(weights), device="cpu", compute_type="int8", cpu_threads=1,
                         num_workers=1, local_files_only=True)
    opened = time.perf_counter() - started
    started = time.perf_counter()
    db = sqlite3.connect(f"file:{DATABASE}?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA mmap_size=0")
    db.execute("PRAGMA cache_size=-32768")
    vocab = tokenizer()
    setup = time.perf_counter() - started
    result = {}
    for key, meta in sorted(items.items()):
        pcm = (STORE / "pcm" / key).read_bytes()
        require(sha(pcm) == meta["pcm_sha256"], "PCM drift")
        cache = STORE / "asr" / f"{key}.json"
        if not cache.exists():
            try:
                record = recognize(model, pcm)
            except (RuntimeError, ValueError) as exc:
                record = {"text": "", "words": [], "error": type(exc).__name__, "ms": None}
            save(cache, {"parent": digest(meta), "result": record})
        stored = read(cache)
        require(stored["parent"] == digest(meta), "Recognition identity drift")
        asr = stored["result"]
        query = search(db, vocab, selection_lock["index"]["windows"], asr["text"], asr["words"])
        result[key] = {"asr": asr, "search": query}
    db.close()
    seal("predictions", result, {
        "n": len(result), "pcm_sha256": digest(items), "audio_s": sum(x["samples"] for x in items.values()) / 16000,
        "open_asr_s": opened, "open_lookup_s": setup, "unique_pcm": 18, "utc": timestamp(),
        "budget_bytes": sum(x["bytes"] for x in journal("budget")),
    }, "selection")


def journal(name):
    import json

    return [json.loads(line) for line in (STORE / f"{name}.jsonl").read_text().splitlines()]


def answers(record):
    data = record["answer_spans"]
    if data is None:
        return []
    if isinstance(data, list):
        data = [row["answer"] for row in data]
    else:
        data = data["answer"]
    if isinstance(data, str):
        data = [data]
    require(isinstance(data, list) and all(isinstance(v, str) for v in data), "Answer schema drift")
    return list(dict.fromkeys(data))


def timing(values):
    values = sorted(x for x in values if x is not None)
    return {"n": len(values), "median": median(values), "p95": values[math.ceil(0.95 * len(values)) - 1],
            "sum": sum(values)} if values else {"n": 0}


def aggregate(rows):
    result = {}
    for name, n in COUNTS.items():
        items = [r for r in rows if r["difficulty"] == name]
        require(len(items) == n, "Changed denominator")
        flags = {k: sum(row["flags"][k] for row in items) for k in items[0]["flags"]}
        result[name] = {"n": n, **flags}
        for attr in ("source", "reader"):
            result[name][attr] = {
                key: {"n": sum(r[attr] == key for r in items),
                      "match": sum(r[attr] == key and r["flags"]["match"] for r in items)}
                for key in sorted({r[attr] for r in items})
            }
    result["status"] = "coverage_pass_only" if result["hard"]["match"] >= 4 else "stop"
    return result


def evaluate(plan):
    seal_info = check("predictions", "selection")
    require(not public("score").exists(), "Coverage retired")
    rows = authorized()
    predictions = read(local("predictions"))
    require(seal_info["n"] == len(rows) and set(predictions) == {r["key"] for r in rows}, "Selection drift")
    require(file_hash(local("pcm")) == seal_info["pcm_sha256"], "Audio drift")
    verify_index()
    vocab = tokenizer()
    ids = {r["key"]: r for r in rows}
    readers = sorted({r["reader"] for r in rows})
    scored = []
    for key, source in selected_rows(plan["questions"], rows, "answers"):
        row = ids[key]
        outcome = predictions[key]
        references = answers(source)
        flags = score(vocab, outcome["asr"], outcome["search"], references)
        scored.append({
            "key": key, "difficulty": row["difficulty"], "source": row["source"], "reference_hash": digest(references),
            "reader": f"r{readers.index(row['reader']) + 1}", "flags": flags,
        })
    require(len(scored) == 18 and {s["key"] for s in scored} == set(ids), "Mismatched references")
    result = aggregate(scored)
    requests = journal("ranges")
    result.update({
        "recognized_ms": timing(r["asr"]["ms"] for r in predictions.values()),
        "lookup_ms": timing(r["search"]["wall_ms"] for r in predictions.values()),
        "lookup_cpu_ms": timing(r["search"]["cpu_ms"] for r in predictions.values()),
        "range_receipts_sha256": digest(requests), "http206": len(requests),
        "reserved_bytes": sum(row["bytes"] for row in journal("budget")),
        "transferred_bytes": sum(row["bytes"] for row in requests), "utc": timestamp(),
    })
    seal("score", scored, result, "predictions")
    print(result, flush=True)
