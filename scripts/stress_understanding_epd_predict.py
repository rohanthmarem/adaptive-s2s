from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from time import perf_counter_ns

from scripts.stress_understanding import WordNet, clears_gap, top_occurrences
from scripts.stress_understanding_continuation import Candidates, both_orders
from scripts.stress_understanding_epd import EPD, FILES, PINS, clips, write_or_verify
from scripts.stress_understanding_eval import Input, align
from scripts.stress_understanding_source import ROOT, checked, encode, resource, sha

EXPERIMENTS = ROOT / "experiments/reasoning"
INTEGRITY = "59859a7a01cdd9cb28802e65f8e3f58e6cc0809e040cc47acce32a5a4d48823a"
SOURCE = json.loads(checked(EXPERIMENTS / "stress_epd_integrity.json", INTEGRITY))
PRIVATE = EPD / "private"
ARMS = ("reference", "raw", "incremental")
VIEWS = (*ARMS, "raw_projected", "incremental_projected")


def parse_rows(data):
    output = {}
    for line in data.splitlines():
        row = json.loads(line)
        k = row["id"]
        if not isinstance(k, str) or k in output:
            raise ValueError("Missing or duplicate sample key")
        output[k] = row
    return output


def prompts():
    raw = [parse_rows(checked(EPD / n, SOURCE["fingerprints"][n])) for n in FILES[:3]]
    audio, text, choices = raw
    if not audio.keys() == text.keys() == choices.keys():
        raise ValueError("Missing blinded row")
    queries = {}
    for k in sorted(text):
        if set(text[k]) != {"id", "text"} or set(choices[k]) != {"id", "options"}:
            raise ValueError("Unexpected prompt field")
        words = tuple(text[k]["text"].split())
        options = tuple(choices[k]["options"])
        if len(set(options)) != 2 or len(options) != 2 or not words:
            raise ValueError("Ambiguous query")
        queries[k] = words, options
    return queries


def pair_map(queries):
    pins = json.loads(checked(PINS, SOURCE["release"]))
    pairs = defaultdict(list)
    for actor, index, _, clean, _, _ in clips(PRIVATE, pins):
        k = sha(clean)[:24]
        if k in queries:
            pairs[(actor, index)].append(k)
    other = {}
    for a, b in pairs.values():
        if queries[a] != queries[b] or a == b or a in other or b in other:
            raise ValueError("Changed prompt, option order or pair identity")
        other[a], other[b] = b, a
    if other.keys() != queries.keys():
        raise ValueError("Missing paired alternative")
    return {k: other[k] for k in sorted(other)}


def read_input(row):
    if row["timing"] not in {"tick_ctc", "asr_fallback", "raw", "missing"}:
        raise ValueError("Unknown timing mode")
    words = row["words"]
    if not isinstance(words, list):
        raise TypeError("Expected word occurrences")
    fields = []
    for entry in words:
        val = entry["focus_id"]
        if val is not None and (type(val) is not int or not 0 <= val <= 255):
            raise ValueError("Invalid focus code")
        fields.append({"text": entry["text"], "focus_id": val or None})
    item = Input.measured({"words": fields})
    ranked = sorted((x for x in item.codes if x is not None), reverse=True)
    peak = row["peak"]
    gap = row["gap"]
    if peak is not None:
        if (
            type(peak) is not int
            or not 0 <= peak < len(item.words)
            or not ranked
            or item.codes[peak] != ranked[0]
        ):
            raise ValueError("Peak disagrees with measured codes")
    elif len(item.focus) == 1:
        raise ValueError("Missing unique peak")
    if len(ranked) >= 2 and gap != ranked[0] - ranked[1]:
        raise ValueError("Gap disagrees with measured codes")
    if len(ranked) < 2 and gap not in (None, 0):
        raise ValueError("One occurrence cannot establish a gap")
    if row["gate"] not in (False, True) or bool(row["gate"]) != clears_gap(item.codes, 206):
        raise ValueError("Gate disagrees with frozen threshold")
    return item


def reindex(item, words):
    mapping, errors, n = align(item.words, words)
    codes = [None] * len(words)
    for i, j in mapping.items():
        codes[j] = item.codes[i]
    focus = tuple(mapping[i] for i in item.focus if i in mapping)
    eligible = tuple(i for i, x in enumerate(codes) if x is not None)
    return Input(words, focus, eligible, tuple(codes)), errors, n


def candidate_orders(words, options, db):
    return tuple(Candidates.derive(words, order, db) for order in (options, options[::-1]))


def bank(queries, db):
    cards = {}
    for words, options in sorted(set(queries.values())):
        fwd, rev = candidate_orders(words, options, db)
        patterns = []
        for mask in range(1 << len(words)):
            codes = tuple(255 if mask & (1 << i) else 1 for i in range(len(words)))
            patterns.append(both_orders(fwd, rev, codes, top_occurrences(codes), codes[::-1]))
        key = sha(encode([words, options]))
        cards[key] = {"key": key, "orders": [asdict(fwd), asdict(rev)], "binary_predictions": patterns}
    return encode(cards[k] for k in sorted(cards))


def prepare(queries, db, build):
    pairs = pair_map(queries)
    rows = encode({"id": k, "other": v} for k, v in pairs.items())
    evidence = bank(queries, db)
    write_or_verify(PRIVATE / "pairs.jsonl", rows, build)
    write_or_verify(PRIVATE / "bank.jsonl", evidence, build)
    hashes = {"pairs": sha(rows), "bank": sha(evidence), "integrity": INTEGRITY}
    return pairs, hashes


def measured_inputs(queries, data):
    rows = parse_rows(data)
    if rows.keys() != queries.keys():
        raise ValueError("All held items must be delivered, including failures")
    items = {k: read_input(rows[k]) for k in queries}
    return items, Counter(row["timing"] for row in rows.values())


def blind_record(key, query, item, twin, db):
    reference, options = query
    other, _, _ = reindex(twin, item.words)
    projected, edits, n = reindex(item, reference)
    start = perf_counter_ns()
    direct, reverse = candidate_orders(item.words, options, db)
    pred = both_orders(direct, reverse, item.codes, item.focus, other.codes)
    elapsed = perf_counter_ns() - start
    return {
        "id": key,
        "pred": pred,
        "transcript": sha(encode([item.words])),
        "reference": sha(encode([reference])),
        "edits": edits,
        "n": n,
        "scored": len(item.eligible),
        "peaks": len(item.focus),
        "mapped": list(projected.focus),
        "gate": clears_gap(item.codes, 206),
        "candidates": [direct.changed.count(x) for x in (1, -1)],
        "available": [
            sum(d == s and x is not None for d, x in zip(direct.changed, item.codes, strict=True))
            for s in (1, -1)
        ],
    }, elapsed


def predict(queries, pairs, db):
    record = {"inputs": {}, "arms": {}, "modes": {}}
    timers = {}
    for arm in ARMS:
        data = (EPD / "predictions" / (arm + ".jsonl")).read_bytes()
        record["inputs"][arm] = sha(data)
        original, modes = measured_inputs(queries, data)
        record["modes"][arm] = dict(modes)
        projected = {k: reindex(item, queries[k][0]) for k, item in original.items()}
        views = [arm] if arm == "reference" else [arm, arm + "_projected"]
        if arm == "reference" and any(error and original[k].words for k, (_, error, _) in projected.items()):
            raise ValueError("Reference transcript changed")
        for view in views:
            blind = []
            timers[view] = []
            use_reference = view == "reference" or view.endswith("_projected")
            items = {k: v[0] for k, v in projected.items()} if use_reference else original
            for k, q in queries.items():
                result, elapsed = blind_record(k, q, items[k], items[pairs[k]], db)
                result["gate"] = clears_gap(original[k].codes, 206)
                blind.append(result)
                timers[view].append(elapsed)
            rows = encode(blind)
            write_or_verify(PRIVATE / (view + ".jsonl"), rows, True)
            record["arms"][view] = sha(rows)
    return record, timers


def main():
    p = argparse.ArgumentParser()
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument("--prepare", action="store_true")
    task.add_argument("--predict", action="store_true")
    args = p.parse_args()
    queries = prompts()
    db = WordNet(resource("english-wordnet-2025.zip"))
    pairs, hashes = prepare(queries, db, args.prepare)
    if args.prepare:
        print(json.dumps(hashes, sort_keys=True))
        return
    protocol = EXPERIMENTS / "stress_epd_protocol.json"
    plan = json.loads(protocol.read_bytes())
    if plan["blind"] != hashes:
        raise ValueError("Blind bank mismatch")
    for name, digest in plan["code"].items():
        checked(ROOT / name, digest)
    if (EXPERIMENTS / "stress_epd_readout.json").exists():
        raise ValueError("Do not replace the prediction ledger after readout")
    lock, times = predict(queries, pairs, db)
    lock.update(blind=hashes, protocol=sha(protocol.read_bytes()))
    blob = (json.dumps(lock, indent=2, sort_keys=True) + "\n").encode()
    write_or_verify(EPD / "lock.json", blob, True)
    if not (PRIVATE / "timings.json").exists():
        write_or_verify(PRIVATE / "timings.json", encode([times]), True)
    print(sha(blob), json.dumps(lock, sort_keys=True))


if __name__ == "__main__":
    main()
