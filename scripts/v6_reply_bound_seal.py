import argparse
import math
from collections import defaultdict

import numpy as np

from scripts import v6_reply_bound as run

ps = run.ps
FIELDS = {"mode", "index", "tokens", "top", "gaps", "changed", "max_gap", "first_s", "seconds"}


def identity(records, pairs):
    controls = {r["index"]: r["tokens"] for r in records if r["mode"] == "text"}
    if any(controls[i] != controls[j] for i, j in pairs):
        raise ValueError("Text-only control depends on delivery")


def valid(row, i, mode, stops, limit, vocab):
    if (
        set(row) != FIELDS
        or type(row["index"]) is not int
        or (row["index"], row["mode"]) != (i, mode)
    ):
        raise ValueError("Invalid order")
    ids, top, gaps = row["tokens"], row["top"], row["gaps"]
    n = len(ids)
    if (
        not 0 < n <= limit
        or len(gaps) != n
        or len(top) != n
        or any(type(t) is not int or not 0 <= t < vocab for t in ids + top)
        or any(t in stops for t in ids[:-1])
        or (n < limit and ids[-1] not in stops)
    ):
        raise ValueError("Invalid greedy trace")
    if (
        not 0 < row["first_s"] <= row["seconds"]
        or not math.isfinite(row["seconds"])
        or any(
            not 0 <= gap <= run.br.LIMIT + 2e-6 or (a == b and gap != 0)
            for a, b, gap in zip(ids, top, gaps, strict=True)
        )
        or max(gaps) != row["max_gap"]
        or type(row["changed"]) is not int
        or sum(a != b for a, b in zip(ids, top, strict=True)) != row["changed"]
        or (mode in ("text", "audio") and row["changed"])
    ):
        raise ValueError("Inconsistent token evidence")


def timing(rows):
    return {
        label: dict(
            zip(
                ("median", "p95"),
                np.percentile([r[key] * 1e3 for r in rows], [50, 95]).tolist(),
                strict=True,
            )
        )
        for label, key in (("first", "first_s"), ("total", "seconds"))
    }


def aggregate(primary, repeat, size, stops, limit, vocab):
    order = run.schedule(size)
    groups = defaultdict(list)
    if not size or len(primary) != len(order) or len(repeat) != len(order):
        raise ValueError("Incomplete run")
    for (i, mode), a, b in zip(order, primary, repeat, strict=True):
        for row in (a, b):
            valid(row, i, mode, stops, limit, vocab)
        if any(a[k] != b[k] for k in FIELDS - {"first_s", "seconds"}):
            raise ValueError("Greedy trajectory changed")
        groups[mode].append((a, b))
    out = {}
    for mode, pairs in groups.items():
        rows, replica = zip(*pairs, strict=True)
        out[mode] = {
            "n": len(rows),
            "tokens": sum(len(r["tokens"]) for r in rows),
            "max_gap": max(r["max_gap"] for r in rows),
            "changed": sum(r["changed"] for r in rows),
            "changed_replies": sum(bool(r["changed"]) for r in rows),
            "at_cap": sum(r["tokens"][-1] not in stops for r in rows),
            "primary_ms": timing(rows),
            "repeat_ms": timing(replica),
        }
    return out


def render(records, decode, stops):
    output = {k: {"texts": [], "limited": []} for k in run.ARMS}
    for row in records:
        ids = row["tokens"]
        limited = ids[-1] not in stops
        group = output[row["mode"]]
        if row["index"] != len(group["texts"]):
            raise ValueError("Prediction order changed")
        group["texts"].append(decode(ids if limited else ids[:-1]))
        group["limited"].append(limited)
    return {"schema": "policy_reply_bound_v1", "arms": output}


def variation(records, parts):
    sequences = {(r["index"], r["mode"]): r["tokens"] for r in records}
    out = {}
    for mode in run.ARMS:
        values = [sequences[i, mode] for i in range(len(parts["clips"]))]
        out[mode] = {
            "different_within_pairs": {
                k: sum(values[a] != values[b] for a, b in parts[k])
                for k in ("pairs", "expressive_pairs")
            },
            "distinct": len({tuple(seq) for seq in values}),
            "different_by_control": {
                m: sum(seq != sequences[i, m] for i, seq in enumerate(values)) for m in run.ARMS
            },
        }
    return out


def seal(verify):
    stamp = run.stream.verified()
    make, vocab, stops = run.stream.language(stamp)
    cfg = run.RULES
    panel = run.corpus.panels()["test"]
    clips = panel["clips"]
    if not verify and run.LOCK.exists():
        raise ValueError("Already locked")
    rows, order = run.examples("test", stamp, make)
    n = len(rows)
    pins = run.provenance()
    checkpoint = run.stream.checkpoint("small")
    hashes = {}
    records = []
    meta = None
    for trial in cfg["trials"]:
        path = run.ROOT / (trial + ".json")
        hashes[trial] = ps.digest(path)
        result = ps.checked(path, hashes[trial])
        record = result.pop("generations")
        if (
            result.pop("trial") != trial
            or result["inputs"] != pins
            or result["runtime"] != run.bench.runtime()
            or result["stops"] != stops
            or result["donors"] != run.donor_digest(order)
            or result["model"] != checkpoint.digest
            or not result["validation"]
            or not max(stops) < result["vocab"]
            or (meta is not None and result != meta)
        ):
            raise ValueError("Changed capture provenance")
        meta = result
        records.append(record)
    entries = aggregate(*records, n, stops, cfg["limit"], meta["vocab"])
    primary = records[0]
    identity(primary, panel["pairs"])
    identity(primary, panel["expressive_pairs"])
    rendered = render(primary, vocab.decode, stops)
    same = {}
    for row, words, cap in zip(
        clips, rendered["arms"]["text"]["texts"], rendered["arms"]["text"]["limited"], strict=True
    ):
        if same.setdefault(row["script_id"], (words, cap)) != (words, cap):
            raise ValueError("Text varies within script")
    if len(same) != 3:
        raise ValueError("Scenario set changed")
    path = run.ROOT / "free.json"
    if verify and not path.is_file():
        raise ValueError("Missing export")
    ps.write_json(path, rendered)
    result = {
        "captures": hashes,
        "provenance": meta,
        "n": n,
        "arms": entries,
        "variation": variation(primary, panel),
        "free_sha256": ps.digest(path),
        "donors_sha256": run.donor_digest(order),
        "identical_replay": len(primary),
        "scripts": len(same),
    }
    if verify:
        if ps.checked(run.LOCK, ps.committed(run.LOCK)) != result:
            raise ValueError("Prediction receipt changed")
    else:
        ps.write_json(run.LOCK, result)
    print(ps.digest(run.LOCK), n, len(primary), len(same))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    seal(parser.parse_args().verify)
