import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from scripts import run_v6_free_reply as job
from scripts.v6_cache import digest
from scripts.v6_prosem import committed
from scripts.v6_rav_ratings_data import write_once

RESULT = job.PLAN.with_name("free_reply_validation.json")
STOPS = tuple(job.MODEL["stops"])
MODULES = (
    "free_reply_data",
    "free_reply_judge",
    "free_reply_score",
    "free_reply_report",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(number):
    return type(number) in (float, int) and math.isfinite(number) and number > 0


def counts(paths):
    valid = paths >= 0
    lengths = valid.sum(1)
    require(
        paths.dtype == np.int64
        and paths.shape[1:] == (48,)
        and lengths.min() > 0
        and paths.min() >= -1
        and paths.max() < job.MODEL["vocab"]
        and not (valid[:, 1:] & ~valid[:, :-1]).any(),
        "Invalid generation layout",
    )
    last = paths[np.arange(len(paths)), lengths - 1]
    ended = np.isin(last, STOPS)
    require(
        np.array_equal(np.isin(paths, STOPS).sum(1), ended)
        and (ended | (lengths == 48)).all(),
        "Invalid stop boundary",
    )
    return {
        "rows": len(paths),
        "tokens": int(lengths.sum()),
        "capped": int((~ended).sum()),
        "stops": {str(s): int((last == s).sum()) for s in STOPS},
    }


def dispatch(prompts, paths):
    sizes = (prompts >= 0).sum(1)
    draws = (paths >= 0).sum(1)
    order = np.argsort(sizes, kind="stable")
    groups = []
    for same in np.split(order, np.flatnonzero(np.diff(sizes[order])) + 1):
        groups.extend(same[i : i + 24] for i in range(0, len(same), 24))
    steps = [min(48, 1 + 4 * ((int(draws[group].max()) + 2) // 4)) for group in groups]
    slots = sum(len(g) * s for g, s in zip(groups, steps, strict=True))
    return {
        "groups": len(groups),
        "max_group": max(map(len, groups)),
        "forward_steps": sum(steps),
        "computed_slots": slots,
        "inactive_slots": slots - int(draws.sum()),
        "polls": sum(1 + (s + 2) // 4 for s in steps),
    }, counts(paths[groups[0]])


def validate(arrays):
    axes = {
        prefix + arm: n
        for prefix, n in (("", 512), ("train_", 1024))
        for arm in job.MARGINS
    }
    require(set(arrays) == set(axes) | set(job.PROMPTS), "Unexpected reply outputs")
    for k, n in axes.items():
        x = arrays[k]
        require(
            x.dtype == np.float32 and x.shape == (3, n) and np.isfinite(x).all(),
            "Invalid reader margin",
        )
    for key in job.PROMPTS:
        require(arrays[key].shape == (512, 48), "Incomplete generation")
        counts(arrays[key])


def training(rows):
    require(set(rows) == {"plain", "hinted"}, "Missing fit")
    for r in rows.values():
        require(
            (r["updates"], r["parameters"], r["tokens"]) == (256, 36864, 44208)
            and positive(r["max_grad_norm"])
            and len(r["epoch_mean_ce"]) == 2
            and all(map(positive, r["epoch_mean_ce"]))
            and all(
                re.fullmatch("[0-9a-f]{64}", r[k])
                for k in ("initial", "final", "order")
            )
            and r["initial"] != r["final"],
            "Incorrect training budget or state",
        )
    require(
        all(rows["plain"][k] == rows["hinted"][k] for k in ("initial", "order")),
        "Unmatched conditions",
    )


def agreement(data):
    n, tokens = data["sequences"], data["tokens"]
    ns, nt = data["exact_sequences"], data["exact_tokens"]
    require(
        all(type(v) is int for v in (n, ns, tokens, nt))
        and n == 16
        and 0 <= ns <= n <= tokens <= n * 48
        and ns <= nt <= tokens
        and (ns == n) == (nt == tokens)
        and n - ns <= tokens - nt,
        "Impossible token agreement",
    )


def panel(data, n):
    elapsed = data["elapsed_s"]
    total = data["tokens"]
    length = data["ttft_s"]
    require(
        data["rows"] == n
        and n <= total <= 48 * n
        and set(data["stops"]) == {str(k) for k in STOPS}
        and sum(data["stops"].values()) + data["capped"] == n
        and all(
            type(k) is int and k >= 0 for k in (*data["stops"].values(), data["capped"])
        )
        and positive(elapsed)
        and 0 < length["p50"] <= length["p95"] <= length["max"] <= elapsed
        and math.isclose(data["tokens_per_s"] * elapsed, total)
        and math.isclose(data["rows_per_s"] * elapsed, n)
        and 0 < data["first_token_s"] <= length["max"]
        and (
            positive(data["later_token_s"])
            if total > n
            else data["later_token_s"] is None
        )
        and data["computed_slots"] == total + data["inactive_slots"]
        and 0 <= data["inactive_slots"]
        and 1 <= data["polls"] <= data["forward_steps"] <= 48 * data["groups"]
        and 1 <= data["max_group"] <= 24,
        "Invalid timing panel",
    )


def timing(record, prompts, paths):
    panel(record, 512)
    visits, replay = dispatch(prompts, paths)
    require(
        all(record[k] == v for k, v in (visits | counts(paths)).items()),
        "Incomplete batch accounting",
    )
    require(
        record["replay"]["exact"] is True
        and positive(record["replay"]["elapsed_s"])
        and all(record["replay"][k] == v for k, v in replay.items()),
        "Missing first group replay",
    )
    comparison = record["comparison"]
    g, s = comparison["grouped"], comparison["native"]
    panel(g, 16)
    panel(s, 16)
    for name in ("grouped_vs_native", "panel_vs_native", "panel_vs_grouped"):
        agreement(comparison[name])
    require(
        comparison["rows"] == 16
        and s["groups"] == 16
        and s["max_group"] == 1
        and s["forward_steps"] == s["polls"] == s["tokens"] == s["computed_slots"]
        and math.isclose(
            comparison["native_over_grouped_wall"], s["elapsed_s"] / g["elapsed_s"]
        )
        and math.isclose(
            comparison["grouped_over_native_tokens_per_s"],
            g["tokens_per_s"] / s["tokens_per_s"],
        )
        and record["wall_s"]
        >= sum(x["elapsed_s"] for x in (record, g, s, record["replay"])),
        "Invalid singleton control",
    )


def verified(run):
    folder = job.folder(run)
    outputs = {"plain.pt", "hinted.pt", "replies.npz"}
    require(
        folder.resolve() == folder.absolute()
        and {p.name for p in folder.iterdir()}
        == outputs | {"source.json", "complete.json"}
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "Unexpected output directory",
    )
    source = folder / "source.json"
    complete = folder / "complete.json"
    require(json.loads(source.read_bytes()) == job.signature(), "Unbound job assets")
    record = json.loads(complete.read_bytes())
    require(
        record["job"] == run
        and record["study"] == job.STUDY
        and record["source"] == digest(source)
        and record["frozen"] == job.BASE
        and record["transformers"] == job.MODEL["transformers"]
        and "T4" in record["device"]
        and record["outputs"] == {f: digest(folder / f) for f in outputs}
        and 0 < record["peak_bytes"] < 16 * 2**30
        and positive(record["fit_s"])
        and set(record["timing"]) == set(job.PROMPTS)
        and record["fit_s"] + sum(t["wall_s"] for t in record["timing"].values())
        <= record["seconds"]
        <= 4200,
        "Unbound predictions or budget",
    )
    training(record["training"])
    with np.load(folder / "replies.npz", allow_pickle=False) as z:
        require(len(set(z.files)) == len(z.files), "Duplicate arrays")
        arrays = dict(z)
    validate(arrays)
    with np.load(job.FILES["dev.npz"], allow_pickle=False) as dev:
        for k in job.PROMPTS:
            timing(record["timing"][k], dev[k], arrays[k])
    return {
        "job": run,
        "record": record,
        "complete_sha": digest(complete),
        "execution_plan": job.PROTOCOL,
        "inputs": job.SEALED,
    }, arrays


def freeze(run):
    if job.PRED.exists() or RESULT.exists():
        raise FileExistsError("Previous free reply experiment")
    committed(Path("scripts/v6_free_reply_report.py"))
    proof, _ = verified(run)
    write_once(job.PRED, proof)
    print("sealed", run, proof["complete_sha"])


def score():
    pin = committed(job.PRED)
    saved = json.loads(job.PRED.read_bytes())
    proof, arrays = verified(saved["job"])
    require(proof == saved, "Predictions changed after freeze")
    sources = {
        str(path): committed(path)
        for name in MODULES
        for path in (Path(f"scripts/v6_{name}.py"), Path(f"tests/test_v6_{name}.py"))
    }

    from scripts import v6_free_reply_score as scoring
    from scripts import v6_reversal_inputs as chat

    tok = chat.tokenizer()
    result = scoring.evaluate(
        arrays["plain"],
        arrays["direct"],
        arrays["permission"],
        {k: arrays[k] for k in job.MARGINS},
        lambda tokens: tok.decode(tokens, skip_special_tokens=False),
    )
    return {"predictions": pin, "sources": sources, "result": result}


def main():
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze")
    g.add_argument("--score", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        return freeze(args.freeze)
    report = score()
    if args.score:
        write_once(RESULT, report)
    else:
        committed(RESULT)
        if json.loads(RESULT.read_bytes()) != report:
            raise ValueError("Free reply replay mismatch")
    print(
        "verified" if args.verify else "scored",
        report["result"]["passed"],
        digest(RESULT),
    )


if __name__ == "__main__":
    main()
