import argparse
import json
import math
import re
from pathlib import Path

from scripts import run_v6_scope_transfer as job
from scripts.v6_cache import digest
from scripts.v6_prosem import committed
from scripts.v6_rav_ratings_data import write_once

RESULT = job.PLAN.with_name("scope_validation.json")
HERE = Path("scripts/v6_scope_report.py")


def checked(path):
    if path.resolve() != path.absolute() or not path.is_file():
        raise ValueError("Missing or redirected file")
    return path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stats_valid(stats, seconds):
    require(
        stats["replay"] is True
        and stats["unchanged"] is True
        and stats["seeds"] == [296311, 296312, 296313]
        and stats["action_tokens"] == [10533, 27083],
        "Missing backbone or replay verification",
    )
    timing = stats["timing"]
    require(
        set(timing)
        == {
            "train",
            "grounded",
            "cheap",
            *job.PANELS,
            *(p + "_replay" for p in job.PANELS),
        }
        and all(
            type(x) in (float, int) and math.isfinite(x) and x > 0
            for x in timing.values()
        )
        and sum(timing.values()) <= seconds,
        "Missing or inconsistent timings",
    )
    for group, arms in (
        ("grounded", {"attention", "mean", "shuffled"}),
        ("cheap", {"reader", "shuffled"}),
    ):
        require(set(stats[group]) == arms, "Unexpected scope training arms")
        for k, series in stats[group].items():
            require(
                [row["seed"] for row in series] == stats["seeds"],
                "Incomplete scope training",
            )
            for row in series:
                require(
                    row["reload_exact"] is True
                    and row["steps"] == 768
                    and len(row["epochs"]) == 12
                    and all(e["steps"] == 64 for e in row["epochs"])
                    and row["pooling"]
                    == (
                        "reader"
                        if group == "cheap"
                        else "mean"
                        if k == "mean"
                        else "attention"
                    ),
                    "Unexpected training schedule or reload",
                )
    tables = stats["tables"]
    support = {"train": 4096, **job.PANELS}
    require(set(tables) == set(support), "Missing panel receipt")
    for p, n in support.items():
        m = tables[p]
        require(
            m["rows"] == n
            and sum(m["cues"]) == n
            and 0 < m["longest"] <= 192
            and n <= m["tokens"] <= 192 * n
            and m["backbone_tokens"] >= (1 if p == "train" else 2) * m["tokens"]
            and re.fullmatch("[0-9a-f]{64}", m["features_sha256"]),
            "Unexpected panel support",
        )


def verified(run):
    folder = job.folder(run)
    outputs = {"grounded.pt", "cheap.pt", "margins.npz"}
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
        and 0 < record["seconds"] <= 3600,
        "Unbound predictions or budget",
    )
    stats_valid(record["stats"], record["seconds"])
    proof = {
        "job": run,
        "study": job.STUDY,
        "complete_sha": digest(complete),
        "record": record,
        "inputs": job.SEALED,
        "protocol": job.PROTOCOL,
        "audit": committed(HERE),
    }
    json.dumps(proof, allow_nan=False)
    return proof, job.read_margins(folder / "margins.npz")


def freeze(run):
    if job.PRED.exists() or RESULT.exists():
        raise FileExistsError("Previous scope transfer run")
    proof, _ = verified(run)
    write_once(job.PRED, proof)
    print("sealed", run, proof["complete_sha"])


def frozen():
    pin = committed(checked(job.PRED))
    saved = json.loads(job.PRED.read_bytes())
    proof, margins = verified(saved["job"])
    require(proof == saved, "Previously recorded scope predictions changed")
    return pin, margins


def score():
    pin, margins = frozen()
    from scripts import v6_scope_evaluation as scoring

    return {"predictions": pin, "result": scoring.evaluate(margins)}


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
            raise ValueError("Scope replay mismatch")
    print(
        "verified" if args.verify else "scored",
        {k: v["passed"] for k, v in report["result"]["checks"].items()},
        digest(RESULT),
    )


if __name__ == "__main__":
    main()
