import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from scripts import run_v6_topic_binding as job
from scripts import v6_topic_binding_inputs as inputs
from scripts.v6_prosem import committed

HERE = Path("scripts/v6_topic_binding_report.py")


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_record(record, run, source, digest, tables):
    required = {
        "job": run, "source": source, "study": job.STUDY, "frozen": job.p48.BASE,
        "transformers": job.p48.MODEL["transformers"], "torch": job.TORCH,
        "action_tokens": list(job.TOKENS), "seeds": list(job.SEEDS), "margins": digest,
    }
    if (
        set(record) != {*required, "device", "peak_bytes", "seconds", "tables"}
        or any(record[k] != v for k, v in required.items())
        or not re.fullmatch(r"(?:NVIDIA )?(?:Tesla )?T4", record["device"])
        or type(record["peak_bytes"]) is not int or not 0 < record["peak_bytes"] < 16 * 2**30
        or not _positive(record["seconds"]) or record["seconds"] > job.TIMEOUT
        or set(record["tables"]) != set(job.PANELS)
    ):
        raise ValueError("Changed P50 prediction receipt, environment or support")
    measured = 0
    for name, item in record["tables"].items():
        expected = {k: tables[name][k] for k in ("rows", "tokens", "longest", "cues")}
        if (
            set(item) != {*expected, "exact", "seconds", "replay_seconds", "features_sha256"}
            or any(item[k] != v for k, v in expected.items())
            or item["exact"] is not True
            or not re.fullmatch("[a-f0-9]{64}", item["features_sha256"])
            or not all(_positive(item[k]) for k in ("seconds", "replay_seconds"))
        ):
            raise ValueError("Missing P50 evidence for an input or replay")
        measured += item["seconds"] + item["replay_seconds"]
    if measured > record["seconds"]:
        raise ValueError("Inconsistent P50 inference timings")


def verified(run):
    folder = job.folder(run)
    if (
        folder.resolve() != folder.absolute()
        or {p.name for p in folder.iterdir()} != {"source.json", "complete.json", "margins.npz"}
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise ValueError("Unexpected P50 run files")
    source = folder / "source.json"
    completed = folder / "complete.json"
    margins = folder / "margins.npz"
    if json.loads(source.read_bytes()) != job.signature():
        raise ValueError("Unbound P50 inference inputs")
    receipt = json.loads(inputs.INPUTS.read_bytes())
    record = json.loads(completed.read_bytes())
    validate_record(record, run, job.sha(source), job.sha(margins), receipt["tables"])
    proof = {
        "job": run, "protocol": job.PROTOCOL, "complete": job.sha(completed),
        "record": record, "audit": committed(HERE), "inputs": committed(inputs.INPUTS),
    }
    json.dumps(proof, allow_nan=False)
    return proof, job.read_margins(margins)


def freeze(run):
    if job.PRED.exists() or job.RESULT.exists():
        raise FileExistsError("An earlier P50 run has been sealed")
    proof, _ = verified(run)
    with job.PRED.open("x") as stream:
        json.dump(proof, stream, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")
    print("sealed", run, proof["complete"])


def frozen():
    if job.PRED.is_symlink():
        raise ValueError("Redirected P50 predictions")
    pin = committed(job.PRED)
    saved = json.loads(job.PRED.read_bytes())
    proof, margins = verified(saved["job"])
    if proof != saved:
        raise ValueError("Changed prediction freeze")
    return pin, margins


def _actions(values):
    with np.errstate(over="raise", invalid="raise"):
        return values.mean(0, dtype=np.float32) > 0


def baseline(current, old):
    job.validate(current)
    job.validate(old)
    result = {}
    for name, values in current.items():
        prior = old[name]
        delta = np.subtract(values, prior, dtype=np.float64)
        result[name] = {
            "exact": values.tobytes() == prior.tobytes(),
            "max_abs": float(np.abs(delta).max()),
            "changed_decisions": int(np.sum((values > 0) != (prior > 0))),
            "changed_ensemble": int(np.sum(_actions(values) != _actions(prior))),
        }
    return result


def _prior(margins):
    saved = json.loads(job.p48.PRED.read_bytes())
    path = job.p48.folder(job.ORIGINAL) / "margins.npz"
    if (
        saved["job"] != job.ORIGINAL or path.resolve() != path.absolute()
        or job.sha(path) != saved["record"]["outputs"]["margins.npz"]
    ):
        raise ValueError("Changed archived P48 prediction array")
    with np.load(path, allow_pickle=False) as archive:
        original = {name: archive[f"p48_{name}"] for name in job.ARMS}
    record = json.loads(job.PRED.read_bytes())["record"]
    previous = saved["record"]["stats"]["tables"]["p48"]
    return {
        "features_exact": previous["features_sha256"] == record["tables"]["p0"]["features_sha256"],
        "arms": baseline(margins["p0"], original),
    }


def pair(current, control):
    if any(
        len(rows) != 8 or any(type(x) is not int or not 0 <= x <= 16 for x in rows)
        for rows in (current, control)
    ):
        raise ValueError("Expected sixteen histories for each of eight paired topics")
    gaps = [a - b for a, b in zip(current, control, strict=True)]
    return {
        "per_topic": gaps,
        "wins": sum(x > 0 for x in gaps),
        "losses": sum(x < 0 for x in gaps),
        "ties": gaps.count(0),
        "delta": sum(gaps) / 128,
    }


def _unchanged(full, edited, reference, scores, expected):
    same = np.ones(job.ROWS, bool)
    for k in full:
        same &= (full[k] == edited[k]).reshape(job.ROWS, -1).all(axis=1)
    if int(same.sum()) != expected:
        raise ValueError("Number of unchanged token rows differs from retrieval abstentions")
    return {
        "rows": int(same.sum()),
        "changed_ensemble": {
            name: int((_actions(values)[same] != _actions(reference[name])[same]).sum())
            for name, values in scores.items()
        },
    }


def grade(margins):
    from scripts import v6_scope_evaluation as legacy

    inputs_lock = json.loads(inputs.INPUTS.read_bytes())
    results = {}
    for name, code in zip(inputs.NAMES, job.PANELS, strict=True):
        scores = margins[code]
        result, gate = legacy._scope(scores)
        result["original_p48_checks"] = gate
        for arm in ("attention", "p43_attention", "reader"):
            details = legacy.scope.evaluate(scores[arm])
            summary = result["arms"][arm]
            if details["ensemble"]["oracle"] != summary["oracle"]:
                raise ValueError("Inconsistent original P48 grading")
            for control in summary["controls"]:
                summary["controls"][control] = details["ensemble"][control]
            summary["per_seed"] = {
                metric: [s["oracle"][metric]["wins"] for s in details["per_seed"]]
                for metric in summary["oracle"]
            }
        results[name] = result
    paired = {}
    for surface in inputs.SURFACES:
        full, matched, wrong = (f"{surface}_{view}" for view in inputs.VIEWS)
        same = inputs_lock["retrieval"][surface]["abstained"]
        codes = dict(zip(inputs.NAMES, job.PANELS, strict=True))
        original = job.table(inputs.WORK, codes[full])
        for edited in (matched, wrong):
            results[edited]["abstentions"] = _unchanged(
                original, job.table(inputs.WORK, codes[edited]),
                margins[codes[full]], margins[codes[edited]], same,
            )
        comparison = {}
        for arm in ("attention", "p43_attention", "reader"):
            selected = results[matched]["arms"][arm]["strict4_by_topic"]
            comparison[arm] = {
                view: pair(selected, results[panel]["arms"][arm]["strict4_by_topic"])
                for view, panel in (("full", full), ("wrong", wrong))
            }
        comparison["attention"]["p43_full"] = pair(
            results[matched]["arms"]["attention"]["strict4_by_topic"],
            results[full]["arms"]["p43_attention"]["strict4_by_topic"],
        )
        paired[surface] = comparison
    return {
        "retrieval": inputs_lock["retrieval"],
        "original_replay": _prior(margins),
        "matched_minus_control_strict4": paired,
        "panels": results,
    }


def score():
    pin, margins = frozen()
    return {
        "study": "P50", "promotion": False, "predictions": pin,
        "primary": "original_matched_attention_oracle_strict4",
        "result": grade(margins),
    }


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze", metavar="RUN")
    modes.add_argument("--score", action="store_true")
    modes.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze is not None:
        freeze(args.freeze)
        return
    if args.score and job.RESULT.exists():
        raise FileExistsError("P50 already scored")
    if args.verify:
        committed(job.RESULT)
    report = score()
    if args.score:
        with job.RESULT.open("x") as stream:
            json.dump(report, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
    elif report != json.loads(job.RESULT.read_bytes()):
        raise ValueError("Changed P50 aggregate replay")
    print(json.dumps(report["result"]["matched_minus_control_strict4"], sort_keys=True))


if __name__ == "__main__":
    main()
