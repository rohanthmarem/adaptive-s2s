import argparse
import json
import math
import re
from pathlib import Path

from scripts import run_v6_scope_router as job
from scripts import v6_scope_router_inputs as inputs
from scripts import v6_scope_router_tables as packets
from scripts.v6_prosem import committed


HERE = Path("scripts/v6_scope_router_report.py")


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def _duration(x):
    return _finite(x) and x > 0


def _training(arms):
    if type(arms) is not dict or set(arms) != set(job.ARMS):
        raise ValueError("Missing P53 matched training arms")
    for rows in arms.values():
        if type(rows) is not list or [s["seed"] for s in rows] != list(job.SEEDS):
            raise ValueError("Changed P53 seed order or count")
        for row in rows:
            epochs = row["epochs"]
            if (
                set(row) != {"epochs", "seed", "reload_exact", "steps", "parameters"}
                or row["reload_exact"] is not True or row["parameters"] != 15370 or row["steps"] != 768
                or [e["epoch"] for e in epochs] != list(range(1, 13))
                or any(
                    set(e) != {"epoch", "steps", "loss", "max_grad_norm"} or e["steps"] != 64
                    or not _finite(e["loss"]) or not _finite(e["max_grad_norm"]) for e in epochs
                )
            ):
                raise ValueError("Changed training budget, parameter count or checkpoint")


def validate_record(record, run, source, outputs, receipt):
    fixed = {
        "study": job.STUDY, "job": run, "source": source, "frozen": job.p48.BASE,
        "torch": job.TORCH, "transformers": job.p48.MODEL["transformers"], "outputs": outputs,
        "seeds": list(job.SEEDS), "action_tokens": list(job.TOKENS),
    }
    if (
        set(record) != {*fixed, "device", "seconds", "peak_bytes", "training", "tables"}
        or any(record[k] != v for k, v in fixed.items())
        or not re.fullmatch(r"(?:NVIDIA )?(?:Tesla )?T4", record["device"])
        or not _duration(record["seconds"]) or record["seconds"] > job.TIMEOUT
        or type(record["peak_bytes"]) is not int or not 0 < record["peak_bytes"] < 16 * 2**30
        or set(record["tables"]) != set(packets.ROWS)
    ):
        raise ValueError("Unbound P53 worker, device or runtime")
    _training(record["training"])
    used = 0
    for panel, item in record["tables"].items():
        expected = {k: v for k, v in receipt[panel].items() if k != "sha"}
        extras = {"features", "seconds", "fit_seconds"} if panel == "train" else {
            "features", "seconds", "replay_seconds", "exact"
        }
        second = "fit_seconds" if panel == "train" else "replay_seconds"
        taps = {"router", "frozen"} if panel in packets.PRIMARY else {"router"}
        if (
            set(item) != {*expected, *extras} or any(item[k] != v for k, v in expected.items())
            or (panel != "train" and item["exact"] is not True)
            or not _duration(item["seconds"]) or not _duration(item[second])
            or set(item["features"]) != taps
            or any(not re.fullmatch("[a-f0-9]{64}", v) for v in item["features"].values())
        ):
            raise ValueError("Missing or changed feature, replay or support receipt")
        used += item["seconds"] + item[second]
    if used > record["seconds"]:
        raise ValueError("Inconsistent P53 timings")


def verified(run):
    folder = job.folder(run)
    outputs = {"margins.npz", "router.pt"}
    if (
        folder.resolve() != folder.absolute()
        or {p.name for p in folder.iterdir()} != outputs | {"source.json", "complete.json"}
        or any(p.is_symlink() or not p.is_file() for p in folder.iterdir())
    ):
        raise ValueError("Unexpected or redirected P53 output")
    source = folder / "source.json"
    complete = folder / "complete.json"
    if json.loads(source.read_bytes()) != job.signature():
        raise ValueError("Source changed after P53 launch")
    record = json.loads(complete.read_bytes())
    receipt = json.loads(inputs.INPUTS.read_bytes())
    validate_record(
        record, run, job.sha(source), {k: job.sha(folder / k) for k in outputs}, receipt["tables"]
    )
    panels = job.read_margins(folder / "margins.npz")
    for panel in packets.PAIRED:
        table = packets.read(inputs.WORK / f"{panel}.npz", panel)
        job.verify_controls(table, panels[panel])
    proof = {
        "job": run, "study": job.STUDY, "protocol": job.PROTOCOL,
        "complete": job.sha(complete), "record": record,
        "audit": committed(HERE), "inputs": committed(inputs.INPUTS),
    }
    json.dumps(proof, allow_nan=False)
    return proof, panels


def _write(path, result, *, compact=False):
    if path.resolve() != path.absolute():
        raise ValueError("Redirected P53 seal")
    payload = json.dumps(
        result, allow_nan=False, sort_keys=True, indent=None if compact else 2,
        separators=(",", ":") if compact else None,
    )
    with path.open("x") as stream:
        stream.write(payload + "\n")


def freeze(run):
    if any(p.exists() for p in (job.PRED, job.RESULT, job.LINK)):
        raise FileExistsError("P53 predictions already sealed")
    receipt, _ = verified(run)
    _write(job.PRED, receipt)
    print("sealed", run, receipt["complete"])


def frozen():
    if job.PRED.resolve() != job.PRED.absolute():
        raise ValueError("Redirected P53 predictions")
    pin = committed(job.PRED)
    saved = json.loads(job.PRED.read_bytes())
    proof, panels = verified(saved["job"])
    if proof != saved:
        raise ValueError("P53 prediction seal changed")
    return pin, panels


def score():
    pin, panels = frozen()
    from scripts import v6_scope_report as prior
    from scripts import v6_scope_router_evaluation as evaluation

    archive, old = prior.frozen()
    result = evaluation.evaluate(panels, old)
    return {
        "study": job.STUDY, "promotion": False, "predictions": pin,
        "p48_predictions": archive, "protocol": job.PROTOCOL, "result": result,
    }


def link():
    pin, panels = frozen()
    validation = committed(job.RESULT)
    from scripts import v6_scope_router_evaluation as evaluation
    from scripts import v6_topic_binding_report as retrieval

    prior, p50 = retrieval.frozen()
    return {
        "study": job.STUDY, "promotion": False, "p53": pin, "p50": prior,
        "scope_result": validation, "routed_minus": evaluation.link(panels, p50),
    }


def main():
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze")
    for choice in ("verify-seal", "score", "verify", "link-p50", "verify-link"):
        g.add_argument("--" + choice, action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
        return
    if args.verify_seal:
        print("verified", frozen()[0])
        return
    linked = args.link_p50 or args.verify_link
    path = job.LINK if linked else job.RESULT
    if args.score or args.link_p50:
        if path.exists():
            raise FileExistsError("A P53 aggregate already exists")
    else:
        committed(path)
    report = link() if linked else score()
    if args.score or args.link_p50:
        _write(path, report, compact=True)
    elif report != json.loads(path.read_bytes()):
        raise ValueError("P53 aggregate changed on replay")
    if linked:
        print("linked", report["p50"])
    else:
        result = report["result"]
        print(json.dumps({
            "gates": result["gates"],
            **{p: result[p]["arms"]["routed"]["oracle"] for p in packets.PRIMARY},
        }, sort_keys=True))


if __name__ == "__main__":
    main()
