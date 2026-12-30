import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from scripts import policy_sina_common as common
from scripts import policy_sina_metrics as metrics
from scripts import policy_sina_pack as pack
from scripts import policy_sina_pcm as pcm
from scripts import policy_sina_readout as readout
from scripts import policy_sina_rebind as binding
from scripts import policy_sina_report as report
from scripts import policy_sina_source as source
from scripts import policy_sina_targets as targets


READER = common.BASE / "scripts/v6_sina_listen.py"
REGISTER = "readout.json"
FIT_PATH = common.WORK / "predictions"


def load_inputs():
    _, origin = binding.lineage()
    census, stamp = common.receipt("census_b.json")
    inputs, inputs_sha = common.receipt(pcm.LOCK)
    if (
        any(census[k] != v for k, v in origin.items())
        or any(inputs[k] != v for k, v in origin.items() if k != "sources")
        or census["coverage"]["issues"] or inputs["census_sha256"] != stamp
        or inputs["sources"] != {**origin["sources"], **common.sources(pack.__file__, pcm.__file__)}
        or any(item["groups"] for item in inputs["duplicate_groups"].values())
    ):
        raise ValueError("P75B input binding changed")
    manifest = pcm.manifest()
    rows = json.loads(common.checked(pack.KEY, inputs["cohort_sha256"]))
    if (
        len(rows) != census["dual_join_agreements"]
        or tuple((row["uid"], row["samples"]) for row in rows) != manifest
        or any(len({r[field] for r in rows}) != len(rows) for field in ("record", "native", "wav"))
    ):
        raise ValueError("P75B records differ from the input manifest")
    for name in report.SPLITS:
        readout.split(rows, name)
    return inputs_sha, manifest, rows


def capture_stamp(capture, inputs_sha):
    receipt = Path(capture).absolute()
    if receipt != common.PUBLIC / "capture.json":
        raise ValueError("P75B expected the registered terminal capture receipt")
    record, stamp = common.receipt(receipt.name)
    if (
        record.get("study") != "P75B" or record.get("stage") != "terminal_views"
        or record.get("input_sha256") != inputs_sha
    ):
        raise ValueError("P75B terminal views do not match the frozen input")
    return receipt, stamp


def register_data(capture):
    code = common.sources(
        __file__, metrics.__file__, report.__file__, readout.__file__, targets.__file__, READER,
    )
    inputs_sha, manifest, rows = load_inputs()
    receipt, capture_sha = capture_stamp(capture, inputs_sha)
    plan = source.spec()
    if (
        tuple(plan["readout"]["C"]) != readout.GRID
        or tuple(plan["capture"]["listeners"]) != readout.LISTENERS
        or set(plan["readout"]["arms"]) | {arm + "_first" for arm in readout.LISTENERS} != set(readout.ARMS)
    ):
        raise ValueError("P75B registered grid or arms changed")
    from scripts import v6_sina_listen as provider

    data = provider.load()
    readout.validate(data, manifest)
    registration = {
        "study": "P75B",
        "stage": "readout_registration",
        "amendment_sha256": binding.PIN,
        "input_sha256": inputs_sha,
        "capture": receipt.relative_to(common.BASE).as_posix(),
        "capture_sha256": capture_sha,
        "sources": code,
        "capsule_sha256": {key: common.sha(np.ascontiguousarray(values)) for key, values in data.items()},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit-learn": version("scikit-learn"),
            "scipy": version("scipy"),
        },
        "arms": list(readout.ARMS),
        "splits": {name: int(len(readout.split(rows, name).held)) for name in report.SPLITS},
    }
    return registration, data, rows


def locked():
    expected, stamp = common.receipt(REGISTER)
    current, data, rows = register_data(common.BASE / expected["capture"])
    if expected != {"protocol_sha256": common.PLAN_SHA, **current}:
        raise ValueError("P75B registered source, input or capture changed")
    return stamp, data, rows


def fit(name):
    stamp, data, rows = locked()
    split = readout.split(rows, name)
    y = targets.training([rows[i] for i in split.fit])
    estimates, decisions, choice = readout.forecast(data, rows, split, y)
    held = [rows[i] for i in split.held]
    record = {
        "ids": [row["uid"] for row in held],
        "scores": {arm: x.tolist() for arm, x in estimates.items()},
        "decisions": {arm: x.tolist() for arm, x in decisions.items()},
        "selection": choice,
    }
    report.check(held, record)
    raw_sha = common.store_once(FIT_PATH / (name + ".json"), common.encoded(record))
    return common.publish("forecast_" + name + ".json", {
        "study": "P75B",
        "stage": "prediction_seal",
        "split": name,
        "registration_sha256": stamp,
        "training_records": len(split.fit),
        "held_records": len(split.held),
        "private_sha256": raw_sha,
    })


def sealed(rows, stamp):
    receipts, forecasts = {}, {}
    for name in report.SPLITS:
        item, receipts[name] = common.receipt("forecast_" + name + ".json")
        split = readout.split(rows, name)
        if (
            item["registration_sha256"] != stamp or item["study"] != "P75B"
            or item["split"] != name or item["stage"] != "prediction_seal"
            or item["held_records"] != len(split.held) or item["training_records"] != len(split.fit)
        ):
            raise ValueError("P75B forecast seal does not match the registration")
        raw = common.checked(FIT_PATH / (name + ".json"), item["private_sha256"])
        forecasts[name] = json.loads(raw)
        report.check([rows[i] for i in split.held], forecasts[name])
    return forecasts, receipts


def score():
    stamp, _, rows = locked()
    forecasts, receipts = sealed(rows, stamp)
    y, ambiguous, checks = targets.evaluation(rows)
    plan = source.spec()
    result = report.report(rows, y, forecasts, plan["reference_audit"], ambiguous)
    return common.publish("report.json", {
        "study": "P75B",
        "stage": "common_scoring",
        "registration_sha256": stamp,
        "seals": receipts,
        "binary_threshold_audit": checks,
        "paper_comparison": report.reference_deltas(result, plan["table_2"]),
        "results": result,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("register").add_argument("--capture", type=Path, required=True)
    commands.add_parser("fit").add_argument("split", choices=report.SPLITS)
    commands.add_parser("score")
    args = parser.parse_args()
    start = time.monotonic()
    try:
        if args.stage == "register":
            receipt = common.publish(REGISTER, register_data(args.capture)[0])
        elif args.stage == "fit":
            receipt = fit(args.split)
        else:
            receipt = score()
        print(json.dumps({"stage": args.stage, "sha256": receipt, "seconds": round(time.monotonic() - start, 3)}))
    except Exception as error:
        message = str(error) if type(error) is ValueError and str(error).startswith("P75B ") else type(error).__name__
        raise SystemExit("P75B readout held. " + message) from None
