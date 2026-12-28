import argparse
import json
from pathlib import Path

import numpy as np

from scripts import run_v6_decoder_scale as runner
from scripts import run_v6_reply as comparison
from scripts import v6_decoder_device as device
from scripts import v6_decoder_scale as scale
from scripts import v6_decoder_scale_report as original
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_corpus as corpus
from scripts import v6_reply_metrics as metrics
from scripts import v6_reply_report as prior
from scripts.v6_translate_report import invariant

DESIGN = ps.RESULTS / "decoder_late_plan.json"
PLAN = json.loads(DESIGN.read_bytes())
FORECAST, SCORE = [ps.RESULTS / (key + ".json") for key in PLAN["output"]]
JOB = PLAN["job"]
NAMES = original.ARMS + original.CONTROLS


def required():
    return {f"{name}.npz" for name in NAMES} | {
        arm + suffix for arm in original.ARMS for suffix in (".pt", "_dev.npy")
    }


def expected_weights():
    return scale.MODEL["model_files"] | {
        key: scale.PINS[key] for key in ("config.json", "model.safetensors.index.json")
    }


def validate(record):
    seconds = record["seconds"]
    model = record["model"]
    first, last = PLAN["basis"]["wiring_loss"]
    if (
        record["job"] != JOB
        or record["hardware"] != PLAN["hardware"]
        or device.matched(record) != "T4"
        or record["source"] != PLAN["payload_sha256"]
        or record["study"] != scale.PLAN["study"]
        or record["versions"] != scale.MODEL["libraries"]
        or record["plan"] != PLAN["primary_plan_sha256"]
        or record["inputs"] != scale.PLAN["base"]["reply_inputs"]
        or not 0 < record["load_seconds"] < seconds
        or not scale.PLAN["deadline_seconds"] < seconds <= PLAN["maximum_seconds"]
        or model["hashes"] != expected_weights()
        or model["four_bit_layers"] < scale.MODEL["blocks"]
        or model["bytes"] <= 0
        or record["wiring"] != {"arm": "paired", "initial": first, "final": last}
        or not 0 <= last < first
        or set(record["arms"]) != set(original.ARMS)
        or set(record["outputs"]) != required()
    ):
        raise ValueError("Ineligible late decoder run")


def require_missed_limit(stamp):
    try:
        runner.outputs(JOB, stamp)
    except ValueError as exc:
        if str(exc) != "Frozen model verification failed":
            raise
    else:
        raise ValueError("Completed inside original time budget")


def capture():
    stamp = scale.base()
    folder = runner.result(JOB)
    expected = runner.source(runner.files(stamp), "T4")
    if (
        ps.committed(scale.DESIGN) != PLAN["primary_plan_sha256"]
        or ps.checked(folder / "source.json", PLAN["payload_sha256"]) != expected
        or scale.PLAN["deadline_seconds"] != PLAN["basis"]["original_report_limit_seconds"]
        or scale.receipt("predictions").exists()
        or scale.receipt("test").exists()
    ):
        raise ValueError("Changed primary run or primary evidence already present")
    require_missed_limit(stamp)
    runner.verify_download(folder, JOB)
    record = json.loads((folder / "complete.json").read_bytes())
    validate(record)
    fields = prior.language(stamp, "language")
    if set(fields) != {"audio", "text", "fixed_audio", "candidates"}:
        raise ValueError("Test prompts include extra fields")
    for key in NAMES:
        name = key + ".npz"
        data = audio.load(folder / name, record["outputs"][name])
        prior.validate(
            data,
            corpus.PLAN["cohort"]["test"]["clips"],
            len(corpus.PLAN["labels"]),
            prior.PAD,
            stamp["stops"],
            corpus.PLAN["decoding"]["max_new_tokens"],
        )
        if key in original.ARMS:
            prior.verify_fit(folder / (key + "_dev.npy"), record["arms"][key], key)
        elif key in ("constant", "text"):
            which = "text" if key == "text" else "audio"
            groups = np.unique(fields[which], axis=0, return_inverse=True)[1]
            invariant(data, groups.reshape(-1))
    return record | {
        "design": ps.committed(DESIGN),
        "reviewer": ps.committed(Path("scripts/v6_decoder_late.py")),
        "late_by_seconds": record["seconds"] - scale.PLAN["deadline_seconds"],
        "primary_eligible": False,
    }


def frozen():
    return ps.checked(FORECAST, ps.committed(FORECAST))


def disposition(summary, effects):
    return {
        "quality": original.gate(summary, effects),
        "time_passed": False,
        "eligible": False,
        "promote": False,
    }


def score():
    record = frozen()
    if record != capture():
        raise ValueError("Changed exploratory decoder lock")
    stamp = scale.base()
    baseline = corpus.read("mechanism_predictions")
    if baseline != prior.checked("mechanism", baseline["job"], stamp) | {"design": stamp["design"]}:
        raise ValueError("Changed control predictions")
    tokenizer, panel, counts, levels = prior.held_panel(stamp)
    args = panel, tokenizer, counts, levels, stamp["stops"]
    rows = {arm: original.grade(runner.result(JOB), record, arm, *args) for arm in NAMES}
    rows["paired_08"] = original.grade(
        comparison.result("mechanism", baseline["job"]), baseline, "paired", *args
    )
    summary = {key: metrics.aggregate(value) for key, value in rows.items()}
    old = ps.RESULTS / "reply_test.json"
    if summary["paired_08"] != ps.checked(old, ps.committed(old))["arms"]["paired"]:
        raise ValueError("Original size control does not reproduce")
    effects = {}
    for part in ("primary", "expressive"):
        if any(
            x["both"] or x["direction"] or x["free"] or not x["same"] for x in rows["text"][part]
        ):
            raise ValueError("Text baseline changed on repeated inputs")
        for name in scale.PLAN["outcomes"]["comparison"]:
            effects.setdefault(name, {})[part] = metrics.compare(
                rows["paired"][part], rows[name][part]
            )
    status = disposition(summary, effects)
    ps.write_json(
        SCORE,
        {
            "design": ps.committed(DESIGN),
            "lock": ps.committed(FORECAST),
            "arms": summary,
            "effects": effects,
            "gate": status,
        },
    )
    print({k: (v["primary"]["both"], v["primary"]["free"]) for k, v in summary.items()}, status)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("freeze", "score"))
    if cli.parse_args().phase == "freeze":
        evidence = capture()
        ps.write_json(FORECAST, evidence)
        print(JOB, evidence["late_by_seconds"])
    else:
        score()
