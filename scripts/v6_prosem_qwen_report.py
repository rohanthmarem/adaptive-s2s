import argparse

import numpy as np

from scripts import run_v6_prosem_qwen as runner
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_metrics as metrics
from scripts import v6_prosem_qwen_data as qd
from scripts import v6_prosem_report as report


CFG = qd.CFG
ARMS = tuple(CFG["arms"])
VARIANTS = ("real", "zero", "reverse", "untrained")


def development(panel, history):
    metrics.validate(history, (CFG["epochs"], len(panel.y), len(ps.LABELS)))
    measures = [
        [metrics.macro_f1(panel.y, scores.argmax(1)), float(panel.order(scores).mean())]
        for scores in history
    ]
    epoch = max(range(len(measures)), key=lambda i: measures[i]) + 1
    return {"epoch": epoch, "validation": measures}


def source_panel(speaker, receipt, stamp):
    labels = ps.meta("targets", speaker, "dev", receipt["files"])
    frames = audio.restore(speaker, "dev", receipt)
    panel = metrics.Panel(
        np.array([x["label"] for x in labels]),
        np.array([x["group"] for x in labels]),
        np.array([x["predicate"] for x in labels]), frames["lengths"],
    )
    item = stamp["inputs"][speaker]["dev"]
    packed = audio.load(qd.DEST / item["name"], item["sha"])
    if (
        [x["key"] for x in labels] != frames["keys"].tolist()
        or not np.array_equal(panel.y, packed["labels"])
        or not np.array_equal(panel.script, packed["groups"])
    ):
        raise ValueError("Validation prompts or annotations changed")
    return panel


def arrays(directory, record, speaker):
    def read(name):
        return audio.load(directory / name, record["outputs"][name])

    n = ps.DATA["splits"]["test"]["rows"]
    values = read(speaker + ".npz")
    if set(values) != {"text", "text_top"}:
        raise ValueError("Unexpected text output")
    for arm in ARMS:
        group = read(ps.other(speaker) + "_" + arm + ".npz")
        if set(group) != {k + tail for k in (*VARIANTS, "transfer") for tail in ("", "_top")}:
            raise ValueError("Missing control or unexpected records")
        for key, array in group.items():
            name = arm + key[len("real"):] if key.startswith("real") else arm + "_" + key
            values[name] = array
    for key, arr in values.items():
        shape = (n, 2) if "transfer" in key else (n,)
        if key.endswith("_top"):
            if arr.shape != shape or arr.dtype.kind != "i" or np.any(arr < 0):
                raise ValueError("Invalid native predictions")
        else:
            metrics.validate(arr, (*shape, 2 if "transfer" in key else len(ps.LABELS)))
    return values


def checked_study(job):
    stamp = ps.read("qwen_inputs")
    receipt = ps.read("audio")
    record = runner.outputs(job, stamp)
    folder = runner.study(job)
    outputs = set()
    verified = {}
    for source in ps.SPEAKERS:
        panel = source_panel(source, receipt, stamp)
        outputs.add(source + ".npz")
        for arm in ARMS:
            key = source + "_" + arm
            study = record["studies"][key]
            inputs = np.load(folder / (key + ".npy"), allow_pickle=False)
            development_check = development(panel, inputs)
            outputs.update(key + suffix for suffix in (".pt", ".npy", ".npz"))
            if (
                study["epoch"] != development_check["epoch"]
                or not np.allclose(study["validation"], development_check["validation"], rtol=0, atol=1e-12)
                or (study["source"], study["target"], study["arm"]) != (source, ps.other(source), arm)
                or study["replay_error"] > .005
                or len(study["loss"]) != CFG["epochs"]
                or not np.isfinite(study["loss"]).all()
            ):
                raise ValueError("Source selection, training or export mismatch")
            verified[key] = development_check["epoch"]
        arrays(folder, record, source)
    if set(record["outputs"]) != outputs or set(record["studies"]) != set(verified):
        raise ValueError("Unexpected set of prediction files")
    return {
        "job": job,
        "source": ps.digest(folder / "source.json"),
        "receipt": ps.digest(folder / "complete.json"),
        "training": record,
        "epochs": verified,
    }


def invariant(panel, logits):
    if not np.array_equal(logits[panel.i], logits[panel.j]):
        raise ValueError("The same text and audio-free control produced different decisions")


def greedy(logits, tokens):
    lookup = np.array(CFG["choices"][:logits.shape[-1]])
    forced = lookup[logits.argmax(-1)]
    valid = np.isin(tokens, lookup)
    if not np.array_equal(forced[valid], tokens[valid]):
        raise ValueError("Native prediction contradicts the constrained scores")
    return valid


def native(panel, scores, top):
    valid = greedy(scores, top)
    expected = np.array(CFG["choices"])[panel.y]
    correct = top == expected
    return {
        "format": int(valid.sum()), "hits": int(correct.sum()),
        "both": int((correct[panel.i] & correct[panel.j]).sum()),
        "exchange": int(((top[panel.i] == expected[panel.j]) & (top[panel.j] == expected[panel.i])).sum()),
    }


def choices(panel, logits, tokens):
    result = metrics.response(panel, logits)
    valid = greedy(logits, tokens)
    want_detail = panel.y == metrics.WH
    expected = np.array(CFG["choices"][:2])[(~want_detail).astype(int)]
    first = tokens[:, 0] == expected
    second = tokens[:, 1] == np.where(want_detail, CFG["choices"][1], CFG["choices"][0])
    correct = first & second
    detail_pairs = panel.wh_yn
    result["free_both_orders_correct"] = int(
        (correct[panel.i] & correct[panel.j] & detail_pairs).sum()
    )
    result["free_letter_count_by_order"] = (
        valid[panel.i[detail_pairs]].sum(0) + valid[panel.j[detail_pairs]].sum(0)
    ).tolist()
    return result


def evaluate(keys, panel, result):
    choices_table = {key: value for key, value in result.items() if "transfer" not in key and not key.endswith("_top")}
    for key in ["text"] + [arm + "_zero" for arm in ARMS]:
        invariant(panel, choices_table[key])
        invariant(panel, result[key + "_top"])
    return {
        "intent": {k: report.audited(keys, panel, v) for k, v in choices_table.items()},
        "native": {k: native(panel, v, result[k + "_top"]) for k, v in choices_table.items()},
        "reply": {arm: choices(panel, result[arm + "_transfer"], result[arm + "_transfer_top"]) for arm in ARMS},
    }


def score():
    record = ps.read("qwen_predictions")
    job = record["job"]
    if record != {"plan": ps.committed(ps.PLAN), **checked_study(job)}:
        raise ValueError("Changed sealed acoustic prefix predictions")
    stamp = ps.read("qwen_inputs")
    keys, panels = report.truth()
    predictions = {}
    for speaker in ps.SPEAKERS:
        key_sha = ps.sha("".join(keys[speaker].tolist()))
        if stamp["inputs"][speaker]["test"]["key_order"] != key_sha:
            raise ValueError("Prediction order mismatch")
        predictions[speaker] = arrays(runner.study(job), record["training"], speaker)
    combined = report.merge(predictions)
    panel = metrics.Panel.merge([panels[k] for k in ps.SPEAKERS])
    ids = np.concatenate([keys[k] for k in ps.SPEAKERS])
    comparisons = [
        (arm, control)
        for arm in ARMS
        for control in (None, "text", arm + "_zero", arm + "_untrained", arm + "_reverse")
    ] + [("small", "contour"), ("pq", "small"), ("pq", "contour")]
    summary = {
        "predictions": ps.digest(ps.receipt("qwen_predictions")),
        "parameters": CFG, "labels": list(ps.LABELS),
        "overall": evaluate(ids, panel, combined),
        "comparisons": report.comparison_table(panel, combined, comparisons),
        "target_reader": {k: evaluate(keys[k], panels[k], predictions[k]) for k in ps.SPEAKERS},
    }
    ps.seal("qwen_test", summary)
    for key, value in summary["overall"]["intent"].items():
        print(key, value["hits"], value["both"], value["exchange"], round(value["ordered"], 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze")
    group.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        data = checked_study(args.freeze)
        ps.seal("qwen_predictions", data)
        print(data["epochs"])
    else:
        score()
