import argparse

import numpy as np

from scripts import run_v6_resolution_reply as job
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_lora_report as tuned
from scripts import v6_reply_metrics as metrics
from scripts import v6_reply_report as prior
from scripts import v6_resolution_reply_gpu as worker
from scripts.v6_translate_report import invariant, translations


def baseline(name):
    if name not in worker.output_names(job.PLAN):
        raise ValueError("Unregistered prediction")
    if name == "disabled":
        return "untuned_text"
    if name.startswith("text_"):
        return name
    return "text_" + ("ordered" if name in job.PLAN["controls"] else name)


def gate(arms, effects):
    focus = arms["ordered"]
    protocol = job.PLAN["evaluation"]
    threshold = protocol["threshold"]
    checks = {"limits": focus["unique"]["at_limit"] <= arms["small"]["unique"]["at_limit"]}
    for arm in protocol["direct_controls"]:
        checks[arm + "_scripts"] = (
            sum(
                row["both"] > arms[arm]["script"][key]["both"]
                for key, row in focus["script"].items()
            )
            >= threshold["improved_scripts"]
        )
        for target in ("both", "free"):
            metric = effects[arm]["primary"][target]
            checks[arm + "_" + target] = (
                metric["delta"] >= threshold[target + "_delta"] and metric["interval"][0] > 0
            )
    return {
        "conditions": checks,
        "passed": all(checks.values()),
        "confirmatory": False,
        "promote": False,
    }


def projection_check(record):
    arms = record["arms"]
    if set(arms) != set(job.PLAN["training"]):
        raise ValueError("Wrong trained adapter set")
    for key in worker.FAMILIES:
        tuned.projections(
            "small",
            record
            | {"arms": {"paired": arms[key], "shuffled": arms["random"], "timing": arms["timing"]}},
        )
    n_projection = arms["ordered"]["projection"]
    hidden = prior.PLAN["frozen"]["projector_hidden"]
    for key, width in job.PLAN["eval_widths"].items():
        if (
            arms[key]["projection"]
            != n_projection + (width - job.PLAN["eval_widths"]["ordered"]) * hidden
            or arms[key]["parameters"] - arms[key]["projection"]
            != arms["small"]["parameters"] - arms["small"]["projection"]
            or not 0 < arms[key]["seconds"] < record["seconds"]
            or arms[key]["peak_bytes"] <= 0
        ):
            raise ValueError("Changed projection, backbone rank or missing runtime")


def checked(run):
    record = job.outputs(run)
    names = worker.output_names(job.PLAN)
    expected = {key + ".npz" for key in names}
    expected.update(key + ext for key in worker.FAMILIES for ext in (".pt", "_dev.npy"))
    if set(record["outputs"]) != expected:
        raise ValueError("Missing or extra prediction artifacts")
    projection_check(record)
    folder = job.folder(run)
    stamp = job.base.scale.base()
    language = prior.language(stamp, "language")
    panel = job.base.scale.corpus.PLAN
    for key in names:
        name = key + ".npz"
        data = audio.load(folder / name, record["outputs"][name])
        prior.validate(
            data,
            panel["cohort"]["test"]["clips"],
            len(panel["labels"]),
            prior.PAD,
            stamp["stops"],
            panel["decoding"]["max_new_tokens"],
        )
        if key in worker.FAMILIES:
            info = record["arms"][key]
            prior.verify_fit(folder / (key + "_dev.npy"), info, worker.assignment(key)[1])
            tuned.weights(folder / (key + ".pt"), info)
        elif key.startswith("text_") or key == "constant":
            symbols = language["audio" if key == "constant" else "text"]
            invariant(data, np.unique(symbols, axis=0, return_inverse=True)[1].reshape(-1))
    return record | {"design": ps.committed(job.slots.DESIGN)}


def freeze(run):
    if job.PREDICTIONS.exists():
        raise FileExistsError("Predictions already locked")
    record = checked(run)
    ps.write_json(job.PREDICTIONS, record)
    print("verified", record["job"], len(record["outputs"]), record["wiring"]["gradient_paths"])


def details(record):
    stamp = job.base.scale.base()
    root = job.folder(record["job"])
    folder, earlier, _ = tuned.reference("small", stamp)
    untuned = audio.load(folder / "text.npz", earlier["outputs"]["text.npz"])["logp"]
    tokenizer, panel, counts, levels = prior.held_panel(stamp)

    def output(name):
        key = name + ".npz"
        return audio.load(root / key, record["outputs"][key])

    scores = {}
    for name in worker.output_names(job.PLAN):
        data = output(name)
        texts, limits = translations(data, tokenizer.decode, stamp["stops"])
        reference = baseline(name)
        logits = untuned if reference == "untuned_text" else output(reference)["logp"]
        score = metrics.grade(panel, texts, data["logp"], logits, counts, levels)
        score["unique"]["at_limit"] = int(sum(limits))
        if name.startswith("text_") and any(
            row["both"] or row["direction"] or row["free"] or not row["same"]
            for row in score["primary"]
        ):
            raise ValueError("Matched plain-text prompts changed")
        scores[name] = score
    return scores


def score():
    lock = ps.committed(job.PREDICTIONS)
    record = ps.checked(job.PREDICTIONS, lock)
    if checked(record["job"]) != record:
        raise ValueError("Trial changed after sealing")
    result = details(record)
    arms = {key: metrics.aggregate(value) for key, value in result.items()}
    comparisons = [
        *job.PLAN["evaluation"]["direct_controls"],
        *job.PLAN["controls"],
        "text_ordered",
    ]
    effects = {
        key: {
            part: metrics.compare(result["ordered"][part], result[key][part])
            for part in ("primary", "expressive")
        }
        for key in comparisons
    }
    previous = job.base.receipt("small", "test")
    reference = ps.checked(previous, ps.committed(previous))
    if reference["lock"] != ps.committed(job.base.receipt("small", "predictions")):
        raise ValueError("Invalid previous language adapter control")
    replication = {}
    for name, key in [("small", "paired"), ("text_small", "text")]:
        prior_result = reference["arms"][key]
        current = arms[name]
        replication[name] = {
            "summary_exact": current == prior_result,
            "previous": prior_result["primary"],
            "current": current["primary"],
        }
    return {
        "lock": lock,
        "design": record["design"],
        "strategy": job.PLAN["scope"],
        "counterfactual_reuse": job.PLAN["held_status"],
        "reference": ps.digest(previous),
        "replication": replication,
        "arms": arms,
        "effects": effects,
        "gate": gate(arms, effects),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", metavar="JOB")
    group.add_argument("--score", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        data = score()
        if args.verify:
            if ps.checked(job.RESULTS, ps.committed(job.RESULTS)) != data:
                raise ValueError("Changed reply scores")
        else:
            ps.write_json(job.RESULTS, data)
        for name, summary in data["arms"].items():
            print(name, summary["primary"]["both"], summary["primary"]["free"])
        print(data["gate"])
