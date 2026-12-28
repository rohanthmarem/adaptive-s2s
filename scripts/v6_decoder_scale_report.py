import argparse
import json

import numpy as np

from scripts import run_v6_decoder_scale as runner
from scripts import run_v6_reply as comparison
from scripts import v6_decoder_scale as scale
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_corpus as corpus
from scripts import v6_reply_metrics as metrics
from scripts import v6_reply_report as prior
from scripts.v6_translate_report import invariant, translations

ARMS = scale.PLAN["arms"]
CONTROLS = scale.PLAN["controls"]


def checked(job, stamp):
    record = runner.outputs(job, stamp)
    folder = runner.result(job)
    fields = prior.language(stamp, "language")
    expected = {name + ".npz" for name in ARMS + CONTROLS}
    expected.update(name + suffix for name in ARMS for suffix in (".pt", "_dev.npy"))
    if (
        set(fields) != {"audio", "text", "fixed_audio", "candidates"}
        or set(record["outputs"]) != expected
        or set(record["arms"]) != set(ARMS)
    ):
        raise ValueError("Unexpected training or test rows")
    smoke = record["wiring"]
    if smoke["arm"] != "paired" or not 0 <= smoke["final"] < smoke["initial"]:
        raise ValueError("Decoder smoke check failed")
    for key in ARMS + CONTROLS:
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
        if key in ARMS:
            prior.verify_fit(folder / (key + "_dev.npy"), record["arms"][key], key)
        elif key != "init":
            groups = np.unique(
                fields["text" if key == "text" else "audio"], axis=0, return_inverse=True
            )[1]
            invariant(data, groups.reshape(-1))
    return record


def gate(summary, effects):
    main = effects["shuffled"]["primary"]["both"]
    large = effects["paired_08"]["primary"]
    conditions = {
        "five_points": main["delta"] >= 0.05,
        "shuffled": main["interval"][0] > 0,
        "timing": effects["timing"]["primary"]["both"]["interval"][0] > 0,
        "scripts": all(
            item["both"] >= summary["shuffled"]["script"][k]["both"]
            for k, item in summary["paired"]["script"].items()
        ),
        "size_both": large["both"]["delta"] > 0,
        "size_free": large["free"]["delta"] > 0,
    }
    return {"conditions": conditions, "passed": all(conditions.values())}


def grade(root, record, key, panel, tokenizer, counts, levels, stops):
    def output(arm):
        name = arm + ".npz"
        return audio.load(root / name, record["outputs"][name])

    data = output(key)
    texts, limits = translations(data, tokenizer.decode, stops)
    details = metrics.grade(panel, texts, data["logp"], output("text")["logp"], counts, levels)
    details["unique"]["at_limit"] = int(sum(limits))
    return details


def score():
    stamp = scale.base()
    record = scale.read("predictions")
    job = record["job"]
    actual = checked(job, stamp)
    if record != actual | {"design": ps.committed(scale.DESIGN)}:
        raise ValueError("Decoder outputs changed after sealing")
    baseline = corpus.read("mechanism_predictions")
    if baseline != prior.checked("mechanism", baseline["job"], stamp) | {"design": stamp["design"]}:
        raise ValueError("Original prediction lock changed")
    tokenizer, panel, counts, levels = prior.held_panel(stamp)
    args = panel, tokenizer, counts, levels, stamp["stops"]
    details = {name: grade(runner.result(job), record, name, *args) for name in ARMS + CONTROLS}
    previous = comparison.result("mechanism", baseline["job"])
    details["paired_08"] = grade(previous, baseline, "paired", *args)
    summary = {key: metrics.aggregate(value) for key, value in details.items()}
    if (
        summary["paired_08"]
        != json.loads((ps.RESULTS / "reply_test.json").read_bytes())["arms"]["paired"]
    ):
        raise ValueError("Failed to reproduce previous score")
    effects = {}
    for part in ("primary", "expressive"):
        if any(
            row["both"] or row["direction"] or row["free"] or not row["same"]
            for row in details["text"][part]
        ):
            raise ValueError("Repeated text inputs differentiated equal prompts")
        for name in scale.PLAN["outcomes"]["comparison"]:
            effects.setdefault(name, {})[part] = metrics.compare(
                details["paired"][part], details[name][part]
            )
    decision = gate(summary, effects)
    scale.seal(
        "test",
        {
            "lock": ps.committed(scale.receipt("predictions")),
            "arms": summary,
            "effects": effects,
            "gate": decision,
        },
    )
    for key, item in summary.items():
        print(key, item["primary"]["both"], item["primary"]["free"], item["expressive"]["both"])
    print(decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", metavar="JOB")
    group.add_argument("--score", action="store_true")
    options = parser.parse_args()
    if options.freeze:
        record = checked(options.freeze, scale.base())
        scale.seal("predictions", record)
        print("sealed", options.freeze, len(record["outputs"]))
    else:
        score()
