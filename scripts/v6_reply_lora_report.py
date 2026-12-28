import argparse

import numpy as np

from scripts import run_v6_decoder_scale as large
from scripts import run_v6_reply as small
from scripts import run_v6_reply_lora as runner
from scripts import v6_decoder_late as late
from scripts import v6_decoder_scale as scale
from scripts import v6_decoder_scale_report as earlier
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_corpus as corpus
from scripts import v6_reply_metrics as metrics
from scripts import v6_reply_report as prior
from scripts.v6_translate_report import invariant, translations

PLAN = runner.PLAN


def projections(study, record):
    cfg = runner.STUDIES[study]
    kinds = record["layout"]
    expected = ["linear_attention"] * 3 + ["full_attention"]
    if kinds != expected * cfg["full"] or len(kinds) != cfg["blocks"]:
        raise ValueError("Unexpected Gated DeltaNet schedule")
    paths = [f"{i}.{name}" for i, k in enumerate(kinds) for name in PLAN["train"]["targets"][k]]
    smoke = record["wiring"]
    if (
        smoke["arm"] != "paired"
        or not 0 <= smoke["final"] < smoke["initial"]
        or smoke["gradient_paths"] != len(paths)
        or smoke["exact_disable"] is not True
    ):
        raise ValueError("Low rank gradient or reset failure")
    if set(record["arms"]) != set(PLAN["arms"]):
        raise ValueError("Incomplete tuned arms")
    for fit in record["arms"].values():
        if fit["targets"] != paths or not 0 < fit["projection"] < fit["parameters"]:
            raise ValueError("Incorrect language adapter coverage")
    return paths


def weights(path, record):
    import torch

    from inkling_duplex.timed_bridge import TimedBridge

    state = torch.load(path, map_location="cpu", weights_only=True)
    bridge = TimedBridge.restore(state["bridge"])
    settings = state["adapters"]
    tensors = settings["weights"]
    rank = PLAN["train"]["rank"]
    if (
        settings["rank"] != rank
        or settings["alpha"] != PLAN["train"]["alpha"]
        or settings["names"] != record["targets"]
        or len(tensors) != 2 * len(settings["names"])
        or bridge.trainable != record["projection"]
        or bridge.trainable + sum(t.numel() for t in tensors.values()) != record["parameters"]
    ):
        raise ValueError("Inconsistent adapter checkpoint")
    for i in range(len(settings["names"])):
        for j, suffix in enumerate(("b", "a")):
            value = tensors[f"branches.{i}.{suffix}"]
            if (
                value.dtype != torch.float32
                or value.ndim != 2
                or value.shape[1 - j] != rank
                or not torch.isfinite(value).all()
                or not torch.count_nonzero(value)
            ):
                raise ValueError("Empty or invalid rank update")


def checked(study, job, stamp):
    record = runner.outputs(study, job, stamp)
    projections(study, record)
    folder = runner.result(study, job)
    fields = prior.language(stamp, "language")
    expected = {name + ".npz" for name in PLAN["arms"] + PLAN["controls"]}
    expected.update(name + suffix for name in PLAN["arms"] for suffix in (".pt", "_dev.npy"))
    if (
        set(fields) != {"audio", "text", "fixed_audio", "candidates"}
        or set(record["outputs"]) != expected
    ):
        raise ValueError("Unexpected training or test rows")
    for key in PLAN["arms"] + PLAN["controls"]:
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
        if key in PLAN["arms"]:
            prior.verify_fit(folder / (key + "_dev.npy"), record["arms"][key], key)
            weights(folder / (key + ".pt"), record["arms"][key])
        elif key != "disabled":
            kind = "audio" if key == "constant" else "text"
            groups = np.unique(fields[kind], axis=0, return_inverse=True)[1].reshape(-1)
            invariant(data, groups)
    return record


def reference(study, stamp):
    if study == "small":
        record = corpus.read("mechanism_predictions")
        reference = prior.checked("mechanism", record["job"], stamp) | {"design": stamp["design"]}
        folder = small.result("mechanism", record["job"])
        result = ps.RESULTS / "reply_test.json"
    elif runner.baseline(study) == late.FORECAST:
        record = runner.replay_secondary()
        folder = large.result(record["job"])
        summary = ps.checked(late.SCORE, ps.committed(late.SCORE))
        if (
            summary["lock"] != ps.committed(late.FORECAST)
            or summary["design"] != ps.committed(late.DESIGN)
            or any(
                summary["gate"][key] is not False for key in ("eligible", "promote", "time_passed")
            )
        ):
            raise ValueError("Unverified late quality baseline")
        return folder, record, summary["arms"]["paired"]
    else:
        record = scale.read("predictions")
        reference = earlier.checked(record["job"], stamp) | {"design": ps.committed(scale.DESIGN)}
        folder = large.result(record["job"])
        result = scale.receipt("test")
    if reference != record:
        raise ValueError("Changed frozen-language reference")
    summary = ps.checked(result, ps.committed(result))
    return folder, record, summary["arms"]["paired"]


def gate(summary, effects):
    focused = summary["paired"]
    wins = sum(
        item["both"] > summary["shuffled"]["script"][k]["both"]
        for k, item in focused["script"].items()
    )
    decisions = {
        "timing": effects["timing"]["primary"]["both"]["interval"][0] > 0,
        "scripts": wins >= 2,
        "length": focused["unique"]["at_limit"] <= summary["base_paired"]["unique"]["at_limit"],
    }
    for name in ("base_paired", "shuffled"):
        change = effects[name]["primary"]
        decisions[name] = change["both"]["delta"] >= 0.05 and change["both"]["interval"][0] > 0
        decisions[name + "_free"] = change["free"]["delta"] > 0
    return {"conditions": decisions, "passed": all(decisions.values())}


def disposition(study, quality, elapsed, legacy_exact=True):
    secondary = runner.baseline(study) == late.FORECAST or not legacy_exact
    within = 0 < elapsed <= runner.STUDIES[study]["timeout"]
    return {
        "quality": quality,
        "legacy_wiring_exact": legacy_exact,
        "exploratory": secondary,
        "within_original_time": within,
        "elapsed_seconds": elapsed,
        "passed": quality["passed"] and within and not secondary,
        "promote": False,
    }


def grade(root, record, key, untuned, panel, tokenizer, counts, levels, stops):
    def output(arm):
        name = arm + ".npz"
        return audio.load(root / name, record["outputs"][name])

    data = output(key)
    texts, limits = translations(data, tokenizer.decode, stops)
    reference = PLAN["evaluation"]["residual_reference"][key]
    baseline = untuned if reference == "untuned_text" else output(reference)["logp"]
    details = metrics.grade(panel, texts, data["logp"], baseline, counts, levels)
    details["unique"]["at_limit"] = int(sum(limits))
    return details


def score(study):
    stamp = scale.base()
    record = runner.read(study)
    job = record["job"]
    if checked(study, job, stamp) | {"design": ps.committed(runner.DESIGN)} != record:
        raise ValueError("Changed outputs after sealing")
    folder, baseline, expected = reference(study, stamp)
    tokenizer, panel, counts, levels = prior.held_panel(stamp)
    args = panel, tokenizer, counts, levels, stamp["stops"]
    untuned = audio.load(folder / "text.npz", baseline["outputs"]["text.npz"])["logp"]
    details = {
        key: grade(runner.result(study, job), record, key, untuned, *args)
        for key in PLAN["arms"] + PLAN["controls"]
    }
    details["base_paired"] = earlier.grade(folder, baseline, "paired", *args)
    summary = {key: metrics.aggregate(item) for key, item in details.items()}
    if summary["base_paired"] != expected:
        raise ValueError("Failed to reproduce frozen projection baseline")
    effects = {}
    for part in ("primary", "expressive"):
        if any(
            row["both"] or row["direction"] or row["free"] or not row["same"]
            for k in ("text", "plain_tuned_shuffle", "plain_tuned_timing")
            for row in details[k][part]
        ):
            raise ValueError("Text control responded to identical prompts differently")
        for name in PLAN["evaluation"]["comparison"]:
            effects.setdefault(name, {})[part] = metrics.compare(
                details["paired"][part], details[name][part]
            )
    decision = disposition(
        study, gate(summary, effects), record["seconds"], record["wiring"]["legacy_exact"]
    )
    ps.write_json(
        runner.receipt(study, "test"),
        {
            "design": ps.committed(runner.DESIGN),
            "lock": ps.committed(runner.receipt(study, "predictions")),
            "reference": ps.committed(runner.baseline(study)),
            "runtime": ps.committed(runner.POLICY),
            "wiring_protocol": ps.committed(runner.AUDIT),
            "interrupted_run": ps.committed(runner.STOPPED),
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
    parser.add_argument("study", choices=list(runner.STUDIES))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze", metavar="JOB")
    group.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        record = checked(args.study, args.freeze, scale.base())
        ps.write_json(
            runner.receipt(args.study, "predictions"),
            record | {"design": ps.committed(runner.DESIGN)},
        )
        print("sealed", args.study, args.freeze, len(record["outputs"]))
    else:
        score(args.study)
