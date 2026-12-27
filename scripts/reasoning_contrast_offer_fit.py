from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

from reasoning_contrast_offer import (
    CACHE,
    checked,
    digest,
    record,
    records,
    stamp,
    write,
)
from reasoning_contrast_offer_policy import (
    CANDIDATES,
    analyze,
    ask_if,
    choose,
    cues,
    plan,
    vote,
)

MARGINS = (0, 0.25, 0.5, 1, 1.5, 2, 3, 5, 10, 1000)
MODULES = ("policy", "fit", "audit")


def pinned():
    inputs = json.loads(record("inputs").read_text())
    outcomes = json.loads(record("outcomes").read_text())
    checked(record("protocol"), inputs["protocol"])
    for key in ("protocol", "scripts", "source", "ratings"):
        if inputs[key] != outcomes[key]:
            raise ValueError("Panel registration changed")
    for key, value in inputs["scripts"].items():
        checked(
            Path("scripts")
            / f"{key if key.startswith('spoken_') else 'reasoning_' + key}.py",
            value,
        )
    return inputs["hashes"], outcomes["hashes"]


def partition(split, inputs, outcomes):
    if split not in ("train", "development"):
        raise ValueError("Labels unavailable to candidate")
    filename = split + ".jsonl"
    for row, target in zip(
        records(filename, inputs), records(filename, outcomes, "outcomes"), strict=True
    ):
        if row["id"] != target["id"]:
            raise ValueError("Unpaired targets")
        yield row, target


def examples(inputs, outcomes):
    main, negative = Counter(), Counter()
    for row, target in partition("train", inputs, outcomes):
        if target["panel"] == "undetected_asr":
            continue
        ctx = analyze(row["body"])
        first, second = cues(ctx, row["cue"]["three"])
        zero = (0.0,) * len(first)
        features = dict(zip(ctx.roles, (first, second), strict=True)) | {"recap": zero}
        action = target["response"]
        protected = action == "defer"
        preferred = "recap" if protected else action
        for key, vector in features.items():
            if key == preferred:
                continue
            x = tuple(a - b for a, b in zip(features[preferred], vector, strict=True))
            (negative if protected else main)[x] += 1
    return [
        (x, n * mass / data.total())
        for mass, data in ((0.8, main), (0.2, negative))
        for x, n in data.items()
    ]


def train(pairs, interaction):
    weighted = Counter()
    for features, mass in pairs:
        x = features if interaction else (*features[:4], 0.0, 0.0, *features[6:])
        weighted[x] += mass
    vectors = list(weighted.items())
    coefficients = [0.0] * len(vectors[0][0])
    for _ in range(180):
        gradient = [-0.01 * w for w in coefficients]
        for x, mass in vectors:
            residual = mass / (1 + math.exp(math.sumprod(x, coefficients)))
            for j, v in enumerate(x):
                gradient[j] += residual * v
        coefficients = [w + g for w, g in zip(coefficients, gradient, strict=True)]
    return coefficients


def select(validation, weights, interaction):
    correct = Counter()
    errors = Counter()
    unnecessary = Counter()
    panels = defaultdict(lambda: defaultdict(set))
    for ctx, score, expected in validation:
        decision = vote(ctx, score, weights, interaction=interaction)
        for margin in MARGINS:
            response = choose(ctx, decision, margin)
            if expected["response"] == "defer":
                panels[margin][expected["pair"]].add(response)
            elif response not in CANDIDATES:
                if expected["response"] == "recap":
                    unnecessary[margin] += 1
                elif expected["response"] == response:
                    correct[margin] += 1
                else:
                    errors[margin] += 1
    profile = []
    for margin in MARGINS:
        switches = sum(len(actions) > 1 for actions in panels[margin].values())
        utility = (
            correct[margin]
            - 3 * unnecessary[margin]
            - 2 * errors[margin]
            - 4 * switches
        )
        profile.append(
            {
                "margin": margin,
                "utility": utility,
                "switches": switches,
                "right": correct[margin],
                "wrong": errors[margin],
                "unnecessary": unnecessary[margin],
            }
        )
    return max(profile, key=lambda v: (v["utility"], v["margin"]))["margin"], profile


def fit(inputs, outcomes):
    pairs = examples(inputs, outcomes)
    validation = [
        (analyze(row["body"]), row["cue"]["three"], target)
        for row, target in partition("development", inputs, outcomes)
        if target["panel"] not in {"spoken", "undetected_asr"}
    ]
    components = {}
    for name, interaction in (("adaptive", True), ("additive", False)):
        weights = train(pairs, interaction)
        margin, calibration = select(validation, weights, interaction)
        components[name] = {
            "weights": weights,
            "margin": margin,
            "calibration": calibration,
        }
    return components


def learned(ctx, rating, model, *, interaction=True, guarded=True):
    return choose(
        ctx,
        vote(ctx, rating, model["weights"], interaction=interaction),
        model["margin"],
        guarded=guarded,
    )


def measured(body, cue, models):
    main = models["adaptive"]
    start = perf_counter_ns()
    response, text = plan(body, cue["three"], main["weights"], main["margin"])
    latency = perf_counter_ns() - start
    ctx = analyze(body)
    decision = vote(ctx, cue["three"], main["weights"])
    if response != choose(ctx, decision, main["margin"]):
        raise ValueError("Planner disagreement")
    reversed_ctx = analyze(body | {"fields": list(reversed(body["fields"]))})
    if learned(reversed_ctx, cue["three"], main) != response:
        raise ValueError("Candidate order dependence")
    choices = {
        "text": ask_if(ctx, False),
        "always": ask_if(ctx, True),
        "midpoint": ask_if(ctx, cue["three"] < 4),
        "adaptive": response,
        "ungated_diagnostic": choose(ctx, decision, main["margin"], guarded=False),
        "without_margin": choose(ctx, decision, 0),
        "additive": learned(ctx, cue["three"], models["additive"], interaction=False),
        "no_cue": learned(ctx, 4, main),
        "single": learned(ctx, cue["single"], main),
        "panel": learned(ctx, cue["panel"], main),
    }
    return choices, text, latency


def interventions(body, view, model):
    ctx = analyze(body)
    state = view["state"]
    prior = analyze(body | {"prior": view["alternate"] or ""})
    last = max(body["fields"], key=lambda pair: body["current"].index(pair[1]))[0]
    return {
        "oracle": ask_if(ctx, state),
        "oracle_literal": ask_if(ctx, state, surface=True),
        "oracle_open_scope": ask_if(ctx, state, open_scope=True),
        "oracle_no_prior": (last if state else "recap")
        if ctx.reliable and ctx.nonbinding
        else "defer",
        "oracle_swapped_prior": ask_if(prior, state),
        "swapped": learned(ctx, view["swapped"], model),
        "intensity": ask_if(ctx, view["intensity"] >= 2),
    }


def predictions(inputs, models, delays):
    rows = records("hold.jsonl", inputs)
    interventions_file = records("hold.intervene.jsonl", inputs)
    for row, view in zip(rows, interventions_file, strict=True):
        if row["id"] != view["id"]:
            raise ValueError("Intervention key mismatch")
        choices, text, latency = measured(row["body"], row["cue"], models)
        delays.append(latency)
        controls = interventions(row["body"], view, models["adaptive"])
        yield {"id": row["id"], "responses": choices | controls, "text": text}


def predict():
    inputs, outcomes = pinned()
    modules = {
        name: digest(Path("scripts") / f"reasoning_contrast_offer_{name}.py")
        for name in MODULES
    }
    models = fit(inputs, outcomes)
    write(CACHE / "coefficients.json", models)
    delays = []
    output = CACHE / "predictions.jsonl"
    write(output, predictions(inputs, models, delays), lines=True)
    delays.sort()
    times = {
        f"p{p}": delays[math.ceil(len(delays) * p / 100) - 1] / 1000
        for p in (50, 95, 99)
    }
    lock = {
        "inputs": digest(record("inputs")),
        "outcomes_manifest": digest(record("outcomes")),
        "scripts": modules,
        "predictions": digest(output),
        "rows": len(delays),
        "coefficients": digest(CACHE / "coefficients.json"),
        "margins": {name: item["margin"] for name, item in models.items()},
    }
    target = record("lock")
    if target.exists():
        saved = json.loads(target.read_text())
        if any(saved[key] != value for key, value in lock.items()):
            raise ValueError("Frozen forecast changed")
    else:
        write(target, lock | {"created": stamp(), "plan_us": times})
    print(
        json.dumps(
            {
                "rows": len(delays),
                "plan_us": times,
                "margins": lock["margins"],
                "sha256": lock["predictions"],
            }
        )
    )
