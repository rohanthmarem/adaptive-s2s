import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np

from scripts import v6_lego as calls
from scripts import v6_lego_crossfit as trained
from scripts import v6_lego_score as phone
from scripts import v6_slue_eval as interviews
from scripts import v6_width_transfer as trial
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once


def verify(actual, baseline, unit, controls):
    if set(actual) != set(baseline):
        raise ValueError("Different transfer subsets")
    for k, result in actual.items():
        earlier = baseline[k]
        if (result[unit], result["pairs"]) != (earlier[unit], earlier["pairs"]):
            raise ValueError("Changed pairs or groups")
        if not result[unit]:
            continue
        for control in controls:
            for name, value in earlier["arms"][control].items():
                measured = result["arms"][control][name]
                if value is None and measured is None:
                    continue
                if not np.allclose(measured, value, rtol=0, atol=1e-12):
                    raise ValueError("Baseline did not reproduce")


def phone_features(data, groups, cue):
    differences, _ = trained.history(data, groups)
    active = np.column_stack([data, differences])
    _, delayed = trained.history(active, groups)
    return np.column_stack([cue, active]), np.column_stack([cue, delayed])


def interview_features(arms, controls, shift):
    voice = {k: array[:, 0] for k, array in arms.items()}
    words = controls["words"]
    return {
        **voice,
        **controls,
        "misaligned_wide": shift(voice["wide"]),
        **{k + "_plus_words": x + words for k, x in voice.items()},
    }


def contrasts(keys, primary):
    return [(primary, k) for k in keys if k != primary]


def phone_results(arms, config):
    seal, meta, original = phone.prepare()
    if seal != json.loads(phone.LOCK.read_bytes()):
        raise ValueError("Changed call predictions")
    groups = phone.grouped(meta)
    design = trained.extract(groups, meta)
    direct = {k: x[:, 1] - x[:, 0] for k, x in arms.items()}
    direct["shifted_wide"] = phone.shift(meta, direct["wide"])
    for key in config["lego"]["controls"]:
        if key not in direct:
            direct[key] = original[key]
    cross = {}
    for key, values in arms.items():
        features, lagged = phone_features(values, groups, design["cue"])
        cross["cue_plus_" + key] = features
        if key == "wide":
            cross["cue_plus_wide_lag"] = lagged
    for key in config["lego_crossfit"]["controls"]:
        if key not in cross and key != "rms":
            cross[key] = design[key]
    with zipfile.ZipFile(calls.ZIP) as archive:
        labels = [v for _, v in calls.interactions(archive, True)]
    direct_results = phone.measure(meta, labels, direct, contrasts(direct, "wide"))
    reference = json.loads(phone.RESULT.read_bytes())["subsets"]
    verify(direct_results, reference, "calls", ["joint", "v5", "rms", "position"])
    ranks = {k: i for i, k in enumerate(calls.PLAN["labels"])}
    y = np.array([ranks.get(k, -1) for k in labels])
    output, folds = trained.crossfit(cross, groups, y)
    output["rms"] = original["rms"]
    checks = {
        k: hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()
        for k, x in output.items()
    }
    prior = json.loads(trained.RESULT.read_bytes())
    if folds != prior["folds"] or any(
        checks[k] != prior["forecasts"][k]
        for k in ("cue", "cue_plus_v5", "cue_plus_joint", "rms")
    ):
        raise ValueError("Earlier crossfit folds or predictions changed")
    metrics = phone.measure(meta, labels, output, contrasts(output, "cue_plus_wide"))
    verify(
        metrics,
        prior["results"],
        "calls",
        ["cue", "rms", "cue_plus_joint", "cue_plus_v5"],
    )
    return {"results": direct_results, "crossfit": metrics, "out_of_fold": checks}


def interview_results(arms, config):
    prior = json.loads(interviews.LOCK.read_bytes())
    seal, names, texts, original = interviews.prepare(
        prior["voice_job"], prior["word_output"]["job"]
    )
    if seal != prior or len(names) != config["slue"]["clips"]:
        raise ValueError("Interview estimates changed")
    controls = {k: original[k] for k in ("joint", "v5", "words")}
    forecasts = interview_features(arms, controls, lambda x: interviews.roll(names, x))
    tests = contrasts([*arms, *controls, "misaligned_wide"], "wide")
    tests.extend(contrasts(config["slue"]["word_test"], "wide_plus_words"))
    metrics = interviews.study(
        names, texts, interviews.outcomes(names), forecasts, tests
    )
    earlier = json.loads(interviews.RESULT.read_bytes())["results"]
    verify(metrics, earlier, "speakers", controls)
    return {"results": metrics}


def evaluate(cohort):
    arms, seal = trial.sealed(cohort)
    protocol = trial.protocol()
    scorer = {"lego": phone_results, "slue": interview_results}[cohort]
    result = scorer(arms, protocol["secondary"])
    comparison = result["results"]["all"]["comparisons"]["wide-continued"]
    if not math.isfinite(comparison["delta"]):
        raise ValueError("Undefined transfer result")
    doc = {
        "plan": digest(trial.DESIGN),
        "lock": digest(seal),
        "cohort": cohort,
        "code": digest(Path(__file__)),
        "selection": "posthoc_transfer_after_dev_only_selection",
        "primary": cohort == protocol["primary"]["dataset"],
        "live_default": False,
        **result,
    }
    write_once(trial.DESIGN.with_name("width_" + cohort + ".json"), doc)
    print(cohort, comparison)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("cohort", choices=trial.COHORTS)
    evaluate(cli.parse_args().cohort)
