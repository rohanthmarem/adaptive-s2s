import argparse

import numpy as np

from scripts import reasoning_prosem_contrasts as prompt
from scripts import run_v6_binding as runner
from scripts import v6_binding_data as data
from scripts import v6_binding_gpu as gpu
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_prosem_metrics as metrics
from scripts import v6_prosem_report as reference

SPEC = data.SPEC
CFG = data.CFG
OUTCOME = SPEC["metrics"]


def audit(variant, pairs, logits, top):
    metrics.validate(logits, (len(logits), 2, 2))
    if top.shape != logits.shape[:2] or top.dtype.kind not in "iu":
        raise ValueError("Incorrect greedy answer grid")
    info = prompt.evaluate(variant, pairs, logits, top)
    i, j = np.asarray(pairs).T
    first, second = prompt.choices(variant)
    actual = np.stack((top[i], top[j]), axis=1)
    wanted = np.array([[first, second], [second, first]])
    hits = (actual == wanted).sum((1, 2))
    swapped = (actual == wanted[::-1]).all((1, 2))
    gap = (logits[..., 0].astype(float) - logits[..., 1]) * np.array([1, -1])
    binary = ((gap[i] > 0) & (gap[j] < 0)).all(1)
    ordered = 0.5 + 0.5 * np.sign(gap[i].sum(1) - gap[j].sum(1))
    if (
        int(binary.sum()) != info["both_orders_correct"]
        or int(swapped.sum()) != info["free_both_orders_swapped"]
        or int((hits == 4).sum()) != info["free_both_orders_correct"]
        or abs(float(ordered.mean()) - info["ordered"]) > 1e-12
    ):
        raise ValueError("Independent counts disagree")
    return {
        "native": hits == 4,
        "restricted": binary,
        "hits": hits,
        "swapped": swapped,
        "ordered": ordered,
        "report": info | {"native_individual": int(hits.sum())},
    }


def hinted(detail, binary, labels):
    if detail.shape != binary.shape or len(detail) != len(labels) or labels.ndim != 1:
        raise ValueError("Oracle hints are misaligned")
    mask = (labels == prompt.WH).reshape((len(labels),) + (1,) * (detail.ndim - 1))
    return np.where(mask, detail, binary)


def decisions(folder, receipt, source, arm):
    name = source + "_" + arm + ".npz"
    values = audio.load(folder / name, receipt["outputs"][name])
    expected = {variant + tail for variant in gpu.variants("test") for tail in ("", ".top")}
    if set(values) != expected:
        raise ValueError("Incorrect held-out evaluation inventory")
    n = SPEC["dataset"]["splits"]["test"]["rows"]
    for variant in gpu.variants("test"):
        scores = values[variant]
        metrics.validate(scores, (n, 2, 2))
        tokens = values[variant + ".top"]
        if tokens.shape != (n, 2) or tokens.dtype.kind not in "iu" or tokens.min() < 0:
            raise ValueError("Unexpected native predictions")
    return values


def verified_epoch(path, sha, pairs):
    arrays = audio.load(path, sha)
    scores, top = arrays["scores"], arrays["tokens"]
    n = SPEC["dataset"]["splits"]["dev"]["rows"]
    metrics.validate(scores, (CFG["epochs"], n, 2, 2))
    if set(arrays) != {"scores", "tokens"} or top.shape != scores.shape[:-1]:
        raise ValueError("Development array shape mismatch")
    points = []
    for s, t in zip(scores, top, strict=True):
        counts = audit(CFG["dev_variant"], pairs, s, t)
        points.append([int(counts[key].sum()) for key in ("native", "restricted", "hits")])
    best = max(range(len(points)), key=points.__getitem__) + 1
    return points, best


def inventory(study):
    return [*SPEC["jobs"][study], *(("text", "wh", "yn", "zero") if study == "mechanism" else ())]


def checked(study, job):
    manifest = data.load("inputs")
    record = runner.outputs(study, job, manifest)
    folder = runner.destination(study, job)
    expected = set()
    choices = {}
    receipt = ps.read("audio")
    for source in ps.SPEAKERS:
        target = ps.other(source)
        keys = [r["key"] for r in ps.meta("scripts", source, "dev", receipt["files"])]
        pairs = data.annotations(source, "dev", keys, receipt)
        pack = manifest["inputs"][data.name(source, "dev")]
        if not np.array_equal(pairs, audio.load(data.ROOT / pack["name"], pack["sha"])["pairs"]):
            raise ValueError("Source development pairs changed")
        for arm in inventory(study):
            name = source + "_" + arm
            decisions(folder, record, source, arm)
            expected.add(name + ".npz")
            if arm not in SPEC["jobs"][study]:
                continue
            dev = name + ".dev.npz"
            expected.update((name + ".pt", dev))
            result = record["studies"][name]
            curve, epoch = verified_epoch(folder / dev, record["outputs"][dev], pairs)
            if (
                (result["source"], result["target"], result["arm"]) != (source, target, arm)
                or result["history"] != curve
                or result["epoch"] != epoch
                or len(result["loss"]) != CFG["epochs"]
                or not np.isfinite(result["loss"]).all()
                or not 0 <= result["replay"] <= 0.005
                or result["parameters"] <= 0
            ):
                raise ValueError("Saved development decision failed independent replay")
            choices[name] = epoch
    if set(record["outputs"]) != expected or set(record["studies"]) != set(choices):
        raise ValueError("Missing or unexpected study output")
    return {
        "job": job,
        "source": ps.digest(folder / "source.json"),
        "receipt": ps.digest(folder / "complete.json"),
        "selection": choices,
        "training": record,
    }


def sealed():
    if any(OUTCOME[k] != metrics.DESIGN[k] for k in ("replicates", "seed")):
        raise ValueError("Predicate bootstrap plan mismatch")
    inputs = data.load("inputs")
    outputs = {s: {} for s in ps.SPEAKERS}
    stamps = {}
    for study in SPEC["jobs"]:
        stage = study + "_predictions"
        lock = data.load(stage)
        job = lock["job"]
        if lock != checked(study, job):
            raise ValueError("Locked predictions changed")
        stamps[stage] = ps.committed(data.receipt(stage))
        for target in ps.SPEAKERS:
            source = ps.other(target)
            keys = [r["key"] for r in ps.meta("scripts", target, "test", ps.read("audio")["files"])]
            if ps.sha("".join(keys)) != inputs["inputs"][data.name(target, "test")]["key_order"]:
                raise ValueError("Held input order changed")
            for arm in inventory(study):
                outputs[target][arm] = decisions(
                    runner.destination(study, job), lock["training"], source, arm
                )
    return stamps, outputs


def expand(rows, panel):
    for key in ("text", "wh", "yn", "zero"):
        for values in rows[key].values():
            if not np.array_equal(values[panel.i], values[panel.j]):
                raise ValueError("Text-only decisions vary within identical script")
    rows["oracle"] = {k: hinted(v, rows["yn"][k], panel.y) for k, v in rows["wh"].items()}


def subset(panel):
    indices = np.array(prompt.pairs(panel.y, panel.script))
    if len(indices) != int(panel.wh_yn.sum()) or not np.array_equal(
        panel.predicates[indices[:, 0]], panel.predicates[indices[:, 1]]
    ):
        raise ValueError("Expected complete same-predicate pairs")
    return indices


def counts(outputs, pairs, v):
    return {arm: audit(v, pairs, row[v], row[v + ".top"]) for arm, row in outputs.items()}


def effects(variants, groups):
    results = {}
    for a, b in (OUTCOME["primary"], *OUTCOME["secondary"]):
        left = variants[a]
        if b == "exchanged":
            results[f"{a}_vs_{b}"] = {
                "native": metrics.clustered_difference(
                    left["native"], left["swapped"], groups, OUTCOME["replicates"]
                )
            }
        else:
            results[f"{a}_vs_{b}"] = {
                key: metrics.clustered_difference(
                    left[key], variants[b][key], groups, OUTCOME["replicates"]
                )
                for key in ("native", "restricted", "ordered")
            }
    return results


def gates(readers, measured):
    target = CFG["primary_variant"]
    a, b = OUTCOME["primary"]
    measure = measured[f"{a}_vs_{b}"]["native"]
    return {
        "at_least_five_points": measure["difference"] >= 0.05,
        "interval_above_zero": measure["ci95"][0] > 0,
        "beats_shuffle": measured["mix_vs_scrambled"]["native"]["ci95"][0] > 0,
        "beats_exchange": measured["mix_vs_exchanged"]["native"]["ci95"][0] > 0,
        "both_readers": all(
            row[target][a]["free_both_orders_correct"] > row[target][b]["free_both_orders_correct"]
            for row in readers.values()
        ),
    }


def score():
    stamps, outputs = sealed()
    keys, panels = reference.truth()
    readers = {}
    variants = gpu.variants("test")
    for speaker in ps.SPEAKERS:
        panel = panels[speaker]
        if len(keys[speaker]) != SPEC["dataset"]["splits"]["test"]["rows"]:
            raise ValueError("Unexpected held cohort")
        rows = outputs[speaker]
        expand(rows, panel)
        pairs = subset(panel)
        readers[speaker] = {
            v: {k: rec["report"] for k, rec in counts(rows, pairs, v).items()} for v in variants
        }
    panel = metrics.Panel.merge([panels[s] for s in ps.SPEAKERS])
    pairs = subset(panel)
    groups = panel.predicates[pairs[:, 0]]
    if len(np.unique(groups)) != OUTCOME["predicate_clusters"]:
        raise ValueError("The matched question predicate inventory changed")
    combined = {
        arm: {key: np.concatenate([outputs[s][arm][key] for s in ps.SPEAKERS]) for key in rec}
        for arm, rec in outputs[ps.SPEAKERS[0]].items()
    }
    overall = {v: counts(combined, pairs, v) for v in variants}
    comparison = {v: effects(t, groups) for v, t in overall.items()}
    pooled = {v: {arm: rec["report"] for arm, rec in t.items()} for v, t in overall.items()}
    criteria = gates(readers, comparison[CFG["primary_variant"]])
    for v, t in pooled.items():
        for arm, report in t.items():
            for field in (
                "pairs",
                "native_individual",
                "both_orders_correct",
                "free_both_orders_correct",
                "free_both_orders_swapped",
            ):
                if report[field] != sum(s[v][arm][field] for s in readers.values()):
                    raise ValueError("Pooled and reader scores differ")
    data.save(
        "test",
        {
            "stamps": stamps,
            "pooled": pooled,
            "readers": readers,
            "comparisons": comparison,
            "gates": criteria,
            "passed": all(criteria.values()),
        },
    )
    print(criteria)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    stage = p.add_mutually_exclusive_group(required=True)
    stage.add_argument("--freeze", nargs=2, metavar=("STUDY", "JOB"))
    stage.add_argument("--score", action="store_true")
    args = p.parse_args()
    if args.freeze:
        study, job = args.freeze
        data.save(study + "_predictions", checked(study, job))
    else:
        score()
