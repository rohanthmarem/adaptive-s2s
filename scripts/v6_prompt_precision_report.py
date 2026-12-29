import argparse

import numpy as np

from scripts import run_v6_prompt_precision as job
from scripts import v6_prompt_precision_gpu as gpu
from scripts import v6_speech_prompt_report as previous

ps = job.ps
audio = previous.audio
metrics = previous.metrics
aligned = previous.aligned
baseline = previous.baseline
PRIMARY = previous.PRIMARY
PLAN = previous.PLAN


def compare(current, prior, *, required):
    for bank in (current, prior):
        if (
            set(bank) != {"lengths", "generated", "logp"}
            or bank["generated"].ndim != 2
            or len(bank["generated"]) != 15
            or bank["generated"].size == 0
            or bank["lengths"].shape != (15,)
            or bank["logp"].shape != (15, 5)
            or any(not np.isfinite(v).all() for v in bank.values())
        ):
            raise ValueError("Malformed paired precision check")
    if prior["generated"].shape != current["generated"].shape:
        raise ValueError("Greedy padding changed")
    same = (current["generated"] == prior["generated"]).all(1) & (
        current["lengths"] == prior["lengths"]
    )
    left = current["logp"].astype(float)
    right = prior["logp"].astype(float)
    delta = np.abs(left - right)

    def order(x):
        return (x[:, :, None] - x[:, None, :]) > metrics.MARGIN

    flips = int(np.count_nonzero(order(left) != order(right)))
    over = int(np.count_nonzero(delta > job.DESIGN["controls"]["max_abs_logp"]))
    ok = not flips and not over and bool(same.all())
    if required and not ok:
        raise ValueError("Unreproduced frozen decisions or log scores")
    return {
        "max_abs": float(delta.max()),
        "over": over,
        "flips": flips,
        "identical": int(same.sum()),
        "pass": ok,
    }


def matches(arrays, old):
    if set(arrays) != gpu.names() or set(old) != set(gpu.CONDITIONS):
        raise ValueError("Missing or extra prompt condition")
    result = {
        "direct": compare(arrays["initial.npz"], arrays["old_bridge.npz"], required=True),
        "cached": {},
        "repeat": {},
        "sensitivity": {},
    }
    for key in gpu.CONDITIONS:
        current = arrays[key + ".npz"]
        fixed = arrays["cached_" + key + ".npz"]
        result["cached"][key] = compare(fixed, old[key], required=True)
        result["repeat"][key] = compare(current, arrays["repeat_" + key + ".npz"], required=True)
        result["sensitivity"][key] = compare(
            current, fixed, required=key in ("zero", "text", "pooled")
        )
    return result


def audit_trace(data, samples):
    if set(data) != set(samples):
        raise ValueError("Changed batch observation sets")
    keys = {"size", "values", "float_changed", "half_changed", "max_abs"}
    for name, expected in samples.items():
        for row, n in zip(data[name], expected, strict=True):
            if (
                set(row) != keys
                or any(type(row[k]) is not int for k in keys - {"max_abs"})
                or row["size"] != n
                or row["values"] != n * 8 * 1024
                or not 0 <= row["half_changed"] <= row["float_changed"] <= row["values"]
                or not np.isfinite(row["max_abs"])
                or row["max_abs"] < 0
                or (row["max_abs"] == 0) != (row["float_changed"] == 0)
            ):
                raise ValueError("Invalid acoustic rounding observations")


def checked(run):
    record = job.outputs(run)
    root = job.folder(run)
    prior = job.prior
    old = prior.outputs(job.DESIGN["job"])
    if any(
        old[k] != record[k]
        for k in ("unchanged", "layout", "targets", "versions", "parameters", "basis")
    ):
        raise ValueError("Trainable state or inference environment changed")
    manifest = prior.data.read(prior.data.INPUTS)
    cfg = gpu.previous.settings(PLAN, prior.parent.settings(), manifest)
    held = gpu.native.cross(
        gpu.native.load(prior.data.path("test").parent, manifest["files"]["test"], "test", cfg)
    )
    groups = gpu.geometry(held, cfg)
    sizes = {k: [len(b) for b in v] for k, v in groups.items()}
    audit_trace(
        record["diagnostics"], sizes | {"probes": job.DESIGN["controls"]["probe_errors_only"]}
    )
    banks = {}
    for k, sha in record["outputs"].items():
        if (root / k).is_symlink():
            raise ValueError("Unexpected symbolic link in prediction bank")
        arrays = audio.load(root / k, sha)
        previous.prior.validate(arrays, 15, 5, cfg["pad"], cfg["stops"], cfg["max_new_tokens"])
        if k.endswith(("zero.npz", "text.npz")):
            previous.invariant(arrays, np.repeat(np.arange(3), 5))
        banks[k] = arrays
    cached = {
        k: audio.load(job.folder(old["job"]) / (k + ".npz"), old["outputs"][k + ".npz"])
        for k in gpu.CONDITIONS
    }
    comparisons = matches(banks, cached)
    template = previous.replay_grid(root, record, previous.ancestor())
    rows = np.arange(3, dtype=np.int64)
    reference = previous.ancestor()
    grid = audio.load(
        previous.centroid_job.folder(reference["job"]) / "grid.npz",
        reference["outputs"]["grid.npz"],
    )
    direct = previous.reproduce(
        banks["old_bridge.npz"], grid, rows, np.asarray(template["rows"], dtype=np.int64)
    )
    return record | {
        "matches": comparisons,
        "template_replay": template,
        "legacy_replay": direct,
        "epochs": {k: v["epoch"] for k, v in old["arms"].items()},
    }


def gate(dynamic, fixed):
    both = dynamic["gate"]["passed"] and fixed["gate"]["passed"]
    return {
        "passed": both,
        "confirmatory": False,
        "promote": False,
        **{
            k: both and dynamic["gate"][k] and fixed["gate"][k]
            for k in ("larger", "specificity", "initialization")
        },
    }


def freeze(run):
    if job.PREDICTIONS.exists():
        raise FileExistsError("Precision trial already sealed")
    record = checked(run)
    ps.write_json(job.PREDICTIONS, record)
    print("sealed", record["job"], len(record["outputs"]), record["template_replay"])


def summarize(record, packet, reference, prefix):
    stamp = baseline.scale.base()
    folder, earlier, _ = previous.tuned.reference("small", stamp)
    untuned = audio.load(folder / "text.npz", earlier["outputs"]["text.npz"])["logp"]
    tokenizer, panel, counts, levels = previous.prior.held_panel(stamp)
    root = job.folder(record["job"])
    truth = previous.native.targets(panel, packet["rows"], 3)
    mapped = previous.routes(packet, truth)
    if len(truth) != PLAN["evaluation"]["reused_clips"]:
        raise ValueError("Incomplete test panel")
    decoded = {}
    crosses = {}
    for arm in gpu.CONDITIONS:
        key = prefix + arm + ".npz"
        arrays = audio.load(root / key, record["outputs"][key])
        texts, limits = previous.translations(arrays, tokenizer.decode, stamp["stops"])
        decoded[arm] = texts, np.array(limits), arrays["logp"]
        crosses[arm] = previous.native.canonical(
            panel, packet["rows"], truth, texts, arrays["logp"]
        )
    rows = {}
    for name, (arm, index) in mapped.items():
        text, limited, logp = decoded[arm]
        predictions = [text[i] for i in index]
        rows[name] = metrics.grade(
            panel, predictions, logp[index], decoded["text"][2][index], counts, levels
        )
        rows[name]["unique"]["at_limit"] = int(limited[index].sum())
        if name in ("text", "zero") and any(
            z["both"] or z["free"] or z["direction"] or not z["same"] for z in rows[name]["primary"]
        ):
            raise ValueError("Constant arm changed with assigned code")
    frozen = baseline.read("small")
    old = baseline.result("small", frozen["job"])
    rows["legacy"] = previous.tuned.grade(
        old, frozen, "paired", untuned, panel, tokenizer, counts, levels, stamp["stops"]
    )
    arms = {k: metrics.aggregate(v) for k, v in rows.items()}
    if any(arm["primary"]["pairs"] != PLAN["evaluation"]["pairs"] for arm in arms.values()):
        raise ValueError("Changed test pairing")
    if arms["legacy"] != reference["arms"]["paired"]:
        raise ValueError("Previous smaller model did not reproduce")
    effects = {
        k: {
            part: metrics.compare(rows[PRIMARY][part], v[part])
            for part in ("primary", "expressive")
        }
        for k, v in rows.items()
        if k != PRIMARY
    }
    return {
        "arms": arms,
        "crosses": crosses,
        "effects": effects,
        "gate": previous.gate(arms, effects),
    }


def score():
    lock = ps.committed(job.PREDICTIONS)
    record = ps.checked(job.PREDICTIONS, lock)
    if checked(record["job"]) != record:
        raise ValueError("Precision trial inputs changed")
    stamp = aligned.freeze()
    packet = audio.load(aligned.CODES, stamp["sha"])
    earlier = baseline.receipt("small", "test")
    reference = job.prior.data.read(earlier)
    if (
        reference["lock"] != ps.committed(baseline.receipt("small", "predictions"))
        or metrics.CONFIG["seed"] != 2684
        or metrics.CONFIG["draws"] != 10000
    ):
        raise ValueError("Changed legacy validation or bootstrap")
    dynamic = summarize(record, packet, reference, "")
    cached = summarize(record, packet, reference, "cached_")
    original, codes, crosses = previous.details(record, packet)
    if (
        dynamic["arms"] != {k: metrics.aggregate(v) for k, v in original.items()}
        or dynamic["crosses"] != crosses
    ):
        raise ValueError("Mismatched legacy scoring implementation")
    return {
        "lock": lock,
        "design": record["plan"],
        "readout": ps.committed(aligned.READOUT),
        "reference": ps.digest(earlier),
        "first_rejection": ps.committed(job.STOP),
        "status": job.DESIGN["scope"],
        "dynamic": dynamic,
        "cached": cached,
        "gate": gate(dynamic, cached),
        "epochs": record["epochs"],
        "codes": codes,
        "matches": record["matches"],
        "template_replay": record["template_replay"],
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
        result = score()
        if args.verify:
            if result != job.prior.data.read(job.RESULTS):
                raise ValueError("Transferred prompt scores changed")
        else:
            ps.write_json(job.RESULTS, result)
        print(
            "verified" if args.verify else "scored",
            result["gate"]["passed"],
            result["gate"]["larger"],
        )
