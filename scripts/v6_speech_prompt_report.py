import argparse
import re

import numpy as np
import torch

from scripts import run_v6_reply_lora as baseline
from scripts import run_v6_speech_centroids as centroid_job
from scripts import run_v6_speech_prompt as job
from scripts import v6_native_code_map as aligned
from scripts import v6_native_code_report as native
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_lora_report as tuned
from scripts import v6_reply_metrics as metrics
from scripts import v6_reply_report as prior
from scripts import v6_speech_centroids_gpu as centroid_gpu
from scripts import v6_speech_prompt_gpu as gpu
from scripts.v6_translate_report import invariant, translations

PLAN = job.PLAN
PRIMARY = PLAN["evidence"]["primary"]
READERS = PLAN["evidence"]["readers"]


COMPARISONS = [
    *PLAN["evaluation"]["conditions"]["targets"],
    *PLAN["evaluation"]["bigger_claim_requires_previous_and_same_conditions_versus"],
    "shared",
    "pooled",
]


def gate(arms, effects):
    protocol = PLAN["evaluation"]
    rule = protocol["conditions"]
    focus = arms[PRIMARY]
    checks = {}
    for arm in COMPARISONS:
        conditions = {}
        for key in ("both", "free"):
            metric = effects[arm]["primary"][key]
            conditions[key] = metric["delta"] >= rule[key + "_delta"] and metric["interval"][0] > 0
            wins = sum(row[key] > arms[arm]["script"][k][key] for k, row in focus["script"].items())
            conditions[key + "_scripts"] = wins >= rule["improved_scenarios_minimum"]
        checks[arm] = conditions
    checks["quality"] = {
        k: focus["unique"][k] <= arms["legacy"]["unique"][k] for k in ("empty", "at_limit")
    }

    def accepted(keys):
        return all(all(checks[k].values()) for k in keys)

    passed = accepted([*rule["targets"], "quality"])
    return {
        "checks": checks,
        "passed": passed,
        "larger": passed
        and accepted(protocol["bigger_claim_requires_previous_and_same_conditions_versus"]),
        "specificity": passed and accepted(["shared"]),
        "initialization": passed and accepted(["pooled"]),
        "confirmatory": False,
        "promote": False,
    }


def routes(packet, truth):
    native.routes(packet, truth, PLAN["test_bank"]["rows"])
    offset = len(PLAN["labels"]) * packet["rows"]
    primary = packet[PRIMARY]
    return {
        **{
            key: ("transfer", offset + packet[key])
            for name in READERS
            for key in (name, name + "_closed")
        },
        **{arm: (arm, offset + primary) for arm in PLAN["test_bank"]["conditions"][1:]},
        "oracle": ("transfer", offset + truth),
        "permuted": ("transfer", offset + primary[packet["permuted"]]),
    }


def reproduce(current, earlier, rows, previous):
    n = PLAN["test_bank"]["rows"]
    codes = len(PLAN["labels"])
    if (
        rows.ndim != 1
        or rows.shape != previous.shape
        or any(
            v.dtype != np.int64 or not np.array_equal(np.unique(v), np.arange(n))
            for v in (rows, previous)
        )
    ):
        raise ValueError("Invalid scenario index")
    first = np.unique(rows, return_index=True)[1]
    remap = previous[first]
    if not np.array_equal(remap[rows], previous):
        raise ValueError("Prompt alignment changed")
    indices = (codes * remap[:, None] + np.arange(codes)).ravel()
    for bank in (current, earlier):
        if (
            set(bank) != {"generated", "logp", "lengths"}
            or bank["generated"].ndim != 2
            or len(bank["generated"]) != n * codes
            or bank["lengths"].shape != (n * codes,)
            or bank["logp"].shape != (n * codes, codes)
            or not np.isfinite(bank["logp"]).all()
        ):
            raise ValueError("Incomplete prompt comparison")
    if any(not np.array_equal(current[k], earlier[k][indices]) for k in ("generated", "lengths")):
        raise ValueError("Greedy template answers differ")

    def decisions(x):
        margins = x[:, :, None] - x[:, None, :]
        return margins > metrics.MARGIN

    left = current["logp"].astype(float)
    right = earlier["logp"][indices].astype(float)
    error = float(np.abs(left - right).max())
    if error > 1e-5 or not np.array_equal(decisions(left), decisions(right)):
        raise ValueError("Template scores or ordering differ")
    return {"identical": len(indices), "error": error, "rows": remap.tolist()}


def load_slots(root, meta, arm, table):
    slots = np.load(root / f"{arm}_slots.npy", allow_pickle=False)
    if (
        slots.dtype != np.float32
        or slots.shape != tuple(table.source.shape)
        or not np.isfinite(slots).all()
    ):
        raise ValueError("Expected finite float32 speech prompts")
    values = torch.from_numpy(slots)
    if meta["slots"] != gpu.audit.hash_tensors([("slots", values)]) or not torch.allclose(
        values, table.values(), rtol=1e-6, atol=1e-7
    ):
        raise ValueError("Materialized prompts differ from selection")
    return values


def check_fit(root, record, cfg, arm):
    meta = record["arms"][arm]
    scores = np.load(root / f"{arm}_dev.npy", allow_pickle=False)
    losses = prior.cost(scores, cfg["beta"], cfg["nll_weight"])
    pairs = cfg["examples"]["train"][1]
    epochs = cfg["epochs"]
    train = meta["training"]
    swaps = [
        int(gpu.native.base.exchange(pairs, k, cfg["seed"]).sum()) if arm == "reverse" else 0
        for k in range(1, epochs + 1)
    ]
    weights = torch.load(root / f"{arm}.pt", map_location="cpu", weights_only=True)
    table = gpu.SpeechPrompt.restore(weights)
    start = gpu.SpeechPrompt(table.source, arm)
    anchor = start.anchor()
    scale = anchor.norm(dim=-1)
    slots = load_slots(root, meta, arm, table)
    correction = (slots - anchor).norm(dim=-1)
    if (
        scores.dtype != np.float32
        or scores.shape != (epochs + 1, 4 * record["dev_pairs"])
        or meta["epoch"] != int(losses.argmin())
        or len(meta["validation"]) != epochs + 1
        or not np.allclose(meta["validation"], losses, atol=1e-7, rtol=0)
        or len(train) != epochs
        or not np.isfinite(train).all()
        or min(train) < 0
        or meta["swaps"] != swaps
        or meta["parameters"] != table.trainable
        or table.trainable != cfg["shared" if arm == "shared" else "parameters"]
        or table.variant != arm
        or not torch.isfinite(correction).all()
        or torch.any(correction > scale * (gpu.RADIUS + 1e-6))
        or gpu.audit.hash_tensors([("source", table.source)]) != record["basis"]
        or meta["selected"] != gpu.table_hash(table)
        or meta["initial"] != gpu.table_hash(start)
        or (arm != "shared" and meta["initial"] != record["wiring"]["before"])
        or (meta["epoch"] == 0) != (meta["initial"] == meta["selected"])
        or not 0 <= meta["replay_error"] <= 1e-5
        or meta["greedy_identical"] is not True
    ):
        raise ValueError("Fit, anchor or development replay differed")


def ancestor():
    digest = ps.committed(centroid_job.PREDICTIONS)
    if digest != PLAN["pins"][str(centroid_job.PREDICTIONS)]:
        raise ValueError("Changed reference centroid study")
    return ps.checked(centroid_job.PREDICTIONS, digest)


def replay_grid(root, record, reference):
    data = job.data
    source = data.source_language(data.corpus.read("inputs"), "test")
    payload, rows = data.unique_prompts(source)
    stamp = data.read(data.INPUTS)
    test = audio.load(data.path("test"), stamp["files"]["test"]["sha"])
    if set(payload) != set(test) or any(not np.array_equal(v, test[k]) for k, v in payload.items()):
        raise ValueError("Held script prompts changed")
    earlier = centroid_job.folder(reference["job"])
    grid = audio.load(earlier / "grid.npz", reference["outputs"]["grid.npz"])
    initial = audio.load(root / "initial.npz", record["outputs"]["initial.npz"])
    centroids = job.centroids
    table = centroid_gpu.table(centroids.ROOT, data.read(centroids.INPUTS)["table"])
    _, base = centroid_gpu.grid({k: torch.from_numpy(v).long() for k, v in source.items()}, table)
    return reproduce(initial, grid, rows, base.numpy() // len(PLAN["labels"]))


def audit(root, record, manifest):
    cfg = gpu.settings(PLAN, job.parent.settings(), manifest)
    checks = record["wiring"]
    names = gpu.conditions(PLAN)
    n = cfg["prompts"] * len(PLAN["labels"])
    required = {k + ".npz" for k in names} | {
        k + ext for k in gpu.VARIANTS for ext in (".pt", "_dev.npy", "_slots.npy")
    }
    previous = ancestor()
    if (
        set(record["outputs"]) != required
        or set(record["arms"]) != set(gpu.VARIANTS)
        or any(
            (root / k).is_symlink() or ps.digest(root / k) != v
            for k, v in record["outputs"].items()
        )
        or not 0 <= checks["final"] < checks["initial"]
        or not np.isfinite(checks["initial"])
        or checks["reset"] is not True
        or checks["pairs"] != cfg["wiring"]["pairs"]
        or checks["steps"] != cfg["wiring"]["steps"]
        or not all(
            re.fullmatch("[0-9a-f]{64}", k)
            for k in (checks["before"], checks["after"], record["basis"])
        )
        or checks["before"] == checks["after"]
        or record["crosses"] != n
        or record["dev_pairs"] != cfg["examples"]["val"][0] - PLAN["cohort"]["val"]["scripts"]
        or len(set(record["targets"])) != 96
        or any(record[k] != previous[k] for k in ("unchanged", "targets", "layout"))
    ):
        raise ValueError("Incomplete prompt trial, invalid reset or changed frozen decoder")
    for arm in names:
        key = arm + ".npz"
        predictions = audio.load(root / key, record["outputs"][key])
        prior.validate(
            predictions, n, len(PLAN["labels"]), cfg["pad"], cfg["stops"], cfg["max_new_tokens"]
        )
        if arm in gpu.VARIANTS:
            check_fit(root, record, cfg, arm)
        elif arm in ("zero", "text"):
            invariant(predictions, np.repeat(np.arange(cfg["prompts"]), len(PLAN["labels"])))
    return replay_grid(root, record, previous)


def checked(run):
    record = job.outputs(run)
    replay = audit(job.folder(run), record, job.data.read(job.data.INPUTS))
    return record | {"template_replay": replay}


def freeze(run):
    if job.PREDICTIONS.exists():
        raise FileExistsError("Predictions already sealed")
    record = checked(run)
    ps.write_json(job.PREDICTIONS, record)
    print("sealed", record["job"], len(record["outputs"]), record["crosses"])


def details(record, packet):
    stamp = baseline.scale.base()
    folder, earlier, _ = tuned.reference("small", stamp)
    untuned = audio.load(folder / "text.npz", earlier["outputs"]["text.npz"])["logp"]
    tokenizer, panel, counts, levels = prior.held_panel(stamp)
    root = job.folder(record["job"])
    n = PLAN["test_bank"]["rows"]
    truth = native.targets(panel, packet["rows"], n)
    mapped = routes(packet, truth)
    if len(truth) != PLAN["evaluation"]["reused_clips"]:
        raise ValueError("Incomplete test panel")
    decoded = {}
    canonical_scores = {}
    for arm in PLAN["test_bank"]["conditions"]:
        key = arm + ".npz"
        arrays = audio.load(root / key, record["outputs"][key])
        texts, limits = translations(arrays, tokenizer.decode, stamp["stops"])
        decoded[arm] = texts, np.array(limits), arrays["logp"]
        canonical_scores[arm] = native.canonical(
            panel, packet["rows"], truth, texts, arrays["logp"]
        )
    scores = {}
    changes = {}
    for name, (arm, index) in mapped.items():
        text, limited, logp = decoded[arm]
        outputs = [text[i] for i in index]
        base = decoded["text"][2][index]
        current = metrics.grade(panel, outputs, logp[index], base, counts, levels)
        current["unique"]["at_limit"] = int(limited[index].sum())
        if name in ("text", "zero") and any(
            row["both"] or row["direction"] or row["free"] or not row["same"]
            for row in current["primary"]
        ):
            raise ValueError("A constant prediction saw a delivery cue")
        scores[name] = current
        if name in packet:
            codes = packet[name]
            changes[name] = {
                "clips": len(codes),
                "correct": int((codes == truth).sum()),
                "unchanged": int((codes == codes[packet["permuted"]]).sum()),
                "fraction_unchanged": float((codes == codes[packet["permuted"]]).mean()),
            }
    frozen = baseline.read("small")
    old = baseline.result("small", frozen["job"])
    scores["legacy"] = tuned.grade(
        old, frozen, "paired", untuned, panel, tokenizer, counts, levels, stamp["stops"]
    )
    return scores, changes, canonical_scores


def score():
    lock = ps.committed(job.PREDICTIONS)
    record = ps.checked(job.PREDICTIONS, lock)
    if checked(record["job"]) != record:
        raise ValueError("Predictions differ from sealed crossed inference")
    stamp = aligned.freeze()
    packet = audio.load(aligned.CODES, stamp["sha"])
    earlier = baseline.receipt("small", "test")
    reference = job.data.read(earlier)
    if (
        reference["lock"] != ps.committed(baseline.receipt("small", "predictions"))
        or metrics.CONFIG["seed"] != 2684
        or metrics.CONFIG["draws"] != 10000
    ):
        raise ValueError("Previous evidence or resampling changed")
    rows, changes, crosses = details(record, packet)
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
        "lock": lock,
        "design": record["plan"],
        "readout": ps.committed(aligned.READOUT),
        "reference": ps.digest(earlier),
        "status": PLAN["status"],
        "arms": arms,
        "codes": changes,
        "crosses": crosses,
        "effects": effects,
        "gate": gate(arms, effects),
        "epochs": {k: v["epoch"] for k, v in record["arms"].items()},
        "replay": record["template_replay"],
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
            if result != job.data.read(job.RESULTS):
                raise ValueError("Transferred prompt scores changed")
        else:
            ps.write_json(job.RESULTS, result)
        print(
            "verified" if args.verify else "scored",
            result["gate"]["passed"],
            result["gate"]["larger"],
        )
