import argparse
import re

import numpy as np
import torch

from inkling_duplex.affect_tokens import AffectTokens
from scripts import run_v6_native_code as job
from scripts import run_v6_reply_lora as baseline
from scripts import v6_native_code_gpu as gpu
from scripts import v6_native_code_map as aligned
from scripts import v6_prosem as ps
from scripts import v6_prosem_audio as audio
from scripts import v6_reply_lora_report as tuned
from scripts import v6_reply_metrics as metrics
from scripts import v6_reply_report as prior
from scripts.v6_translate_report import invariant, translations

PLAN = job.data.PLAN
PRIMARY = PLAN["evidence"]["primary"]
READERS = PLAN["evidence"]["readers"]


def gate(arms, effects):
    protocol = PLAN["evaluation"]
    rule = protocol["conditions"]
    focus = arms[PRIMARY]
    checks = {}
    controls = rule["targets"]
    comparators = protocol["bigger_claim_requires_previous_and_same_conditions_versus"]
    for arm in controls + comparators:
        trial = effects[arm]["primary"]
        conditions = {}
        for key in ("both", "free"):
            m = trial[key]
            conditions[key] = m["delta"] >= rule[key + "_delta"] and m["interval"][0] > 0
            wins = sum(row[key] > arms[arm]["script"][k][key] for k, row in focus["script"].items())
            conditions[key + "_scripts"] = wins >= rule["improved_scenarios_minimum"]
        checks[arm] = conditions
    passed = all(all(checks[k].values()) for k in controls)
    return {
        "checks": checks,
        "passed": passed,
        "larger": passed and all(all(checks[k].values()) for k in comparators),
        "confirmatory": False,
        "promote": False,
    }


def verify_fit(root, record, cfg, arm):
    meta = record["arms"][arm]
    scores = np.load(root / f"{arm}_dev.npy", allow_pickle=False)
    losses = prior.cost(scores, cfg["beta"], cfg["nll_weight"])
    n = cfg["examples"]["train"][1]
    epochs = cfg["epochs"]
    train = meta["training"]
    swaps = [
        int(gpu.base.exchange(n, k, cfg["seed"]).sum()) if arm == "reverse" else 0
        for k in range(1, epochs + 1)
    ]
    weights = torch.load(root / f"{arm}.pt", map_location="cpu", weights_only=True)
    table = AffectTokens.restore(weights)
    if (
        scores.dtype != np.float32
        or scores.shape != (epochs, 4 * record["dev_pairs"])
        or meta["epoch"] != int(losses.argmin()) + 1
        or len(meta["validation"]) != epochs
        or not np.allclose(meta["validation"], losses, atol=1e-7, rtol=0)
        or len(train) != epochs
        or not np.isfinite(train).all()
        or min(train) < 0
        or meta["swaps"] != swaps
        or meta["parameters"] != table.trainable
        or table.trainable != cfg["parameters"]
        or table.rms != meta["rms"]
        or meta["initial"] != record["wiring"]["before"]
        or not 0 <= meta["replay_error"] <= 1e-5
        or meta["greedy_identical"] is not True
    ):
        raise ValueError("Delivery fit or validation replay did not reproduce")


def audit(root, record, plan, manifest):
    cfg = gpu.settings(plan, manifest)
    checks = record["wiring"]
    names = plan["test_bank"]["conditions"]
    n = cfg["prompts"] * len(plan["labels"])
    required = {k + ".npz" for k in names} | {
        k + ext for k in gpu.ARMS for ext in (".pt", "_dev.npy")
    }
    if (
        set(record["outputs"]) != required
        or set(record["arms"]) != set(gpu.ARMS)
        or any(ps.digest(root / k) != v for k, v in record["outputs"].items())
        or not 0 <= checks["final"] < checks["initial"]
        or not checks["reset"]
        or checks["pairs"] != cfg["wiring"]["pairs"]
        or checks["steps"] != cfg["wiring"]["steps"]
        or not all(
            re.fullmatch("[0-9a-f]{64}", k)
            for k in (checks["before"], checks["after"], record["frozen"])
        )
        or checks["before"] == checks["after"]
        or record["crosses"] != n
        or record["dev_pairs"]
        != cfg["examples"]["val"][0] - plan.get("cohort", {}).get("val", {}).get("scripts", 1)
    ):
        raise ValueError("Incomplete prediction or invalid smoke test")
    expected_scale = record["arms"]["direct"]["rms"]
    from scripts import v6_native_seed_check as replay

    if record.get("job") == replay.PLAN["run"]:
        computed = replay.initial_hash(record, cfg)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg["seed"])
            initial = AffectTokens(cfg["embedding_dimension"], expected_scale)
            computed = gpu.audit.model_hash(initial)
    if computed != checks["before"]:
        raise ValueError("Incorrect initial affect vectors")
    for arm in names:
        key = arm + ".npz"
        predictions = audio.load(root / key, record["outputs"][key])
        prior.validate(
            predictions, n, len(plan["labels"]), cfg["pad"], cfg["stops"], cfg["max_new_tokens"]
        )
        if arm in gpu.ARMS:
            verify_fit(root, record, cfg, arm)
            if record["arms"][arm]["rms"] != expected_scale:
                raise ValueError("Mismatched vector normalization")
        else:
            invariant(predictions, np.repeat(np.arange(cfg["prompts"]), len(plan["labels"])))


def checked(run):
    record = job.outputs(run)
    manifest = job.data.read(job.data.INPUTS)
    audit(job.folder(run), record, PLAN, manifest)
    return record


def freeze(run):
    if job.PREDICTIONS.exists():
        raise FileExistsError("Predictions already sealed")
    record = checked(run)
    ps.write_json(job.PREDICTIONS, record)
    print("sealed", record["job"], len(record["outputs"]), record["crosses"])


def routes(packet, truth, n):
    names = [*READERS, *(key + "_closed" for key in READERS)]
    if (
        set(packet) != {"rows", "permuted", *names}
        or not len(truth)
        or truth.ndim != 1
        or any(v.dtype != np.int64 or v.shape != truth.shape for v in (*packet.values(), truth))
    ):
        raise ValueError("Missing choices or row assignments")
    width = len(PLAN["labels"])
    rows = packet["rows"]
    donors = packet["permuted"]
    if (
        not np.array_equal(np.unique(rows), np.arange(n))
        or not np.array_equal(donors, aligned.permutation(rows))
        or any(v.min() < 0 or v.max() >= width for v in [truth, *(packet[k] for k in names)])
    ):
        raise ValueError("Expected registered script donors and valid cue indices")
    offset = width * rows
    primary = packet[PRIMARY]
    result = {name: ("direct", offset + packet[name]) for name in names}
    for arm in PLAN["test_bank"]["conditions"][1:]:
        result[arm] = (arm, offset + primary)
    return result | {
        "oracle": ("direct", offset + truth),
        "permuted": ("direct", offset + primary[donors]),
    }


def targets(panel, rows, n):
    if len(rows) != len(panel["clips"]):
        raise ValueError("Missing prompt identity")
    scripts = {}
    gold = {}
    truth = []
    for clip, group in zip(panel["clips"], rows, strict=True):
        name = clip["script_id"]
        if scripts.setdefault(group, name) != name:
            raise ValueError("Shared index for distinct scenarios")
        code = PLAN["labels"].index(clip["delivery"])
        reply = clip["target_reply"]
        if gold.setdefault((group, code), reply) != reply or reply not in panel["choices"][name]:
            raise ValueError("Ambiguous reference")
        truth.append(code)
    if (
        set(scripts) != set(range(n))
        or len(set(scripts.values())) != n
        or len(gold) != n * len(PLAN["labels"])
    ):
        raise ValueError("Missing scenario or condition")
    return np.array(truth, dtype=np.int64)


def canonical(panel, rows, truth, texts, scores):
    width = len(PLAN["labels"])
    keep = {}
    for i, (row, code) in enumerate(zip(rows, truth, strict=True)):
        keep.setdefault(width * int(row) + int(code), i)
    if set(keep) != set(range(len(texts))) or scores.shape != (len(texts), width):
        raise ValueError("Expected an exhaustive prompt and affect grid")
    exact = ranked = free = 0
    for index, i in keep.items():
        clip = panel["clips"][i]
        answer = clip["target_reply"]
        options = panel["choices"][clip["script_id"]]
        col = options.index(answer)
        lexical = np.array([metrics.chrf(texts[index], s) for s in options])
        free += int(lexical[col] - np.delete(lexical, col).max() > metrics.MARGIN)
        ranked += int(
            float(scores[index, col]) - float(np.delete(scores[index], col).max()) > metrics.MARGIN
        )
        exact += int(texts[index] == answer)
    return {
        "crosses": len(texts),
        "scripts": len(set(rows)),
        "free": free,
        "ranked": ranked,
        "exact": exact,
    }


def details(record, packet):
    stamp = baseline.scale.base()
    folder, earlier, _ = tuned.reference("small", stamp)
    untuned = audio.load(folder / "text.npz", earlier["outputs"]["text.npz"])["logp"]
    tokenizer, panel, counts, levels = prior.held_panel(stamp)
    root = job.folder(record["job"])
    n = PLAN["test_bank"]["rows"]
    truth = targets(panel, packet["rows"], n)
    mapped = routes(packet, truth, n)
    if len(truth) != PLAN["evaluation"]["reused_clips"]:
        raise ValueError("Incomplete test panel")
    decoded = {}
    canonical_scores = {}
    for arm in PLAN["test_bank"]["conditions"]:
        key = arm + ".npz"
        arrays = audio.load(root / key, record["outputs"][key])
        texts, limits = translations(arrays, tokenizer.decode, stamp["stops"])
        decoded[arm] = texts, np.array(limits), arrays["logp"]
        canonical_scores[arm] = canonical(panel, packet["rows"], truth, texts, arrays["logp"])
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
                raise ValueError("Native reply result changed")
        else:
            ps.write_json(job.RESULTS, result)
        print(
            "verified" if args.verify else "scored",
            result["gate"]["passed"],
            result["gate"]["larger"],
        )
