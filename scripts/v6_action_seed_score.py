from __future__ import annotations

import argparse
import re
from itertools import combinations

import numpy as np
import torch

from scripts import run_v6_action_seed as job
from scripts import v6_reply_report as prior
from scripts.v6_nv_hold import write_once
from scripts.v6_translate_metrics import chrf, words
from scripts.v6_translate_report import translations

data = job.data
worker = job.worker
ps = job.ps
D = data.CFG["decoding"]["margin"]
GRID = len(worker.seeds.AFFECTS)
SCENES = data.CFG["cohort"]["val"]["scripts"]
RULE = data.CFG["validation"]["gate"]


def validate_grid(arrays, cfg, zero):
    if set(arrays) != {"logp", "generated", "lengths"}:
        raise ValueError("Unexpected validation arrays")
    ids, n, lp = (arrays[k] for k in ("generated", "lengths", "logp"))
    limit = cfg["max_new_tokens"]
    if (
        ids.shape != (SCENES, GRID, limit)
        or ids.dtype != np.int32
        or n.shape != ids.shape[:2]
        or n.dtype != np.int32
        or lp.shape != (GRID, cfg["examples"]["val"][0])
        or lp.dtype != np.float32
        or not np.isfinite(lp).all()
        or (lp > 0).any()
        or zero
        and (not (ids == ids[:, :1]).all() or not (n == n[:, :1]).all() or not (lp == lp[:1]).all())
    ):
        raise ValueError("Unexpected validation grid or inconsistent zero control")
    for row in range(SCENES):
        prior.validate(
            {"generated": ids[row], "lengths": n[row], "logp": lp},
            GRID,
            lp.shape[1],
            cfg["pad"],
            cfg["stops"],
            limit,
        )


def verify_fit(root, record, cfg, name):
    meta = record["arms"][name]
    scores = np.load(root / f"{name}_dev.npy", allow_pickle=False)
    cost = prior.cost(scores, cfg["beta"], cfg["nll_weight"])
    n = cfg["examples"]["train"][1]
    epochs = cfg["epochs"]
    flags = [
        int(worker.native.base.exchange(n, k, cfg["seed"]).sum()) if name == "exchange" else 0
        for k in range(1, epochs + 1)
    ]
    export = torch.load(root / f"{name}.pt", map_location="cpu", weights_only=True)
    table = worker.seeds.AffectTokens.restore(export)
    if (
        scores.shape != (epochs, 4 * record["dev_pairs"])
        or scores.dtype != np.float32
        or meta["epoch"] != int(cost.argmin()) + 1
        or len(meta["validation"]) != epochs
        or not np.allclose(meta["validation"], cost, atol=1.0e-7, rtol=0)
        or len(meta["training"]) != epochs
        or not np.isfinite(meta["training"]).all()
        or min(meta["training"]) < 0
        or flags != meta["swaps"]
        or meta["parameters"] != table.trainable
        or cfg["parameters"] != table.trainable
        or table.rms != meta["rms"]
        or table.rms != record["arms"]["action"]["rms"]
        or not 0 <= meta["replay_error"] <= 1.0e-5
        or meta["greedy_identical"] is not True
    ):
        raise ValueError("Validation losses, checkpoint or reset failed to reproduce")


def audit(root, record, plan, stamp):
    cfg = worker.settings(plan, stamp)
    required = {n + ".npz" for n in worker.OUTPUTS} | {
        n + ext for n in worker.seeds.ARMS for ext in (".pt", "_dev.npy")
    }
    proof = record["wiring"]
    if (
        set(record["outputs"]) != required
        or set(record["arms"]) != set(worker.seeds.ARMS)
        or any(
            (root / k).is_symlink() or ps.digest(root / k) != v
            for k, v in record["outputs"].items()
        )
        or record["dev_pairs"] != cfg["examples"]["val"][0] - SCENES
        or record["crosses"] != SCENES * GRID
        or not 0 <= proof["final"] < proof["initial"]
        or proof["before"] == proof["after"]
        or proof["reset"] is not True
        or any(proof[k] != cfg["wiring"][k] for k in ("steps", "pairs"))
    ):
        raise ValueError("Incomplete receipt or failed update smoke check")
    starts = {k: v["initial"] for k, v in record["arms"].items()}
    if (
        starts["action"] != starts["exchange"]
        or starts["action"] != proof["before"]
        or len(set(starts.values())) != len(starts) - 1
        or any(
            not re.fullmatch("[0-9a-f]{64}", v)
            for v in (*starts.values(), record["frozen"], proof["after"])
        )
    ):
        raise ValueError("Mismatched response initializations")
    for arm in worker.seeds.ARMS:
        verify_fit(root, record, cfg, arm)
    for arm in worker.OUTPUTS:
        path = root / (arm + ".npz")
        validate_grid(data.audio.load(path, record["outputs"][path.name]), cfg, arm == "zero")


def checked(run):
    record = job.outputs(run)
    audit(job.folder(run), record, data.settings(), data.frozen())
    return record


def freeze(run):
    if data.PRED.exists() or data.RESULT.exists():
        raise FileExistsError("Validation already recorded")
    record = checked(run)
    write_once(data.PRED, record)
    print("sealed", run, len(record["outputs"]), record["crosses"])


def sources(panel, packet):
    clips = panel["clips"]
    rows, codes = data.keys(clips)
    if (
        set(packet) != {"rows", "oracle", "donors", "gated", "wide"}
        or any(v.dtype != np.int64 or v.shape != rows.shape for v in packet.values())
        or not np.array_equal(rows, packet["rows"])
        or not np.array_equal(codes, packet["oracle"])
        or not np.array_equal(data.roll(rows), packet["donors"])
        or any((x < 0).any() or (x >= GRID).any() for x in (packet["gated"], packet["wide"]))
    ):
        raise ValueError("Corrupt routing or speaker assignment")
    lookup = {}
    for clip, r, t in zip(clips, rows, codes, strict=True):
        reply = clip["target_reply"]
        if not reply.strip() or lookup.setdefault((int(r), int(t)), reply) != reply:
            raise ValueError("Unstable target")
    if len(set(lookup.values())) != len(lookup):
        raise ValueError("Ambiguous reference")
    for part in ("pairs", "expressive_pairs"):
        seen = set()
        for i, j in panel[part]:
            if (
                not 0 <= i < len(clips)
                or not 0 <= j < len(clips)
                or rows[i] != rows[j]
                or clips[i]["speaker"] != clips[j]["speaker"]
                or codes[i] == codes[j]
                or codes[j] == 0
                or (part == "pairs") != (codes[i] == 0)
                or (min(i, j), max(i, j)) in seen
            ):
                raise ValueError("Invalid contrast")
            seen.add((min(i, j), max(i, j)))
    return sorted(lookup), lookup


def comparison(left, right, a, b):
    x, y = left[a] - left[b], right[b] - right[a]
    return (int(x > D and y > D), int(x + y > D))


def totals(pairs, assignments, targets, scores, similar, normalized, swap=False):
    counts = dict.fromkeys(("pairs", "both", "direction", "free", "free_direction", "same"), 0)
    for i, j in pairs:
        a, b = targets[i], targets[j]
        u, v = assignments[i], assignments[j]
        if swap:
            u, v = v, u
        both, direction = comparison(scores[u], scores[v], a, b)
        free, free_direction = comparison(similar[u], similar[v], a, b)
        counts["pairs"] += 1
        counts["both"] += both
        counts["direction"] += direction
        counts["free"] += free
        counts["free_direction"] += free_direction
        counts["same"] += int(normalized[u] == normalized[v])
    return counts


def best(row, index, alternatives):
    return int(row[index] - max(row[j] for j in alternatives if j != index) > D)


def metrics(panel, packet, grid):
    keys, lookup = sources(panel, packet)
    text, limited, lp = grid
    rows = packet["rows"]
    scenes = np.unique(rows)
    shape = (len(scenes), GRID)
    if (
        text.shape != shape
        or limited.shape != shape
        or limited.dtype != bool
        or lp.shape != (GRID, len(keys))
        or not np.isfinite(lp).all()
        or (lp > 0).any()
    ):
        raise ValueError("Incomplete response grid")
    refs = [lookup[k] for k in keys]
    groups = [[j for j, (r, _) in enumerate(keys) if r == scene] for scene in scenes]
    if any(len(ids) < 2 or keys[ids[0]][1] != 0 for ids in groups):
        raise ValueError("Missing neutral or expressive control")
    targets = [keys.index((r, t)) for r, t in zip(rows, packet["oracle"], strict=True)]
    scores = lp.astype(float)
    normalized = {(r, t): tuple(words(text[r, t])) for r in scenes for t in range(GRID)}
    lexical = {(r, t): [chrf(text[r, t], s) for s in refs] for r, t in normalized}
    ranks = {(r, t): scores[t] for r, t in normalized}
    language = totals(
        [p for ids in groups for p in combinations(ids, 2)],
        keys,
        list(range(len(keys))),
        ranks,
        lexical,
        normalized,
    )
    routes = {}
    for route in data.CFG["validation"]["routes"]:
        if route == "permuted_gated":
            input_codes = packet["gated"][packet["donors"]]
        else:
            input_codes = packet["gated" if route == "swapped_gated" else route]
        ids = list(zip(rows.tolist(), input_codes.tolist(), strict=True))
        swapped = route == "swapped_gated"

        def count(pairs, ids=ids, swapped=swapped):
            return totals(pairs, ids, targets, ranks, lexical, normalized, swapped)

        routes[route] = {
            "primary": count(panel["pairs"]),
            "expressive": count(panel["expressive_pairs"]),
            "scripts": {
                str(i): count([p for p in panel["pairs"] if rows[p[0]] == i]) for i in scenes
            },
        }
        if not swapped:
            observations = dict.fromkeys(
                ("recognized", "top", "nearest", "exact", "empty", "truncated"), 0
            )
            for key, j in zip(ids, targets, strict=True):
                options = groups[key[0]]
                observations["recognized"] += int(key == keys[j])
                observations["top"] += best(ranks[key], j, options)
                observations["nearest"] += best(lexical[key], j, options)
                observations["exact"] += int(text[key] == refs[j])
                observations["empty"] += int(not text[key].strip())
                observations["truncated"] += int(limited[key])
            routes[route]["clips"] = observations | {"total": len(ids)}
    return {
        "routes": routes,
        "language": language | {"targets": len(keys)},
        "grid": {
            "responses": text.size,
            "empty": sum(not x.strip() for x in text.flat),
            "truncated": int(limited.sum()),
        },
    }


def gate(result):
    def get(key):
        arm, group = key.split(".")
        return result[arm]["routes"][group]

    primary = get(RULE["primary"])
    counts = result["action"]["grid"]
    checks = {"complete": counts["empty"] == counts["truncated"] == 0}
    for key in RULE["contrast"]:
        control = get(key)
        for measure in ("both", "free"):
            checks[key + "." + measure] = (
                primary["primary"][measure] > control["primary"][measure]
                and set(primary["scripts"]) == set(control["scripts"])
                and all(
                    v[measure] >= control["scripts"][i][measure]
                    for i, v in primary["scripts"].items()
                )
            )
    return {"checks": checks, "passed": all(checks.values()), "promote": False}


def decode(path, digest, tokenizer, stops):
    values = data.audio.load(path, digest)
    text, limited = translations(
        {
            "generated": values["generated"].reshape(SCENES * GRID, -1),
            "lengths": values["lengths"].flatten(),
        },
        tokenizer.decode,
        stops,
    )
    return np.reshape(text, (SCENES, GRID)), np.reshape(limited, (SCENES, GRID)), values["logp"]


def score():
    from transformers import AutoTokenizer

    saved = data.source.read(data.PRED)
    if saved != checked(saved["job"]):
        raise ValueError("Changed validation outputs")
    stamp = data.frozen()
    packet = data.audio.load(data.ROUTES, stamp["local"]["sha"])
    panel = data.corpus.panels()["val"]
    if (
        data.corpus.fingerprint(panel) != data.corpus.read("inputs")["inputs"]["val"]["order"]
        or data.corpus.describe(panel) != data.CFG["cohort"]["val"]
    ):
        raise ValueError("Changed validation assignments")
    tok = AutoTokenizer.from_pretrained(data.replies.qd.TOKENIZER, local_files_only=True)
    keys, lookup = sources(panel, packet)
    values = data.audio.load(data.source.path("val"), stamp["files"]["val"]["sha"])
    if values["codes"].tolist() != [t for _, t in keys] or any(
        tok.decode([int(x) for x in ids if x not in stamp["stops"]]) != lookup[k]
        for k, ids in zip(keys, values["target"], strict=True)
    ):
        raise ValueError("Changed reply or candidate order")
    root = job.folder(saved["job"])
    results = {}
    for arm in worker.OUTPUTS:
        path = root / (arm + ".npz")
        grid = decode(path, saved["outputs"][path.name], tok, stamp["stops"])
        results[arm] = metrics(panel, packet, grid)
        if results[arm]["language"]["pairs"] != data.CFG["training"]["examples"]["val"][1]:
            raise ValueError("Incomplete unique contrasts")
    return {
        "plan": ps.committed(data.PLAN),
        "inputs": ps.committed(data.INPUTS),
        "predictions": ps.committed(data.PRED),
        "scorer": ps.committed(job.REPORT),
        "cohort": data.CFG["cohort"]["val"],
        "arms": results,
        "gate": gate(results),
    }


def main():
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--freeze")
    task.add_argument("--score", action="store_true")
    task.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.freeze:
        freeze(args.freeze)
        return
    result = score()
    if args.score:
        write_once(data.RESULT, result)
    elif data.source.read(data.RESULT) != result:
        raise ValueError("Changed validation scores")
    print("scored" if args.score else "verified", len(result["arms"]), result["gate"]["passed"])


if __name__ == "__main__":
    main()
