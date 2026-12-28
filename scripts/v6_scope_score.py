import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts import run_v6_scope as runner
from scripts import v6_scope_gpu as job
from scripts import v6_scope_lock as lock
from scripts import v6_scope_source as source
from scripts.v6_cache import digest, save
from scripts.v6_nv_hold import write_once
from scripts.v6_prosem import committed as signature
from scripts.v6_rav_ratings_data import committed

RESULT = lock.LOCK.with_name("scope_inference_test.json")
PROGRAM = Path("scripts/v6_scope_score.py")


def audit(item):
    answer = item["A"]
    focus, alternative = int(item["focus"]), int(item["alternative"])
    word = item["S1"].split()
    if (
        answer not in ("A", "B", "C")
        or focus not in (1, 2)
        or alternative not in (1, 2)
        or item["logic"] not in ("NEG", "POS")
        or len(word) != 5
        or [i for i, w in enumerate(word) if w.isupper()] != [focus + 2]
    ):
        raise ValueError("Invalid focus or answer metadata")
    logical = "B" if alternative != focus else ("A" if item["logic"] == "NEG" else "C")
    return "ABC".index(answer), focus + 2, logical == answer


def key(name, words):
    spec = source.COHORTS[name]
    table = source.roster(source.speech.HOME / "assets.json", False)
    raw = []
    for i in range(1, spec["files"] + 1):
        filename = f"data/stimuli/{spec['group']}{i}.json"
        raw.extend(json.loads(source.payload(source.ROOT, filename, table[filename], False)))
    if [source.unmarked(item) for item in raw] != words:
        raise ValueError("Unverified release or transcript order")
    y, position, verified = zip(*(audit(item) for item in raw), strict=True)
    return np.array(y), np.array(position), int(len(y) - sum(verified))


def oracle(position):
    if position.ndim != 1 or not len(position) or not np.isin(position, [3, 4]).all():
        raise ValueError("Expected reference focus on recipient or object")
    x = np.eye(5, dtype=np.float32)[position] * 3.25
    return x - x.mean(1, keepdims=True)


def answers(pred, gold, valid, choices):
    return (pred["token"] == np.asarray(choices)[gold]) & valid, (
        pred["abc"].argmax(1) == gold
    ) & valid


def pairs(words):
    rows = defaultdict(list)
    for idx, row in enumerate(words):
        rows[row].append(idx)
    if any(len(v) > 2 for v in rows.values()):
        raise ValueError("Unexpected repeated word sets")
    return np.asarray([v for v in rows.values() if len(v) == 2], np.int64).reshape(-1, 2)


def matched(groups, ok, valid, gold, logits):
    a, b = groups.T
    different = gold[a] != gold[b]
    complete = valid[a] & valid[b]
    both = ok[a] & ok[b] & complete
    scores = logits.astype(np.float64)
    margin = (scores[a, gold[a]] - scores[a, gold[b]]) + (scores[b, gold[b]] - scores[b, gold[a]])
    eligible = complete & different
    wins = int(((margin > 0) & eligible).sum())
    ties = int(((margin == 0) & eligible).sum())
    n = int(different.sum())
    return {
        "pairs": len(groups),
        "changed": n,
        "invalid": int((~complete).sum()),
        "both": int(both.sum()),
        "equal_both": int((both & ~different).sum()),
        "changed_both": int((both & different).sum()),
        "signed_wins": wins,
        "signed_ties": ties,
        "signed_losses": int(((margin < 0) & eligible).sum()),
        "assignment": (wins + ties / 2) / n if n else None,
    }


def resamples(words, cfg):
    names = [w[0] for w in words]
    labels = {s: i for i, s in enumerate(dict.fromkeys(names))}
    k = len(labels)
    rng = np.random.default_rng(cfg["seed"])
    frequency = rng.multinomial(k, np.full(k, 1 / k), size=cfg["n"])
    weights = frequency[:, [labels[s] for s in names]]
    return weights / weights.sum(1, keepdims=True)


def interval(values, weight, cfg):
    distribution = weight @ np.asarray(values, dtype=np.float64)
    lo, hi = np.quantile(distribution, cfg["interval"])
    return {"mean": float(np.mean(values)), "lo": float(lo), "hi": float(hi)}


def decision(diff, both, gate):
    def clear(names, gain):
        return all(
            diff[name]["mean"] >= gain and diff[name]["lo"] > gate["lower_bound_gt"]
            for name in names
        )

    main = both >= gate["minimum_both"] and clear(gate["gain_vs_each"], gate["min_gain"])
    larger = main and clear(("guided_medium232", "wide", "signal", "wide_static"), 0.03)
    return {"primary": main, "larger": larger}


def report(name, plan, archive, vectors, words, fields):
    y, where, exceptions = fields
    spec = plan["evaluation"]
    choices = plan["frozen"]["choices"]
    cfg = spec["uncertainty"]
    weight = resamples(words, cfg)
    groups = pairs(words)
    if len(groups) != source.COHORTS[name]["repeated_both"]:
        raise ValueError("Matched transcript coverage changed")
    valid = vectors["valid"]
    primary = spec["primary"]
    base = archive[primary, name]
    reference = answers(base, y, valid, choices)[0]
    results, diff = {}, {}
    for arm in [*lock.arms(plan), "oracle"]:
        predictions = archive[arm, name]
        signal = oracle(where) if arm == "oracle" else vectors[arm]
        native, forced = answers(predictions, y, valid, choices)
        inside = np.isin(predictions["token"], choices)
        wrong = reference.astype(np.int64) - native
        results[arm] = {
            "correct": int(native.sum()),
            "forced_correct": int(forced.sum()),
            "invalid_answer": int((~inside).sum()),
            "accuracy": interval(native, weight, cfg),
            "letter_frequencies": [int((predictions["token"] == v).sum()) for v in choices],
            "different_token_vs_primary": int((base["token"] != predictions["token"]).sum()),
            "matched": matched(groups, native, valid, y, predictions["abc"]),
            "forced_matched": matched(groups, forced, valid, y, predictions["abc"]),
            "focus_peak": int(((signal.argmax(1) == where) & valid).sum()),
            "focus_final_two": int(
                (
                    (signal[:, 3:].argmax(1) + 3 == where) & (signal[:, 3] != signal[:, 4]) & valid
                ).sum()
            ),
            "tied_final_two": int((signal[:, 3] == signal[:, 4]).sum()),
            "primary_only": int((wrong == 1).sum()),
            "this_only": int((wrong == -1).sum()),
        }
        diff[arm] = interval(wrong, weight, cfg)
    unchanged = np.all(vectors[primary] == vectors["shuffled"], axis=1)
    membership = defaultdict(list)
    for i, (first, _) in enumerate(words):
        membership[first].append(i)
    return {
        "n": len(words),
        "premises": len(membership),
        "missing_audio": int((~valid).sum()),
        "answers": np.bincount(y, minlength=3).tolist(),
        "logic_exceptions": exceptions,
        "unchanged_after_shuffle": int(unchanged.sum()),
        "unchanged_groups": sum(bool(unchanged[g].all()) for g in membership.values()),
        "rows": results,
        "delta": diff,
    }


def replicas(archive, plan, panels):
    proof = source.verified()
    table = source.roster(source.speech.HOME / "assets.json", False)
    ids = {table[k]["sha"]: i for i, k in enumerate(source.clips("main"))}
    pairs = [
        (ids[table[k]["sha"]], j)
        for j, k in enumerate(source.clips("repeat"))
        if table[k]["sha"] in ids
    ]
    if len(pairs) != proof["coverage"]["main_repeat"]:
        raise ValueError("Unexpected recording duplicates")
    a, b = np.array(pairs).T
    if not np.array_equal(panels["main"][0][a], panels["repeat"][0][b]):
        raise ValueError("Repeated words give different tokens")
    diagnostics = {}
    for arm in lock.arms(plan):
        if arm == "shuffled":
            continue
        x = archive[arm, "main"]
        y = archive[arm, "repeat"]
        diagnostics[arm] = {
            "token_disagreements": int((x["token"][a] != y["token"][b]).sum()),
            "max_letter_logit_error": float(np.max(np.abs(x["abc"][a] - y["abc"][b]))),
            "max_cue_error": float(
                np.max(np.abs(panels["main"][1][arm][a] - panels["repeat"][1][arm][b]))
            ),
        }
    return {"rows": len(pairs), "aligned": diagnostics}


def run(mode):
    archive, inputs = lock.locked()
    plan = runner.spec()
    proof = {"lock": signature(lock.LOCK), "reader": signature(PROGRAM), "oracle": {}}
    model = None
    panels = {}
    for name, (ids, vectors) in inputs.items():
        words = source.transcript(name)
        fields = key(name, words)
        signal = oracle(fields[1])
        marker = {
            "lock": proof["lock"],
            "reader": proof["reader"],
            "tokens": lock.identity(ids),
            "part": name,
            "oracle": lock.identity(signal),
        }
        path = lock.ROOT / "diagnostic" / (name + ".npz")
        choices = plan["frozen"]["choices"]
        if (
            mode == "oracle"
            and not RESULT.exists()
            and not path.exists()
            and not path.with_suffix(".json").exists()
        ):
            if model is None:
                model = job.language(plan, local=True)
                adapter, project = job.restore(
                    model, runner.sealed() / "salience.pt", plan, "salience"
                )
            with adapter.connected(model):
                data = lock.infer(model, project, ids, signal, choices)
            save(path, marker, data)
        archive["oracle", name] = lock.read(path, marker, choices, len(ids))
        proof["oracle"][name] = digest(path)
        if mode != "oracle":
            panels[name] = report(name, plan, archive, vectors, words, fields)
        print(name, len(ids), proof["oracle"][name], flush=True)
    if mode == "oracle":
        return
    spec = plan["evaluation"]
    main = panels[spec["primary_panel"]]
    result = proof | {
        "panels": panels,
        "duplicates": replicas(archive, plan, inputs),
        "gate": decision(
            main["delta"], main["rows"][spec["primary"]]["matched"]["both"], spec["gate"]
        ),
    }
    if mode == "score":
        write_once(RESULT, result)
    elif committed(RESULT) != result:
        raise ValueError("Emphasis results changed")
    print(digest(RESULT), result["gate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("oracle", "score", "verify"))
    torch.set_num_threads(1)
    run(parser.parse_args().mode)
