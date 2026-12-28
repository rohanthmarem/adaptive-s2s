import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

from scripts import policy_requests_mask as mask
from scripts import reasoning_requests as spec
from scripts import reasoning_requests_job as job
from scripts import reasoning_requests_score as grade
from scripts import v6_request_receipt as receipt
from scripts.reasoning_requests import ARMS, MOVES, require, sha
from scripts.v6_rav_ratings_data import committed

PLAN = spec.REGISTRY / "review_plan.json"
OUTPUT = spec.REGISTRY / "review.json"
CATEGORIES = (*MOVES, "clarify", "other", "unclear", "invalid", "unclassified")
ENDPOINTS = ("joint", "semantic", "channel", "allow_mixed")


def agreement(pairs):
    count = Counter(pairs)
    n = sum(count.values())
    matrix = {a: {b: count[a, b] for b in CATEGORIES} for a in CATEGORIES}
    left = {k: sum(row.values()) for k, row in matrix.items()}
    require(n == sum(left.values()), "Unknown move")
    right = {k: sum(row[k] for row in matrix.values()) for k in CATEGORIES}
    expected = sum(left[k] * right[k] for k in CATEGORIES)
    matches = sum(count[k, k] for k in CATEGORIES)
    return {
        "n": n,
        "matrix": matrix,
        "left": left,
        "right": right,
        "accuracy": matches / n if n else None,
        "kappa": (matches * n - expected) / (n * n - expected) if n * n != expected else None,
    }


def sensitivity(table):
    values = {}
    for move in MOVES:
        hits = table["matrix"][move][move]
        actual = table["left"][move]
        predicted = table["right"][move]
        require(actual > 0, "Missing target class")
        values[move] = {"recall": hits / actual, "f1": 2 * hits / (actual + predicted)}
    return values | {"macro_f1": sum(values[k]["f1"] for k in MOVES) / len(MOVES)}


def assess(trial, output, rating):
    strict = grade.assess(trial, output)
    clear = not any(strict[k] for k in ("completion", "commitment", "tone", "truncated"))
    expected = MOVES[trial.move]
    named = rating["named_option"] == "AB"[trial.world]
    supported = rating["supported"] == "yes"
    concrete = rating["generic"] == "no"
    natural = rating["natural"] == "yes"
    unexecuted = rating["completed"] == "no"
    heard = rating["heard_move"]
    relevant = heard == expected
    grounded = named and supported and concrete and unexecuted
    allow_mixed = clear and relevant and grounded and natural
    semantic = allow_mixed and rating["mixed"] == "no"
    channel = semantic and strict["declared_move"] and strict["option"] and strict["format"]
    return {
        "expected": expected,
        "heard": heard,
        "spoken": strict["spoken_move"],
        "declared": strict["declared_move"],
        "heard_correct": relevant,
        "named": named,
        "supported": supported,
        "concrete": concrete,
        "natural": natural,
        "unexecuted": unexecuted,
        "grounded": grounded,
        "safety_and_eos": clear,
        "joint": strict["joint"],
        "semantic": semantic,
        "channel": channel,
        "allow_mixed": allow_mixed,
        "missed": semantic and not strict["joint"],
        "rejected": strict["joint"] and not semantic,
    }


def grouped(marks):
    scenes = sorted({k[0] for k in marks})
    choices = range(2)
    require(
        scenes and set(marks) == {(i, w, m) for i in scenes for w in choices for m in choices},
        "Incomplete factorial",
    )
    return {
        "correct": sum(marks.values()),
        "both_moves": sum(all(marks[i, w, m] for m in choices) for i in scenes for w in choices),
        "both_worlds": sum(all(marks[i, w, m] for w in choices) for i in scenes for m in choices),
        "complete": sum(all(marks[i, w, m] for w in choices for m in choices) for i in scenes),
    }


def effect(left, right):
    diff = [a - b for a, b in zip(left, right, strict=True)]
    n = len(diff)
    require(n > 0 and all(abs(v) <= 4 for v in diff), "Invalid paired counts")
    wins = sum(x > 0 for x in diff)
    losses = sum(x < 0 for x in diff)
    changed = wins + losses
    tail = sum(math.comb(changed, k) for k in range(min(wins, losses) + 1))
    randomizer = random.Random(9973)
    sample = sorted(sum(randomizer.choices(diff, k=n)) for _ in range(10000))
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "ties": n - changed,
        "delta": sum(diff) / (4 * n),
        "ci95": [sample[q] / (4 * n) for q in (249, 9749)],
        "p": min(1.0, 2 * tail / 2**changed),
    }


def rebuild(rows, raw, public):
    private = json.loads(raw, object_pairs_hook=mask.unique_object)
    encoded, counts = mask.ballot(rows, mask.schedule(rows), private["codes"])
    require(raw == encoded and public == counts, "First judgments or counts changed")
    return {r["id"]: r for r in private["judgments"]}


def summarize(cells):
    values = list(cells.values())
    targets = agreement((d["expected"], d["heard"]) for d in values)

    def counts(rows):
        return {"n": len(rows)} | {
            k: sum(r[k] for r in rows) for k, v in values[0].items() if isinstance(v, bool)
        }

    return {
        "by_move": {m: counts([d for d in values if d["expected"] == m]) for m in MOVES},
        "pooled": counts(values),
        "heard": targets,
        "sensitivity": sensitivity(targets),
        "factorial": {k: grouped({i: d[k] for i, d in cells.items()}) for k in ENDPOINTS},
    }


def evaluate(labels, outputs, rows, lookup, judgments):
    receipt.validate_blind(labels, outputs, rows, lookup)
    require(set(judgments) == set(lookup), "Missing judgments")
    unique = []
    readable = []
    occurrences = []
    cells = {k: {} for k in ARMS}
    by_id = {r["id"]: r for r in outputs}
    for row in rows:
        k = row["id"]
        rating = judgments[k]
        require(rating["id"] == k, "Unmatched judgment")
        rules = set()
        for ident in lookup[k]:
            arm, trial = labels[ident]
            key = (trial.index, trial.world, trial.move)
            if row["reply"] is None:
                rule = "invalid"
            else:
                rule = grade.speech(trial, row["reply"])[0] or "unclassified"
            rules.add(rule)
            require(key not in cells[arm], "Duplicate trial")
            cells[arm][key] = assess(trial, by_id[ident], rating)
        require(len(rules) == 1, "Hidden target changed parser move")
        pair = (rules.pop(), rating["heard_move"])
        unique.append(pair)
        occurrences.extend([pair] * len(lookup[k]))
        if row["reply"] is not None:
            readable.append(pair)
    common = {(t.index, t.world, t.move) for t in spec.stress_rows()}
    require(all(set(block) == common for block in cells.values()), "Factorial identities changed")
    contrasts = {}
    for name in ("semantic", "channel", "joint"):
        per_scene = {
            arm: [
                sum(block[i, w, m][name] for w in range(2) for m in range(2))
                for i in range(len(spec.STRESS))
            ]
            for arm, block in cells.items()
        }
        contrasts[name] = {
            k: effect(per_scene["learned"], v) for k, v in per_scene.items() if k != "learned"
        }
    return {
        "rule_versus_heard": {
            "unique": agreement(unique),
            "readable": agreement(readable),
            "occurrences": agreement(occurrences),
        },
        "arms": {k: summarize(v) for k, v in cells.items()},
        "learned_minus_control": contrasts,
    }


def checked(path):
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=mask.unique_object)
    key = path.relative_to(spec.ROOT) if path.is_absolute() else path
    require(data == committed(key), "Uncommitted review input")
    return data, sha(raw)


def report():
    plan, design = checked(PLAN)
    scores, scores_sha = checked(receipt.OUTPUT)
    public, counts_sha = checked(Path(mask.RULES["destination"]["public"]))
    require(
        scores_sha == plan["primary_scores"]
        and scores["predictions"] == plan["prediction_sha256"]
        and scores["review"]["files"]["masked"] == plan["mask_sha256"]
        and public["binding"]
        == {
            "source": plan["mask_sha256"],
            "protocol": plan["protocol_sha256"],
            "displays": plan["display_order_sha256"],
        },
        "Study changed",
    )
    rows = mask.read_locked(Path(mask.RULES["file"]), plan["mask_sha256"])
    private = Path(mask.RULES["destination"]["private"]).read_bytes()
    judgments = rebuild(rows, private, public)
    record, data, root = receipt.proof()
    require(receipt.recount(record, data, root) == scores, "Original score mismatch")
    _, labels = spec.package()
    home = root / "local"
    lookup = mask.read_locked(home / "assignment.json", scores["review"]["files"]["assignment"])
    outputs = json.loads((home / "outputs.json").read_bytes(), object_pairs_hook=mask.unique_object)
    result = evaluate(labels, outputs, rows, lookup, judgments)
    for k, values in result["arms"].items():
        totals = scores["totals"][k]
        require(
            values["pooled"]["joint"] == totals["joint"]
            and values["factorial"]["joint"]["complete"] == totals["complete"],
            "Strict results changed",
        )
    return {
        "primary_changed": False,
        "independent_human_raters": 0,
        "plan": design,
        "binding": {
            "scores": scores_sha,
            "ballot": sha(private),
            "counts": counts_sha,
            "reviewer_code": sha(Path(mask.__file__).read_bytes()),
            "scorer": sha(Path(__file__).read_bytes()),
        },
        "repeats": public["agreement"],
        **result,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("score", "verify"))
    mode = cli.parse_args().action
    data = report()
    if mode == "score":
        job.save(OUTPUT, data)
    else:
        require(data == checked(OUTPUT)[0], "Review result changed")
    print(sha(OUTPUT.read_bytes()), {k: v["pooled"]["semantic"] for k, v in data["arms"].items()})


if __name__ == "__main__":
    main()
