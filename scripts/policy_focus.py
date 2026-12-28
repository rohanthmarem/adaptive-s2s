import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from scripts.policy_ground_inputs import clean_text, committed, digest, parse, require, sha
from scripts.policy_retention import ARMS as PRIOR, VISIBLE as OLD, messages as original

ROOT = Path("experiments/policy/focus")
LEARNING = ROOT / "learning.json"
DEVELOPMENT = ROOT / "development.json"
GRADING = ROOT / "grading.json"
STUDY = ROOT / "study.json"
WEIGHTS = ROOT / "weights.npz"
FIT = ROOT / "fit.json"
CALLS = ROOT / "calls.jsonl"
GUARD = ROOT / "resources.jsonl"
RECEIPT = ROOT / "capture.json"
BALLOT = ROOT / "grades.json"
RESULT = ROOT / "result.json"
LABELS = ("u0", "u1", "u2", "done", "withdrawn", "unclear")
STATES = ("open", "open", "open", "completed", "withdrawn", "unclear")
HEADS = ("state", "permuted", "lexical", "shape")
DYNAMIC = ("focus", "status", "permuted")
BASIC = ("current", "question")
STATIC = PRIOR + BASIC
ARMS = STATIC + DYNAMIC
OLD_COUNT = 36
DEV_COUNT = 48
PENALTY = 0.1
BINS = 4096
PROBES = (
    ("What name is on the desk?", "Can you read it?", "It says Jo."),
    ("How long is it?", "Three days.", "What's the fee?", "I need the ad.", "Ten dollars."),
    ("read the tag", "what's there", "skip the tag just say hello"),
    ("Who chose teal?", "I chose red. Which did you pick?", "I picked teal."),
)


def check(turns):
    require(
        isinstance(turns, (list, tuple)) and len(turns) in (3, 5)
        and all(clean_text(t) and "\n" not in t for t in turns),
        "Expected one or two complete exchanges followed by the user",
    )


def examples(seed):
    _, first, second, ask, fact, one, two, thanks, cancel, vague, which = seed
    replacement = cancel + " " + second
    quoted = fact + " The text below it says " + json.dumps(cancel) + "."
    variant = int(digest(seed[0])[:2], 16)
    return (
        ("u0", [first, ask, replacement] if variant % 2 else [first, one, second]),
        ("u0", [second, ask, fact, two, first]),
        ("u1", [first, ask, quoted if variant % 3 == 1 else fact]),
        ("u1", [first, one, second, ask, fact]),
        ("u2", [first, ask, second, two, fact]),
        ("u2", [second, ask, first, one, fact]),
        ("done", [second, two, thanks]),
        ("done", [first, ask, fact, one, thanks]),
        ("withdrawn", [first, ask, cancel]),
        ("withdrawn", [second, two, first, ask, cancel]),
        ("unclear", [first + " " + second, which, vague]),
        ("unclear", [first, ask, second, which, vague]),
    )


def training(seeds):
    require(len(seeds) == len({s[0] for s in seeds}) == 20, "Invalid learning groups")
    turns, labels, shuffled = [], [], []
    for seed in seeds:
        rows = examples(seed)
        other = [None] * len(rows)
        for size in (3, 5):
            subset = [j for j, (_, row) in enumerate(rows) if len(row) == size]
            order = sorted(subset, key=lambda j: digest(["focus-shuffle-1", rows[j][1]]))
            for dest, src in zip(subset, order, strict=True):
                other[dest] = rows[src][0]
        for label, row in rows:
            check(row)
            turns.append(row)
            labels.append(label)
        shuffled.extend(other)
    require(len(turns) == len(set(map(digest, turns))) == 240, "Duplicate learning example")
    require(Counter(labels) == Counter(shuffled) == Counter(dict.fromkeys(LABELS, 40)), "Label drift")
    return turns, labels, shuffled


def development():
    old, fresh = (parse(path.read_bytes()) for path in (OLD, DEVELOPMENT))
    require(len(old) == OLD_COUNT and len(fresh) == DEV_COUNT, "Development size changed")
    train, _, _ = training(parse(LEARNING.read_bytes()))
    known = {text.casefold() for turns in train for text in turns}
    for row in old + fresh:
        check(row)
        require(all(t.casefold() not in known for t in row), "Fitting turn reused for evaluation")
    require(len(set(map(digest, old + fresh))) == OLD_COUNT + DEV_COUNT, "Duplicate case")
    return old + fresh


def static(turns, arm):
    check(turns)
    require(arm in STATIC, "Not a baseline")
    if arm in PRIOR:
        return original(turns, arm)
    latest = turns[-1]
    if arm == "question":
        questions = [
            sentence
            for text in turns[::2]
            for sentence in re.split(r"(?<=[.!?])\s+", text)
            if sentence.endswith("?")
        ]
        if questions:
            latest = questions[-1]
    return original([latest], "natural")


def marker(turns, label, status_only=False):
    check(turns)
    index = LABELS.index(label)
    tag = "\n[Task " + STATES[index] + "]"
    if index >= 3:
        return tag
    position = len(turns) - 1 - 2 * index
    require(position >= 0 and not position % 2, "User pointer is out of range")
    if status_only:
        return tag
    quoted = json.dumps(turns[position], ensure_ascii=False)
    return f"{tag}\n[User turn {1 + position // 2}] {quoted}"


def schedule(cases):
    order = sorted(range(len(cases)), key=lambda i: digest(["focus-order-1", cases[i]]))
    jobs = []
    for i in order:
        names = BASIC + DYNAMIC if i < OLD_COUNT else ARMS
        for name in sorted(names, key=lambda arm: digest(["focus-arm-1", cases[i], arm])):
            jobs.append((i, name))
    return jobs


def registration():
    raw = committed(STUDY)
    study = parse(raw)
    for path, key in study["pins"].items():
        at_head = subprocess.check_output(
            ["git", "rev-parse", "--verify", f"HEAD:{path}"], stdin=subprocess.DEVNULL,
        ).decode().strip()
        require(at_head == key, f"Pin changed for {path}")
        if path not in study["scoring_files"]:
            committed(Path(path), key)
    turns, labels, shuffled = training(parse(LEARNING.read_bytes()))
    cases = development()
    jobs = schedule(cases)
    require(len(jobs) == len(set(jobs)) == study["logical_jobs"], "Schedule drift")
    return {
        "registration": sha(raw), "fit": digest([turns, labels, shuffled]),
        "cases": digest(cases), "schedule": digest(jobs), "count": len(jobs),
    }


def normalize(values):
    import numpy as np

    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.maximum(norm, 1e-8)


def features(hidden, spans, turns):
    import numpy as np

    check(turns)
    require(
        hidden.ndim == 2 and len(spans) == len(turns)
        and all(0 <= a < b <= len(hidden) for a, b in spans)
        and all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
        and spans[-1][1] == len(hidden),
        "Unauditable turn features",
    )
    width = hidden.shape[1]
    role = np.zeros((5, 2, width), dtype=np.float32)
    lexical = np.zeros((5, BINS), dtype=np.float32)
    timing = np.zeros((5, 3), dtype=np.float32)
    for i, ((a, b), text) in enumerate(zip(reversed(spans), reversed(turns), strict=True)):
        role[i] = hidden[a:b].mean(axis=0), hidden[b - 1]
        tokens = re.findall(r"\w+|[^\w\s]", text.casefold())
        for n in (1, 2):
            for j in range(len(tokens) + 1 - n):
                key = " ".join(tokens[j : j + n]).encode()
                bucket = int.from_bytes(hashlib.blake2s(key, digest_size=4).digest(), "little") % BINS
                lexical[i, bucket] += 1
        timing[i] = 1, np.log1p(len(text)) / 5, np.log1p(b - a) / 4
    return {
        "state": normalize(role).ravel() / 10**0.5,
        "lexical": normalize(lexical).ravel() / 5**0.5,
        "shape": timing.ravel() / 15**0.5,
    }


def ridge(x, labels):
    import numpy as np

    raw = np.asarray(x, dtype=np.float64)
    y = np.eye(len(LABELS))[[LABELS.index(k) for k in labels]]
    mu, prior = raw.mean(axis=0), y.mean(axis=0)
    centered = raw - mu
    gram = centered @ centered.T
    w = centered.T @ np.linalg.solve(gram + PENALTY * np.eye(len(x)), y - prior)
    out = np.vstack((w, prior - mu @ w)).astype(np.float32)
    require(np.isfinite(out).all(), "Non-finite probe")
    return out


def fit(vectors, labels, shuffled):
    return {
        name: ridge([r["state" if name == "permuted" else name] for r in vectors],
                    shuffled if name == "permuted" else labels)
        for name in HEADS
    }


def predict(vectors, weights, length):
    import numpy as np

    result = {}
    for name in HEADS:
        x = vectors["state" if name == "permuted" else name]
        matrix = weights[name]
        scores = x @ matrix[:-1] + matrix[-1]
        require(scores.shape == (6,) and np.isfinite(scores).all(), "Invalid state scores")
        result[name] = scores.tolist()
    return {"scores": result, "labels": choose(result, length)}


def choose(scores, length):
    import math

    require(scores.keys() == set(HEADS) and length in (3, 5), "Invalid readout")
    labels = {}
    for name, values in scores.items():
        require(len(values) == 6 and all(map(math.isfinite, values)), "Invalid scores")
        allowed = [j for j in range(6) if j != 2 or length == 5]
        labels[name] = LABELS[max(allowed, key=values.__getitem__)]
    return labels
