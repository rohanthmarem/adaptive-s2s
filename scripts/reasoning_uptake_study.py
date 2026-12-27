from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import scipy
from reasoning_floor_data import digest, line, save
from reasoning_uptake_data import (
    ARCHIVE,
    EXPERIMENT,
    MANIFEST,
    PRIOR,
    SCENES,
    annotations,
    inventory,
    labels,
    next_response,
    partitions,
    transcript,
)
from reasoning_uptake_model import samples, train
from reasoning_uptake_score import summarize

CACHE = Path("out/reasoning_uptake")
PRED = CACHE / "blind.npz"
SPEC = EXPERIMENT / "uptake_protocol.json"
LOCK = EXPERIMENT / "uptake_lock.json"
RESULT = EXPERIMENT / "uptake_results.json"
PROTO_SHA = "f2ca6b7dadc9c24c5956eb74036b13daf48c09afaa209e3a954669fd74139de1"
FILES = [
    SPEC,
    *sorted(Path("scripts").glob("reasoning_uptake*.py")),
    *sorted(Path("tests").glob("test_reasoning_uptake*.py")),
]
EXTRA = [
    Path("scripts") / name
    for name in (
        "reasoning_floor_data.py",
        "reasoning_floor_guard.py",
        "guard_spoken_reasoning.py",
        "synthesis_focus_guard.py",
        "prepare_ami_scenario.py",
    )
] + [Path("src/adaptive_s2s/causal_prosody.py")]


def utc():
    return datetime.now(UTC).isoformat(timespec="seconds")


def git(*args):
    return subprocess.check_output(
        ["git", *args], text=True, timeout=15, stdin=subprocess.DEVNULL
    ).strip()


def ensure_clean(paths):
    if git("status", "--short", "--", *paths):
        raise ValueError("Commit frozen study inputs first")


def tensor_hash(arrays):
    result = sha256()
    for k, v in sorted(arrays.items()):
        a = np.ascontiguousarray(v)
        result.update(line([k, a.dtype.str, list(a.shape)]).encode())
        result.update(a.tobytes())
    return result.hexdigest()


def sources(groups):
    if digest(SPEC) != PROTO_SHA:
        raise ValueError("Changed registration")
    ensure_clean(FILES + EXTRA)
    cfg = json.loads(SPEC.read_bytes())
    if any(
        digest(p) != cfg["data"][k]
        for p, k in (
            (PRIOR, "membership_sha256"),
            (MANIFEST, "manifest_sha256"),
            (ARCHIVE, "manual_sha256"),
        )
    ):
        raise ValueError("Changed split or annotations")
    frames = [
        SCENES / "causal" / (r["meeting"] + ".npy")
        for part in groups.values()
        for r in part
    ]
    return cfg, {
        "protocol": git("log", "-1", "--format=%H", "--", SPEC),
        "implementation": git("log", "-1", "--format=%H", "--", *FILES),
        "code_sha256": {str(p): digest(p) for p in FILES + EXTRA},
        "causal_files": len(frames),
        "causal_digest": sha256(
            line({str(p): digest(p) for p in frames}).encode()
        ).hexdigest(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def freeze(groups, cfg):
    items = []
    split = []
    truth = {}
    coverage = {}
    with ZipFile(ARCHIVE) as archive:
        if inventory(archive, groups["fit"]) != cfg["audit"]["terminal_window_only"]:
            raise ValueError("Training support audit changed")
        for part in ("fit", "calibrate", "held"):
            y = []
            counts = Counter()
            start = len(items)
            for row in groups[part]:
                source = transcript(archive, row)
                counts.update(source.counts)
                records = list(samples(row, source))
                items.extend(records)
                if part == "held":
                    split.extend([row["split"]] * len(records))
                else:
                    y.extend(labels(archive, row, source))
            if part != "held":
                if len(y) != len(items) - start:
                    raise ValueError("Failed annotation join")
                truth[part] = y
            coverage[part] = dict(counts)
    if len(items) != len({i.key for i in items}) or not split:
        raise ValueError("Missing or duplicate question identifiers")
    pred, models, scales, donors, meta, latency = train(
        items, truth["fit"], truth["calibrate"], cfg["model"]
    )
    n = len(split)
    held = items[-n:]
    seen = {x.literal for x in items[:-n]}
    arrays = {
        "key": np.array([x.key for x in held]),
        "team": np.array([x.team for x in held]),
        "split": np.array(split),
        "donor": donors,
        "unseen": np.array([x.literal not in seen for x in held]),
    }
    for name, p in pred.items():
        if (
            p.shape[-2:] != (n, 2)
            or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))
        ):
            raise ValueError("Invalid frozen probabilities")
        arrays["p_" + name] = p
    provenance = {
        "counts": coverage,
        "held_ids": n,
        "held_acts_opened": False,
        "probability_and_membership_digest": tensor_hash(arrays),
        "weights_digest": tensor_hash(models),
        "transform_digest": sha256(line(scales).encode()).hexdigest(),
        "settings": meta,
    }
    return arrays, provenance, latency


def earlier_ids(cfg):
    path = Path(cfg["split"]["ids_only"])
    if digest(path) != cfg["split"]["ids_file_sha256"]:
        raise ValueError("Earlier source panel differs")
    keys = set()
    with path.open("rb") as stream:
        for raw in stream:
            key = re.match(rb'^\{\s*"key"\s*:\s*"([^"]+)"[,}]', raw)
            if not key or key[1] in keys:
                raise ValueError("Invalid prior membership")
            keys.add(key[1])
    return {k.decode() for k in keys}


def readout(z, row, source, old):
    acts, links = annotations(z, row, source, released=True)
    prior = {b for a, b in links if a in old}
    tokens = [x for x in source.events if x.text]
    starts = [x.start for x in tokens]
    for q in source.questions:
        response = next_response(q, tokens, starts, acts, links)
        code = acts.get(q.last.key)
        stale_source = bool(code and code.key in old)
        yield response, stale_source, response.target_id in prior


def join(groups, cfg, arrays, meta, *, audit=False):
    old = earlier_ids(cfg)
    keys = []
    replies = []
    keep = []
    exclusions = Counter()
    with ZipFile(ARCHIVE) as archive:
        for row in groups["held"]:
            source = transcript(archive, row)
            subset = list(readout(archive, row, source, old))
            if audit:
                from reasoning_uptake_verify import independent

                if independent(archive, row, source, old) != subset:
                    raise ValueError("Independent human response join differs")
            for q, (r, src, dst) in zip(source.questions, subset, strict=True):
                i = len(keys)
                if (
                    arrays["team"][i] != row["team"]
                    or arrays["split"][i] != row["split"]
                ):
                    raise ValueError("Changed group or split")
                keys.append(sha256(q.last.key.encode()).hexdigest())
                replies.append(r)
                keep.append(not (src or dst))
                exclusions[
                    "both"
                    if src and dst
                    else "source"
                    if src
                    else "response"
                    if dst
                    else "retained"
                ] += 1
    if not np.array_equal(keys, arrays["key"]):
        raise ValueError("Held prompt identity or order changed")
    predictions = {
        k.removeprefix("p_"): v for k, v in arrays.items() if k.startswith("p_")
    }
    metrics = summarize(predictions, replies, arrays, np.array(keep), meta)
    return {"earlier_membership_exclusion": dict(exclusions), **metrics}


def study(stage):
    groups = partitions()
    cfg, source = sources(groups)
    if stage == "fit":
        if LOCK.exists() or RESULT.exists():
            raise ValueError("Study already sealed")
        arrays, proof, speed = freeze(groups, cfg)
        tmp = PRED.with_suffix(".part.npz")
        np.savez(tmp, **arrays)
        tmp.replace(PRED)
        save(
            LOCK,
            {
                "frozen_utc": utc(),
                "source": source,
                "proof": proof,
                "two_linear_heads_us": speed,
            },
        )
        print(json.dumps(proof))
        return
    ensure_clean([LOCK])
    lock = json.loads(LOCK.read_bytes())
    if source != lock["source"]:
        raise ValueError("Changed code, environment or inputs after freeze")
    if stage == "verify":
        ensure_clean([RESULT])
        arrays, proof, _ = freeze(groups, cfg)
        if proof != lock["proof"]:
            raise ValueError("Refit or blind replay differs")
    else:
        if RESULT.exists():
            raise ValueError("Score already saved")
        with np.load(PRED, allow_pickle=False) as frozen:
            arrays = dict(frozen)
    if tensor_hash(arrays) != lock["proof"]["probability_and_membership_digest"]:
        raise ValueError("Predictions no longer match lock")
    report = join(
        groups, cfg, arrays, lock["proof"]["settings"], audit=stage == "verify"
    )
    if stage == "verify":
        previous = json.loads(RESULT.read_bytes())
        if previous["report"] != report or previous["lock_sha256"] != digest(LOCK):
            raise ValueError("Reproduced results differ")
        print(
            "Exact model, prediction, independent response join and aggregate replay",
            report["offered_after_input_screen"],
        )
    else:
        save(
            RESULT, {"scored_utc": utc(), "lock_sha256": digest(LOCK), "report": report}
        )
        print(
            json.dumps(
                {
                    "passes": report["passes"],
                    "new_questions": report["new_questions"],
                    "summary": report["conditional"]["all"],
                }
            )
        )
