import argparse
from itertools import product
from pathlib import Path

import numpy as np

from scripts import v6_language_score as metrics
from scripts import v6_surrey as data
from scripts import v6_surrey_capture as study
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once
from scripts.v6_rav_ratings_data import committed


def exposure(rows, mode):
    repeats = []
    for i in study.REPEATS:
        speaker_count = 0
        seen = 0
        for train, dev, test in data.cuts(rows, mode, i):
            prior = [rows[j] for j in np.concatenate((train, dev))]
            actors = {r.actor for r in prior}
            scripts = {r.ordinal for r in prior}
            speaker_count += sum(rows[j].actor in actors for j in test)
            seen += sum(rows[j].ordinal in data.COMMON and rows[j].ordinal in scripts for j in test)
        repeats.append({"actor_seen": speaker_count, "shared_script_seen": seen})
    return repeats


def pair_stats(rows, p):
    groups = data.blocks(rows)
    C = len(data.CLASSES)
    l, r = np.triu_indices(C, k=1)
    cells = p[:, groups]
    pred = cells.argmax(-1)
    logp = np.log(np.maximum(cells.astype(float), 1e-35))
    diff = (logp[:, :, l, l] - logp[:, :, l, r]) + (logp[:, :, r, r] - logp[:, :, r, l])
    correct = (pred[:, :, l] == l) & (pred[:, :, r] == r)
    swapped = (pred[:, :, l] == r) & (pred[:, :, r] == l)
    counts = (pred[:, :, :, None] == np.arange(C)).sum(2)
    expected = counts[:, :, l] * counts[:, :, r] / (C * (C - 1))
    if len(l) * len(groups) != data.PLAN["structure"]["contrasts"]:
        raise ValueError("Unmatched shared prompts")
    return {
        "pairs": len(l) * len(groups),
        "trials": correct.size,
        "both": float(correct.mean()),
        "wrong_way": float(swapped.mean()),
        "null_both": float(expected.mean()),
        "assignment": float(((diff > 0) + 0.5 * (diff == 0)).mean()),
        "ties": float((diff == 0).mean()),
    }


def masks(rows):
    speakers = np.array([r.actor for r in rows])
    ordinals = np.array([r.ordinal for r in rows])
    shared = np.isin(ordinals, data.COMMON)
    reprise = np.isin(ordinals, data.PLAN["structure"]["neutral_common_reprises"])
    return speakers, {
        "all": np.ones(len(rows), bool),
        "shared": shared,
        "reprises": reprise,
        "other": ~(shared | reprise),
    }


def hits(rows, p):
    if (
        p.shape != (len(study.REPEATS), len(rows), len(data.CLASSES))
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
        or not np.allclose(p.sum(-1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Unregistered score panel")
    return p.argmax(2) == np.array([r.label for r in rows])


def measure(rows, p):
    correct = hits(rows, p)
    speakers, groups = masks(rows)
    y = np.array([r.label for r in rows])
    top = p.argmax(2)

    def pack(mask):
        stats = [metrics.stats(y[mask], v[mask], speakers[mask]) for v in top]
        return {
            "n": int(mask.sum()),
            "replicate_WA": [v["WA"] for v in stats],
            **{k: float(np.mean([v[k] for v in stats])) for k in stats[0]},
        }

    return {
        **{k: pack(v) for k, v in groups.items() if k != "reprises"},
        "reprises": {
            "n": int(groups["reprises"].sum()),
            "WA": float(correct[:, groups["reprises"]].mean()),
        },
        "actors": {actor: pack(speakers == i) for i, actor in enumerate(data.ACTORS)},
        "pairs": pair_stats(rows, p),
    }


def sign_probability(counts):
    signs = np.array(list(product((-1, 1), repeat=len(counts))), dtype=np.int64)
    return float(np.mean(np.abs(signs @ counts) >= abs(sum(counts))))


def delta(rows, a, b):
    gains = hits(rows, a).astype(int) - hits(rows, b).astype(int)
    actors, groups = masks(rows)
    diffs = {
        actor: {k: float(gains[:, m & (actors == i)].mean()) for k, m in groups.items()}
        for i, actor in enumerate(data.ACTORS)
    }
    count = np.array(
        [gains[:, groups["shared"] & (actors == i)].sum() for i in range(len(data.ACTORS))]
    )
    return {
        **{k: float(gains[:, mask].mean()) for k, mask in groups.items()},
        "actors": diffs,
        "p_shared": sign_probability(count),
        "wins": int((count > 0).sum()),
        "ties": int((count == 0).sum()),
    }


def score():
    ledger = study.verified()
    lock = committed(study.FEATURES)
    rows = data.expected()
    results = {}
    paper = data.PLAN["sources"]["paper_percent"]
    for mode in data.PLAN["protocols"]:
        table = {}
        for arm in study.ARMS:
            trials = []
            for path, stamp, _ in study.schedule(arm, lock):
                if stamp["mode"] == mode:
                    label = arm + "/" + path.stem
                    if digest(path) != ledger["files"][label]["sha"]:
                        raise ValueError("Changed predictions")
                    with np.load(path, allow_pickle=False) as z:
                        trials.append(z["probs"][np.argsort(z["held"])])
            table[arm] = np.stack(trials)
        measures = {arm: measure(rows, v) for arm, v in table.items()}
        primary = table["wide_delta"]
        teacher = table["emotion2vec_base"]
        results[mode] = {
            "exposure": exposure(rows, mode),
            "arms": measures,
            "wide_delta_minus": {
                name: delta(rows, primary, table[name]) for name in data.PLAN["contrast"]
            },
            "minus_local_teacher": {
                name: delta(rows, value, teacher) for name, value in table.items()
            },
            "minus_published_unmatched_pp": {
                name: {
                    metric: 100 * row["all"][metric] - reference
                    for metric, reference in paper.items()
                }
                for name, row in measures.items()
            },
        }
    return {
        "plan": digest(data.PROTOCOL),
        "predictions": digest(data.LOCK),
        "scorer": digest(Path(__file__)),
        "primary": results["unseen"]["wide_delta_minus"]["guided_medium232"],
        "modes": results,
        "removal_vs_matched": {
            arm: results["unseen"]["arms"][arm]["shared"]["WA"]
            - results["matched"]["arms"][arm]["shared"]["WA"]
            for arm in study.ARMS
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = score()
    if args.verify:
        if result != committed(data.RESULT):
            raise ValueError("Readout changed")
    else:
        write_once(data.RESULT, result)
    print(result["primary"]["shared"], result["primary"]["p_shared"], digest(data.RESULT))
