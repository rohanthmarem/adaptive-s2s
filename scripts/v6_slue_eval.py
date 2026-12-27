import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import run_v6_attribute_transfer as transfer
from scripts import run_v6_slue_words as word_run
from scripts import v6_paths_report as trial
from scripts import v6_slue_data as data
from scripts import v6_slue_words as words
from scripts.v6_cache import digest
from scripts.v6_nv_hold import write_once

EVAL = data.CFG["endpoint"]
PLAN = data.CFG["transfer"]
LOCK = data.DESIGN.with_name("slue_predictions.json")
RESULT = data.DESIGN.with_name("slue_eval.json")


def by_speaker(keys):
    groups = defaultdict(list)
    for i, (speaker, _) in enumerate(data.check_index(keys, len(keys))):
        groups[speaker].append(i)
    return (np.array(sorted(rows, key=keys.__getitem__)) for rows in groups.values())


def roll(keys, voice):
    other = np.empty_like(voice)
    for rows in by_speaker(keys):
        other[rows] = voice[np.roll(rows, 1)]
    return other


def ordinal(raw):
    name = raw.casefold().strip().strip("<>[]")
    if name in EVAL["exclude"]:
        return -1
    if name not in EVAL["order"]:
        raise ValueError(f"Unknown interview label {name!r}")
    return EVAL["order"].index(name)


def normalize(transcript):
    text = unicodedata.normalize("NFKC", transcript).casefold()
    return " ".join(re.findall(r"[^\W_]+", text))


def conditions(i, j, y, video, text, words):
    left, right = y[i], y[j]
    return {
        "all": np.ones(len(i), dtype=bool),
        "same_recording": video[i] == video[j],
        "adjacent_labels": right - left == 1,
        "opposite_labels": right - left == 2,
        "words_score_gap_at_most_025": np.abs(words[i] - words[j]) <= 0.25,
        "equal_ASR_words": (text[i] != "") & (text[i] == text[j]),
        "positive_vs_neutral": (left == 1) & (right == 2),
        "negative_vs_neutral": (left == 0) & (right == 1),
    }


def summarize(keys, rows, contrasts, draws):
    result = {"pairs": sum(count for count, _ in rows), "speakers": len(rows)}
    if not rows:
        return result
    points = np.stack([r for _, r in rows])
    means = points.mean(axis=0)
    n = len(points)
    rng = np.random.default_rng(EVAL["seed"])
    sampled = rng.integers(n, size=(draws, n), dtype=np.int32)
    frequencies = np.bincount(
        (sampled + n * np.arange(draws, dtype=np.int32)[:, None]).ravel(),
        minlength=n * draws,
    )
    boot = (frequencies.reshape(draws, n) / n) @ points

    def ci(v):
        return np.quantile(v, (0.025, 0.975)).tolist() if n > 1 else None

    result["arms"] = {
        name: {"score": float(means[j]), "interval95": ci(boot[:, j])}
        for j, name in enumerate(keys)
    }
    comparisons = {}
    for left, right in contrasts:
        a, b = keys.index(left), keys.index(right)
        gap = points[:, a] - points[:, b]
        comparisons[left + "-" + right] = {
            "delta": float(gap.mean()),
            "paired95": ci(boot[:, a] - boot[:, b]),
            "wins": int((gap > 0).sum()),
            "ties": int((gap == 0).sum()),
            "losses": int((gap < 0).sum()),
        }
    result["comparisons"] = comparisons
    return result


def study(names, texts, labels, forecasts, contrasts, draws=EVAL["draws"]):
    n = len(names)
    if (
        not n
        or len(texts) != n
        or len(labels) != n
        or any(z.shape != (n,) or not np.isfinite(z).all() for z in forecasts.values())
    ):
        raise ValueError("Incomplete interview forecast table")
    y = np.array([ordinal(v) for v in labels])
    normalized = np.array(list(map(normalize, texts)), dtype=object)
    recordings = np.array([data.key(k)[1] for k in names], dtype=object)
    results = {k: [] for k in ["all", *EVAL["controls"]]}
    bank = np.column_stack(list(forecasts.values()))
    for group in by_speaker(names):
        eligible = group[y[group] >= 0]
        i, j = np.where(y[eligible, None] < y[None, eligible])
        i, j = eligible[i], eligible[j]
        if not len(i):
            continue
        scores = (1 + np.sign(bank[j] - bank[i])) * 0.5
        for key, mask in conditions(
            i, j, y, recordings, normalized, forecasts["words"]
        ).items():
            if mask.any():
                results[key].append((int(mask.sum()), scores[mask].mean(axis=0)))
    return {
        key: summarize(list(forecasts), rows, contrasts, draws)
        for key, rows in results.items()
    }


def prepare(voice_job, word_job):
    plan, outputs = transfer.verify(voice_job)
    chosen = json.loads(trial.RESULT.read_bytes())
    index = data.load_index()
    names = [k for part in index["shards"] for k in part["names"]]
    texts, lexical, word_info = word_run.validated(
        word_run.RUNS / word_job, word_run.request(word_job)
    )
    paths = transfer.RUNS / voice_job
    with np.load(paths / "slue.npz") as z:
        arm = {
            name: z[name][:, 0].astype(np.float64)
            for name in plan["splits"]["slue"]["arms"]
        }
    if set(arm) != (set(PLAN["candidates"] + PLAN["controls"]) - {"seconds"}) or len(
        texts
    ) != len(names):
        raise ValueError("Transfer comparison incomplete")
    seconds = []
    for spec in index["shards"]:
        with np.load(data.PACKS / spec["file"]) as z:
            seconds.extend(z["samples"] / data.CFG["rate"])
    atom = arm[chosen["selected"]]
    other = roll(names, atom)
    table = arm | {
        "words": lexical,
        "selected": atom,
        "seconds": np.array(seconds),
        "misaligned": other,
        "v5_plus_words": lexical + arm["v5"],
        "misaligned_plus_words": lexical + other,
        "selected_plus_words": lexical + atom,
    }
    if any(
        v.shape != (len(names),) or not np.isfinite(v).all() for v in table.values()
    ):
        raise ValueError("Missing or corrupt forecasts")
    arrays = {k: words.stamp({}, v.tolist()) for k, v in table.items()}
    seal = {
        "plan": digest(data.DESIGN),
        "selection": digest(trial.RESULT),
        "scorer": digest(Path(__file__)),
        "index": digest(data.INDEX),
        "order": words.stamp({}, names),
        "summary": index["summary"],
        "voice_job": voice_job,
        "voice_request": digest(paths / "request.json"),
        "voice_outputs": outputs,
        "word_job": word_job,
        "word_output": word_info,
        "word_check": digest(Path(word_run.__file__)),
        "empty": sum(not t.strip() for t in texts),
        "arms": arrays,
        "selected": chosen["selected"],
        "selected_sha": chosen["selected_sha"],
    }
    return seal, names, texts, table


def ensure_sealed(path, seal, create):
    if create:
        write_once(path, seal)
    if not path.is_file() or json.loads(path.read_bytes()) != seal:
        raise ValueError("Complete predictions must be frozen before outcome access")


def outcomes(names):
    import pyarrow.parquet as pq

    labels = []
    for path, _ in data.archives():
        with pq.ParquetFile(path) as archive:
            records = archive.read(columns=["file", "label"], use_threads=False)
        if (
            records.column("file").to_pylist()
            != names[len(labels) : len(labels) + len(records)]
        ):
            raise ValueError("Unexpected label order")
        labels.extend(records.column("label").to_pylist())
    return labels


def run(voice_job, word_job, freeze):
    seal, names, texts, table = prepare(voice_job, word_job)
    ensure_sealed(LOCK, seal, freeze)
    if freeze:
        print("frozen", seal["selected"], len(names), digest(LOCK), flush=True)
        return
    raw = outcomes(names)
    metrics = study(names, texts, raw, table, [PLAN["primary"], *PLAN["secondary"]])
    summary = {
        "predictions": digest(LOCK),
        "protocol": seal["plan"],
        "selected": seal["selected"],
        "counts": dict(Counter(raw)),
        "primary": PLAN["primary"],
        "controls": PLAN["secondary"],
        "summary": seal["summary"],
        "scope": EVAL["scope"],
        "live_default": False,
        "results": metrics,
    }
    write_once(RESULT, summary)
    print(
        "all",
        metrics["all"]["pairs"],
        metrics["all"]["speakers"],
        {k: round(v["score"], 5) for k, v in metrics["all"]["arms"].items()},
        metrics["all"]["comparisons"]["-".join(PLAN["primary"])],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["freeze", "score"])
    cli.add_argument("voice_job")
    cli.add_argument("word_job")
    args = cli.parse_args()
    run(args.voice_job, args.word_job, args.action == "freeze")
