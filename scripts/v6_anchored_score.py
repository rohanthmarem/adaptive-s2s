import json
import unicodedata
from collections import defaultdict
from statistics import fmean

import numpy as np

from scripts import v6_anchored as generation
from scripts import v6_prosem as ps
from scripts import v6_reply_corpus as corpus
from scripts.v6_translate_metrics import chrf, words

PLAN = generation.PLAN
TOL = corpus.PLAN["decoding"]["margin"]
UTTERANCE = ("topic", "empty_or_limit", "symbol", "overlap", "same_text", "length", "distance")
PAIR = ("both", "direction", "reverse", "same")
CONTRASTS = (
    ("anchored", "audio"),
    ("anchored", "text"),
    ("anchored", "anchored_zero"),
    ("anchored", "anchored_shuffled"),
    ("continued_anchored", "continued"),
    ("wide_anchored", "wide"),
    ("wide_anchored", "wide_anchored_shuffled"),
    ("wide_anchored", "continued_anchored"),
    ("continued_anchored", "anchored"),
)


def runs(text):
    seq = words(text)
    return {tuple(seq[i : i + 6]) for i in range(len(seq) - 5)}


def metrics(row, reply, limit, baseline, train):
    sequence = words(reply)
    empty_or_limit = bool(limit or not sequence)
    return {
        "speaker": row["speaker"],
        "script": row["script_id"],
        "topic": not empty_or_limit
        and bool(set(sequence).intersection(PLAN["topic_terms"][row["script_id"]])),
        "symbol": any(unicodedata.category(s) == "So" for s in reply)
        or any(x in reply for x in ("*", "<|", "|>", "<think>", "</think>")),
        "empty_or_limit": empty_or_limit,
        "overlap": bool(runs(reply) & train),
        "same_text": sequence == words(baseline),
        "distance": 1 - chrf(reply, baseline) if reply != baseline else 0.0,
        "length": len(sequence),
    }


def pairs(panel, texts):
    if len(texts) != len(panel["clips"]):
        raise ValueError("Missing generation in paired response comparison")
    rows = []
    for i, j in panel["pairs"]:
        x, y = panel["clips"][i], panel["clips"][j]
        a, b = x["target_reply"], y["target_reply"]
        if x["speaker"] != y["speaker"] or x["script_id"] != y["script_id"] or a == b:
            raise ValueError("Unexpected matched reply pair")
        v = chrf(texts[i], a) - chrf(texts[i], b)
        w = chrf(texts[j], b) - chrf(texts[j], a)
        rows.append(
            {
                "speaker": x["speaker"],
                "script": x["script_id"],
                "ids": [i, j],
                "both": v > TOL and w > TOL,
                "direction": v + w > TOL,
                "reverse": v < -TOL and w < -TOL,
                "same": words(texts[i]) == words(texts[j]),
            }
        )
    return rows


def compare(left, right, fields, draws=PLAN["draws"]):
    if not left or len(left) != len(right) or draws < 1:
        raise ValueError("Unpaired speaker panels")
    groups = defaultdict(list)
    for x, y in zip(left, right, strict=True):
        if any(x.get(k) != y.get(k) for k in ("speaker", "script", "ids")):
            raise ValueError("Speaker, script or pair differs between conditions")
        groups[x["speaker"]].append([float(x[k]) - float(y[k]) for k in fields])
    sizes = np.array([len(group) for group in groups.values()])
    totals = np.array([np.sum(group, axis=0) for group in groups.values()])
    rng = np.random.default_rng(PLAN["order_seed"])
    idx = rng.integers(len(groups), size=(draws, len(groups)))
    sims = totals[idx].sum(1) / sizes[idx].sum(1)[:, None]
    return {
        k: {
            "actors": len(groups),
            "n": len(left),
            "delta": float(totals[:, i].sum() / len(left)),
            "interval": np.quantile(sims[:, i], [0.025, 0.975]).tolist(),
        }
        for i, k in enumerate(fields)
    }


def summary(rows, fields):
    return {
        "n": len(rows),
        "actors": len({r["speaker"] for r in rows}),
        **{
            name: sum(r[name] for r in rows)
            for name in fields
            if name not in ("length", "distance")
        },
        **{name: fmean(r[name] for r in rows) for name in fields if name in ("length", "distance")},
    }


def latency(samples):
    if any(r["failed"] for r in samples):
        return None
    return {
        stage: {
            "mean": fmean(r[stage] for r in samples),
            "median": float(np.median([r[stage] for r in samples])),
            "p95": float(np.quantile([r[stage] for r in samples], 0.95)),
        }
        for stage in ("first", "elapsed")
    }


def outputs(rows, stops, decode):
    raw = {key: [None] * PLAN["recordings"] for key in PLAN["branches"]}
    for item in rows:
        branch = raw[item["name"]]
        if branch[item["item"]] is not None:
            raise ValueError("Repeated generation row")
        if item["failed"]:
            text, limit = "", True
        else:
            ids = item["tokens"]
            limit = ids[-1] not in stops
            text = decode(ids if limit else ids[:-1])
        branch[item["item"]] = (text, limit, item)
    if any(None in branch for branch in raw.values()):
        raise ValueError("Incomplete generation panel")
    return raw


def summarize(panel, raw, train):
    summaries = {}
    clips = {}
    matched = {}
    for name, branch in raw.items():
        texts, limited, samples = zip(*branch, strict=True)
        views = [
            metrics(row, text, limit, base[0], train)
            for row, text, limit, base in zip(
                panel["clips"], texts, limited, raw["text"], strict=True
            )
        ]
        branch_pairs = pairs(panel, texts)
        clips[name] = views
        matched[name] = branch_pairs
        changes = [r["changes"] for r in samples if r.get("changes") is not None]
        summaries[name] = {
            "clips": summary(views, UTTERANCE),
            "pairs": summary(branch_pairs, PAIR),
            "scripts": {
                k: summary([r for r in views if r["script"] == k], UTTERANCE)
                for k in panel["choices"]
            },
            "timing": latency(samples),
            "failed": sum(r["failed"] for r in samples),
            "distinct": len({tuple(words(x)) for x in texts}),
            "choices": sum(len(r.get("tokens", [])) for r in samples),
            "departures": np.sum(changes, axis=0).tolist() if changes else None,
        }
    comparisons = {}
    for left, right in CONTRASTS:
        comparisons[left + "_minus_" + right] = {
            "clips": compare(clips[left], clips[right], UTTERANCE),
            "pairs": compare(matched[left], matched[right], PAIR),
        }
    return summaries, comparisons


def main():
    from transformers import AutoTokenizer

    from scripts.v6_prosem_qwen_data import TOKENIZER

    sha = ps.committed(generation.PREDICTIONS)
    info, panel, records = generation.verify_output()
    if json.loads(generation.PREDICTIONS.read_bytes()) != info:
        raise ValueError("Changed development answers")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    raw = outputs(records, info["inputs"]["stops"], tokenizer.decode)
    train = set().union(*(runs(x["target_reply"]) for x in corpus.panels()["train"]["clips"]))
    arms, effects = summarize(panel, raw, train)
    chosen = effects[PLAN["primary"]]
    p = PLAN["thresholds"]
    checks = {
        "topic": chosen["clips"]["topic"]["delta"] >= p["content_gain_points"] / 100,
        "lexical_pairs": chosen["pairs"]["both"]["delta"] >= p["both_gain_points"] / 100,
        "variety": arms["anchored"]["distinct"] > arms["anchored_zero"]["distinct"],
        "no_failures": not info["failed"],
        "unsupported_fact": None,
    }
    ps.write_json(
        generation.RESULT,
        {
            "design": info["inputs"]["plan"],
            "predictions": sha,
            "arms": arms,
            "comparisons": effects,
            "checks": checks,
            "promotion": False,
        },
    )
    for name, a in arms.items():
        print(
            name,
            a["clips"]["topic"],
            a["pairs"]["both"],
            a["pairs"]["reverse"],
            a["clips"]["symbol"],
            a["clips"]["empty_or_limit"],
        )
    print(checks)


if __name__ == "__main__":
    main()
