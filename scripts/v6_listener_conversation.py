import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_policy_check_asr import VOCAB, WEIGHTS, recognizer
from v6_ivie import WORK, points, verify
from v6_ivie_bench import CFG, LAG, audio, encode, measures, recover_words, summary, word_labels

from scripts.v6_cache import cached, digest, save
from scripts.v6_libri_features import TICKS
from scripts.v6_listener_focus import CONTROL, LOCK, PRIMARY, SHUFFLE, load_models, rotate

CLOCK = WORK / "emphasis_clocks.npz"


def free(keys):
    values = [k for k in keys if k not in CFG["exclusions"] and k[2] == "c"]
    if not values or len(values) != len(set(values)):
        raise ValueError("Expected unique free conversation recordings")
    return values


def projections(models, decoded, hidden):
    tokens = [word for word, _, _ in decoded]
    spans = [(a, b) for _, a, b in decoded]
    scores = {k: m.predict(tokens, spans, hidden[LAG:]) for k, m in models.items()}
    scores["duration"] = np.array([b - a for a, b in spans])
    scores[SHUFFLE] = rotate(scores[PRIMARY], [len(tokens)])
    return scores


def score(decoded, scores, marks):
    if not decoded or any(len(values) != len(decoded) for values in scores.values()):
        raise ValueError("Missing word predictions")
    spans = [(a, b) for _, a, b in decoded]
    y, aligned, mask = word_labels(spans, marks)
    coverage = {"marks": len(marks["P"]), "aligned": aligned, "active": int(mask.sum()),
                "positives": int(y[mask].sum()), "decoded": len(decoded)}
    return measures(y[mask], {name: values[mask] for name, values in scores.items()}), coverage


def timings(keys, *, generate):
    pins = {"code": digest(Path(__file__)), "source": digest(LOCK.with_name("ivie_source.json")),
            "align": digest(Path(__file__).with_name("v6_ivie_bench.py")),
            "recognizer": WEIGHTS, "vocabulary": VOCAB, "keys": keys}
    if not cached(CLOCK, pins):
        if not generate:
            raise ValueError("Build the CTC timing cache before evaluation")
        session, vocab = recognizer()
        words = {}
        for key in keys:
            data = recover_words(audio(WORK, key), session, vocab)
            if not data:
                raise ValueError(f"Empty recognition for {key}")
            words[key] = [(w, int(a), int(b)) for w, a, b in data]
        save(CLOCK, pins, {"data": np.frombuffer(json.dumps(words).encode(), np.uint8)})
    with np.load(CLOCK, allow_pickle=False) as archive:
        words = json.loads(archive["data"].tobytes())
    if list(words) != keys:
        raise ValueError("Changed recording order")
    return words


def run(keys, words):
    import torch

    from adaptive_s2s.affect_runtime import AffectRuntime

    torch.set_num_threads(1)
    heads = load_models()
    engine = AffectRuntime.load(TICKS)
    results, coverage = {}, {}
    for key in keys:
        with torch.inference_mode():
            states, _ = encode(audio(WORK, key), {"alpha157": engine})
        predictions = projections(heads, words[key], states["alpha157"])
        marks = points((WORK / f"labels/{key}.pms").read_bytes())
        results[key], coverage[key] = score(words[key], predictions, marks)
    return {
        "design": digest(LOCK), "heads": digest(LOCK.with_name("listener_focus.json")),
        "code": digest(Path(__file__)), "timings": digest(CLOCK), "coverage": coverage,
        "clocks": {"model": WEIGHTS, "vocabulary": VOCAB}, "transfer": summary(results, CONTROL),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--clocks", action="store_true")
    task.add_argument("--out", type=Path)
    args = parser.parse_args()
    clips = free(verify(WORK))
    decoded = timings(clips, generate=args.clocks)
    if args.clocks:
        print(len(clips), sum(len(data) for data in decoded.values()), flush=True)
    else:
        report = run(clips, decoded)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for arm, info in report["transfer"]["models"].items():
            print(arm, info["macro"], info["delta_ci95"], flush=True)
