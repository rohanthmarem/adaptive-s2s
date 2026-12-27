import argparse
import json
from pathlib import Path

import torch
from sklearn.cluster import MiniBatchKMeans
from v6_boundaries import fingerprint
from v6_event_probe import Panel, compare, metrics
from v6_local_events import CONFIG, EVENTS, WORK, aligned, fit, logits
from v6_local_events import PROTOCOL as LOCAL_PROTOCOL

from adaptive_s2s.acoustic_tokens import AcousticUnits, EventVocabulary

PROTOCOL = Path("experiments/encoder_v6/discrete_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())


def fit_vocabulary(training):
    if training.ndim != 3 or training.shape[-1] != len(EVENTS) or not training.isfinite().all():
        raise ValueError("Invalid event training predictions")
    scores = training.flatten(0, 1).float().sigmoid()
    scale = scores.sqrt().std(0).clamp_min(0.03)
    size = SPEC["vocabulary"]
    learner = MiniBatchKMeans(n_clusters=size, random_state=SPEC["seed"], n_init=3, batch_size=2048, max_iter=35)
    learner.fit((scores.sqrt() / scale).numpy())
    centers = torch.from_numpy(learner.cluster_centers_)
    bundle = {"scale": scale, "centers": centers, "values": (centers * scale).square().clamp(0, 1)}
    ids = EventVocabulary(bundle).encode(scores).long()
    totals = torch.zeros_like(centers).index_add_(0, ids, scores)
    count = torch.bincount(ids, minlength=size)[:, None]
    bundle["values"] = torch.where(count > 0, totals / count.clamp_min(1), bundle["values"])
    return bundle


def statistics(ids, size):
    counts = torch.bincount(ids.long().flatten(), minlength=size)
    p = counts[counts > 0].double() / ids.numel()
    return {"used": len(p), "entropy_bits": float(-(p * p.log2()).sum()), "top_share": float(p.max())}


def indicators(ids, size):
    if ids.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError("Expected integer IDs")
    ids = ids.long()
    if ids.ndim != 3 or not ((ids >= 0) & (ids < size)).all():
        raise ValueError("Invalid token sequence")
    shape = (*ids.shape, size)
    return torch.zeros(shape, dtype=torch.float16).scatter_(-1, ids.unsqueeze(-1), 1).flatten(2)


def project(head, ids, size):
    weight = head["weight"].unflatten(-1, (ids.size(-1), size))
    return sum(w.T[i.long()] for w, i in zip(weight.unbind(1), ids.unbind(-1), strict=True)) + head["bias"]


@torch.inference_mode()
def codes(units, hidden):
    return torch.cat([units.logits(batch).argmax(-1).byte() for batch in hidden.split(64)])


def evaluate(path, train, held, work, *, bounded=False):
    sha = fingerprint(path)
    units = AcousticUnits.load(path)
    lag = units.lag
    if lag != SPEC["unit_delay_ticks"] or units.size != SPEC["vocabulary"]:
        raise ValueError("Different acoustic token protocol")
    batch = 8 if bounded else 48
    source = aligned(train.encode(path, work, batch)[0], lag)
    target = aligned(held.encode(path, work, batch)[0], lag)
    inputs, test = codes(units, source), codes(units, target)
    ref = fit(source, train.target, bounded=bounded)

    def probe(states):
        if bounded:
            return torch.cat([logits(ref, part) for part in states.split(32)])
        return logits(ref, states)

    bundle = fit_vocabulary(probe(source))
    vocab = EventVocabulary(bundle)
    predictions = probe(target)
    discrete = vocab.encode(predictions.sigmoid())
    reconstructed = vocab.decode(discrete).logit(eps=1e-7)
    results = {"continuous": metrics(held.target, predictions, held.teams),
               "event": metrics(held.target, reconstructed, held.teams)}
    usage = {"event": statistics(discrete, units.size)}
    del source, target
    for name, keep in {"speech": [0], "delivery": [1], "both": [0, 1]}.items():
        if len(keep) == 1:
            usage[name] = statistics(test[:, :, keep[0]], units.size)
        if bounded:
            head = fit(inputs[:, :, keep], train.target, categories=units.size)
        else:
            head = fit(indicators(inputs[:, :, keep], units.size), train.target)
        guessed = project(head, test[:, :, keep], units.size)
        results[name] = metrics(held.target, guessed, held.teams)
    out = work / f"{sha}_{lag}_discrete.pt"
    torch.save({
        "protocol": fingerprint(LOCAL_PROTOCOL), "training": train.sha, "encoder": sha, "lag": lag,
        "events": EVENTS, "burn_in": CONFIG["burn_in"], "vocabulary": bundle,
        "vocabulary_protocol": fingerprint(PROTOCOL), **ref,
    }, out)
    return {
        "encoder": sha, "units": fingerprint(path.with_name("units.pt")), "usage": usage, "scores": results,
        "vs_continuous": {k: compare(v, results["continuous"]) for k, v in results.items() if k != "continuous"},
        "event_vs_both": compare(results["event"], results["both"]),
    }


def run(args):
    split = "test" if args.test else "validation"
    train, held = Panel("train"), Panel(split)
    if set(train.teams) & set(held.teams):
        raise ValueError("Leaking teams")
    WORK.mkdir(parents=True, exist_ok=True)
    report = {"protocol": fingerprint(PROTOCOL), "training": train.sha, "held": held.sha, "split": split,
              "train_windows": len(train.teams), "held_windows": len(held.teams), "models": {}}
    for path in args.encoders:
        name = path.parent.name
        if name in report["models"]:
            raise ValueError("Duplicate encoder")
        result = evaluate(path, train, held, WORK, bounded=args.bounded)
        report["models"][name] = result
        for method, scores in result["scores"].items():
            print(name, method, *(round(scores[k]["average_precision"], 4) for k in EVENTS), flush=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("encoders", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--test", action="store_true")
    cli.add_argument("--bounded", action="store_true")
    torch.set_num_threads(1)
    run(cli.parse_args())
