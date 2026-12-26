import argparse
import json
from pathlib import Path

import numpy as np
import torch
from e2v_features import digest
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from v6_data import aligned
from v6_evaluate import measures
from v6_event_probe import Panel
from v6_local_events import WORK
from v6_matched import assignment, matches
from v6_token_affect import shuffled
from v6_tone_codes import DELAY, actor_states, histogram
from v6_tone_window import PROTOCOL as WINDOW, heads, smoothed_ids

from adaptive_s2s.affect_runtime import AffectRuntime

PROTOCOL = Path("experiments/encoder_v6/tone_decode_protocol.json")
SPEC = json.loads(PROTOCOL.read_text())


def label_targets(rows):
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Only training speakers can supply labels")
    targets = np.eye(8)[[r["label_idx"] for r in rows]]
    mass = np.zeros(len(rows))
    sources = SPEC["labels"]
    for corpus, recipe in sources.items():
        which = np.array([r["corpus"] == corpus for r in rows])
        if not which.any():
            raise ValueError("Missing training corpus")
        mass[which] = 1 / (len(sources) * which.sum())
        targets[which] *= recipe["acted"]
        if "listener" in recipe:
            votes = np.array([r["soft_target"] for r in rows if r["corpus"] == corpus])
            targets[which] += recipe["listener"] * votes
    return targets, mass


def fit(x, y, mass):
    if (x.shape != (len(mass), 256) or y.shape != (len(mass), 8) or mass.ndim != 1
            or not np.isclose(mass.sum(), 1) or not np.allclose(y.sum(1), 1)
            or not np.allclose(x.sum(1), 1) or any((a < 0).any() for a in (x, y, mass))):
        raise ValueError("Expected normalized tone frequencies, class targets, and sample weights")
    features = np.ascontiguousarray(x, dtype=np.float64)
    weighted = mass[:, None] * y
    penalty = SPEC["l2"]

    def loss(theta):
        log_prob = log_softmax(features @ theta.reshape(256, 8), axis=1)
        ce = -(weighted * log_prob).sum() + 0.5 * penalty * (theta @ theta)
        grad = features.T @ (mass[:, None] * np.exp(log_prob) - weighted)
        return ce, grad.ravel() + penalty * theta

    result = minimize(loss, np.zeros(256 * 8), method="L-BFGS-B", jac=True,
                      options={"maxiter": SPEC["max_steps"], "gtol": 1e-7})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Aborted decoder fit: {result.message}")
    return result.x.reshape(256, 8).astype(np.float32)


def code_features(hidden, counts, head, width):
    ids = smoothed_ids(hidden[:, DELAY:], width, head)
    return histogram(ids, counts - DELAY, 256, 0).numpy()


def posterior(runtime, hidden, lengths):
    time = torch.arange(hidden.size(1))[None, :]
    outputs = [runtime.probabilities(h.float(), time < n[:, None])
               for h, n in zip(hidden.split(48), lengths.split(48), strict=True)]
    return torch.cat(outputs).numpy().astype(np.float64)


def conversation(model, runtime, panel, candidates):
    state = panel.encode(model, WORK, 48)[0]
    ticks = SPEC["conversation_ticks"]
    gold = np.concatenate([posterior(runtime, state[:, :n], torch.full((len(state),), n)) for n in ticks])
    arrays = {}
    for name, width, head in candidates:
        codes = smoothed_ids(state[:, DELAY:], width, head)
        arrays[name] = np.concatenate([histogram(codes, torch.full((len(state),), n-DELAY), 256, 0).numpy()
                                       for n in ticks])
    return gold, arrays


def actor_data(args, runtime, candidates):
    rows, frames, _ = aligned()
    indices = np.flatnonzero([r["split"] in ("train", "validation") for r in rows])
    rows = [rows[i] for i in indices]
    state, lengths = actor_states(rows, frames, indices, args.model)
    targets = posterior(runtime, state, lengths)
    arrays = {k: code_features(state, lengths, head, width) for k, width, head in candidates}
    return rows, targets, arrays


def fidelity(teacher, scores):
    log_prob = log_softmax(scores, axis=1)
    kl = (teacher * (np.log(np.maximum(teacher, 1e-12)) - log_prob)).sum(1)
    same = teacher.argmax(1) == scores.argmax(1)
    return {"n": len(scores), "mean_kl": float(kl.mean()), "top1": float(same.mean()),
            "by_tick": {t: {"mean_kl": float(loss.mean()), "top1": float(hit.mean())}
                        for t, loss, hit in zip(SPEC["conversation_ticks"],
                            np.split(kl, len(SPEC["conversation_ticks"])),
                            np.split(same, len(SPEC["conversation_ticks"])), strict=True)}}


def evaluate(rows, logits, order):
    result = measures(rows, logits)
    for corpus, record in result.items():
        take = np.array([r["corpus"] == corpus for r in rows])
        selected = [r for r in rows if r["corpus"] == corpus]
        for task in (("acted", "listener") if corpus == "cremad" else ("acted",)):
            pairs = matches(selected, corpus, task == "listener")
            record[task + "_match"] = float(assignment(logits[take], pairs).mean())
            record[task + "_shuffle"] = float(assignment(logits[order][take], pairs).mean())
    return result


def scores(result):
    return np.array([result["cremad"]["WA"], result["ravdess"]["WA"],
                     result["cremad"]["listener_majority"]["accuracy"]])


def select(report):
    if report["split"] != "validation" or report["protocol"] != digest(PROTOCOL):
        raise ValueError("Development selection requires the declared protocol")
    reference = scores(report["continuous"])
    candidates = {name: data["ami"]["mean_kl"] for name, data in report["models"].items()
                  if (scores(data) >= reference - 0.03).all()}
    return min(candidates, key=candidates.get, default=None)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    if args.model.stem != SPEC["encoder"] or SPEC["source"] != WINDOW.name:
        raise ValueError("Use the declared encoder and vocabulary")
    runtime = AffectRuntime.load(args.model)
    train, held = Panel("train"), Panel("validation")
    if set(train.teams) & set(held.teams):
        raise ValueError("Overlapping meeting teams")
    candidates = [(key.removesuffix("_tone"), width, head)
                  for key, width, head in heads(args.vocabulary, args.model, train.sha)
                  if key.removesuffix("_tone") in SPEC["conditions"]]
    if sorted(k for k, _, _ in candidates) != sorted(SPEC["conditions"]):
        raise ValueError("Missing tone conditions")
    report = {"split": "validation", "protocol": digest(PROTOCOL), "encoder": digest(args.model),
              "ami_train": train.sha, "ami_dev": held.sha, "models": {}}
    natural, x_nat = conversation(args.model, runtime, train, candidates)
    test_nat, z_nat = conversation(args.model, runtime, held, candidates)
    del train, held
    rows, teacher, arrays = actor_data(args, runtime, candidates)
    train_rows, dev_rows = [[r for r in rows if r["split"] == split] for split in ("train", "validation")]
    if {r["speaker"] for r in train_rows} & {r["speaker"] for r in dev_rows}:
        raise ValueError("Overlapping actor panels")
    active = np.array([r["split"] == "train" for r in rows])
    order = shuffled(dev_rows)
    labels, weights = label_targets(train_rows)
    report["continuous"] = evaluate(dev_rows, np.log(np.maximum(teacher[~active], 1e-12)), order)
    print("continuous", scores(report["continuous"]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for key, width, head in candidates:
        x = arrays[key]
        vocabulary = args.vocabulary / (args.model.stem.rsplit("_", 1)[0] + "_" + key.rsplit("_", 1)[0] + ".pt")
        for mode, mix in SPEC["training"].items():
            name = key + "_" + mode
            a, p, n = (mix[k] for k in ("actors", "posteriors", "conversations"))
            targets = (a * labels + p * teacher[active]) / (a + p)
            if n:
                coef = fit(np.vstack([x[active], x_nat[key]]), np.vstack([targets, natural]),
                           np.r_[weights * (a + p), np.full(len(natural), n / len(natural))])
            else:
                coef = fit(x[active], targets, weights)
            item = evaluate(dev_rows, x[~active] @ coef, order)
            item["ami"] = fidelity(test_nat, z_nat[key] @ coef)
            saved = args.out / (name + ".pt")
            torch.save(dict(head, window=width, decoder=torch.from_numpy(coef), decoder_protocol=digest(PROTOCOL),
                            vocabulary_sha=digest(vocabulary), objective=mode), saved)
            item["head"] = digest(saved)
            report["models"][name] = item
            print(name, scores(item).round(4), round(item["ami"]["mean_kl"], 4), flush=True)
    report["chosen"] = select(report)
    print("chosen", report["chosen"])
    (args.out / "validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--vocabulary", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    run(cli.parse_args())
